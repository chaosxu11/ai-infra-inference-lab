"""CPU transfer experiments: compare with independent oracles and saved runs."""

from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from infra_lab.hf_parity import _first_difference, projection
from infra_lab.model import Decoder, Shape, dense_attention, rope
from infra_lab.nano import local_trace
from infra_lab.prefix import Key, PrefixStore, capacity_sweep, prefix_demo
from infra_lab.split_kv import State, merge, split_attention, split_demo
from practice import oss_reference
from practice.oss import TASKS, _check

ROOT = Path(__file__).resolve().parents[1]


def saved(name):
    data = json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf-8"))
    if data["schema"] != 1 or data["task"] != name:
        raise ValueError("wrong saved result")
    return data["data"]


class PrefixTests(unittest.TestCase):
    def test_exact_boundary_tail_namespace_and_release(self):
        s = PrefixStore(Decoder(), 6, 4)
        stem = tuple(range(8))
        self.assertEqual(s.prefill(stem).reused, 0)
        self.assertEqual(s.prefill(stem).reused, 4)
        self.assertEqual(s.prefill(stem + (0,)).reused, 8)
        self.assertEqual(s.prefill(stem, "other").reused, 0)
        self.assertEqual(s.prefill((0, 1, 2)).reused, 0)
        self.assertEqual(s.pool.used, 4)
        self.assertNotEqual(
            s.entries[Key("default", stem)].table, s.entries[Key("other", stem)].table
        )
        s.close()
        s.close()
        self.assertEqual(s.pool.available, 6)
        with self.assertRaises(RuntimeError):
            s.prefill(stem)

    def test_oldest_unlocked_leaf_only(self):
        s = PrefixStore(Decoder(), 3, 2)
        a, b, c = (1, 2, 3, 4), (1, 2, 5, 6), (1, 2, 7, 8)
        for ids in (a, b, a + (9,)):
            s.prefill(ids)
        # Extending A with a private tail already needed one page, evicting B.
        self.assertNotIn(Key("default", b), s.entries)
        self.assertIn(Key("default", a), s.entries)
        self.assertEqual(s.prefill(c).reused, 2)
        self.assertEqual(s.pool.used, 3)
        self.assertEqual(s.prefill(c + (9,)).evicted, 1)
        self.assertNotIn(Key("default", a), s.entries)
        s.close()

    def test_boundaries_and_failed_forward(self):
        s = PrefixStore(Decoder(), 2, 2)
        s.prefill([1, 2])
        old = list(s.entries)
        for bad in ([], [True], [100]):
            with self.assertRaises(ValueError):
                s.prefill(bad)
        with self.assertRaises(ValueError):
            s.prefill([1], "")
        with self.assertRaises(MemoryError):
            s.prefill([1] * 5)
        self.assertEqual(list(s.entries), old)
        with patch.object(s.model, "forward", side_effect=RuntimeError("broken")):
            with self.assertRaisesRegex(RuntimeError, "broken"):
                s.prefill([1, 2, 3])
        s.audit()
        self.assertEqual(s.prefill([1, 2, 3]).reused, 2)
        s.close()

    def test_seeded_against_dense_and_longest_prefix(self):
        rng = np.random.default_rng(16)
        model = Decoder(Shape(layers=1, heads=2, kv_heads=1, dim=4))
        for pages in (1, 2, 3, 5):
            for block in (1, 2, 3, 4):
                s = PrefixStore(model, pages, block)
                for _ in range(24):
                    size = int(rng.integers(1, pages * block + 1))
                    ids = tuple(map(int, rng.integers(0, 3, size=size)))
                    if size >= block and rng.random() < 0.6:
                        ids = (1,) * block + ids[block:]
                    ns = str(int(rng.integers(0, 2)))
                    expect = max(
                        (
                            len(x.tokens)
                            for x in s.entries
                            if x.namespace == ns
                            and len(x.tokens) < size
                            and x.tokens == ids[: len(x.tokens)]
                        ),
                        default=0,
                    )
                    got = s.prefill(ids, ns)
                    self.assertEqual(got.reused, expect)
                    self.assertEqual(got.computed, size - expect)
                    self.assertLessEqual(got.retained, pages)
                    np.testing.assert_allclose(
                        got.logits, model.forward(ids)[expect:], rtol=1e-5, atol=1e-5
                    )
                s.close()

    def test_capacity_sweep_raw_rows(self):
        for row, run in zip(saved("prefix-sweep"), capacity_sweep(), strict=True):
            self.assertEqual(row["pages"], run["pages"])
            self.assertEqual(row["pages_after_close"], 0)
            self.assertEqual(row["reused_tokens"], sum(r["reused"] for r in row["cases"]))
            self.assertEqual(row["computed_tokens"], sum(r["computed"] for r in row["cases"]))
            for old, new in zip(row["cases"], run["cases"], strict=True):
                self.assertLess(old.pop("max_abs"), 1e-5)
                self.assertLess(new.pop("max_abs"), 1e-5)
                self.assertEqual(old, new)

    def test_saved_work_is_not_a_timing(self):
        frozen, replay = saved("prefix"), prefix_demo()
        for key in (
            "cold_tokens",
            "computed_tokens",
            "reused_tokens",
            "peak_pages",
            "pages_after_close",
        ):
            self.assertEqual(frozen[key], replay[key])
        self.assertEqual((frozen["cold_tokens"], frozen["reused_tokens"]), (55, 20))
        for old, new in zip(frozen["cases"], replay["cases"], strict=True):
            for key in ("reused", "evicted", "case", "retained", "computed", "namespace", "tokens"):
                self.assertEqual(old[key], new[key])
            self.assertLess(old["max_abs"], 1e-5)


class SplitTests(unittest.TestCase):
    def test_masked_empty_and_many_partitions(self):
        rng = np.random.default_rng(13)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for n in (1, 3, 9, 12):
                for kv in (1, 2, 4):
                    q = rng.standard_normal((n, 4, 6), dtype=np.float32)
                    k, v = rng.standard_normal((2, n, kv, 6), dtype=np.float32)
                    ref = dense_attention(q, k, v)
                    for t in {1, n, (n + 1) // 2}:
                        for cuts in (1, 2, 3, 5, 16):
                            out = split_attention(q[-t:], k, v, cuts)
                            self.assertEqual(out.dtype, np.float32)
                            np.testing.assert_allclose(ref[-t:], out, atol=1e-5, rtol=1e-5)

    def test_shift_of_1000_and_bad_inputs(self):
        q = np.ones((1, 1, 1), np.float32)
        k = np.array([1000, 999, -1000], np.float32).reshape(3, 1, 1)
        v = np.array([0, 1, 2], np.float32).reshape(3, 1, 1)
        self.assertAlmostEqual(split_attention(q, k, v, 9).item(), 1 / (1 + np.e), places=6)
        for parts in (0, -1, True, 257):
            with self.assertRaises(ValueError):
                split_attention(q, k, v, parts)
        for inputs in (
            (q, k, v[:-1]),
            (q, k * np.nan, v),
            (q[:0], k, v),
            (q.astype(float), k, v),
            (k, q, q),
        ):
            with self.assertRaises(ValueError):
                split_attention(*inputs, 3)

    def test_empty_state_and_negative_control(self):
        z = np.zeros((1, 1, 1), np.float32)
        empty = State(z - np.inf, z, z)
        with self.assertRaises(ValueError):
            merge(empty, empty).output()
        frozen, observed = saved("split-kv"), split_demo()
        self.assertEqual(len(frozen["cases"]), 5)
        for a, b in zip(frozen["cases"], observed["cases"], strict=True):
            self.assertLess(max(a["split_max_abs"], a["online_max_abs"]), 1e-5)
            for name in ("kv", "queries", "kv_heads", "empty_partitions"):
                self.assertEqual(a[name], b[name])
        self.assertEqual(frozen["two_block_control"]["mean_of_outputs"], 0.5)
        self.assertAlmostEqual(
            frozen["two_block_control"]["rescaled"], 1 / (1 + np.exp(-6)), places=6
        )


class IntegrationTests(unittest.TestCase):
    def test_rope_permutation_against_direct_rotation(self):
        rng = np.random.default_rng(67)
        w = rng.standard_normal((13, 24), dtype=np.float32)
        x = rng.standard_normal((5, 13), dtype=np.float32)
        local = rope((x @ w).reshape(5, 3, 8), start=2)
        half = (x @ projection(w, 3).T).reshape(5, 3, 8)
        turned = np.concatenate([-half[..., 4:], half[..., :4]], axis=-1)
        angles = np.arange(2, 7)[:, None, None] / (10000 ** (np.arange(4) / 4))
        angles = np.concatenate([angles, angles], axis=-1)
        rotated = half * np.cos(angles) + turned * np.sin(angles)
        np.testing.assert_allclose(
            rotated, local[..., [0, 2, 4, 6, 1, 3, 5, 7]], atol=2e-6, rtol=1e-5
        )
        with self.assertRaises(ValueError):
            projection(w, 5)
        self.assertEqual(_first_difference(np.zeros((2, 3)), np.eye(2, 3)), [0, 0])

    def test_real_transformers_record_and_negative_control(self):
        doc = saved("hf")
        self.assertEqual(doc["backend"], "eager")
        self.assertEqual(doc["cache"], "DynamicCache")
        self.assertEqual(doc["positions_checked"], sum(r["positions"] for r in doc["cases"]))
        self.assertEqual(doc["logits_per_path"], 37 * 64)
        for row in doc["cases"]:
            self.assertTrue(row["top1_equal"])
            self.assertEqual(row["cache_lengths"][-1], row["positions"])
            self.assertEqual(set(row["max_abs"]), {"hf_full", "hf_incremental", "lab_paged"})
            self.assertLess(max(row["max_abs"].values()), 1e-5)
        self.assertEqual(doc["transpose_only"]["first_bad_position_vocab"][0], 1)
        self.assertGreater(doc["transpose_only"]["max_abs"], 1)

    def test_nano_traces_and_local_reexecution(self):
        doc = saved("nano")
        self.assertEqual(doc["prefix_hits"], [0, 256, 512, 0])
        for row in doc["cases"]:
            self.assertEqual(row["lab"], local_trace(row["prompt_B"]))
            for trace in [row["lab"], row["nano"]]:
                self.assertEqual(trace["free_after"], 8)
                self.assertEqual(sum(trace["work_per_turn"]), 6 + row["prompt_B"])
                self.assertLessEqual(max(trace["work_per_turn"]), 6)
        self.assertEqual(doc["cases"][0]["nano"]["output_turns"]["A"], [1, 3, 4, 5])
        self.assertEqual(doc["cases"][1]["nano"]["output_turns"]["A"], [1, 4, 5, 6])

    def test_new_exercises_and_wrong_variants(self):
        for seed in (42, 307):
            self.assertEqual(
                sum(_check(w, getattr(oss_reference, name), seed) for w, name in TASKS.items()), 333
            )
        bad = {
            "w07": lambda matrix, heads: matrix.T,
            "w12": lambda terminal, *args: terminal,
            "w13": lambda tokens, *args: len(tokens),
            "w15": lambda a, b: State(
                np.maximum(a.high, b.high), a.mass + b.mass, a.total + b.total
            ),
            "w21": lambda size, first, empty, elapsed: None if size < 2 else elapsed / (size - 1),
        }
        for week, f in bad.items():
            with self.subTest(week=week), self.assertRaises(AssertionError):
                _check(week, f, 42)
