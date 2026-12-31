"""Validate the project's single story across scheduling, attention, and release."""

import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from infra_lab.engine import replay
from cpp_lab import REPLAY_CASES, check_replay_output
from infra_lab.journey import journey
from infra_lab.split_kv import State, merge
from practice.reference import plan

ROOT = Path(__file__).resolve().parents[1]


def student_modules(planner=plan, combine=merge):
    # Never import the learner's working files in the reference suite.
    return patch.dict("sys.modules", {
        "practice.mine": SimpleNamespace(plan=planner),
        "practice.oss_mine": SimpleNamespace(merge=combine),
    })


class JourneyTests(unittest.TestCase):
    def test_cpp_replay_checks_accepted_candidate_and_rejects_wrong_stop(self):
        trace = journey()["trace"]
        rows = ["1 3 3 0 -1 0", "2 2 5 1 0 0", "3 1 6 2 17 0", "4 1 7 3 34 1"]
        good = "\r\n".join(rows) + "\r\n"
        check_replay_output(good, trace)
        for output, message in [
            ("", "no output"),
            ("turn 1", "expected turn positions"),
            (good.replace("3 3 0 -1", "3 3 1 47"), "turn 1, generated"),
            (good.replace("5 1 0", "5 1 -1"), "turn 2, accepted"),
            (good.replace("6 2 17", "5 2 17"), "turn 3, kv"),
            ("\n".join(rows[:3]), "missing turn 4"),
            (good + rows[-1], "extra output"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                check_replay_output(output, trace)

    def test_cpp_replay_cases_cover_partial_chunks_and_single_output(self):
        for p, g, c in REPLAY_CASES:
            with self.subTest(prompt=p, outputs=g, chunk=c):
                rows = []
                first = (p + c - 1) // c
                for turn in range(1, first + g):
                    count = max(0, turn - first + 1)
                    total = min(p, turn * c) + max(0, count - 1)
                    fresh = min(c, p - (turn - 1) * c) if turn <= first else 1
                    chosen = (30 + 17 * turn) % 64 if count else -1
                    rows.append(f"{turn} {fresh} {total} {count} {chosen} {int(count == g)}")
                check_replay_output("\n".join(rows), journey(p, g, c)["trace"])

    def test_single_prompt_first_output_and_final_release(self):
        run = journey()
        rows = run["trace"]
        self.assertEqual([x["new"] for x in rows], [3, 2, 1, 1])
        self.assertEqual([x["kv"] for x in rows], [3, 5, 6, 7])
        self.assertEqual([x["table"] for x in rows], [[0], [0, 1], [0, 1], [0, 1]])
        self.assertEqual([x["generated"] for x in rows], [0, 1, 2, 3])
        self.assertEqual([x["token"] is None for x in rows], [True, False, False, False])
        self.assertEqual([x["finished"] for x in rows], [False, False, False, True])
        self.assertEqual(run["work"], 7)
        self.assertEqual(run["pages_after"], 0)

    def test_lengths_and_page_boundaries(self):
        for p, g, c, b in [(1, 1, 6, 1), (4, 3, 4, 4), (6, 1, 3, 4), (11, 4, 7, 3), (17, 2, 1, 5)]:
            with self.subTest(prompt=p, outputs=g, chunk=c, block=b):
                r = journey(p, g, c, b)
                first = (p + c - 1) // c
                self.assertEqual(r["first_turn"]["A"], first)
                self.assertEqual(r["finish"], first + g - 1)
                self.assertEqual(r["work"], p + g - 1)
                self.assertEqual(r["pages_after"], 0)
                for row in r["trace"]:
                    self.assertEqual(len(row["table"]), (row["kv"] + b - 1) // b)
                    self.assertEqual(row["generated"], max(0, row["turn"] - first + 1))

    def test_mixed_trace_matches_original_experiment_and_split_backend(self):
        for c in (3, 6):
            baseline = replay(c)
            for k in (None, 2, 5, 19):
                r = journey(12, 2, c, mix=True, parts=k)
                self.assertEqual(r["work"], baseline["total_work"])
                self.assertEqual(r["first_turn"], baseline["first_turn"])
                self.assertEqual(r["finish"], baseline["finish"])
                for t in baseline["trace"]:
                    rows = [x for x in r["trace"] if x["turn"] == t["number"]]
                    self.assertEqual(sum(x["new"] for x in rows), t["used"])
                    self.assertEqual(
                        tuple((x["request"], x["token"]) for x in rows if x["token"] is not None),
                        t["events"],
                    )

    def test_student_functions_are_really_used(self):
        baseline = journey(12, 2, 3, mix=True)
        for mode in ("plan", "merge", "both"):
            planner, combine = Mock(wraps=plan), Mock(wraps=merge)
            with student_modules(planner, combine):
                r = journey(12, 2, 3, mix=True, mine=mode)
            self.assertEqual(r["trace"], baseline["trace"])
            self.assertEqual(planner.call_count, 0 if mode == "merge" else baseline["finish"])
            self.assertEqual(combine.called, mode != "plan")

    def test_reject_stalled_schedule_bad_numerics_and_unfinished_code(self):
        with student_modules(planner=lambda a, b, c: [0] * len(a)):
            with self.assertRaisesRegex(ValueError, "stalled"):
                journey(mine="plan")

        def broken(a, b):
            actual = merge(a, b)
            return State(actual.high, actual.mass, np.zeros_like(actual.total))

        with student_modules(combine=broken):
            with self.assertRaisesRegex(AssertionError, "first mismatch at position"):
                journey(mine="merge")
        with student_modules(Mock(side_effect=NotImplementedError), Mock(side_effect=NotImplementedError)):
            with self.assertRaisesRegex(ValueError, "practice/mine.py"):
                journey(mine="both")
            with self.assertRaisesRegex(RuntimeError, "practice/oss_mine.py"):
                journey(mine="merge")
        for kw in ({"prompt": 0}, {"outputs": 17}, {"chunk": 65}, {"block": -1},
                   {"parts": 1}, {"parts": 33}, {"mine": "wrong"}):
            with self.assertRaises(ValueError):
                journey(**kw)

    def test_reader_cases_are_live_reference_outputs(self):
        data = json.loads((ROOT / "results/journey.json").read_text(encoding="utf-8"))["data"]
        for case in data:
            saved = case["result"].copy()
            actual = journey(**case["args"])
            for run in (saved, actual):
                self.assertLess(run.pop("max_abs"), 2e-5)
            self.assertEqual(actual, saved)


class ServiceProgressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_implementations_in_service_and_untimed_checks(self):
        from infra_lab.benchmark import run_load
        from infra_lab.review import verify_row

        # The real service has a different total budget than the preflight.
        budgets = []

        def recording_plan(remaining, budget, chunk):
            budgets.append(budget)
            return plan(remaining, budget, chunk)

        combine = Mock(wraps=merge)
        with student_modules(recording_plan, combine):
            run = await run_load(20, 120, 1, chunk=3, parts=2, mine="both", stages=True)
        self.assertEqual((run["mode"], run["attention"]), ("both", "split-2"))
        self.assertIn(6, budgets)
        self.assertIn(12, budgets)
        self.assertTrue(combine.called)
        self.assertEqual(run["config"]["chunk"], 3)
        self.assertEqual(len(verify_row(run)), 3)

    async def test_chunk_sweep_and_aggregation(self):
        from infra_lab.benchmark import sweep
        from infra_lab.review import recompute

        runs = await sweep([20], [1], 50, 2, chunks=(3, 6))
        self.assertEqual([r["config"]["chunk"] for r in runs], [3, 6, 6, 3])
        output = recompute(dict(task="load", schema=1, data=runs))
        self.assertEqual([(r["chunk"], r["runs"]) for r in output], [(3, 2), (6, 2)])
        for invalid in ((), (13,), (0, 6)):
            with self.assertRaises(ValueError):
                await sweep([20], [1], 50, 1, chunks=invalid)

    def test_saved_ab_replay(self):
        from infra_lab.review import recompute

        doc = json.loads((ROOT / "results/chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(len(r["samples"]) for r in doc["data"]), 1920)
        self.assertEqual(
            [(r["rate"], r["chunk"], r["runs"], r["met_total"]) for r in recompute(doc)],
            [(40, 3, 4, 192), (40, 6, 4, 192), (160, 3, 4, 255), (160, 6, 4, 643)],
        )
