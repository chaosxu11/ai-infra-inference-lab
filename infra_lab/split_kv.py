"""Simulate independent KV partitions on CPU with a stable tree reduction.

A query covers the final Q rows of a K-token causal sequence. Different rows
may have different empty partitions. Scores use natural exponentials.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kv import positive
from .model import dense_attention, online_attention


@dataclass(frozen=True)
class State:
    high: np.ndarray  # [queries, heads, 1], -inf for empty rows
    mass: np.ndarray  # sum of exp(score - high)
    total: np.ndarray  # [queries, heads, dim], unnormalized weighted values

    def output(self):
        if np.any(self.mass <= 0):
            raise ValueError("cannot normalize a fully masked query")
        return self.total / self.mass


def _weight(high, base):
    # Empty rows contribute zero. Filtering *before* subtraction avoids -inf - -inf.
    diff = np.full_like(high, -np.inf)
    np.subtract(high, base, out=diff, where=np.isfinite(high))
    return np.exp(diff)


def merge(a: State, b: State) -> State:
    if a.total.shape != b.total.shape or a.mass.shape != b.mass.shape:
        raise ValueError("partition shapes differ")
    top = np.maximum(a.high, b.high)
    wa, wb = _weight(a.high, top), _weight(b.high, top)
    return State(top, wa * a.mass + wb * b.mass, wa * a.total + wb * b.total)


def _partition(q, k, v, first_query, first_key):
    rows, heads, dim = q.shape
    size, kv_heads, _ = k.shape
    if not size:
        high = np.full((rows, heads, 1), -np.inf, q.dtype)
        return State(high, np.zeros_like(high), np.zeros_like(q))
    grouped = q.reshape(rows, kv_heads, heads // kv_heads, dim)
    scores = np.einsum("tkgd,skd->tkgs", grouped, k).reshape(rows, heads, size)
    scores /= np.float32(np.sqrt(dim))
    visible = first_key + np.arange(size) <= first_query + np.arange(rows)[:, None]
    scores = np.where(visible[:, None, :], scores, -np.inf)
    high = scores.max(axis=-1, keepdims=True)
    p = _weight(scores, high)
    total = np.einsum("tkgs,skd->tkgd", p.reshape(rows, kv_heads, -1, size), v)
    return State(high, p.sum(axis=-1, keepdims=True), total.reshape(rows, heads, dim))


def split_attention(q, k, v, parts: int, *, combine=merge) -> np.ndarray:
    """Split by key position, then merge pairs. Empty partitions are legal."""
    positive(parts)
    if parts > 256:
        raise ValueError("use at most 256 partitions in this CPU lab")
    if any(
        x.ndim != 3 or min(x.shape) == 0 or x.dtype != np.float32 or not np.isfinite(x).all()
        for x in (q, k, v)
    ):
        raise ValueError("expected finite, nonempty FP32 [positions, heads, dim]")
    if k.shape != v.shape or len(q) > len(k) or q.shape[1] % k.shape[1] or q.shape[2] != k.shape[2]:
        raise ValueError("incompatible GQA shape")
    boundaries = [i * len(k) // parts for i in range(parts + 1)]
    level = [
        _partition(q, k[a:b], v[a:b], len(k) - len(q), a)
        for a, b in zip(boundaries, boundaries[1:])
    ]
    while len(level) > 1:
        level = [
            combine(level[i], level[i + 1]) if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
    return level[0].output()


def split_demo(parts: int = 5) -> dict:
    rng = np.random.default_rng(17)
    cases = []
    # Full prefill, cached chunk, single-token decode and very short prompts.
    for n, t, kv_heads in [(17, 17, 2), (17, 4, 2), (17, 1, 1), (3, 3, 4), (1, 1, 2)]:
        q = rng.standard_normal((n, 4, 8), dtype=np.float32)
        k, v = rng.standard_normal((2, n, kv_heads, 8), dtype=np.float32)
        expected = dense_attention(q, k, v)[-t:]
        actual = split_attention(q[-t:], k, v, parts)
        tiles = [(k[: n - t], v[: n - t])] if n > t else []
        tiles.append((k[-t:], v[-t:]))
        online = online_attention(q[-t:], iter(tiles), n - t)
        for x in (actual, online):
            if not np.allclose(x, expected, atol=1e-5, rtol=1e-5):
                raise AssertionError(f"mismatch: n={n}, t={t}, kv_heads={kv_heads}")
        cases.append(
            {
                "kv": n,
                "queries": t,
                "kv_heads": kv_heads,
                "empty_partitions": max(parts - n, 0),
                "split_max_abs": float(np.abs(expected - actual).max()),
                "online_max_abs": float(np.abs(expected - online).max()),
            }
        )

    # Two equally sized blocks. Their normalized outputs alone lose the relative mass.
    q = np.ones((1, 1, 1), np.float32)
    k = np.asarray([0, 0, 6, 6], np.float32).reshape(4, 1, 1)
    v = np.asarray([0, 0, 1, 1], np.float32).reshape(4, 1, 1)
    correct = float(split_attention(q, k, v, 2).item())
    wrong = float(
        np.mean([split_attention(q, k[i : i + 2], v[i : i + 2], 1).item() for i in (0, 2)])
    )
    if abs(correct - 1 / (1 + np.exp(-6))) > 1e-6 or abs(wrong - correct) < 0.49:
        raise AssertionError("missing counterexample")
    return {
        "evidence": "CPU FP32 causal GQA, separate KV partitions with pairwise reduction",
        "parts": parts,
        "cases": cases,
        "two_block_control": {"mean_of_outputs": wrong, "rescaled": correct},
    }
