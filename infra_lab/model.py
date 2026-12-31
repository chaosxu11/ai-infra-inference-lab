"""Two paths through one small, randomly initialized decoder.

The dense path builds the entire causal mask. The incremental path streams
over pages with per-row online softmax. Both use float32 and the same weights.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain
import numpy as np

from .kv import Cache, PagePool, positive


@dataclass(frozen=True)
class Shape:
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    dim: int = 8
    vocab: int = 64

    def __post_init__(self):
        positive(self.layers, self.heads, self.kv_heads, self.dim, self.vocab)
        if self.heads % self.kv_heads or self.dim % 2:
            raise ValueError("require equal GQA groups and even head dimension")

    @property
    def width(self) -> int:
        return self.heads * self.dim

    @property
    def bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.dim * 4


@dataclass
class Weights:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    out: np.ndarray
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray


def rms(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-5))


def rope(x: np.ndarray, start: int) -> np.ndarray:
    """Adjacent real / imaginary pairs, absolute logical positions."""
    d = x.shape[-1]
    if d % 2 or start < 0:
        raise ValueError("invalid rotary shape or position")
    freq = np.float32(10000) ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    angle = np.arange(start, start + len(x), dtype=np.float32)[:, None, None] * freq
    co, si = np.cos(angle), np.sin(angle)
    a, b = x[..., ::2], x[..., 1::2]
    y = np.empty_like(x)
    y[..., ::2] = a * co - b * si
    y[..., 1::2] = a * si + b * co
    return y


def dense_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Full recomputation. Repeat KV heads explicitly for a simple oracle."""
    groups = q.shape[1] // k.shape[1]
    keys = k.repeat(groups, axis=1)
    values = v.repeat(groups, axis=1)
    scores = np.einsum("thd,shd->hts", q, keys) / np.float32(np.sqrt(q.shape[-1]))
    scores[:, np.triu_indices(len(q), 1)[0], np.triu_indices(len(q), 1)[1]] = -np.inf
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("hts,shd->thd", weights, values)


def online_attention(
    q: np.ndarray, tiles: Iterable[tuple[np.ndarray, np.ndarray]], start: int
) -> np.ndarray:
    """Each old KV tile is wholly visible. Final tile = current causal chunk.

    Maintain maximum m, normalizer z, and unnormalized weighted sum acc.
    First tile must include position zero, so no row is completely masked.
    """
    t, h, d = q.shape
    row = np.arange(start, start + t)[:, None]
    m = np.full((t, h, 1), -np.inf, np.float32)
    z = np.zeros_like(m)
    acc = np.zeros_like(q)
    offset = 0
    for k, v in tiles:
        n, kv_heads, _ = k.shape
        # [token, kv_head, query_within_group, key_position]
        groups = q.reshape(t, kv_heads, h // kv_heads, d)
        scores = np.einsum("tkgd,skd->tkgs", groups, k).reshape(t, h, n)
        scores /= np.float32(np.sqrt(d))
        future = np.arange(offset, offset + n)[None, :] > row
        scores = np.where(future[:, None, :], -np.inf, scores)
        new_m = np.maximum(m, scores.max(axis=-1, keepdims=True))
        rescale = np.exp(m - new_m)
        p = np.exp(scores - new_m)
        acc *= rescale
        acc += np.einsum("tkgs,skd->tkgd", p.reshape(t, kv_heads, -1, n), v).reshape(t, h, d)
        z = z * rescale + p.sum(axis=-1, keepdims=True)
        m = new_m
        offset += n
    if offset != start + t:
        raise ValueError("missing or extra cached positions")
    return acc / z


class Decoder:
    def __init__(self, shape: Shape = Shape(), seed: int = 17, *, cached_attention=online_attention):
        self.shape = shape
        # The dense reference stays independent when students plug in a KV reduction.
        self.cached_attention = cached_attention
        rng = np.random.default_rng(seed)

        def weight(m, n):
            return rng.standard_normal((m, n), dtype=np.float32) / np.float32(np.sqrt(m))

        d, k = shape.width, shape.kv_heads * shape.dim
        self.embed = rng.standard_normal((shape.vocab, d), dtype=np.float32)
        self.layers = [
            Weights(
                weight(d, d),
                weight(d, k),
                weight(d, k),
                weight(d, d),
                weight(d, 2 * d),
                weight(d, 2 * d),
                weight(2 * d, d),
            )
            for _ in range(shape.layers)
        ]
        self.lm_head = weight(d, shape.vocab)

    def pool(self, pages: int = 32, size: int = 4) -> PagePool:
        s = self.shape
        return PagePool(pages, size, s.layers, s.kv_heads, s.dim)

    def validate(self, ids: Sequence[int]) -> None:
        if not len(ids) or any(
            isinstance(t, (bool, np.bool_))
            or not isinstance(t, (int, np.integer))
            or not 0 <= t < self.shape.vocab
            for t in ids
        ):
            raise ValueError("expected non-empty in-vocabulary integer token IDs")

    def forward(self, ids: Sequence[int], cache: Cache | None = None) -> np.ndarray:
        """No cache: recompute the full prefix. With cache: append only new IDs."""
        self.validate(ids)
        s, n = self.shape, len(ids)
        start = cache.length if cache is not None else 0
        if cache is not None:
            if start + n > cache.limit:
                raise ValueError("context limit exceeded")
            if cache.pool.layers != s.layers or cache.pool.data.shape[-2:] != (s.kv_heads, s.dim):
                raise ValueError("cache layout mismatch")
        staged = []
        x = self.embed[np.asarray(ids, np.int64)]
        for layer, w in enumerate(self.layers):
            r = rms(x)
            q = rope((r @ w.q).reshape(n, s.heads, s.dim), start)
            k = rope((r @ w.k).reshape(n, s.kv_heads, s.dim), start)
            v = (r @ w.v).reshape(n, s.kv_heads, s.dim)
            if cache is None:
                a = dense_attention(q, k, v)
            else:
                a = self.cached_attention(q, chain(cache.tiles(layer), [(k, v)]), start)
                staged.append((k, v))
            x = x + a.reshape(n, s.width) @ w.out
            r = rms(x)
            gate = r @ w.gate
            x = x + ((gate / (1 + np.exp(-gate))) * (r @ w.up)) @ w.down
        logits = rms(x) @ self.lm_head
        if not np.isfinite(logits).all():
            raise FloatingPointError("non-finite model output")
        if cache is not None:
            cache.append(np.asarray(staged))
        return logits

    def greedy(self, prompt: Sequence[int], count: int) -> list[int]:
        """Uncached generation, used outside benchmark timing for validation."""
        positive(count)
        result = []
        for _ in range(count):
            scores = self.forward([*prompt, *result])[-1]
            result.append(int(np.argmax(scores)))
        return result


def compare(model: Decoder, ids: Sequence[int], chunk: int, block: int) -> dict:
    positive(chunk, block)
    full = model.forward(ids)
    pool = model.pool((len(ids) + block - 1) // block, block)
    with pool.open(len(ids)) as cache:
        actual = np.concatenate(
            [model.forward(ids[i : i + chunk], cache) for i in range(0, len(ids), chunk)]
        )
        pool.audit()
    pool.audit(drained=True)
    mask = np.isclose(full, actual, atol=1e-5, rtol=1e-5)
    where = np.argwhere(~mask)
    if len(where):
        i, j = map(int, where[0])
        raise AssertionError(
            f"first mismatch at position={i}, vocab={j}: {full[i,j]} vs {actual[i,j]}"
        )
    return {
        "positions": len(ids),
        "chunk": chunk,
        "block": block,
        "max_abs": float(np.abs(full - actual).max()),
        "logical_bytes": len(ids) * model.shape.bytes_per_token,
        "physical_bytes": pool.data.nbytes,
        "free_after": len(pool.free),
    }
