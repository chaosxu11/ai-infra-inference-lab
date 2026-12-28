"""Numerical references, tiling, simple quantization and CPU microbenchmarks."""

from __future__ import annotations

from statistics import median
from time import perf_counter_ns
import numpy as np

from .kv import positive
from .model import Decoder


def matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("expected nonempty, finite 2-D input")
    return x


def softmax64(x):
    x = matrix(x).astype(np.float64)
    ex = np.exp(x - x.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def vectorized(x):
    ex = np.exp(x - x.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def tiled_softmax(x: np.ndarray, tile: int) -> np.ndarray:
    """Online (max, normalizer) merge then a second pass for probabilities.

    Operates on finite, nonempty FP32 rows. Validation is outside timing.
    """
    positive(tile)
    rows, width = x.shape
    m = np.full((rows, 1), -np.inf, np.float32)
    z = np.zeros_like(m)
    residual = np.zeros_like(m)
    for i in range(0, width, tile):
        a = x[:, i : i + tile]
        combined = np.maximum(m, a.max(axis=1, keepdims=True))
        # Compensate loss of many sub-ULP contributions after one large value.
        # The running sum and the correction live in the same max-relative scale.
        scale = np.exp(m - combined)
        base = z * scale
        add = np.exp(a - combined).sum(axis=1, keepdims=True) - residual * scale
        z = base + add
        residual = (z - base) - add
        m = combined
    result = np.empty_like(x)
    for i in range(0, width, tile):
        result[:, i : i + tile] = np.exp(x[:, i : i + tile] - m) / z
    return result


def split_rows(rows: int, cores: int) -> list[tuple[int, int]]:
    """Disjoint [begin,end) row ranges, including zero-work cores."""
    positive(rows, cores)
    q, r = divmod(rows, cores)
    cuts = [i * q + min(i, r) for i in range(cores + 1)]
    return list(zip(cuts, cuts[1:]))


def int8_roundtrip(w, per_output: bool = False):
    """Symmetric [-127,127], round-to-nearest-even, one or N scales for [K,N]."""
    w = matrix(w).astype(np.float32)
    peak = np.max(np.abs(w), axis=0 if per_output else None, keepdims=True)
    scale = np.where(peak == 0, np.float32(1.0), peak / np.float32(127.0))
    q = np.rint(w / scale).clip(-127, 127).astype(np.int8)
    return q, scale, q.astype(np.float32) * scale


def topk(values, k):
    positive(k)
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or k > len(a) or not np.isfinite(a).all():
        raise ValueError("invalid top-k input")
    return np.argsort(-a, kind="stable")[:k].tolist()


def numerics() -> dict:
    rng = np.random.default_rng(23)
    x = rng.standard_normal((2, 3))
    w = rng.standard_normal((3, 4))
    target = rng.standard_normal((2, 4))
    analytic = (x.T @ (x @ w - target))[1, 2]
    delta = np.zeros_like(w)
    delta[1, 2] = 1

    def loss(weights):
        return np.square(x @ weights - target).sum() / 2

    errors = {}
    for h in (1e-2, 1e-5, 1e-9, 1e-13):
        estimated = (loss(w + h * delta) - loss(w - h * delta)) / (2 * h)
        errors[str(h)] = float(abs(estimated - analytic))
    features = rng.standard_normal((128, 32), dtype=np.float32)
    w = rng.standard_normal((32, 8), dtype=np.float32)
    # A large coefficient on a weakly active dimension distorts tensor-wide scale.
    w[0, 0] = 100
    w[:, -1] = 0
    features[:, 0] *= 0.001
    reference = features @ w
    stats = {}
    for method in ["tensor", "channel"]:
        q, scale, recovered = int8_roundtrip(w, method == "channel")
        out = features @ recovered
        stats[method] = {
            "weight_max_error": float(abs(w - recovered).max()),
            "logit_mae": float(abs(out - reference).mean()),
            "changed_argmax_of_128": int((out.argmax(1) != reference.argmax(1)).sum()),
            "quantized_bytes": q.nbytes + scale.nbytes,
        }
    if errors["1e-05"] > 1e-6:
        raise ArithmeticError("unexpected gradient mismatch")
    return {
        "analytic_gradient": float(analytic),
        "absolute_error_by_step": errors,
        "float32_weight_bytes": w.nbytes,
        "int8": stats,
    }


def make_input(rows, width, seed=2026):
    positive(rows, width)
    a = np.random.default_rng(seed).standard_normal((rows, width), dtype=np.float32)
    a[0] = -30
    a[0, -1] = -11
    if rows > 1:
        a[1, 0] = a[1, -1] = 1000
    if rows > 2:
        a[2] = 0
    return a


def check_output(y, reference, *, atol=2e-6, rtol=2e-5) -> float:
    if (
        y.shape != reference.shape
        or not np.isfinite(y).all()
        or not np.allclose(y, reference, atol=atol, rtol=rtol)
    ):
        raise AssertionError("incorrect or nonfinite output")
    return float(np.max(np.abs(y - reference)))


def timed_pair(a, b, repeats, inner, warmup=3):
    positive(repeats, inner, warmup)
    for _ in range(warmup):
        a()
        b()
    samples = {"A": [], "B": []}
    for i in range(repeats):
        order = [("A", a), ("B", b)]
        for key, fn in order if i % 2 == 0 else reversed(order):
            start = perf_counter_ns()
            for _ in range(inner):
                fn()
            samples[key].append((perf_counter_ns() - start) / inner / 1000)
    times = {key: median(points) for key, points in samples.items()}
    return {
        "unit": "us",
        "warmup": warmup,
        "inner": inner,
        "repeats": repeats,
        "samples": samples,
        "median": times,
        "a_over_b": times["A"] / times["B"],
        "mad": {k: median(abs(x - times[k]) for x in points) for k, points in samples.items()},
    }


def softmax_bench(rows=64, tile=128, repeats=12, inner=5):
    positive(rows, tile, repeats, inner)
    result = []
    for width in (127, 1024, 1025):
        x = make_input(rows, width)
        ref = softmax64(x)
        a = lambda: vectorized(x)
        b = lambda: tiled_softmax(x, tile)
        errors = [check_output(fn(), ref) for fn in (a, b)]
        for fn in (a, b):
            np.testing.assert_allclose(fn().sum(axis=1), 1, atol=2e-6)
        times = timed_pair(a, b, repeats, inner)
        result.append(
            {
                "shape": [rows, width],
                "tile": tile,
                "max_abs": errors,
                "A": "vectorized",
                "B": "tiled",
                **times,
            }
        )
    return result


def decode_bench(lengths=(8, 64, 192), outputs=5, block=16, repeats=8):
    """Compare equal work: same prompt and continuation, prefill included.

    Teacher forcing fixes every token, avoiding divergent generation lengths.
    Weight initialization and GPU-independent pool allocation are not timed.
    """
    positive(*lengths, outputs, block, repeats)
    model = Decoder()
    results = []
    for length in lengths:
        ids = [(7 * i + 5) % model.shape.vocab for i in range(length + outputs - 1)]
        pool = model.pool((len(ids) + block - 1) // block, block)

        def full():
            return np.stack([model.forward(ids[: length + i])[-1] for i in range(outputs)])

        def cached():
            with pool.open(len(ids)) as cache:
                scores = [model.forward(ids[:length], cache)[-1]]
                for t in ids[length:]:
                    scores.append(model.forward([t], cache)[-1])
                return np.stack(scores)

        err = check_output(cached(), full(), atol=1e-5, rtol=1e-5)
        times = timed_pair(full, cached, repeats, 1, warmup=2)
        pool.audit(drained=True)
        results.append(
            {
                "prompt": length,
                "outputs": outputs,
                "block": block,
                "max_abs": err,
                "A": "full",
                "B": "cached",
                **times,
            }
        )
    return results
