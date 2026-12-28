"""Independent open-source variants. These replace a retest in the same week."""

from __future__ import annotations

import argparse
from itertools import product
import math
import numpy as np

from infra_lab.model import dense_attention
from infra_lab.split_kv import State, split_attention

TASKS = {
    "w07": "projection",
    "w12": "can_free",
    "w13": "hit_length",
    "w15": "merge",
    "w21": "interval",
}


def _check(week, f, seed):
    rng = np.random.default_rng(seed)
    n = 0
    if week == "w07":
        for heads, dim, width in product((1, 2, 4), (2, 4, 8, 16), (3, 16)):
            matrix = rng.standard_normal((width, heads * dim), dtype=np.float32)
            order = [
                head * dim + i
                for head in range(heads)
                for parity in (0, 1)
                for i in range(parity, dim, 2)
            ]
            before = matrix.copy()
            actual = f(matrix, heads)
            if not isinstance(actual, np.ndarray) or actual.dtype != np.float32:
                raise AssertionError("return a float32 ndarray")
            np.testing.assert_array_equal(matrix, before)
            np.testing.assert_array_equal(actual, before[:, order].T)
            n += 1
    elif week == "w12":
        for row in product((True, False), range(3), (0, 2, 4), range(5)):
            terminal, writers, last, done = row
            unsafe = not terminal or writers > 0 or done < last
            if f(*row) is not (not unsafe):
                raise AssertionError(f"wrong release decision for {row}")
            n += 1
    elif week == "w13":
        for block, length, gap in product((1, 2, 4, 7), (1, 4, 7, 8, 9, 13, 17), (0, 1, 2, 99)):
            tokens = tuple(map(int, rng.integers(0, 4, size=length)))
            pages = [tokens[:i] for i in range(block, length + 1, block)]
            entries = {
                (ns, p) for ns in ("A", "B") for j, p in enumerate(pages) if ns == "B" or j != gap
            }
            expected = min(gap, (length - 1) // block) * block
            before = entries.copy()
            actual = f(tokens, "A", entries, block)
            if entries != before or type(actual) is not int or actual != expected:
                raise AssertionError(
                    f"block={block}, length={length}, missing page={gap}, want {expected}"
                )
            n += 1
    elif week == "w15":
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            empty = State(
                np.full((1, 1, 1), -np.inf, np.float32),
                np.zeros((1, 1, 1), np.float32),
                np.zeros((1, 1, 2), np.float32),
            )
            both = f(empty, empty)
            if not (
                np.isneginf(both.high).all() and (both.mass == 0).all() and (both.total == 0).all()
            ):
                raise AssertionError("empty + empty must stay empty")
            n += 1
            for length, kv, parts in product((1, 3, 9, 17), (1, 2, 4), (2, 3, 8)):
                q = rng.standard_normal((length, 4, 8), dtype=np.float32)
                k, v = rng.standard_normal((2, length, kv, 8), dtype=np.float32)
                k *= np.float32(5)
                take = max(1, length // 2)
                actual = split_attention(q[-take:], k, v, parts, combine=f)
                want = dense_attention(q, k, v)[-take:]
                if actual.shape != want.shape:
                    raise AssertionError("wrong merged shape")
                np.testing.assert_allclose(actual, want, atol=1e-5, rtol=1e-5, equal_nan=False)
                n += 1
    elif week == "w21":
        for count, first, empty in product(
            (0, 1, 2, 5, 17), (None, -1, 0, 1, 2, 5, 18), (True, False)
        ):
            elapsed = float(rng.integers(1, 200))
            actual = f(count, first, empty, elapsed)
            divisor = count if empty else count - 1
            if not empty and first is not None and first in range(1, count):
                divisor = count - first
            if count < 2:
                if actual is not None:
                    raise AssertionError("single token has no measurable interval")
            elif not math.isclose(actual, elapsed / divisor, rel_tol=1e-9):
                raise AssertionError(
                    f"count={count}, first={first}, empty={empty}, divisor={divisor}"
                )
            n += 1
    if not n:
        raise ValueError("unknown week")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", type=str.lower, choices=["all", *TASKS])
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args(argv)
    if a.seed < 0:
        parser.error("seed must be nonnegative")
    if a.reference:
        from . import oss_reference as candidate
    else:
        from . import oss_mine as candidate
    print("CHECK", candidate.__name__, "seed", a.seed)
    failed = False
    for week in TASKS if a.week == "all" else [a.week]:
        name = TASKS[week]
        try:
            print("PASS", week, name, _check(week, getattr(candidate, name), a.seed))
        except NotImplementedError:
            print("TODO", week, "practice/oss_mine.py", name)
            failed = True
        except Exception as exc:
            print("RETRY", week, name, str(exc)[:500])
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
