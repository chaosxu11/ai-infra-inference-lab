"""Seeded exercise checks. No solutions are copied into the learner's file."""

from __future__ import annotations

import argparse
from copy import deepcopy
import random
import sys

import numpy as np

from infra_lab.engine import replay
from infra_lab.metrics import Sample
from infra_lab.operators import make_input, softmax64
from infra_lab.wire import frame
from . import reference

TASKS = {
    "w05": "gradient",
    "w06": "attention",
    "w07": "step_gqa",
    "w08": "topk",
    "w10": "admit",
    "w11": "plan",
    "w13": "plan",
    "w14": "union_time",
    "w15": "tiled",
    "w16": "ranges",
    "w18": "tp",
    "w19": "dispatch",
    "w20": "decode_frames",
    "w21": "score",
    "w22": "capacity",
    "w24": "lru_trace",
    "w26": "deadlines",
}


def cases(week: str, seed: int):
    rand = random.Random(seed)
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal
    if week == "w05":
        for m, k, n in [(1, 1, 1), (2, 3, 4), (7, 1, 3), (4, 6, 2)]:
            yield normal((m, k)), normal((k, n)), normal((m, n))
    elif week == "w06":
        for t, d in [(1, 2), (3, 2), (4, 8), (9, 3)]:
            yield normal((t, d)), normal((t, d)), normal((t, d))
        yield np.array([[100.0], [-100.0]]), np.array([[100.0], [-100.0]]), np.eye(2, 1)
    elif week == "w07":
        for t, h, k, d in [(1, 4, 1, 2), (3, 4, 2, 8), (9, 6, 3, 4), (7, 3, 3, 6)]:
            yield normal((h, d)), normal((t, k, d)), normal((t, k, d))
    elif week == "w08":
        yield [3, 8, 3, 8, -1], 3
        for n in range(1, 21):
            yield [rand.randint(-3, 3) for _ in range(n)], rand.randint(1, n)
    elif week == "w10":
        yield [3, 6, 1], 5, 3
        for _ in range(30):
            yield [rand.randint(1, 7) for _ in range(rand.randrange(9))], rand.randrange(
                10
            ), rand.randrange(5)
    elif week in ("w11", "w13"):
        yield [12, 2], 6, 3
        yield [9, 0, 0, 2], 2, 4
        yield [0, 0, 0], 1, 1
        for _ in range(50):
            yield [
                rand.choice([0, 0, 1, 2, 7, 12]) for _ in range(rand.randrange(9))
            ], rand.randint(1, 9), rand.randint(1, 6)
    elif week == "w14":
        yield ([(0, 6), (4, 9)],)
        yield ([],)
        for _ in range(25):
            yield ([(x, x + rand.randrange(9)) for x in (rand.randint(-9, 11) for _ in range(9))],)
    elif week == "w15":
        for n in (1, 127, 128, 129, 1024, 1025):
            for tile in (7, 128):
                yield make_input(5, n, seed), tile
    elif week == "w16":
        for rows in [1, 8, 17, 33, 64, 257]:
            for cores in [1, 8, 31]:
                yield rows, cores
    elif week == "w18":
        for m, k, n in [(2, 4, 6), (4, 7, 5), (1, 3, 4)]:
            yield normal((m, k)), normal((k, n))
    elif week == "w19":
        for _ in range(25):
            yield [rand.randrange(4) for _ in range(rand.randrange(25))], [
                rand.randrange(2) for _ in range(4)
            ]
    elif week == "w20":
        payload = frame({"token": "昇腾"}) + frame({"idx": 1}) + frame({"done": True})
        for i in range(len(payload) + 1):
            yield ([payload[:i], payload[i:]],)
        yield ([bytes([b]) for b in payload],)
        yield ([payload[:-1]],)
    elif week == "w21":
        samples = [
            Sample("a", "s", 0, 0, (1, 3, 9), 10, "ok", True, 3),
            Sample("b", "s", 2, 3, (7,), 8, "ok", True, 1),
            Sample("c", "s", 3, 5, (), 5, "overload", False, 1),
            Sample("d", "l", 5, 6, (8, 9), 11, "ok", False, 2),
            Sample("e", "l", 3, 4, (5,), 7, "timeout", False, 2),
        ]
        yield [], 100, 2, 2
        for window in [3, 5, 8, 10, 12, 1000]:
            for ttft, tpot in [(1, 1), (4, 4), (3, 3)]:
                yield samples, window, ttft, tpot
    elif week == "w22":
        yield 24, 4, 128, 2, 2049, 32, 12 * 2**30
        for _ in range(24):
            yield 12, rand.choice([1, 2, 4]), 64, rand.choice([1, 2]), rand.randint(
                1, 4097
            ), rand.choice([4, 16, 32]), rand.randint(1, 12) * 2**20
    elif week == "w24":
        for capacity in (0, 1, 2, 8):
            for _ in range(5):
                ops = [("get", 0), ("put", 0, 3), ("put", 0, 4), ("get", 0)]
                for i in range(60):
                    key = rand.randrange(8)
                    ops.append(("put", key, i) if rand.random() > 0.5 else ("get", key))
                yield capacity, ops
    elif week == "w26":
        yield (
            [
                (0, "add", "a", 5),
                (0, "add", "b", 5),
                (1, "add", "a", 5),
                (3, "cancel", "x", 0),
                (5, "poll", "", 0),
                (5, "poll", "", 0),
            ],
        )
        for _ in range(20):
            ops = [
                (
                    t,
                    rand.choice(["add", "add", "cancel", "poll"]),
                    str(rand.randrange(8)),
                    t + rand.randrange(5),
                )
                for t in range(65)
            ]
            yield (ops + [(100, "poll", "", 0)],)


def check(week, candidate, seed=42):
    func = getattr(candidate, TASKS[week])
    expected = getattr(reference, TASKS[week])
    count = 0
    for count, args in enumerate(cases(week, seed), 1):
        try:
            if week == "w20" and not b"".join(args[0]).endswith(b"\n"):
                try:
                    func(*deepcopy(args))
                except ValueError:
                    continue
                raise AssertionError("truncated final record must raise ValueError")
            result = func(*deepcopy(args))
            if week in ("w05", "w06", "w07", "w15", "w18"):
                if week == "w15":
                    want = softmax64(args[0])
                    np.testing.assert_allclose(np.asarray(result).sum(axis=1), 1.0, atol=2e-6)
                elif week == "w18":
                    y = args[0] @ args[1]
                    want = (y, y)
                else:
                    want = expected(*args)
                if np.shape(result) != np.shape(want):
                    raise AssertionError(f"shape expected {np.shape(want)}, got {np.shape(result)}")
                np.testing.assert_allclose(result, want, atol=2e-6, rtol=2e-5, equal_nan=False)
            elif week == "w21":
                want = expected(*args)
                if np.shape(result) != (3,):
                    raise AssertionError("expected 3 metrics")
                np.testing.assert_allclose(result, want, rtol=1e-9, atol=1e-9)
            else:
                want = expected(*args)
                if result != want:
                    raise AssertionError(f"expected {want!r}, got {result!r}")
        except NotImplementedError:
            raise
        except Exception as exc:
            raise AssertionError(
                f"case={count}, seed={seed}, input={str(args)[:200]}\n{str(exc)[:420]}"
            ) from exc
    if week == "w13":
        for c, first, finish in [(6, 3, 4), (3, 1, 5)]:
            r = replay(c, planner=func)
            if (r["first_turn"]["B"], r["finish"], r["total_work"]) != (first, finish, 16):
                raise AssertionError(f"wrong integrated schedule for chunk={c}")
            count += 1
    if not count:
        raise AssertionError("no tests")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", choices=["all", *TASKS])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference", action="store_true", help="check supplied answer only")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    candidate = reference
    if not args.reference:
        from . import mine

        candidate = mine
    print("CHECK", candidate.__name__, "seed", args.seed)
    failed = 0
    for week in TASKS if args.week == "all" else [args.week]:
        try:
            n = check(week, candidate, args.seed)
            print("PASS", week, TASKS[week], n)
        except NotImplementedError:
            print("TODO", week, "practice/mine.py", TASKS[week])
            failed += 1
        except Exception as exc:
            print("RETRY", week, str(exc))
            failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
