"""Run the visible acceptance tests from the repository root, e.g. python -m month02.grade w05."""
from __future__ import annotations

import argparse
from importlib import import_module
import traceback

import torch

from .core import WEEKS, stack


def close(actual, expected, *, atol=2e-5, rtol=2e-5):
    """Give the first failing coordinate, including shape and dtype errors."""
    assert isinstance(actual, torch.Tensor), f"需要 Tensor，实际是 {type(actual).__name__}"
    assert actual.shape == expected.shape, f"形状 {tuple(actual.shape)}，期望 {tuple(expected.shape)}"
    assert actual.dtype == expected.dtype, f"dtype {actual.dtype}，期望 {expected.dtype}"
    ok = torch.isclose(actual, expected, atol=atol, rtol=rtol)
    if not ok.all():
        idx = tuple(int(x) for x in (~ok).nonzero()[0])
        raise AssertionError(
            f"首个偏差 {idx}，得到 {actual[idx].item():.7g}，期望 {expected[idx].item():.7g}"
        )


def invalid(fn, *args, **kwargs):
    """The exercises specify ValueError for contract violations."""
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("没有按约定抛出 ValueError")


def run(weeks=WEEKS, *, reference=False, chain=False, seed=2027, detail=False):
    if not __debug__:
        raise RuntimeError("验收依赖断言，请去掉 Python 的 -O / -OO 选项")
    if chain and reference:
        raise ValueError("chain and reference are exclusive")
    if isinstance(weeks, str):
        weeks = (weeks,)
    if not weeks or any(w not in WEEKS for w in weeks):
        raise ValueError("specify w05, w06, w07, or w08")
    mode = "参考实现" if reference else ("四周自主联调" if chain else "单周作答，前置组件用参考实现")
    print(f"{mode}  ·  seed={seed}")
    passed, total = 0, 0
    for week in weeks:
        checks = import_module(f"month02.{week}.checks")
        selected = () if reference else (WEEKS if chain else (week,))
        ops = stack(selected)
        for title, test, hint in checks.cases(ops, seed):
            total += 1
            try:
                test()
            except NotImplementedError as exc:
                print(f"  TODO  {week}  {title}  ·  待实现 {exc}")
            except Exception as exc:
                print(f"  FAIL  {week}  {title}  ·  {type(exc).__name__} {exc}")
                print("        " + hint)
                if detail:
                    traceback.print_exc()
            else:
                passed += 1
                print(f"  PASS  {week}  {title}")
    print(f"通过 {passed}/{total} 组")
    return passed == total and total > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("week", choices=(*WEEKS, "all"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="only test the supplied answers")
    mode.add_argument("--chain", action="store_true", help="use learner modules for every dependency")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--detail", action="store_true", help="include tracebacks for failed cases")
    args = p.parse_args()
    torch.set_num_threads(1)
    weeks = WEEKS if args.week == "all" else (args.week,)
    ok = run(weeks, reference=args.reference, chain=args.chain, seed=args.seed, detail=args.detail)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
