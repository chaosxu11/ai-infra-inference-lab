"""第 9–13 周的 CPU 参考模拟器。Python 3.9+，只依赖标准库。
先自己手推或写一版，再运行 python runtime_lab.py chunks 对照。
模拟单位是轮次。这里没有模型计算、线程、异步设备或真实耗时。
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
import argparse
import sys
import unittest

if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
    sys.stdout.reconfigure(encoding="utf-8")


class BlockPool:
    """教学用单线程引用计数。以整组成功或失败的方式申请。"""
    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("容量不能是负数")
        self.refs = [0] * capacity
        self.free = list(reversed(range(capacity)))

    def allocate(self, count):
        if count < 0:
            raise ValueError("申请数不能是负数")
        if count > len(self.free):
            return None
        chosen = [self.free.pop() for _ in range(count)]
        for i in chosen:
            self.refs[i] = 1
        return chosen

    def _check(self, block):
        if not 0 <= block < len(self.refs) or self.refs[block] == 0:
            raise ValueError("块越界或已经释放")

    def retain(self, block):
        self._check(block)
        self.refs[block] += 1

    def release(self, block):
        self._check(block)
        self.refs[block] -= 1
        if self.refs[block] == 0:
            self.free.append(block)

    def audit(self):
        empty = {i for i, r in enumerate(self.refs) if r == 0}
        if set(self.free) != empty or len(self.free) != len(empty) or min(self.refs, default=0) < 0:
            raise RuntimeError("空闲与占用不一致")


@dataclass(frozen=True)
class Request:
    name: str
    arrival: int
    prompt: int
    outputs: int


@dataclass
class State:
    request: Request
    consumed: int = 0
    emitted: int = 0
    first: Optional[int] = None
    end: Optional[int] = None
    status: str = "等待"
    blocks: tuple = ()


def run(requests, *, budget=6, slots=2, cap=6, block_size=4, blocks=8,
        continuous=True, cancellations=()):
    """返回最终状态与逐轮记录。简化规则见《推理实验》。
    完成预填充的那轮产生首个输出。后续解码一轮每条最多一个。
    按请求的最大需要预留整块，既不抢占，也不跨请求共享。
    """
    requests = list(requests)
    if any(type(x) is not int or x < 1 for x in (budget, slots, cap, block_size, blocks)):
        raise ValueError("预算、槽位、分块和池大小必须是正整数")
    states = {}
    arrivals = defaultdict(list)
    cancels = defaultdict(list)
    for p in requests:
        if not p.name or p.name in states or any(type(x) is not int or x < 1
                                                for x in (p.arrival, p.prompt, p.outputs)):
            raise ValueError("请求名必须非空且唯一，轮次和长度必须是正整数")
        states[p.name] = State(p)
        arrivals[p.arrival].append(p.name)
    for turn, name in cancellations:
        if name not in states or type(turn) is not int or turn < states[name].request.arrival:
            raise ValueError("取消必须发生在有效请求到达后或到达当轮")
        cancels[turn].append(name)
    pool = BlockPool(blocks)
    wait, active, history = [], [], []

    def finish(name, status):
        s = states[name]
        if name in active:
            active.remove(name)
        if name in wait:
            wait.remove(name)
        for b in s.blocks:
            pool.release(b)
        s.blocks = ()
        s.status, s.end = status, t

    # 是离散事件的教学模拟。无在途请求时直接跳到下一个到达轮次。
    t = 0
    unfinished = len(requests)
    while unfinished:
        t = t + 1 if wait or active else min(arrivals)
        wait.extend(arrivals.pop(t, []))
        ops = []
        for name in cancels.get(t, ()):
            if states[name].end is None:
                finish(name, "取消")
                unfinished -= 1
                ops.append(name + "取消")

        # 静态批次仅在上批全部退出后准入。连续补位在每轮开始时准入。
        if continuous or not active:
            while wait and len(active) < slots:
                name = wait[0]
                s = states[name]
                p = s.request
                need = (p.prompt + p.outputs - 1 + block_size - 1) // block_size
                if need > blocks:
                    finish(name, "拒绝")
                    unfinished -= 1
                    ops.append(name + "拒绝")
                    continue
                got = pool.allocate(need)
                if got is None:
                    break  # 严格先来先服务。队首暂时装不下，不让后面的插队。
                wait.pop(0)
                active.append(name)
                s.blocks, s.status = tuple(got), "执行"

        left = budget
        for name in active:
            s = states[name]
            if left and s.emitted:
                s.emitted += 1
                left -= 1
                ops.append(name + "解码1")
        for name in active:
            s = states[name]
            if not left or s.emitted:
                continue
            take = min(left, cap, s.request.prompt - s.consumed)
            s.consumed += take
            left -= take
            ops.append(f"{name}预填{take}")
            if s.consumed == s.request.prompt:
                s.emitted, s.first = 1, t
                ops.append(name + "首个输出")

        for name in active.copy():
            s = states[name]
            if s.emitted == s.request.outputs:
                finish(name, "完成")
                unfinished -= 1
                ops.append(name + "结束")

        pool.audit()
        if not 0 <= left <= budget or len(active) > slots:
            raise RuntimeError("预算或槽位越界")
        if len(pool.free) + sum(len(states[x].blocks) for x in active) != blocks:
            raise RuntimeError("资源数量不守恒")
        if not ops and (wait or active):
            raise RuntimeError("该轮没有可推进的工作")
        history.append((t, tuple(ops), budget - left, len(pool.free)))
    return states, history


BATCHES = [Request("A", 1, 1, 5), Request("B", 1, 1, 1), Request("C", 1, 1, 2)]
CHUNKS = [Request("A", 1, 12, 2), Request("B", 1, 2, 2)]
CANCEL = [Request("A", 1, 8, 3), Request("B", 1, 2, 2),
          Request("C", 1, 1, 1), Request("D", 1, 1, 1)]
STOP = [(2, "A"), (2, "A"), (2, "C")]


def show(title, requests, **settings):
    states, log = run(requests, **settings)
    print("\n" + title)
    for t, ops, used, free in log:
        print(f"  第 {t} 轮    " + "  ".join(ops) + f"    用量 {used}    轮末空闲块 {free}")
    for name, s in states.items():
        print(f"  {name}  {s.status}  首个输出轮次 {s.first or '-'}  退出轮次 {s.end}")
    print("  全部退出轮次", log[-1][0])


def pool_demo():
    pool = BlockPool(3)
    a, b = pool.allocate(2)
    print("申请两块，空闲", len(pool.free))
    pool.retain(a)
    print("另一请求共享首块，引用计数", pool.refs[a])
    print("再申请两块的结果", pool.allocate(2), "空闲仍为", len(pool.free))
    pool.release(a)
    pool.release(b)
    print("第一请求结束，首块引用", pool.refs[a], "空闲", len(pool.free))
    pool.release(a)
    pool.audit()
    print("第二请求结束，空闲", len(pool.free))

class Tests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(run([]), ({}, []))

    def test_pool(self):
        pool = BlockPool(3)
        i, j = pool.allocate(2)
        pool.retain(i)
        self.assertIsNone(pool.allocate(2))
        self.assertEqual(len(pool.free), 1)
        pool.release(i)
        pool.release(j)
        self.assertEqual(pool.refs[i], 1)
        pool.release(i)
        with self.assertRaises(ValueError):
            pool.release(i)
        with self.assertRaises(ValueError):
            pool.retain(-1)
        self.assertEqual(len(pool.free), 3)
        pool.audit()

    def test_admission(self):
        a, _ = run(BATCHES, continuous=False)
        b, _ = run(BATCHES)
        self.assertEqual((a["C"].first, b["C"].first), (6, 2))
        self.assertEqual((a["C"].end, b["C"].end), (7, 3))
        self.assertEqual(b["A"].end, 5)

    def test_tradeoff(self):
        a, h = run(CHUNKS, cap=6)
        b, k = run(CHUNKS, cap=3)
        self.assertEqual((a["B"].first, h[-1][0]), (3, 4))
        self.assertEqual((b["B"].first, k[-1][0]), (1, 5))
        self.assertEqual(sum(x[2] for x in h), sum(x[2] for x in k))

    def test_cancel(self):
        a, h = run(CANCEL, cap=3, cancellations=STOP)
        self.assertEqual([x.status for x in a.values()], ["取消","完成","取消","完成"])
        self.assertEqual(h[-1][3], 8)
        self.assertIsNone(a["C"].first)
        self.assertEqual(a["D"].first, 2)

    def test_oversize(self):
        a, h = run([Request("x", 3, 9, 1), Request("y", 3, 2, 1)], blocks=1)
        self.assertEqual(a["x"].status, "拒绝")
        self.assertEqual(a["y"].end, 3)
        self.assertEqual(h[-1][3], 1)

    def test_wait_for_space(self):
        a, _ = run([Request("x", 1, 2, 2), Request("y", 1, 1, 1)], blocks=1)
        self.assertEqual(a["y"].first, 3)

    def test_no_unneeded_token(self):
        a, h = run([Request("x", 1, 4, 1)], blocks=1)
        self.assertEqual(a["x"].end, 1)
        self.assertEqual(h[0][2], 4)

    def test_cancel_on_arrival(self):
        a, h = run([Request("x", 3, 2, 3)], cancellations=[(3,"x")])
        self.assertEqual(a["x"].status, "取消")
        self.assertEqual(h[-1][2], 0)

    def test_gap(self):
        _, h = run([Request("x", 1, 1, 1), Request("y", 50, 1, 1)])
        self.assertEqual([s[0] for s in h], [1, 50])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run(CHUNKS, cap=0)
        with self.assertRaises(ValueError):
            run(CHUNKS * 2)
        with self.assertRaises(ValueError):
            run(CHUNKS, cancellations=[(1,"X")])

    def test_small_budgets(self):
        for budget in (1, 2, 5, 6):
            for cap in (1, 3, 6):
                for policy in (False, True):
                    a, h = run(CHUNKS, budget=budget, cap=cap, continuous=policy)
                    self.assertTrue(all(s.status == "完成" for s in a.values()))
                    self.assertTrue(all(0 < row[2] <= budget for row in h))
                    self.assertEqual(h[-1][3], 8)
                    self.assertEqual(sum(row[2] for row in h), 16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", default="chunks",
                   choices=("pool", "batches", "chunks", "cancel", "test"))
    cmd = p.parse_args().mode
    if cmd == "test":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    print("仅用于教学。轮次没有固定时长，不表示设备或服务性能。")
    if cmd == "pool":
        pool_demo()
    elif cmd == "batches":
        show("固定批次", BATCHES, continuous=False)
        show("连续补位", BATCHES)
    elif cmd == "chunks":
        for size in (6, 3):
            show(f"分块上限 {size}", CHUNKS, cap=size)
    else:
        show("取消运行和等待请求", CANCEL, cap=3, cancellations=STOP)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
