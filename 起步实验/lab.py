"""Python 3.9+。只用标准库。本地 CPU 实验，无网络、外部输入或安装步骤。"""
import argparse
import asyncio
import sys
from time import perf_counter, process_time, sleep

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
    sys.stdout.reconfigure(encoding="utf-8")

CASES = [
    ("最后一段", [4, 5, 2, 6, 7, 8], 3, 3),
    ("空序列", [], 0, 0),
    ("等于阈值", [3, 3, 3], 3, 0),
    ("只有一个", [9], 3, 1),
    ("负数", [-5, -1, -2, -5], -3, 2),
    ("并列与重置", [4, 5, 3, 7, 8], 3, 2),
    ("最长在开头", [7, 6, 5, 1, 9], 4, 3),
    ("连续十万项", [1] * 100000, 0, 100000),
]


def check(reference=False):
    if reference:
        from solution.answer import longest_run
        print("正在运行参考解。")
    else:
        from practice import longest_run
        print("正在检查你在 practice.py 中的实现。")
    passed = 0
    for name, values, limit, expected in CASES:
        actual = longest_run(values.copy(), limit)
        if type(actual) is int and actual == expected:
            passed += 1
        else:
            print(f"  {name}    预期 {expected}，得到 {str(actual)[:60]}")
    print("PASS" if passed == len(CASES) else "RETRY", f"{passed}/{len(CASES)}")
    return 0 if passed == len(CASES) else 1


async def simulate(capacity, delay):
    queue = asyncio.Queue(maxsize=capacity)
    received = []
    n = 20
    high = blocked = 0
    started = perf_counter()

    async def producer():
        nonlocal high, blocked
        for x in range(n):
            if queue.full():
                blocked += 1
            await queue.put(x)
            high = max(high, queue.qsize())
            # 每送一项就主动把执行权交回事件循环。避免依赖毫秒级定时精度。
            await asyncio.sleep(0)
        await queue.put(None)

    async def consumer():
        while True:
            value = await queue.get()
            try:
                if value is None:
                    return
                await asyncio.sleep(delay)
                received.append(value)
            finally:
                queue.task_done()

    await asyncio.wait_for(asyncio.gather(producer(), consumer()), timeout=15)
    await asyncio.wait_for(queue.join(), timeout=1)
    if received != list(range(n)) or high > capacity or not queue.empty():
        raise RuntimeError("数量、顺序或容量不满足约定。")
    print(f"容量 {capacity}   最高排队 {high}   提交前队列已满 {blocked} 次   "
          f"按顺序收到 {len(received)} 项   总时长 {(perf_counter()-started)*1000:.1f} ms")


async def queue_demo(fast):
    delay = 0 if fast else 0.025
    print("单生产者与单消费者。排队数不含正在处理的那一项，计数不含结束标记。")
    for capacity in (1, 4):
        await simulate(capacity, delay)
    print("观察提交前队列已满的次数。时长会受系统调度影响，只比较这一轮的条件。")


def _alpha():
    sleep(0.35)


def _beta():
    deadline = perf_counter() + 0.35
    x = 0
    while perf_counter() < deadline:
        x = (x + 1) % 100000
    return x


def diagnose():
    print("本地单进程实验。先根据两列时间给两组分类，再读 _alpha 和 _beta。")
    for name, f in (("A", _alpha), ("B", _beta)):
        wall0, cpu0 = perf_counter(), process_time()
        f()
        wall, cpu = perf_counter() - wall0, process_time() - cpu0
        print(f"组 {name}    墙钟 {wall*1000:.2f} ms    进程 CPU {cpu*1000:.2f} ms")
    print("CPU 时间低只能说明该进程计算较少。思考如何进一步区分计时器、锁和 I/O。")


def main():
    parser = argparse.ArgumentParser(description="起步实验。直接运行可查看说明。")
    parser.add_argument("task", nargs="?", default="start",
                        choices=("start", "check", "answer", "queue", "fast", "diagnose"))
    cmd = parser.parse_args().task
    if cmd in ("check", "answer"):
        return check(cmd == "answer")
    if cmd in ("queue", "fast"):
        asyncio.run(queue_demo(cmd == "fast"))
    elif cmd == "diagnose":
        diagnose()
    else:
        print("W01  连续严格大于阈值的最长长度")
        print("输入 [4, 5, 2, 6, 7, 8]，阈值 3。正确长度为 3。")
        print("先写 practice.py，再运行 python lab.py check。初始版本显示 RETRY 是正常的。")
        print("W02  见先读我.md 的 C++ 容器练习")
        print("W03  python lab.py queue    再运行 python lab.py fast")
        print("W04  python lab.py diagnose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
