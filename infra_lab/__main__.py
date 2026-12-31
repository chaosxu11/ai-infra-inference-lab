"""Command-line entry point. All default examples are CPU-only and use synthetic IDs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import platform
import sys

# Only this CLI process. Keep small dense kernels from oversubscribing the host.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from .benchmark import run_load, sweep
from .codewalk import ASCEND, CORE, scan
from .device import fixture, torch_probe, verify
from .engine import replay
from .model import Decoder, compare
from .operators import decode_bench, numerics, softmax_bench
from .parallel import parallel_demo
from .profile import profile_demo
from .wire import loopback


def environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_logical": os.cpu_count(),
        "threads_env": 1,
        "seed": 17,
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)

    def cmd(name, info):
        arg = sub.add_parser(name, help=info)
        arg.add_argument("--save", type=Path, help="save raw JSON to a new file")
        return arg

    cmd("demo", "numerics, paged GQA and W11 scheduler in one run")
    journey = cmd("journey", "trace prompt, sampling, KV and release in one CPU decoder")
    journey.add_argument("--prompt", type=int, default=5, help="prompt length for A")
    journey.add_argument("--outputs", type=int, default=3, help="generated token count for A")
    journey.add_argument("--chunk", type=int, default=3, help="prefill limit per request")
    journey.add_argument("--block", type=int, default=4, help="KV page size")
    journey.add_argument("--mix", action="store_true", help="add B with 2 input and 2 output tokens")
    cmd("math", "gradient and INT8 study")
    cmd("profile", "ideal Roofline, dependency example and local CPU forward spans")
    gqa = cmd("model", "full causal vs paged online attention")
    gqa.add_argument("--chunk", type=int, default=3)
    gqa.add_argument("--block", type=int, default=4)
    hf = cmd("hf", "optional CPU parity with Transformers Llama using local random weights")
    hf.add_argument("--chunk", type=int, default=3)
    hf.add_argument("--block", type=int, default=4)
    nano = cmd("nano", "optional CPU probe running five verified Nano-vLLM modules")
    nano.add_argument("--root", type=Path, required=True, help="pinned local Nano-vLLM checkout")
    eng = cmd("engine", "replay W11 with a real decoder")
    eng.add_argument("--chunk", type=int, default=3)
    prefix = cmd("prefix", "retained full pages, namespace isolation and LRU leaf eviction")
    prefix.add_argument("--pages", type=int, default=4)
    prefix.add_argument("--block", type=int, default=4)
    cmd("prefix-sweep", "compare 3-8 physical pages with identical prompts and block size")
    split = cmd("split-kv", "compare GQA KV partitions with dense and online attention")
    split.add_argument("--parts", type=int, default=5)
    bench = cmd("bench", "paired CPU microbenchmarks")
    bench.add_argument("--repeats", type=int, default=12)
    bench.add_argument("--tile", type=int, default=128)
    bench.add_argument("--block", type=int, default=16)
    par = cmd("parallel", "two CPU processes and MoE routing")
    par.add_argument("--late-ms", type=int, default=35)
    cmd("wire", "open a transient TCP loopback, stream and verify tokens")
    load = cmd("load", "open-loop load sweep, no network")
    load.add_argument("--rates", type=int, nargs="+", default=[40, 160, 480])
    load.add_argument("--queues", type=int, nargs="+", default=[0, 8])
    load.add_argument("--repeats", type=int, default=1)
    fault = cmd("fault", "slow one worker during middle third of observation")
    fault.add_argument("--rate", type=int, default=70)
    fault.add_argument("--waiting", type=int, default=8)
    fault.add_argument("--chunk", type=int, default=4, help="prefill limit per request (1-12)")
    load.add_argument("--chunk", type=int, nargs="+", default=[4], help="compare prefill limits (1-12)")
    for a in [load, fault]:
        a.add_argument("--stages", action="store_true", help="record six first-token stages")
        a.add_argument("--window-ms", type=int, default=1000)
        a.add_argument("--ttft-ms", type=float, default=40.0)
        a.add_argument("--tpot-ms", type=float, default=12.0)
    for a in [journey, load, fault]:
        a.add_argument("--parts", type=int, help="use split-KV instead of online attention (2-32)")
        a.add_argument("--mine", choices=["plan", "merge", "both"], help="use learner code")
    src = cmd("source", "locate V1 symbols from a local source checkout without importing it")
    src.add_argument("root", type=Path)
    src.add_argument("--ascend", action="store_true")
    case = cmd("fixture", "create a new, synthetic FP32 binary case for an external device")
    case.add_argument("root", type=Path)
    case.add_argument("--width", type=int, default=1025)
    case.add_argument("--rows", type=int, default=17)
    case.add_argument("--cores", type=int, default=8)
    chk = cmd("verify", "check raw device result against the CPU oracle")
    chk.add_argument("root", type=Path)
    chk.add_argument("op", choices=["rowmax", "softmax"])
    dev = cmd("device", "optional torch backend, requires an existing device setup")
    dev.add_argument("backend", choices=["npu", "cuda"])
    return p


def run(a):
    ids = [4, 5, 4, 5, 1, 0, 1, 2, 19, 11, 5]
    if a.task == "journey":
        from .journey import journey

        return journey(a.prompt, a.outputs, a.chunk, a.block, mix=a.mix, parts=a.parts, mine=a.mine)
    if a.task == "math":
        return numerics()
    if a.task == "profile":
        return profile_demo()
    if a.task == "demo":
        return {
            "numerics": numerics(),
            "model": compare(Decoder(), ids, 3, 4),
            "replays": [{k: v for k, v in replay(c).items() if k != "trace"} for c in (6, 3)],
        }
    if a.task == "model":
        return compare(Decoder(), ids, a.chunk, a.block)
    if a.task == "hf":
        from .hf_parity import hf_demo

        return hf_demo(a.chunk, a.block)
    if a.task == "nano":
        from .nano import nano_demo

        return nano_demo(a.root)
    if a.task == "engine":
        return replay(a.chunk)
    if a.task == "prefix":
        from .prefix import prefix_demo

        return prefix_demo(a.pages, a.block)
    if a.task == "prefix-sweep":
        from .prefix import capacity_sweep

        return capacity_sweep()
    if a.task == "split-kv":
        from .split_kv import split_demo

        return split_demo(a.parts)
    if a.task == "bench":
        return {
            "softmax": softmax_bench(tile=a.tile, repeats=a.repeats),
            "decode": decode_bench(block=a.block, repeats=a.repeats),
        }
    if a.task == "parallel":
        return parallel_demo(a.late_ms)
    if a.task == "wire":
        return asyncio.run(loopback())
    if a.task == "load":
        return asyncio.run(
            sweep(
                a.rates, a.queues, a.window_ms, a.repeats, a.ttft_ms, a.tpot_ms, a.stages,
                chunks=a.chunk, parts=a.parts, mine=a.mine,
            )
        )
    if a.task == "fault":
        return asyncio.run(
            run_load(
                a.rate,
                a.window_ms,
                a.waiting,
                slow=True,
                chunk=a.chunk,
                parts=a.parts,
                mine=a.mine,
                ttft_ms=a.ttft_ms,
                tpot_ms=a.tpot_ms,
                stages=a.stages,
            )
        )
    if a.task == "source":
        return scan(a.root, ASCEND if a.ascend else CORE)
    if a.task == "fixture":
        return fixture(a.root, rows=a.rows, width=a.width, cores=a.cores)
    if a.task == "verify":
        return verify(a.root, a.op)
    if a.task == "device":
        return torch_probe(a.backend)
    raise ValueError("select a subcommand")


def compact(task, output):
    if task == "prefix-sweep":
        return [
            {
                k: row[k]
                for k in (
                    "pages",
                    "cold_tokens",
                    "computed_tokens",
                    "reused_tokens",
                    "pages_after_close",
                )
            }
            for row in output
        ]
    if task in ("load", "fault"):

        def line(r):
            m = r["all"]
            return {
                "rate": r["rate"],
                "waiting": r["config"]["waiting"],
                "chunk": r["config"]["chunk"],
                "mode": r["mode"],
                "attention": r["attention"],
                "sent": m["sent"],
                "terminal": m["terminal"],
                "pending": m["pending"],
                "goodput": m["goodput_rps"],
                "p95_ttft_ms": m["ttft_ms"]["p95"],
                "p95_tpot_ms": m["tpot_ms"]["p95"],
                "p95_dispatch_lag_ms": m["dispatch_lag_ms"]["p95"],
                "drain_ms": r["drain_ms"],
                "pages_after": r["pages_after"],
                **({"mean_stages_ms": r["stages_ms"]["mean"]} if "stages_ms" in r else {}),
            }

        return (
            [line(r) for r in output]
            if task == "load"
            else {**line(output), "phases": output["phases"]}
        )
    if task == "bench":
        return {
            name: [{k: v for k, v in row.items() if k != "samples"} for row in rows]
            for name, rows in output.items()
        }
    return output


def main():
    args = parser().parse_args()
    try:
        if args.save and args.save.exists():
            raise FileExistsError("choose a fresh --save path")
        data = run(args)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            doc = {"schema": 1, "task": args.task, "environment": environment(), "data": data}
            with args.save.open("x", encoding="utf-8", newline="\n") as f:
                json.dump(
                    doc,
                    f,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=None if args.task == "load" else 2,
                )
                f.write("\n")
        print(json.dumps(compact(args.task, data), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, ArithmeticError, AssertionError, MemoryError) as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
