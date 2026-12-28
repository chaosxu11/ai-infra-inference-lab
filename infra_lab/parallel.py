"""Two CPU processes communicating through a local pipe, plus a top-1 MoE model."""

from __future__ import annotations

import multiprocessing as mp
from time import perf_counter, sleep

import numpy as np

from .kv import positive


def _data():
    x = np.arange(8, dtype=np.int32).reshape(2, 4) - 3
    w = np.arange(24, dtype=np.int32).reshape(4, 6) % 7 - 3
    return x, w


def _rank(i, peer, report, barrier, late_ms):
    try:
        x, w = _data()
        sl = slice(i * 2, (i + 1) * 2)
        local = {
            "v": [2 * i + 1, 2 * i + 2],
            "col": (x @ w[:, 3 * i : 3 * (i + 1)]).tolist(),
            "row": (x[:, sl] @ w[sl]).tolist(),
        }
        barrier.wait(timeout=10)
        if i == 1 and late_ms:
            sleep(late_ms / 1000)
        started = perf_counter()
        # Opposite send/receive order keeps even large messages from deadlocking.
        if i == 0:
            peer.send(local)
            remote = peer.recv()
        else:
            remote = peer.recv()
            peer.send(local)
        elapsed = (perf_counter() - started) * 1000
        a, b = (local, remote) if i == 0 else (remote, local)
        report.send(
            {
                "rank": i,
                "exchange_ms": elapsed,
                "injected_before_ms": late_ms if i else 0,
                "sum": (np.array(a["v"]) + np.array(b["v"])).tolist(),
                "gather": a["v"] + b["v"],
                "column_gather": np.concatenate((a["col"], b["col"]), axis=1).tolist(),
                "row_reduce": (np.array(a["row"]) + np.array(b["row"])).tolist(),
            }
        )
    finally:
        peer.close()
        report.close()


def two_ranks(late_ms=0):
    if type(late_ms) is not int or not 0 <= late_ms <= 2000:
        raise ValueError("expected 0..2000 milliseconds")
    ctx = mp.get_context("spawn")
    peers, channels = ctx.Pipe(), [ctx.Pipe(duplex=False) for _ in range(2)]
    barrier = ctx.Barrier(2)
    procs, results = [], []
    try:
        for i in range(2):
            p = ctx.Process(target=_rank, args=(i, peers[i], channels[i][1], barrier, late_ms))
            p.start()
            procs.append(p)
        for end in peers:
            end.close()
        for recv, send in channels:
            send.close()
            if not recv.poll(20):
                raise TimeoutError("rank did not report")
            results.append(recv.recv())
        for p in procs:
            p.join(5)
            if p.exitcode != 0:
                raise RuntimeError(f"rank failed, exit={p.exitcode}")
    finally:
        for end in [*peers, *(conn for pair in channels for conn in pair)]:
            end.close()
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(3)
            p.close()
    x, w = _data()
    for r in results:
        if r["gather"] != [1, 2, 3, 4] or r["sum"] != [4, 6]:
            raise AssertionError("wrong vector collective")
        np.testing.assert_array_equal(r["column_gather"], x @ w)
        np.testing.assert_array_equal(r["row_reduce"], x @ w)
    return results


def route(experts: list[int], placement: list[int]):
    """Top-1 routing. Source device alternates, output order must be restored."""
    if not placement or any(type(p) is not int or p not in (0, 1) for p in placement):
        raise ValueError("only two devices are modeled")
    if any(type(e) is not int or not 0 <= e < len(placement) for e in experts):
        raise ValueError("unknown expert")
    queues = [[], []]
    crossings = 0
    for index, expert in enumerate(experts):
        dst = placement[expert]
        queues[dst].append((index, expert))
        crossings += int(dst != index % 2)
    output = [None] * len(experts)
    for queue in queues:
        for index, expert in sorted(queue, key=lambda item: item[1]):
            output[index] = (index + 1) * (expert + 1)
    if output != [(i + 1) * (e + 1) for i, e in enumerate(experts)]:
        raise AssertionError("inverse dispatch failed")
    loads = list(map(len, queues))
    return {
        "per_device": loads,
        "critical_count": max(loads),
        "remote_tokens_one_way": crossings,
        "restored": output,
    }


def ring_bytes(nbytes: int, ranks: int) -> int:
    positive(nbytes, ranks)
    if nbytes % ranks:
        raise ValueError("equal shards require exact divisibility")
    return 2 * (ranks - 1) * (nbytes // ranks)


def parallel_demo(late_ms=35):
    skewed = [0] * 6 + [1] * 4 + [2, 3]
    return {
        "ipc": two_ranks(late_ms),
        "ring_tx_MiB": ring_bytes(24 * 2**20, 4) / 2**20,
        "co_located": route(skewed, [0, 0, 1, 1]),
        "balanced": route(skewed, [0, 1, 1, 0]),
        "kv_transfer_ms": {str(b): 1000 * 256 / (1024 * b) for b in (16, 8)},
    }
