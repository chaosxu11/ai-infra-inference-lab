"""Open-loop replay with fixed request mix, a fixed window and an explicit drain."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from time import perf_counter, sleep

from .engine import Config
from .journey import components, journey
from .kv import positive
from .metrics import Sample, summary, stage_summary
from .model import Decoder
from .service import Service


@dataclass(frozen=True)
class Offer:
    name: str
    bucket: str
    at_ms: float
    ids: tuple[int, ...]
    count: int


def workload(rate: int, window_ms: int) -> list[Offer]:
    positive(rate, window_ms)
    n = (rate * window_ms + 999) // 1000
    if n > 20000:
        raise ValueError("use at most 20,000 offers per replay")
    offers = []
    for i in range(n):
        long = i % 4 == 0
        length = 21 if long else 3
        # Repeat after 64 offers so output verification is cheap and deterministic.
        ids = tuple((7 * i + 11 * j + j * j) % 64 for j in range(length))
        count = 6 if long else (1 if i % 8 == 7 else 4)
        offers.append(Offer(f"r{i}", "long" if long else "short", i * 1000 / rate, ids, count))
    return offers


async def run_load(
    rate: int,
    window_ms: int,
    waiting: int,
    *,
    slow: bool = False,
    stages: bool = False,
    ttft_ms: float = 40,
    tpot_ms: float = 12,
    chunk: int = 4,
    parts: int | None = None,
    mine: str | None = None,
) -> dict:
    """One worker, fixed spacing, no waiting for earlier replies before sending."""
    offers = workload(rate, window_ms)
    cfg = Config(waiting=waiting, budget=12, slots=4, pages=40, block=4, chunk=chunk)
    if chunk > cfg.budget:
        raise ValueError("choose a prefill chunk between 1 and the service budget of 12")
    planner, attention, backend = components(mine, parts)
    if mine or parts is not None:
        # Fail early on incomplete implementations, outside the service measurement.
        journey(12, 2, chunk, mix=True, parts=parts, mine=mine)
    model = Decoder(cached_attention=attention)
    # Inputs and expected tokens are prepared before the measurement window.
    expected = {}
    for o in offers:
        key = (o.ids, o.count)
        if key not in expected:
            expected[key] = model.greedy(o.ids, o.count)
    # Warm up the same worker thread pool and the actual incremental path.
    async with Service(model, cfg, planner=planner) as warm:
        for o in offers[:2]:
            s = warm.submit(o.name, o.ids, o.count)
            if [x async for x in s] != expected[o.ids, o.count] or s.status != "ok":
                raise AssertionError("warmup mismatch")

    def elapsed():
        return (perf_counter() - start) * 1000

    events = {}

    def observe(name, point):
        # Calls are serialized: only the owner, or the worker it is awaiting.
        row = events.setdefault(name, {})
        if point in row:
            raise RuntimeError(f"duplicate first-token event {name}/{point}")
        row[point] = elapsed()

    async def wait_until(at_ms):
        # Windows asyncio timers may wake up one coarse clock tick early.
        # Recheck an absolute high-resolution deadline without spinning.
        await asyncio.sleep(0)
        while (remaining := at_ms - elapsed()) > 0:
            await asyncio.to_thread(sleep, remaining / 1000)

    def pause(_turn):
        return 0.012 if slow and window_ms / 3 <= elapsed() < window_ms * 2 / 3 else 0.0

    async def read(o, stream, sent):
        times, tokens = [], []
        async for token in stream:
            times.append(elapsed())
            tokens.append(token)
        return Sample(
            o.name,
            o.bucket,
            o.at_ms,
            sent,
            tuple(times),
            elapsed(),
            stream.status,
            tokens == expected[o.ids, o.count],
            o.count,
        )

    async with Service(
        model, cfg, planner=planner, delay=pause if slow else None, observe=observe if stages else None
    ) as svc:
        readers = []
        start = perf_counter()
        try:
            for o in offers:
                await wait_until(o.at_ms)
                sent = elapsed()
                stream = svc.submit(o.name, o.ids, o.count, timeout=0.250)
                readers.append(asyncio.create_task(read(o, stream, sent)))
            rows = await asyncio.wait_for(asyncio.gather(*readers), timeout=10.0)
            # Keep the observation window fixed even if the last response is early.
            await wait_until(window_ms)
            drain_ms = max(0.0, max(s.end for s in rows) - window_ms)
        finally:
            for reader in readers:
                if not reader.done():
                    reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)

    svc.engine.pool.audit(drained=True)
    if any(s.status == "ok" and not s.correct for s in rows):
        raise AssertionError("at least one completed request differs from full recomputation")
    result = {
        "rate": rate,
        "config": asdict(cfg),
        "mode": mine or "reference",
        "attention": backend,
        "slow": slow,
        "timeout_ms": 250,
        "drain_ms": drain_ms,
        "high_water": svc.high_water,
        "peak_pages": svc.engine.pool.peak_pages,
        "live_after": svc.outstanding,
        "pages_after": svc.engine.pool.used,
        "all": summary(rows, window_ms, ttft_ms, tpot_ms),
        "by_length": {
            bucket: summary([r for r in rows if r.bucket == bucket], window_ms, ttft_ms, tpot_ms)
            for bucket in ["short", "long"]
        },
        "samples": [asdict(r) for r in rows],
    }
    if stages:
        result["stamps"] = events
        result["stages_ms"] = stage_summary(rows, events, window_ms)
    if slow:
        # Phase snapshots use half-open intervals. An end exactly on the right
        # boundary is counted in the following phase.
        boundaries = (0, window_ms / 3, window_ms * 2 / 3, window_ms)
        result["phases"] = []
        for a, b in zip(boundaries, boundaries[1:]):
            done = [s for s in rows if a <= s.end < b]
            result["phases"].append(
                {
                    "start_ms": a,
                    "end_ms": b,
                    "sent": sum(a <= s.sent < b for s in rows),
                    "ok": sum(s.status == "ok" and s.correct for s in done),
                    "rejected": sum(s.status == "overload" for s in done),
                    "pending_at_end": sum(s.sent < b <= s.end for s in rows),
                }
            )
    return result


async def sweep(
    rates=(40, 160, 480),
    queues=(0, 8),
    window_ms=1000,
    repeats=1,
    ttft_ms=40.0,
    tpot_ms=12.0,
    stages=False,
    *,
    chunks=(4,),
    parts=None,
    mine=None,
) -> list[dict]:
    positive(repeats)
    if not chunks or any(type(c) is not int or not 1 <= c <= 12 for c in chunks):
        raise ValueError("choose prefill chunks between 1 and the service budget of 12")
    configs = [(waiting, chunk) for waiting in queues for chunk in chunks]
    results = []
    for rep in range(repeats):
        for rate in rates:
            for waiting, chunk in (configs if rep % 2 == 0 else reversed(configs)):
                row = await run_load(
                    rate, window_ms, waiting, ttft_ms=ttft_ms, tpot_ms=tpot_ms, stages=stages,
                    chunk=chunk, parts=parts, mine=mine,
                )
                row["repeat"] = rep + 1
                results.append(row)
    return results
