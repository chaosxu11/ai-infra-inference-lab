"""W14. Exclusive activities, explicit dependencies and an ideal Roofline bound."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from math import isfinite
from time import perf_counter_ns

from .kv import positive
from .engine import Config, Engine
from .model import Decoder


@dataclass(frozen=True)
class Span:
    name: str
    lane: str
    start_us: float
    end_us: float
    depends_on: tuple[str, ...] = ()


def analyze(events: list[Span]) -> dict:
    """Longest chain counts activity durations only. Never infer edges from overlap."""
    if not events:
        raise ValueError("empty trace")
    by_name = {s.name: s for s in events}
    if len(by_name) != len(events):
        raise ValueError("duplicate event name")
    cost, parent, last_on_lane = {}, {}, {}
    ordered = sorted(events, key=lambda s: s.start_us)
    start = right = ordered[0].start_us
    total = union = 0.0
    for s in ordered:
        if not (
            s.name
            and s.lane
            and isfinite(s.start_us)
            and isfinite(s.end_us)
            and 0 <= s.start_us < s.end_us
        ):
            raise ValueError("invalid span")
        if last_on_lane.get(s.lane, 0) > s.start_us:
            raise ValueError("overlapping exclusive events on one lane")
        last_on_lane[s.lane] = s.end_us
        for dep in s.depends_on:
            if dep not in cost or by_name[dep].end_us > s.start_us:
                raise ValueError("unknown, cyclic or temporally impossible dependency")
        d = s.end_us - s.start_us
        total += d
        union += max(0, s.end_us - max(right, s.start_us))
        right = max(right, s.end_us)
        best = max(s.depends_on, key=cost.get, default=None)
        parent[s.name] = best
        cost[s.name] = d + (cost[best] if best is not None else 0.0)
    last = max(cost, key=cost.get)
    path = [last]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return {
        "sum_us": total,
        "union_us": union,
        "excess_us": total - union,
        "wall_us": right - start,
        "idle_us": right - start - union,
        "longest_chain_us": cost[last],
        "chain": path[::-1],
    }


def roofline(m: int, k: int, n: int, *, itemsize=2, peak_tflops=100.0, tb_s=1.0):
    positive(m, k, n, itemsize)
    if not all(isfinite(x) and x > 0 for x in (peak_tflops, tb_s)):
        raise ValueError("invalid peak")
    flops = 2 * m * k * n
    traffic = itemsize * (m * k + k * n + m * n)
    calc_us = flops / (peak_tflops * 1e6)
    move_us = traffic / (tb_s * 1e6)
    return {
        "M": m,
        "K": k,
        "N": n,
        "flops": flops,
        "min_bytes": traffic,
        "flops_per_byte": flops / traffic,
        "balance_flops_per_byte": peak_tflops / tb_s,
        "compute_us": calc_us,
        "memory_us": move_us,
        "ideal_lower_bound_us": max(calc_us, move_us),
    }


class _Measured(Decoder):
    def __init__(self):
        super().__init__()
        self.spans = []
        self.origin = perf_counter_ns()

    def forward(self, ids, cache=None):
        a = perf_counter_ns()
        y = super().forward(ids, cache)
        b = perf_counter_ns()
        prev = (self.spans[-1].name,) if self.spans else ()
        self.spans.append(
            Span(
                f"forward-{len(self.spans)}-n{len(ids)}",
                "cpu",
                (a - self.origin) / 1000,
                (b - self.origin) / 1000,
                prev,
            )
        )
        return y


def profile_demo():
    # Designed example. B and A have no edge. C requires both.
    synthetic = [
        Span("A", "compute", 0, 6),
        Span("B", "copy", 4, 9),
        Span("C", "compute", 10, 12, ("A", "B")),
    ]
    model = _Measured()
    engine = Engine(model, Config(slots=2, budget=6, chunk=3))
    engine.submit("A", list(range(12)), 2)
    engine.submit("B", [3, 2], 2)
    model.origin = perf_counter_ns()
    while engine.live:
        engine.step()
    wall = (perf_counter_ns() - model.origin) / 1000
    engine.close()
    measured = analyze(model.spans)
    trace = [
        {
            "name": e.name,
            "ph": "X",
            "cat": "cpu_forward",
            "pid": 1,
            "tid": 1,
            "ts": e.start_us,
            "dur": e.end_us - e.start_us,
        }
        for e in model.spans
    ]
    return {
        "roofline": [roofline(m, 4096, 4096) for m in (1, 128)],
        "synthetic": {"spans": [asdict(s) for s in synthetic], "analysis": analyze(synthetic)},
        "observed_cpu": {
            "step_loop_us": wall,
            "forward_intervals": measured,
            "outside_forward_us": wall - measured["union_us"],
            "traceEvents": trace,
        },
    }
