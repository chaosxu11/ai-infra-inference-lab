"""Request-level timing in milliseconds on one monotonic client clock."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Sample:
    name: str
    bucket: str
    planned: float
    sent: float
    received: tuple[float, ...]
    end: float
    status: str
    correct: bool
    target: int

    def __post_init__(self):
        times = (self.planned, self.sent, *self.received, self.end)
        if not all(math.isfinite(x) and x >= 0 for x in times) or any(
            a > b for a, b in zip(times, times[1:])
        ):
            raise ValueError("timestamps must be finite, monotonic and nonnegative")
        if (
            type(self.target) is not int
            or self.target <= 0
            or len(self.received) > self.target
            or (self.status == "ok" and len(self.received) != self.target)
        ):
            raise ValueError("inconsistent output count")

    @property
    def ttft(self):
        return self.received[0] - self.sent if self.received else None

    @property
    def itls(self):
        return [b - a for a, b in zip(self.received, self.received[1:])]

    @property
    def tpot(self):
        n = len(self.received)
        return (self.received[-1] - self.received[0]) / (n - 1) if n > 1 else None


def rank(values, q: float):
    if not 0 < q <= 1:
        raise ValueError("quantile must lie in (0,1]")
    values = sorted(values)
    if any(not math.isfinite(x) for x in values):
        raise ValueError("non-finite sample")
    return values[math.ceil(len(values) * q) - 1] if values else None


def distribution(values) -> dict:
    xs = list(values)
    return {"n": len(xs), "p50": rank(xs, 0.5), "p95": rank(xs, 0.95), "p99": rank(xs, 0.99)}


def summary(
    samples: list[Sample], window_ms: float, ttft_ms: float = 40, tpot_ms: float = 12
) -> dict:
    """Accounting interval [0, window_ms). No successes borrowed from drain.

    Latencies use correct, fully completed requests only. Singleton TPOT is
    absent. Failures, pending and client dispatch slippage are reported too.
    """
    if not all(math.isfinite(x) and x > 0 for x in (window_ms, ttft_ms, tpot_ms)):
        raise ValueError("window and latency limits must be finite and positive")
    if len(set(s.name for s in samples)) != len(samples):
        raise ValueError("duplicate request name")
    planned = [s for s in samples if s.planned < window_ms]
    sent = [s for s in planned if s.sent < window_ms]
    done = [s for s in sent if s.end < window_ms]
    ok = [s for s in done if s.status == "ok" and s.correct]
    good = [s for s in ok if s.ttft <= ttft_ms and (s.tpot is None or s.tpot <= tpot_ms)]
    status = Counter("incorrect" if s.status == "ok" and not s.correct else s.status for s in done)
    return {
        "window_ms": window_ms,
        "ttft_slo_ms": ttft_ms,
        "tpot_slo_ms": tpot_ms,
        "planned": len(planned),
        "sent": len(sent),
        "not_sent_in_window": len(planned) - len(sent),
        "pending": len(sent) - len(done),
        "terminal": dict(sorted(status.items())),
        "correct": len(ok),
        "met_slo": len(good),
        "goodput_rps": 1000 * len(good) / window_ms,
        "completed_rps": 1000 * len(ok) / window_ms,
        "correct_tokens_per_s": 1000 * sum(len(s.received) for s in ok) / window_ms,
        "met_per_sent": len(good) / len(sent) if sent else None,
        "dispatch_lag_ms": distribution(s.sent - s.planned for s in planned),
        "ttft_ms": distribution(s.ttft for s in ok),
        "tpot_ms": distribution(s.tpot for s in ok if s.tpot is not None),
        "itl_ms": distribution(v for s in ok for v in s.itls),
        "e2e_ms": distribution(s.end - s.sent for s in ok),
        "after_drain": dict(
            sorted(
                Counter(
                    "incorrect" if s.status == "ok" and not s.correct else s.status for s in planned
                ).items()
            )
        ),
    }


def stage_summary(samples: list[Sample], events: dict, window_ms: float) -> dict:
    """Add means over one fixed cohort. Never add p95s of different stages."""
    markers = ["queued", "admitted", "compute", "ready", "published"]
    labels = ["ingress", "queue", "scheduled_wait", "prefill_span", "publish", "consume"]
    durations = {key: [] for key in [*labels, "ttft"]}
    for s in samples:
        if s.status != "ok" or not s.correct or s.end >= window_ms:
            continue
        stamps = events.get(s.name, {})
        if any(key not in stamps for key in markers):
            raise ValueError(f"missing stage for {s.name}")
        times = [s.sent, *(stamps[k] for k in markers), s.received[0]]
        for label, a, b in zip(labels, times, times[1:]):
            if not math.isfinite(b) or b < a:
                raise ValueError(f"invalid stage order for {s.name}/{label}")
            durations[label].append(b - a)
        durations["ttft"].append(s.ttft)
    n = len(durations["ttft"])
    means = {k: math.fsum(v) / n if n else None for k, v in durations.items()}
    if n and not math.isclose(math.fsum(means[k] for k in labels), means["ttft"], abs_tol=1e-8):
        raise ValueError("stage times do not reconcile")
    return {"n": n, "mean": means, "p95": {k: rank(v, 0.95) for k, v in durations.items()}}
