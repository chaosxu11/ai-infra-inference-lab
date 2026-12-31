"""Recalculate a saved load sweep with alternate latency targets, without rerunning it."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .benchmark import workload
from .metrics import Sample, summary, stage_summary


def verify_row(row: dict) -> list[Sample]:
    m = row["all"]
    offers = workload(row["rate"], m["window_ms"])
    samples = [Sample(**item) for item in row["samples"]]
    if len(offers) != len(samples):
        raise ValueError("planned arrival count differs")
    for offer, s in zip(offers, samples):
        if (offer.name, offer.at_ms, offer.count, offer.bucket) != (
            s.name,
            s.planned,
            s.target,
            s.bucket,
        ):
            raise ValueError(f"workload metadata mismatch at {offer.name}")
    limits = (m["window_ms"], m["ttft_slo_ms"], m["tpot_slo_ms"])
    if summary(samples, *limits) != m:
        raise ValueError("request samples disagree with saved summary")
    if "stamps" in row or "stages_ms" in row:
        if stage_summary(samples, row["stamps"], m["window_ms"]) != row["stages_ms"]:
            raise ValueError("first-token stages disagree with saved summary")
    for bucket in ("short", "long"):
        if summary([s for s in samples if s.bucket == bucket], *limits) != row["by_length"][bucket]:
            raise ValueError(f"incorrect {bucket} summary")
    if row["live_after"] or row["pages_after"]:
        raise ValueError("resources did not drain")
    cfg = row["config"]
    if row["high_water"] > cfg["slots"] + cfg["waiting"] or row["peak_pages"] > cfg["pages"]:
        raise ValueError("resource bound exceeded")
    if any(s.status == "ok" and not s.correct for s in samples):
        raise ValueError("incorrect token stream")
    return samples


def recompute(doc: dict, ttft_ms=40.0, tpot_ms=12.0, bucket="all") -> list[dict]:
    if doc.get("schema") != 1 or doc.get("task") not in ("load", "fault"):
        raise ValueError("expected schema 1 load or fault document")
    if bucket not in ("short", "long", "all"):
        raise ValueError("unknown bucket")
    runs = doc["data"] if doc["task"] == "load" else [doc["data"]]
    groups = defaultdict(list)
    timing_groups = defaultdict(list)
    for r in runs:
        samples = verify_row(r)
        if bucket != "all":
            samples = [s for s in samples if s.bucket == bucket]
        key = (
            r["rate"], r["config"]["waiting"], r["config"]["chunk"],
            r.get("mode", "reference"), r.get("attention", "online"),
        )
        groups[key].append(summary(samples, r["all"]["window_ms"], ttft_ms, tpot_ms))
        if "stamps" in r:
            timing_groups[key].append(stage_summary(samples, r["stamps"], r["all"]["window_ms"]))
    output = []
    for group, ms in sorted(groups.items()):
        rate, waiting, chunk, mode, attention = group

        def p95(key):
            vals = [m[key]["p95"] for m in ms if m[key]["n"]]
            return median(vals) if vals else None

        output.append(
            {
                "rate": rate,
                "waiting": waiting,
                "chunk": chunk,
                "mode": mode,
                "attention": attention,
                "bucket": bucket,
                "runs": len(ms),
                "sent_total": sum(m["sent"] for m in ms),
                "met_total": sum(m["met_slo"] for m in ms),
                "median_completed_rps": median(m["completed_rps"] for m in ms),
                "median_goodput_rps": median(m["goodput_rps"] for m in ms),
                "range_goodput_rps": [
                    min(m["goodput_rps"] for m in ms),
                    max(m["goodput_rps"] for m in ms),
                ],
                "median_p95_ttft_ms": p95("ttft_ms"),
                "median_p95_tpot_ms": p95("tpot_ms"),
                "median_p95_lag_ms": p95("dispatch_lag_ms"),
            }
        )
        timings = timing_groups[group]
        if timings:
            n = sum(t["n"] for t in timings)
            output[-1]["stage_n"] = n
            output[-1]["mean_stages_ms"] = {
                key: sum(t["n"] * t["mean"][key] for t in timings if t["n"]) / n if n else None
                for key in timings[0]["mean"]
            }
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=Path("results/load.json"))
    p.add_argument("--ttft-ms", type=float, default=40.0)
    p.add_argument("--tpot-ms", type=float, default=12.0)
    p.add_argument("--bucket", choices=["short", "long", "all"], default="all")
    a = p.parse_args()
    try:
        doc = json.loads(a.path.read_text(encoding="utf-8"))
        rows = recompute(doc, a.ttft_ms, a.tpot_ms, a.bucket)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
