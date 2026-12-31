"""Follow the same requests from a scheduling decision to verified logits.

A correctness trace, not a benchmark. Recompute the dense prefix outside the
paged path and inspect each cache before Engine releases its last page.
"""

from __future__ import annotations

import numpy as np

from .engine import Config, Engine, plan_tokens
from .kv import blocks_for, positive
from .model import Decoder, online_attention
from .split_kv import merge, split_attention


def _split_backend(parts, combine):
    def attend(q, tiles, start):
        # This CPU path includes a contiguous copy. It is not a fused device kernel.
        pairs = list(tiles)
        k = np.concatenate([key for key, _ in pairs])
        v = np.concatenate([value for _, value in pairs])
        if len(k) != start + len(q):
            raise ValueError("incomplete KV history")
        try:
            return split_attention(q, k, v, parts, combine=combine)
        except NotImplementedError as exc:
            raise ValueError("complete merge in practice/oss_mine.py first, or omit --mine") from exc

    return attend


def components(mine=None, parts=None):
    """Select the same implementations for correctness checks and later service runs."""
    if mine not in (None, "plan", "merge", "both"):
        raise ValueError("select plan, merge, or both")
    planner, combine = plan_tokens, merge
    if mine in ("plan", "both"):
        from practice.mine import plan as planner
    if mine in ("merge", "both"):
        from practice.oss_mine import merge as combine

        if parts is None:
            parts = 5
    attention = online_attention
    if parts is not None:
        if type(parts) is not int or not 2 <= parts <= 32:
            raise ValueError("choose 2 to 32 partitions for the reduction")
        attention = _split_backend(parts, combine)
    return planner, attention, "online" if parts is None else f"split-{parts}"


def journey(prompt=5, outputs=3, chunk=3, block=4, *, mix=False, parts=None, mine=None):
    """A deterministic single-request trace, optionally with a competing short request."""
    positive(prompt, outputs, chunk, block)
    if max(prompt, chunk, block) > 64 or outputs > 16:
        raise ValueError("this teaching trace supports prompt/chunk/block <= 64 and outputs <= 16")
    planner, attention, backend = components(mine, parts)

    trace = []
    errors = []

    class RecordingDecoder(Decoder):
        def forward(self, ids, cache=None):
            if cache is None:
                return super().forward(ids)
            r = next(r for r in engine.running if r.cache is cache)
            start = cache.length
            history = [*r.prompt, *r.tokens]
            end = start + len(ids)
            if list(ids) != history[start:end]:
                raise AssertionError(f"{r.name}: unexpected input at offset {start}")
            logits = super().forward(ids, cache)
            full = super().forward(history[:end])[start:]
            close = np.isclose(logits, full, rtol=1e-5, atol=1e-5)
            if not close.all():
                row, col = map(int, np.argwhere(~close)[0])
                raise AssertionError(
                    f"request {r.name}, turn {engine.turn}: first mismatch at "
                    f"position {start+row}, vocab {col}, got {logits[row,col]}, expected {full[row,col]}"
                )
            errors.append(float(np.abs(logits - full).max()))
            trace.append({
                "turn": engine.turn,
                "request": r.name,
                "phase": "decode" if r.tokens else "prefill",
                "new": len(ids),
                "kv": cache.length,
                "table": list(cache.table),
            })
            return logits

    inputs = [("A", list(range(prompt)), outputs)]
    if mix:
        inputs.append(("B", [3, 2], 2))
    work = sum(len(ids) + count - 1 for _, ids, count in inputs)
    pages = sum(blocks_for(len(ids) + count - 1, block) for _, ids, count in inputs)
    config = Config(pages=pages, block=block, chunk=chunk, budget=max(6, chunk), slots=2, reuse=False)
    model = RecordingDecoder(cached_attention=attention)
    engine = Engine(model, config, planner=planner)
    try:
        requests = {name: engine.submit(name, ids, count) for name, ids, count in inputs}
        while engine.live:
            if engine.turn >= work:
                raise AssertionError("schedule made insufficient progress")
            offset = len(trace)
            turn = engine.step()
            for r in requests.values():
                if r.status == "failed":
                    raise RuntimeError(f"request {r.name}: {r.error}")
            events = dict(turn.events)
            for row in trace[offset:]:
                name = row["request"]
                row["token"] = events.get(name)
                row["generated"] = len(requests[name].tokens)
                row["finished"] = requests[name].done
        engine.pool.audit(drained=True)
        if sum(row["new"] for row in trace) != work:
            raise AssertionError("unexpected number of computed positions")
        for r in requests.values():
            if r.status != "ok" or r.tokens != model.greedy(r.prompt, r.count):
                raise AssertionError(f"{r.name}: decode differs from greedy reference")
    except NotImplementedError as exc:
        raise ValueError("complete plan in practice/mine.py first, or omit --mine") from exc
    finally:
        engine.close()
    return {
        "mode": mine or "reference",
        "attention": backend,
        "block": block,
        "chunk": chunk,
        "budget": config.budget,
        "first_turn": {r.name: r.first_turn for r in requests.values()},
        "finish": engine.turn,
        "work": work,
        "max_abs": max(errors),
        "pages_after": engine.pool.used,
        "trace": trace,
    }
