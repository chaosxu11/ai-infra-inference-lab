"""Deterministic token-budget scheduler backed by real KV pages and a decoder."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import numpy as np

from .kv import Cache, blocks_for, positive
from .model import Decoder


@dataclass(frozen=True)
class Config:
    pages: int = 32
    block: int = 4
    slots: int = 4
    budget: int = 8
    chunk: int = 4
    waiting: int = 8
    reuse: bool = True
    continuous: bool = True

    def __post_init__(self):
        positive(self.pages, self.block, self.slots, self.budget, self.chunk)
        if type(self.waiting) is not int or self.waiting < 0:
            raise ValueError("waiting must be non-negative")


@dataclass
class Request:
    name: str
    prompt: tuple[int, ...]
    count: int
    status: str = "queued"
    cache: Cache | None = None
    prefilled: int = 0
    reused: int = 0
    tokens: list[int] = field(default_factory=list)
    first_turn: int | None = None
    last_turn: int | None = None
    error: str | None = None

    @property
    def limit(self) -> int:
        return len(self.prompt) + self.count - 1

    @property
    def done(self) -> bool:
        return self.last_turn is not None


@dataclass(frozen=True)
class Turn:
    number: int
    used: int
    events: tuple[tuple[str, int], ...]
    waiting: int
    active: int
    pages: int
    reserved: int


def plan_tokens(remaining: list[int], budget: int, chunk: int) -> list[int]:
    """Allocate one turn. A zero remaining length means an existing decode."""
    amounts = [0] * len(remaining)
    for i, n in enumerate(remaining):
        if not n and budget:
            amounts[i] = 1
            budget -= 1
    for i, n in enumerate(remaining):
        if n and budget:
            amounts[i] = min(n, chunk, budget)
            budget -= amounts[i]
    return amounts


class Engine:
    """Serial execution within a scheduled turn, not a fused hardware batch.

    'waiting' is additional queue capacity. A request can be queued before
    the first step; total outstanding requests never exceed slots + waiting.
    """

    def __init__(
        self,
        model: Decoder,
        config: Config = Config(),
        *,
        planner: Callable[[list[int], int, int], list[int]] = plan_tokens,
        observe: Callable[[str, str], None] | None = None,
    ):
        self.model, self.cfg = model, config
        self.planner = planner
        self.observe = observe
        self.pool = model.pool(config.pages, config.block)
        self.live: dict[str, Request] = {}
        self.queue: deque[Request] = deque()
        self.running: list[Request] = []
        self.turn = 0
        self.closed = False

    def submit(self, name: str, prompt, count: int) -> Request:
        if self.closed:
            raise RuntimeError("engine is closed")
        if not isinstance(name, str) or not name or name in self.live:
            raise ValueError("request name must be unique among live requests")
        positive(count)
        self.model.validate(prompt)
        r = Request(name, tuple(map(int, prompt)), count)
        if blocks_for(r.limit, self.cfg.block) > self.cfg.pages:
            r.status, r.last_turn = "oversize", self.turn
        elif len(self.live) >= self.cfg.slots + self.cfg.waiting:
            r.status, r.last_turn = "overload", self.turn
        else:
            self.live[name] = r
            self.queue.append(r)
            if self.observe:
                self.observe(r.name, "queued")
        return r

    def _finish(self, r: Request, reason: str) -> None:
        if self.live.get(r.name) is not r:
            return
        if r.cache is not None:
            r.cache.close()
            r.cache = None
            self.running.remove(r)
        else:
            self.queue.remove(r)
        r.status, r.last_turn = reason, self.turn
        del self.live[r.name]

    def cancel(self, r: Request, reason: str = "cancelled") -> bool:
        """Compare the handle, not just its text ID, to reject stale cancels."""
        if reason not in {"cancelled", "timeout", "slow_reader", "shutdown"}:
            raise ValueError("invalid cancellation reason")
        if self.live.get(r.name) is not r:
            return False
        self._finish(r, reason)
        return True

    def _best_prefix(self, r: Request) -> tuple[Cache | None, int]:
        if not self.cfg.reuse:
            return None, 0
        best, source = 0, None
        for other in self.running:
            # Never skip the last prompt token: we do not cache its logits.
            limit = min(other.prefilled, len(r.prompt) - 1)
            n = 0
            while n < limit and r.prompt[n] == other.prompt[n]:
                n += 1
            full = n // self.cfg.block * self.cfg.block
            if full > best:
                source, best = other.cache, full
        return source, best

    def _admit(self):
        if self.running and not self.cfg.continuous:
            return
        while self.queue and len(self.running) < self.cfg.slots:
            r = self.queue[0]
            source, prefix = self._best_prefix(r)
            needed = blocks_for(r.limit, self.cfg.block) - prefix // self.cfg.block
            if needed > self.pool.available:
                break  # Strict FIFO, no bypass of a temporarily blocked head.
            r.cache = self.pool.open(r.limit, source, prefix)
            r.reused = r.prefilled = prefix
            r.status = "running"
            self.queue.popleft()
            self.running.append(r)
            if self.observe:
                self.observe(r.name, "admitted")

    def step(self) -> Turn:
        if self.closed:
            raise RuntimeError("engine is closed")
        self.turn += 1
        self._admit()
        left = self.cfg.budget
        events = []
        # Freeze the phase order. A new first token cannot decode twice this turn.
        remaining = [len(r.prompt) - r.prefilled for r in self.running]
        amounts = list(self.planner(remaining.copy(), left, self.cfg.chunk))
        if (
            len(amounts) != len(remaining)
            or any(
                type(a) is not int or a < 0 or a > (min(n, self.cfg.chunk) if n else 1)
                for n, a in zip(remaining, amounts)
            )
            or sum(amounts) > left
            or (self.running and not sum(amounts))
        ):
            raise ValueError("invalid or stalled schedule")
        order = sorted(zip(self.running, amounts), key=lambda pair: not pair[0].tokens)
        for r, take in order:
            if not take:
                continue
            if r.tokens:
                ids = [r.tokens[-1]]
            else:
                ids = r.prompt[r.prefilled : r.prefilled + take]
            left -= len(ids)
            if self.observe and not r.tokens and r.prefilled == r.reused:
                self.observe(r.name, "compute")
            try:
                logits = self.model.forward(ids, r.cache)
            except (ValueError, FloatingPointError, MemoryError, RuntimeError) as exc:
                r.error = f"{type(exc).__name__}: {exc}"
                self._finish(r, "failed")
                continue
            if not r.tokens:
                r.prefilled += len(ids)
                if r.prefilled < len(r.prompt):
                    continue
                r.first_turn = self.turn
                if self.observe:
                    self.observe(r.name, "ready")
            token = int(np.argmax(logits[-1]))
            r.tokens.append(token)
            events.append((r.name, token))
            if len(r.tokens) == r.count:
                self._finish(r, "ok")
        self.audit()
        return Turn(
            self.turn,
            self.cfg.budget - left,
            tuple(events),
            len(self.queue),
            len(self.running),
            self.pool.used,
            self.pool.reserved,
        )

    def audit(self):
        self.pool.audit(drained=not self.live)
        members = [*self.queue, *self.running]
        if (
            len(members) != len(self.live)
            or len(self.running) > self.cfg.slots
            or len(self.live) > self.cfg.slots + self.cfg.waiting
            or len({r.name for r in members}) != len(members)
            or any(r.done or self.live.get(r.name) is not r for r in members)
        ):
            raise RuntimeError("inconsistent request queues")
        for r in self.running:
            length = r.prefilled + max(0, len(r.tokens) - 1)
            if r.cache is None or r.cache.length != length:
                raise RuntimeError("logical positions and KV length disagree")

    def close(self) -> None:
        for r in list(self.live.values()):
            self.cancel(r, "shutdown")
        self.closed = True
        self.audit()


def replay(chunk: int, reuse: bool = False, *, planner=plan_tokens) -> dict:
    """Same W11 workload as the introductory simulator, now with actual logits."""
    engine = Engine(
        Decoder(), Config(pages=8, slots=2, budget=6, chunk=chunk, reuse=reuse), planner=planner
    )
    reqs = [engine.submit("A", list(range(12)), 2), engine.submit("B", [3, 2], 2)]
    trace = []
    try:
        while engine.live:
            t = engine.step()
            trace.append(vars(t))
    finally:
        engine.close()
    for r in reqs:
        if r.status != "ok" or r.tokens != engine.model.greedy(r.prompt, r.count):
            raise AssertionError("scheduler changed the greedy output")
    return {
        "chunk": chunk,
        "first_turn": {r.name: r.first_turn for r in reqs},
        "finish": engine.turn,
        "total_work": sum(t["used"] for t in trace),
        "peak_pages": engine.pool.peak_pages,
        "trace": trace,
    }
