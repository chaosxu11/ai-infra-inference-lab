"""Async stream transport. One owner task, one bounded mailbox per request.

Only the owner touches Engine. A step runs off the event loop. While it is
in flight the loop may accept/expire clients but may not free live KV pages.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import math
from time import perf_counter, sleep

from .engine import Config, Engine, Request, plan_tokens
from .kv import blocks_for, positive
from .model import Decoder


class Stream:
    """Single-consumer token stream. Use async with to cancel on early exit."""

    def __init__(self, name: str, prompt: tuple, count: int, buffer: int, until: float):
        self.name, self.prompt, self.count = name, prompt, count
        self.buffer, self.until = buffer, until
        self._queue = asyncio.Queue(maxsize=buffer + 1)  # reserve a terminal slot
        self._request: Request | None = None
        self._stop: str | None = None
        self.status: str | None = None
        self.done = asyncio.Event()
        self._eof = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> int:
        if self._eof:
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is None:
            self._eof = True
            raise StopAsyncIteration
        return item

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.cancel()
        await self.done.wait()

    def cancel(self) -> bool:
        if self.status is not None or self._stop is not None:
            return False
        self._stop = "cancelled"
        return True

    def _finish(self, reason: str):
        if self.status is not None:
            raise RuntimeError("duplicate terminal event")
        self.status = reason
        self._queue.put_nowait(None)
        self.done.set()


class Service:
    def __init__(
        self,
        model: Decoder | None = None,
        config: Config = Config(),
        *,
        buffer: int = 8,
        planner=plan_tokens,
        delay: Callable[[int], float] | None = None,
        observe: Callable[[str, str], None] | None = None,
    ):
        positive(buffer)
        self.engine = Engine(model or Decoder(), config, planner=planner, observe=observe)
        self.buffer, self.delay = buffer, delay
        self._live: dict[str, Stream] = {}
        self._wake = asyncio.Event()
        self._owner: asyncio.Task | None = None
        self._closing = False
        self.high_water = 0

    @property
    def outstanding(self):
        return len(self._live)

    async def __aenter__(self):
        if self._owner is not None or self._closing:
            raise RuntimeError("a service can only be started once")
        self._owner = asyncio.create_task(self._run(), name="inference-owner")
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        self._closing = True
        self._wake.set()
        if self._owner is not None:
            await asyncio.shield(self._owner)
        else:
            self.engine.close()

    def submit(self, name: str, prompt, count: int, *, timeout: float = 5.0) -> Stream:
        if self._closing or self._owner is None or self._owner.done():
            raise RuntimeError("service is not running")
        if not isinstance(name, str) or not name or name in self._live:
            raise ValueError("request name must be unique among live requests")
        positive(count)
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and nonnegative")
        self.engine.model.validate(prompt)
        until = perf_counter() + timeout
        s = Stream(name, tuple(prompt), count, self.buffer, until)
        cfg = self.engine.cfg
        if blocks_for(len(prompt) + count - 1, cfg.block) > cfg.pages:
            s._finish("oversize")
        elif self.outstanding >= cfg.slots + cfg.waiting:
            s._finish("overload")
        else:
            self._live[name] = s
            self.high_water = max(self.high_water, self.outstanding)
            self._wake.set()
        return s

    def _finish(self, s: Stream, status: str):
        if s._request is not None and not s._request.done:
            self.engine.cancel(s._request, status)
        del self._live[s.name]
        s._finish(status)

    def _expire(self, now: float) -> None:
        # Cooperative deadlines are checked at boundaries, including after compute.
        for s in tuple(self._live.values()):
            if s._stop or now >= s.until:
                self._finish(s, s._stop or "timeout")

    async def _run(self):
        failure = False
        try:
            while not self._closing:
                if not self._live:
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                self._expire(perf_counter())
                for s in tuple(self._live.values()):
                    if s._request is None:
                        s._request = self.engine.submit(s.name, s.prompt, s.count)
                if not self.engine.live:
                    continue
                if self.delay:
                    pause = self.delay(self.engine.turn + 1)
                    if not math.isfinite(pause) or pause < 0:
                        raise ValueError("invalid injected delay")
                    if pause:
                        await asyncio.to_thread(sleep, pause)
                        if self._closing:
                            break
                        self._expire(perf_counter())
                        if not self.engine.live:
                            continue
                turn = await asyncio.to_thread(self.engine.step)
                if self._closing:
                    break
                self._expire(perf_counter())
                for name, token in turn.events:
                    s = self._live.get(name)
                    if s is None:
                        continue  # cancelled or expired while compute was in flight
                    if s._queue.qsize() >= s.buffer:
                        self._finish(s, "slow_reader")
                    else:
                        if self.engine.observe and s._request.first_turn == turn.number:
                            self.engine.observe(s.name, "published")
                        s._queue.put_nowait(token)
                for s in tuple(self._live.values()):
                    if s._request is not None and s._request.done:
                        self._finish(s, s._request.status)
                await asyncio.sleep(0)
        except BaseException:
            failure = True
            raise
        finally:
            self._closing = True
            self.engine.close()
            for s in tuple(self._live.values()):
                self._finish(s, "failed" if failure else "shutdown")
