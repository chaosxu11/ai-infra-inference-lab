"""One local TCP client and one server. Newline-delimited UTF-8 JSON frames."""

from __future__ import annotations

import asyncio
import json

from .service import Service


def frame(event: dict) -> bytes:
    return (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


class Frames:
    """Buffer bytes until a complete record; never decode a partial code point."""

    def __init__(self, limit: int = 4096):
        if type(limit) is not int or limit <= 0:
            raise ValueError("invalid frame limit")
        self.limit = limit
        self.pending = bytearray()

    def feed(self, data: bytes) -> list[dict]:
        self.pending.extend(data)
        records = []
        while True:
            split = self.pending.find(b"\n")
            if split > self.limit or (split == -1 and len(self.pending) > self.limit):
                raise ValueError("frame too large")
            if split == -1:
                break
            event = json.loads(self.pending[:split].decode("utf-8"))
            if not isinstance(event, dict):
                raise ValueError("object expected")
            records.append(event)
            del self.pending[: split + 1]
        return records

    def eof(self):
        if self.pending:
            raise ValueError("truncated record at EOF")


async def loopback() -> dict:
    """One-shot loopback example with deliberately tiny reads and real logits."""
    completed = asyncio.get_running_loop().create_future()
    ids, count = [3, 5, 2, 1, 0], 4
    async with Service() as svc:

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                line = await asyncio.wait_for(reader.readline(), 3)
                if line != b"demo\n":
                    raise ValueError("expected demo request")
                async with svc.submit("wire", ids, count) as stream:
                    writer.write(frame({"type": "meta", "text": "开始"}))
                    async for token in stream:
                        writer.write(frame({"type": "token", "id": token}))
                        await writer.drain()
                    writer.write(frame({"type": "end", "status": stream.status}))
                    await writer.drain()
            except Exception as exc:
                if not completed.done():
                    completed.set_exception(exc)
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                finally:
                    if not completed.done():
                        completed.set_result(True)

        server = await asyncio.start_server(handle, "127.0.0.1", 0, limit=1024)
        async with server:
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"demo\n")
                await writer.drain()
                frames, events, reads = Frames(), [], 0
                while data := await asyncio.wait_for(reader.read(2), 5):
                    events.extend(frames.feed(data))
                    reads += 1
                frames.eof()
                await asyncio.wait_for(completed, 3)
            finally:
                writer.close()
                await writer.wait_closed()
        tokens = [e["id"] for e in events if e["type"] == "token"]
        if (
            tokens != svc.engine.model.greedy(ids, count)
            or events[0].get("text") != "开始"
            or events[-1] != {"type": "end", "status": "ok"}
        ):
            raise AssertionError("corrupted stream")
    return {
        "address": "127.0.0.1",
        "reads": reads,
        "events": len(events),
        "tokens": tokens,
        "status": "ok",
        "pages_after": svc.engine.pool.used,
    }
