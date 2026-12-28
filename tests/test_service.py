import asyncio
import threading
import unittest
from unittest.mock import patch

from infra_lab.benchmark import run_load, workload
from infra_lab.engine import Config
from infra_lab.model import Decoder
from infra_lab.service import Service
from infra_lab.wire import Frames, frame, loopback


async def collect(s):
    return [value async for value in s]


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_overload_pre_admission_and_deadline(self):
        async with Service(config=Config(slots=1, waiting=1, pages=1)) as svc:
            a = svc.submit("a", [1], 1, timeout=0)
            b = svc.submit("b", [2], 3)
            c = svc.submit("c", [1], 1)
            d = svc.submit("d", [1], 5)
            self.assertEqual((c.status, d.status), ("overload", "oversize"))
            self.assertEqual(await collect(a), [])
            self.assertEqual(a.status, "timeout")
            self.assertEqual(await collect(b), svc.engine.model.greedy([2], 3))
            self.assertEqual(await collect(b), [])
            self.assertEqual(svc.outstanding, 0)
        svc.engine.pool.audit(drained=True)

    async def test_slow_reader_has_own_terminal_slot(self):
        async with Service(buffer=1) as svc:
            slow = svc.submit("slow", [2, 4], 7)
            fast = svc.submit("fast", [3], 4)
            self.assertEqual(await collect(fast), svc.engine.model.greedy([3], 4))
            await asyncio.wait_for(slow.done.wait(), 2.0)
            self.assertEqual(slow.status, "slow_reader")
            self.assertEqual(len(await collect(slow)), 1)
            self.assertFalse(slow.cancel())
            self.assertEqual(svc.outstanding, 0)

    async def test_early_reader_exit_releases_pages(self):
        async with Service(config=Config(slots=1)) as svc:
            async with svc.submit("quit", [4], 20) as s:
                async for _ in s:
                    break
            self.assertEqual(s.status, "cancelled")
            self.assertEqual(svc.engine.pool.used, 0)
            b = svc.submit("quit", [6], 2)
            self.assertEqual(len(await collect(b)), 2)
            self.assertEqual(b.status, "ok")

    async def test_cancel_during_native_compute_waits_for_owner(self):
        model = Decoder()
        entered, release = threading.Event(), threading.Event()
        original = model.forward

        def delayed(*args):
            output = original(*args)
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test watchdog")
            return output

        async with Service(model) as svc:
            with patch.object(model, "forward", side_effect=delayed):
                a = svc.submit("a", [4, 3], 3)
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    self.assertTrue(a.cancel())
                    self.assertFalse(a.cancel())
                    self.assertFalse(a.done.is_set())
                    self.assertGreater(svc.engine.pool.used, 0)
                finally:
                    release.set()
                self.assertEqual(await asyncio.wait_for(collect(a), 3), [])
            self.assertEqual(a.status, "cancelled")
            self.assertEqual(svc.engine.pool.used, 0)

    async def test_cancel_before_schedule_and_close(self):
        svc = Service(config=Config(slots=1))
        with self.assertRaises(RuntimeError):
            svc.submit("x", [1], 1)
        async with svc:
            a = svc.submit("x", [1], 5)
            b = svc.submit("y", [2], 2)
            with self.assertRaises(ValueError):
                svc.submit("x", [1], 1)
            self.assertTrue(b.cancel())
            await b.done.wait()
            self.assertEqual(b.status, "cancelled")
            self.assertFalse(b.cancel())
        self.assertEqual(a.status, "shutdown")
        self.assertEqual(svc.outstanding, 0)
        await svc.close()
        with self.assertRaises(RuntimeError):
            svc.submit("z", [2], 2)

    async def test_recovery_after_stall(self):
        async with Service(delay=lambda n: 0.03 if n == 1 else 0) as svc:
            failed = svc.submit("a", [1, 2], 4, timeout=0.01)
            self.assertEqual(await collect(failed), [])
            self.assertEqual(failed.status, "timeout")
            recovered = svc.submit("b", [3], 2)
            self.assertEqual(len(await collect(recovered)), 2)
            self.assertEqual(recovered.status, "ok")
        self.assertEqual(svc.engine.pool.available, svc.engine.cfg.pages)

    async def test_compute_failure_and_reuse(self):
        async with Service() as svc:
            with patch.object(svc.engine.model, "forward", side_effect=FloatingPointError()):
                a = svc.submit("a", [1], 2)
                self.assertEqual(await collect(a), [])
                self.assertEqual(a.status, "failed")
            b = svc.submit("b", [1], 2)
            self.assertEqual(len(await collect(b)), 2)
        svc.engine.pool.audit(drained=True)

    async def test_fatal_owner_failure_wakes_clients(self):
        svc = Service(delay=lambda _: -1.0)
        with self.assertRaises(ValueError):
            async with svc:
                a = svc.submit("bad", [1], 2)
                await asyncio.wait_for(a.done.wait(), 3.0)
        self.assertEqual((a.status, svc.outstanding), ("failed", 0))
        svc.engine.pool.audit(drained=True)

    async def test_loopback_real_tcp(self):
        result = await asyncio.wait_for(loopback(), 10)
        self.assertGreater(result["reads"], result["events"])
        self.assertEqual((result["events"], result["pages_after"]), (6, 0))

    async def test_open_loop_smoke(self):
        result = await run_load(100, 70, 1, slow=True, stages=True)
        m = result["all"]
        self.assertEqual(result["stages_ms"]["n"], m["correct"])
        self.assertEqual(m["planned"], 7)
        self.assertEqual(m["sent"], sum(m["terminal"].values()) + m["pending"])
        self.assertEqual(sum(m["after_drain"].values()), 7)
        self.assertEqual((result["live_after"], result["pages_after"]), (0, 0))
        self.assertLessEqual(result["high_water"], 5)


class FramingTests(unittest.TestCase):
    def test_every_byte_boundary(self):
        items = [{"k": "中文分帧"}, {"k": "hello"}, {"k": 308}]
        payload = b"".join(frame(x) for x in items)
        for i in range(len(payload) + 1):
            f = Frames()
            self.assertEqual(f.feed(payload[:i]) + f.feed(payload[i:]), items)
            f.eof()

    def test_truncation_malformed_and_length(self):
        f = Frames()
        f.feed(b'{"x":1}')
        with self.assertRaises(ValueError):
            f.eof()
        for case in [b"false\n", b"1234567", b"1234567\n", b"\xff\n"]:
            with self.assertRaises(ValueError):
                Frames(6).feed(case)

    def test_offers_do_not_depend_on_service(self):
        offers = workload(5, 801)
        self.assertEqual([x.at_ms for x in offers], [0, 200, 400, 600, 800])
        self.assertEqual([x.bucket for x in offers], ["long", "short", "short", "short", "long"])
        self.assertEqual(len(workload(5, 800)), 4)
