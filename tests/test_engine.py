import random
import unittest
from unittest.mock import patch

from infra_lab.engine import Config, Decoder, Engine, replay


class EngineTests(unittest.TestCase):
    def test_w11_tradeoff(self):
        a, b = replay(6), replay(3)
        self.assertEqual([a["first_turn"]["B"], a["finish"]], [3, 4])
        self.assertEqual([b["first_turn"]["B"], b["finish"]], [1, 5])
        self.assertEqual(a["total_work"], b["total_work"])
        self.assertEqual(a["total_work"], 16)

    def test_static_and_continuous(self):
        for cont, expected in [(False, 6), (True, 2)]:
            e = Engine(Decoder(), Config(slots=2, continuous=cont))
            reqs = [e.submit(str(i), [2], n) for i, n in enumerate([5, 1, 2])]
            while e.live:
                e.step()
            self.assertEqual(reqs[-1].first_turn, expected)
            e.close()

    def test_reuse_reduces_work_not_output(self):
        def run(reuse):
            e = Engine(Decoder(), Config(block=2, chunk=8, reuse=reuse))
            parent = e.submit("a", [2, 5, 4, 4, 0], 5)
            e.step()
            child = e.submit("b", [2, 5, 4, 4, 8], 4)
            t = e.step()
            self.assertEqual(e.pool.refs[parent.cache.table[0]], 2 if reuse else 1)
            e.cancel(parent)
            while e.live:
                e.step()
            e.close()
            return t.used, child.tokens, child.reused

        a, b = run(True), run(False)
        self.assertEqual((a[0], b[0], a[2]), (2, 6, 4))
        self.assertEqual(a[1], b[1])

    def test_identical_prompt_must_compute_last_logit(self):
        e = Engine(Decoder(), Config(block=2))
        e.submit("long", [1, 2, 3, 4, 5], 3)
        e.step()
        same = e.submit("copy", [1, 2, 3, 4], 1)
        e.step()
        self.assertEqual(same.reused, 2)
        self.assertEqual(same.tokens, e.model.greedy(same.prompt, 1))
        e.close()

    def test_temporary_oom_fifo_oversize_and_overload(self):
        e = Engine(Decoder(), Config(slots=2, waiting=0, pages=1, block=4))
        self.assertEqual(e.submit("too_long", [3], 5).status, "oversize")
        a = e.submit("a", [1], 3)
        b = e.submit("b", [3], 1)
        self.assertEqual(e.submit("no_room", [3], 1).status, "overload")
        e.step()
        self.assertEqual(b.status, "queued")
        self.assertTrue(e.cancel(a))
        e.step()
        self.assertEqual(b.status, "ok")
        e.close()

    def test_cancel_id_reuse_and_shutdown(self):
        e = Engine(Decoder(), Config(slots=1))
        a = e.submit("a", [1], 4)
        with self.assertRaises(ValueError):
            e.submit("a", [1], 2)
        b = e.submit("b", [3], 1)
        e.step()
        self.assertTrue(e.cancel(b))
        self.assertTrue(e.cancel(a))
        c = e.submit("a", [1], 2)
        self.assertFalse(e.cancel(a))
        e.step()
        self.assertEqual(c.status, "running")
        e.close()
        e.close()
        self.assertEqual(c.status, "shutdown")
        with self.assertRaises(RuntimeError):
            e.step()

    def test_compute_error_isolated(self):
        model = Decoder()
        e = Engine(model)
        a, b = e.submit("a", [2], 2), e.submit("b", [1], 1)
        out = model.forward([1])
        with patch.object(model, "forward", side_effect=[FloatingPointError(), out]):
            e.step()
        self.assertEqual((a.status, b.status), ("failed", "ok"))
        e.close()

    def test_seeded_request_interleavings(self):
        rng = random.Random(72)
        model = Decoder()
        for case in range(36):
            cfg = Config(
                slots=rng.randint(1, 4),
                pages=rng.randint(2, 9),
                block=rng.randint(1, 4),
                chunk=rng.randint(1, 5),
                budget=rng.randint(1, 6),
                continuous=bool(case % 2),
            )
            e = Engine(model, cfg)
            records = []
            for turn in range(100):
                if turn < 5:
                    ids = [rng.randint(0, 4) for _ in range(rng.randint(1, 8))]
                    records.append(e.submit(str(turn), ids, rng.randint(1, 5)))
                if e.live and rng.random() < 0.25:
                    e.cancel(rng.choice(list(e.live.values())))
                if turn >= 5 and not e.live:
                    break
                t = e.step()
                self.assertTrue(0 <= t.used <= cfg.budget)
                self.assertLessEqual(t.pages + t.reserved, cfg.pages)
                self.assertEqual(len(set(k for k, _ in t.events)), len(t.events))
            self.assertFalse(e.live)
            for r in records:
                self.assertIn(r.status, ("ok", "oversize", "cancelled"))
                if r.status == "ok":
                    self.assertEqual(r.tokens, model.greedy(r.prompt, r.count))
            e.close()
