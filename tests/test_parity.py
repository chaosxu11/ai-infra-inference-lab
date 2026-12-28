"""Cross-check W10–13 state transitions against the independent turn simulator."""

import random
import unittest

from infra_lab.engine import Engine, Config
from infra_lab.model import Decoder, Shape
from practice.reference import plan
from 起步实验 import runtime_lab as simulator


class SchedulerParityTests(unittest.TestCase):
    def test_budget_progress_first_token_and_release(self):
        # Align both semantics before comparing them. No live prefix reuse,
        # external overload, or requests that could never fit the whole pool.
        rng = random.Random(20261228)
        model = Decoder(Shape(layers=1, heads=2, kv_heads=1, dim=4))
        for case in range(250):
            with self.subTest(case=case):
                slots, budget, cap = rng.randint(1, 4), rng.randint(1, 9), rng.randint(1, 5)
                block, pages = rng.randint(1, 5), rng.randint(2, 10)
                cont = bool(case % 2)
                requests, cancels = [], []
                for i in range(rng.randint(1, 6)):
                    n = rng.randint(1, min(block * pages, 9))
                    m = rng.randint(1, min(6, block * pages - n + 1))
                    r = simulator.Request(str(i), rng.randint(1, 7), n, m)
                    requests.append(r)
                    if rng.random() < 0.33:
                        event = (r.arrival + rng.randint(0, 4), r.name)
                        cancels.extend([event, event])
                states, log = simulator.run(
                    requests,
                    budget=budget,
                    slots=slots,
                    cap=cap,
                    blocks=pages,
                    block_size=block,
                    continuous=cont,
                    cancellations=cancels,
                )
                cfg = Config(
                    pages, block, slots, budget, cap, waiting=12, reuse=False, continuous=cont
                )
                engine = Engine(model, cfg, planner=plan)
                handles = {}
                expected = {t: used for t, _, used, _ in log}
                try:
                    for turn in range(1, max(expected) + 1):
                        for q in requests:
                            if q.arrival == turn:
                                handles[q.name] = engine.submit(
                                    q.name, [int(q.name) + 1] * q.prompt, q.outputs
                                )
                        for t, k in cancels:
                            if t == turn:
                                engine.cancel(handles[k])
                        step = engine.step()
                        self.assertEqual(step.used, expected.get(turn, 0))
                    for name, old in states.items():
                        current = handles[name]
                        self.assertEqual(old.first, current.first_turn)
                        self.assertEqual(old.emitted, len(current.tokens))
                        if old.status == "完成":
                            self.assertEqual(current.status, "ok")
                            self.assertEqual(old.end, current.last_turn)
                        else:
                            self.assertEqual(old.status, "取消")
                            self.assertEqual(current.status, "cancelled")
                    self.assertFalse(engine.live)
                    engine.pool.audit(drained=True)
                finally:
                    engine.close()
