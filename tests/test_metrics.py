import unittest

from infra_lab.metrics import Sample, rank, summary


class MetricTests(unittest.TestCase):
    def test_hand_calculated_pooled_itl_and_per_request_tpot(self):
        a = Sample("a", "s", 0, 1, (4, 5, 10), 11, "ok", True, 3)
        b = Sample("b", "s", 3, 4, (10,), 10, "ok", True, 1)
        self.assertEqual((a.ttft, a.itls, a.tpot), (3, [1, 5], 3))
        self.assertIsNone(b.tpot)
        m = summary([a, b], 100, ttft_ms=6, tpot_ms=3)
        self.assertEqual(m["goodput_rps"], 20)
        self.assertEqual(m["correct_tokens_per_s"], 40)
        self.assertEqual(m["itl_ms"]["p95"], 5)
        self.assertEqual(m["tpot_ms"]["p95"], 3)
        self.assertEqual(m["ttft_ms"]["n"], 2)

    def test_window_end_exclusive_and_failure_denominators(self):
        rows = [
            Sample("a", "s", 0, 0, (3,), 5, "ok", True, 1),
            Sample("b", "s", 0, 0, (2,), 10, "ok", True, 1),
            Sample("c", "s", 1, 2, (), 3, "overload", False, 1),
            Sample("d", "s", 1, 2, (3,), 4, "timeout", False, 2),
            Sample("e", "s", 2, 10, (11,), 12, "ok", True, 1),
            Sample("f", "s", 3, 5, (6,), 8, "ok", False, 1),
            Sample("g", "s", 10, 11, (), 11, "overload", False, 1),
        ]
        m = summary(rows, 10, ttft_ms=2)
        self.assertEqual((m["planned"], m["sent"], m["pending"]), (6, 5, 1))
        self.assertEqual(m["terminal"], dict(ok=1, overload=1, timeout=1, incorrect=1))
        self.assertEqual(m["goodput_rps"], 0)
        self.assertEqual(m["met_per_sent"], 0)
        self.assertEqual(m["ttft_ms"]["n"], 1)
        self.assertEqual(m["after_drain"]["ok"], 3)
        self.assertIsNone(m["tpot_ms"]["p95"])

    def test_nearest_rank_and_empty(self):
        self.assertEqual(rank(range(1, 21), 0.95), 19)
        self.assertEqual(rank([3, 1], 0.5), 1)
        self.assertIsNone(rank([], 0.95))
        self.assertIsNone(summary([], 1000)["met_per_sent"])
        with self.assertRaises(ValueError):
            summary([], 0)
        with self.assertRaises(ValueError):
            rank([1], 1.1)

    def test_bad_timestamps_and_duplicate(self):
        with self.assertRaises(ValueError):
            Sample("a", "s", 2, 3, (4, 2), 9, "ok", True, 2)
        with self.assertRaises(ValueError):
            Sample("b", "s", 2, 3, (), 9, "ok", True, 1)
        row = Sample("c", "s", 0, 0, (), 0, "timeout", False, 1)
        with self.assertRaises(ValueError):
            summary([row, row], 50)
