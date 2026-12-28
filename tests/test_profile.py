import unittest

from infra_lab.profile import Span, analyze, profile_demo, roofline


class ProfilingTests(unittest.TestCase):
    def test_overlap_is_not_an_edge(self):
        s = [Span("A", "m", 0, 6), Span("B", "n", 4, 9)]
        d = analyze(s[::-1])
        self.assertEqual(
            (d["sum_us"], d["union_us"], d["excess_us"], d["longest_chain_us"]), (11, 9, 2, 6)
        )
        s.append(Span("C", "m", 10, 12, ("A", "B")))
        d = analyze(s)
        self.assertEqual(d["chain"], ["A", "C"])
        self.assertEqual((d["wall_us"], d["idle_us"], d["longest_chain_us"]), (12, 1, 8))

    def test_reject_missing_cycle_and_invalid_overlap(self):
        a = Span("x", "compute", 0, 3)
        for spans in (
            [],
            [a, a],
            [a, Span("y", "compute", 1, 3)],
            [a, Span("y", "copy", 2, 5, ("x",))],
            [Span("x", "cpu", 1, 2, ("x",))],
            [Span("x", "cpu", 1, 2, ("missing",))],
        ):
            with self.assertRaises(ValueError):
                analyze(spans)

    def test_real_forward_spans(self):
        d = profile_demo()["observed_cpu"]
        self.assertEqual(len(d["traceEvents"]), 7)
        self.assertAlmostEqual(d["forward_intervals"]["excess_us"], 0.0, places=6)
        self.assertGreaterEqual(d["outside_forward_us"], 0.0)

    def test_bound(self):
        a, b = [roofline(m, 4096, 4096) for m in (1, 128)]
        self.assertEqual(a["flops"], 33554432)
        self.assertEqual(b["min_bytes"], 34 * 2**20)
        self.assertAlmostEqual(b["flops_per_byte"], 120.47, places=2)
        self.assertEqual(b["ideal_lower_bound_us"], b["compute_us"])
        self.assertEqual(a["ideal_lower_bound_us"], a["memory_us"])
