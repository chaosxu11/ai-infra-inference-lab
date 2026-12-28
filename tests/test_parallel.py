import unittest

from infra_lab.parallel import parallel_demo, ring_bytes, route, two_ranks


class ParallelTests(unittest.TestCase):
    def test_two_cpu_processes(self):
        d = parallel_demo(20)
        self.assertEqual([r["rank"] for r in d["ipc"]], [0, 1])
        self.assertEqual(d["ipc"][0]["column_gather"], d["ipc"][1]["row_reduce"])
        self.assertEqual(d["ipc"][1]["injected_before_ms"], 20)
        self.assertEqual(d["co_located"]["restored"], d["balanced"]["restored"])
        self.assertEqual(d["co_located"]["per_device"], [10, 2])
        self.assertEqual(d["balanced"]["per_device"], [7, 5])

    def test_bad_rank_or_expert(self):
        with self.assertRaises(ValueError):
            two_ranks(-1)
        with self.assertRaises(ValueError):
            route([3], [0, 1])
        self.assertEqual(route([], [0, 1])["restored"], [])

    def test_equal_shard_ring(self):
        self.assertEqual(ring_bytes(24 * 2**20, 4), 36 * 2**20)
        self.assertEqual(ring_bytes(32 * 2**20, 8), 56 * 2**20)
        self.assertEqual(ring_bytes(42, 1), 0)
        with self.assertRaises(ValueError):
            ring_bytes(9, 2)
