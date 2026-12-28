from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from infra_lab.device import fixture, verify, torch_probe
from infra_lab.operators import (
    decode_bench,
    int8_roundtrip,
    make_input,
    numerics,
    softmax64,
    split_rows,
    tiled_softmax,
    topk,
    vectorized,
)


class OperatorTests(unittest.TestCase):
    def test_tails_extreme_and_strided(self):
        for n in [1, 2, 63, 127, 128, 129, 1024, 1025]:
            for tile in [1, 7, 128, 2048]:
                x = make_input(6, n)[:, ::-1]
                ref = softmax64(x)
                for y in (tiled_softmax(x, tile), vectorized(x)):
                    np.testing.assert_allclose(y, ref, atol=2e-6, rtol=2e-5)
                    np.testing.assert_allclose(y.sum(axis=1), 1, atol=2e-6)
                    self.assertTrue(np.isfinite(y).all())

    def test_independent_local_normalization_is_wrong(self):
        x = np.array([[0, 0, 10]], dtype=np.float32)
        wrong = np.column_stack([softmax64(x[:, :2]), softmax64(x[:, 2:])])
        self.assertAlmostEqual(float(wrong.sum()), 2.0)
        self.assertGreater(float(abs(wrong - softmax64(x)).max()), 0.49)

    def test_split_rows_covers_exactly_once(self):
        for rows in [1, 2, 17, 33]:
            for cores in [1, 8, 20]:
                ranges = split_rows(rows, cores)
                self.assertEqual([j for a, b in ranges for j in range(a, b)], list(range(rows)))
                work = [b - a for a, b in ranges]
                self.assertLessEqual(max(work) - min(work), 1)

    def test_int8_zero_outliers_rounding(self):
        w = np.array([[0, -127], [0, 2.5], [0, 3.5]], np.float32)
        q, scale, _ = int8_roundtrip(w, True)
        np.testing.assert_array_equal(q, [[0, -127], [0, 2], [0, 4]])
        np.testing.assert_equal(scale, [[1, 1]])
        self.assertEqual(q.dtype, np.int8)
        stats = numerics()
        self.assertLess(stats["absolute_error_by_step"]["1e-05"], 1e-6)
        self.assertLess(stats["int8"]["channel"]["logit_mae"], stats["int8"]["tensor"]["logit_mae"])

    def test_topk_ties(self):
        self.assertEqual(topk([9, 8, 9, 7], 3), [0, 2, 1])
        with self.assertRaises(ValueError):
            topk([1], 2)
        with self.assertRaises(ValueError):
            topk([np.nan], 1)

    def test_cpu_file_roundtrip_and_bad_tail(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "样例"
            fixture(root)
            with self.assertRaises(FileExistsError):
                fixture(root)
            x = make_input(17, 1025)
            for op, y in (("rowmax", x.max(1)), ("softmax", tiled_softmax(x, 128))):
                path = root / (op + ".bin")
                path.write_bytes(y.astype("<f4").tobytes())
                self.assertTrue(verify(root, op)["verified"])
                y[0] = 0.0
                path.write_bytes(y.astype("<f4").tobytes())
                with self.assertRaises(AssertionError):
                    verify(root, op)
                path.write_bytes(b"")
                with self.assertRaises(ValueError):
                    verify(root, op)

    def test_no_hidden_device_fallback(self):
        with self.assertRaises(ValueError):
            torch_probe("cpu")

    def test_decode_benchmark_checks_values(self):
        a, b = decode_bench(lengths=(3, 5), outputs=3, block=2, repeats=2)
        for row in (a, b):
            self.assertEqual(len(row["samples"]["A"]), 2)
            self.assertLess(row["max_abs"], 1e-5)
