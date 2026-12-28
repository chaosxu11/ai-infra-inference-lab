"""Independent invariants for the decoder, paged attention and storage."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from infra_lab.kv import PagePool, blocks_for
from infra_lab.model import Decoder, Shape, compare, dense_attention, online_attention, rope


class ModelTests(unittest.TestCase):
    def test_group_mapping_and_causal_mask_by_hand(self):
        q = np.zeros((2, 4, 2), np.float32)
        k = q[:, :2]
        v = np.array([[[1, 0], [7, 2]], [[5, 4], [9, -4]]], np.float32)
        expected = [[[1, 0], [1, 0], [7, 2], [7, 2]], [[3, 2], [3, 2], [8, -1], [8, -1]]]
        assert_allclose(dense_attention(q, k, v), expected)
        assert_allclose(online_attention(q[1:], [(k[:1], v[:1]), (k[1:], v[1:])], 1), expected[1:])

    def test_position_is_absolute_not_page_offset(self):
        x = np.array([[[1.0, 0.0, 0.0, 1.0]]], np.float32)
        assert_allclose(rope(x, 0), x)
        assert_allclose(
            rope(x, 3)[0, 0], [np.cos(3), np.sin(3), -np.sin(0.03), np.cos(0.03)], atol=1e-6
        )
        assert_allclose(rope(rope(x, 4), 3), rope(x, 7), atol=1e-6)

    def test_no_future_leakage(self):
        model = Decoder()
        a = model.forward([1, 5, 3, 7])
        b = model.forward([1, 5, 3, 9])
        assert_allclose(a[:3], b[:3], atol=1e-6)
        self.assertGreater(np.max(abs(a[-1] - b[-1])), 0.1)

    def test_differential_shape_chunk_and_seed(self):
        rng = np.random.default_rng(33)
        for heads, kv, dim in [(4, 1, 6), (4, 4, 8), (6, 2, 4)]:
            model = Decoder(Shape(heads=heads, kv_heads=kv, dim=dim), seed=kv)
            for n in [1, 4, 5, 13]:
                ids = rng.integers(0, 8, n)
                for chunk, block in [(1, 1), (1, 4), (3, 2), (5, 4), (17, 7)]:
                    with self.subTest(n=n, chunk=chunk, block=block, kv=kv):
                        result = compare(model, ids, chunk, block)
                        self.assertEqual(result["free_after"], blocks_for(n, block))
                        self.assertEqual(result["logical_bytes"], n * model.shape.bytes_per_token)

    def test_bad_inputs_leave_cache_intact(self):
        model = Decoder()
        pool = model.pool(2, 2)
        with pool.open(3) as cache:
            for bad in [[], [True], [-1], [64], [1.0], [1, 2, 3, 4]]:
                with self.assertRaises(ValueError):
                    model.forward(bad, cache)
            self.assertEqual((cache.length, pool.used), (0, 0))
            # Fault at the final projection must not advance any layer's KV.
            model.lm_head[0, 0] = np.nan
            with self.assertRaises(FloatingPointError):
                model.forward([1, 2, 3], cache)
            self.assertEqual(cache.length, 0)
        pool.audit(drained=True)
        with self.assertRaises(RuntimeError):
            model.forward([1], cache)

    def test_bad_dimensions(self):
        for kwargs in [dict(dim=7), dict(heads=3), dict(kv_heads=0), dict(layers=True)]:
            with self.assertRaises(ValueError):
                Shape(**kwargs)


class CacheTests(unittest.TestCase):
    def test_growth_credits_and_rejected_open(self):
        p = PagePool(3, 4, 1, 1, 2)
        with p.open(9) as s:
            self.assertEqual((p.used, p.reserved, p.available), (0, 3, 0))
            with self.assertRaises(MemoryError):
                p.open(1)
            s.append(np.zeros((1, 2, 5, 1, 2), np.float32))
            self.assertEqual((p.used, p.reserved, p.available), (2, 1, 0))
            p.audit()
        p.audit(drained=True)

    def test_copy_partial_share_full_then_diverge(self):
        model = Decoder()
        p = model.pool(5, 3)
        parent = p.open(9)
        model.forward([3, 2, 1, 4, 4], parent)
        child = p.open(9, parent, 5)
        self.assertEqual(child.table[0], parent.table[0])
        self.assertNotEqual(child.table[1], parent.table[1])
        self.assertEqual(p.refs[child.table[0]], 2)
        p.audit()
        model.forward([7, 9], parent)
        parent.close()
        self.assertEqual(p.refs[child.table[0]], 1)
        out = model.forward([5, 8, 1, 3], child)
        want = model.forward([3, 2, 1, 4, 4, 5, 8, 1, 3])[-4:]
        assert_allclose(out, want, atol=1e-5, rtol=1e-5)
        child.close()
        child.close()
        p.audit(drained=True)

    def test_bad_writes_and_stale_handle(self):
        p = PagePool(1, 2, 1, 1, 2)
        s = p.open(2)
        with self.assertRaises(ValueError):
            s.append(np.zeros((1, 2, 1, 1, 2), np.float64))
        with self.assertRaises(ValueError):
            p.open(1, s, 1)
        s.close()
        with p.open(2) as t:
            with self.assertRaises(RuntimeError):
                s.append(np.zeros((1, 2, 1, 1, 2), np.float32))
            with self.assertRaises(ValueError):
                p.open(1, s)
            t.append(np.ones((1, 2, 2, 1, 2), np.float32))
            view, _ = next(t.tiles(0))
            with self.assertRaises(ValueError):
                view[0] = 5
            assert_array_equal(view, np.ones((2, 1, 2)))
        p.audit(drained=True)

    def test_detect_corruption(self):
        p = PagePool(2, 2, 1, 1, 2)
        p.free.append(0)
        with self.assertRaises(RuntimeError):
            p.audit()

    def test_fragmentation_and_recycled_pages(self):
        model = Decoder()
        p = model.pool(6, 2)
        a, b = p.open(4), p.open(8)
        model.forward([2, 4], b)
        model.forward([2, 9], a)
        model.forward([3, 8], b)
        a.close()
        actual = model.forward([4, 6, 1], b)
        self.assertEqual(b.table, [0, 2, 1, 3])
        assert_allclose(actual, model.forward([2, 4, 3, 8, 4, 6, 1])[-3:], atol=1e-5)
        b.close()
        p.audit(drained=True)
