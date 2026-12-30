"""Small, synthetic checks independent of any dataset or training code."""

from itertools import permutations, product
import unittest

import numpy as np

from rma import analyze, decompose, reassign


class RivalMarginTests(unittest.TestCase):
    def test_two_errors_one_hit(self):
        # Columns: true match, rival j, rival k.
        r = [0.0, 0.2, -0.3]
        e = [0.0, -0.3, 0.2]
        x = [0.0, 0.2, -0.3]
        d = analyze(r, e, 0)
        self.assertFalse(d["rgb_hit"][0])
        self.assertFalse(d["aux_hit"][0])
        self.assertTrue(d["joint_rescue"][0])
        self.assertTrue(d["reachable"][0])
        self.assertAlmostEqual(d["lower"][0], 0.4)
        self.assertAlmostEqual(d["upper"][0], 0.6)
        self.assertEqual(d["uniform_hit_probability"][0], 0.5)
        np.testing.assert_equal(reassign(e, x, 0), [x])
        h = decompose(r, e, x, 0)
        self.assertEqual(h["H_EE"][0], 1)
        self.assertEqual(h["H_EX"][0], 0)
        self.assertEqual(h["order_effect"][0], 1)
        self.assertEqual(h["value_effect"][0], 0)

    def test_reachability_exhaustive(self):
        # All pairs of integer margins on two rivals. Every possible cut
        # has denominator <=4. Grid denominator 24 includes the midpoints.
        rows = np.array(list(product(range(-2, 3), repeat=4)))
        rgb = np.column_stack((np.zeros(len(rows)), -rows[:, :2]))
        aux = np.column_stack((np.zeros(len(rows)), -rows[:, 2:]))
        d = analyze(rgb, aux, np.zeros(len(rows), dtype=int))
        valid = np.array([
            ((24 - i) * rows[:, :2] + i * rows[:, 2:] > 0).all(axis=1)
            for i in range(25)
        ])
        np.testing.assert_equal(d["include_zero"], valid[0])
        np.testing.assert_equal(d["include_one"], valid[-1])
        np.testing.assert_equal(d["reachable"], valid.any(axis=0))
        np.testing.assert_equal(d["strict_hit"], valid[12])
        np.testing.assert_equal(d["blocked"] | d["incompatible"], ~d["reachable"])
        self.assertFalse((d["blocked"] & d["incompatible"]).any())
        scaled = analyze(4 * rgb - 1, 0.25 * aux + 2, np.zeros(len(rows), dtype=int))
        np.testing.assert_equal(scaled["reachable"], d["reachable"])

    def test_ties_and_blockers(self):
        rgb = [[0, 1, -1], [0, 1, 0], [0, 1, -2], [2, 0, 1]]
        aux = [[0, -1, 1], [0, 0, 1], [0, 2, 0], [-3, 0, 1]]
        d = analyze(rgb, aux, [0, 0, 0, 0])
        self.assertTrue(d["fused_hit"][0])  # Equal scores, true column first.
        self.assertFalse(d["strict_hit"][0])
        np.testing.assert_equal(d["incompatible"], [True, False, False, False])
        np.testing.assert_equal(d["blocked"], [False, True, True, False])
        np.testing.assert_equal(d["shared_rival"], [False, False, True, False])
        self.assertTrue(d["harm"][3])
        self.assertTrue(d["include_zero"][3])
        self.assertFalse(d["include_one"][3])

    def test_uniform_count_and_extrema_by_enumeration(self):
        rng = np.random.default_rng(143)
        for n in range(1, 7):
            for _ in range(8):
                r, a = rng.integers(-4, 6, size=(2, n))
                assignments = np.array(list(permutations(a)))
                for w in (0, 0.25, 0.5, 0.75, 1):
                    d = analyze(np.r_[0, -r], np.r_[0, -a], 0, weight=w)
                    worst_rival = ((1 - w) * r + w * assignments).min(axis=1)
                    self.assertEqual(d["worst_margin"][0], worst_rival.min())
                    self.assertEqual(d["best_margin"][0], worst_rival.max())
                    self.assertAlmostEqual(d["uniform_hit_probability"][0],
                                           (worst_rival > 0).mean())

    def test_exchange_keeps_target_and_breaks_rival_ties_by_column(self):
        values = np.array([[4, 9, 3, 1], [1, 2, 3, 4]])
        order = [[1, 0, 0, 0], [2, 0, 0, 1]]
        expected = [[4, 9, 1, 3], [3, 1, 2, 4]]
        actual = reassign(values, order, [1, 3])
        np.testing.assert_equal(actual, expected)
        np.testing.assert_equal(reassign(values, values, [1, 3]), values)
        np.testing.assert_equal(values[0], [4, 9, 3, 1])

    def test_batch_accounting_and_symmetry(self):
        rng = np.random.default_rng(18)
        rgb, e, x = rng.normal(size=(3, 60, 9))
        y = rng.integers(0, 9, size=60)
        w = 0.375
        d = decompose(rgb, e, x, y, w)
        reverse = decompose(rgb, x, e, y, w)
        np.testing.assert_equal(d["gap"], d["order_effect"] + d["value_effect"])
        for key in ("gap", "order_effect", "value_effect"):
            np.testing.assert_equal(d[key], -reverse[key])
        a = analyze(rgb, e, y, w)
        np.testing.assert_equal(d["H_EE"], a["fused_hit"])
        np.testing.assert_equal(a["rescue"], a["joint_rescue"] | a["retained"])
        self.assertEqual(a["fused_hit"].sum(),
                         a["rgb_hit"].sum() + a["rescue"].sum() - a["harm"].sum())
        for cols, order, name in ((e, x, "H_EX"), (x, e, "H_XE")):
            reference = []
            for r, p, s, label in zip(rgb, cols, order, y):
                ranked = sorted((j for j in range(len(p)) if j != label), key=s.__getitem__)
                exchanged = p.copy()
                exchanged[ranked] = sorted(p[ranked])
                reference.append(np.argmax((1 - w) * r + w * exchanged) == label)
            np.testing.assert_equal(d[name], reference)

    def test_invalid_input(self):
        for args in (
            ([0], [0], 0), ([0, 1], [0, 1], -1), ([0, 1], [0, 1], 2),
            ([0, 1], [0, 1], 0.2), ([0, 1], [0, 1], 0, 1.1),
            ([0, 1], [0, 1], 0, np.nan), ([0, 1], [np.inf, 2], 1),
            ([[0, 1], [0, 1]], [0, 1], [1, 0]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                analyze(*args)


if __name__ == "__main__":
    unittest.main()
