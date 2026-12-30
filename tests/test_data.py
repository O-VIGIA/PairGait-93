"""Data-free protocol checks."""
import unittest
import numpy as np

from pairgait.data import signal, batch, evaluation_plans, score_windows, train_stats
from export_opengait import frame_array


class ClipTests(unittest.TestCase):
    def test_rebin_and_validity(self):
        v = np.zeros((24, 128, 128, 2), dtype='u1')
        v[:3] = 250
        v[-3:] = 250
        v[3:6, :2, :2, 0] = 2
        v[6:9, :2, :2, 1] = 4
        z = dict(voxel=v, rgb_valid=np.array([True]*4),
                 event_roi_valid=np.array([True, True, False, True]),
                 simulated=np.zeros((3, 2, 64, 64), np.uint16))
        e, m = signal(z, 'E')
        np.testing.assert_array_equal(m, [True, False, False])
        np.testing.assert_allclose(e[0, :, 0, 0], np.log1p([1, 2]), atol=.001)
        self.assertEqual(np.count_nonzero(e), 2)
        self.assertTrue(signal(z, 'V')[1].all())
        self.assertFalse(frame_array(v)[..., 1].any())
        np.testing.assert_array_equal(frame_array(v)[..., ::2], v)

    def test_signed_differences(self):
        z = dict(rgb=np.zeros((3, 128, 128, 3), dtype='u1'),
                 rgb_valid=np.array([True, True, False]))
        z['rgb'][1] = 255
        x, m = signal(z, "D")
        np.testing.assert_array_equal(m, [True, False])
        np.testing.assert_array_equal(x[:, :, 0, 0], np.eye(2))

    def test_valid_pixels_only(self):
        x = np.zeros((30, 3, 64, 64), dtype=np.uint8)
        x[0] = 255
        m = np.arange(30) > 0
        rows = [(x, m)] * 184
        stats = train_stats(rows)
        self.assertEqual(stats['mean'], [0., 0., 0.])
        self.assertEqual(stats['pixels'], 184 * 29 * 4096)
        values, valid = batch(rows, [(0, 0)], stats)
        self.assertFalse(values.any())
        self.assertFalse(valid[0, 0])

    def test_queries_in_direction_blocks(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(3, 560, 9))
        s = score_windows(x)
        for i, (q, g) in enumerate(((2, 2), (1, 0), (0, 1))):
            a, b = x[q, 8*42+3], x[g, 8*17]
            self.assertAlmostEqual(s[i, 2*70+42, 17],
                                   a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        for n, dtype in [(73, np.uint8), (72, np.float32)]:
            plans = list(evaluation_plans([(np.empty(n, dtype), None)] * 560))
            self.assertEqual([p[21] for p in plans], [(21, 0), (21, 43), (21, 21)])
