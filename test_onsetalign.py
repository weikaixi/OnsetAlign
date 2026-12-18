"""Synthetic tests without weights, recordings or network access."""

import unittest
import numpy as np
from onsetalign import prepare, pool
from replay import streams, allocate, metrics
from settings import SETTINGS
from signals import night
from targets import targets


class TestStudy(unittest.TestCase):
    def test_targets(self):
        y, n = targets([60, 70, 80, 90], [89, 120, 149, 150], [92, 131, 150, 152])
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(y[:, 0], [0, 1, 1, 1])
        np.testing.assert_array_equal(y[:, 9], [0, 2, 1, 0])
        np.testing.assert_allclose(metrics([1], [y[:, 0]], [n]), [0.5, 1, 0])

    def test_preprocessing(self):
        r = np.random.default_rng(16)
        for rate, oxy in [(200, 200), (128, 8), (256, 4)]:
            z = r.normal(0, 15, 150 * rate)
            t, x, b = night(
                None if rate == 256 else z, z, np.full(150 * oxy, 95.0), rate, oxy
            )
            self.assertEqual(x.shape, (4, 107))
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(b.shape, (4, 41))
            self.assertEqual(t[-1], 90)

    def test_allocation(self):
        rng = np.random.default_rng(57)
        n = np.array([862, 187, 530, 705])
        d = rng.uniform(size=sum(n))
        s = rng.beta(2, 6, size=sum(n))
        for m, cfg in SETTINGS.items():
            v = streams(m, s, n, d)
            a = allocate(v)
            offsets = n.cumsum() - n
            prepared = [
                prepare(s[i : i + k], d[i : i + k], cfg) for i, k in zip(offsets, n)
            ]
            b = sorted(
                offsets[i - 1] + (t - 60) // 10
                for i, t, _, _, _, alarm in pool(prepared, cfg)
                if alarm
            )
            self.assertTrue(b)
            np.testing.assert_array_equal(a, b, err_msg=m)
            for j, k in zip(offsets, n):
                self.assertTrue(np.all(np.diff(a[(a >= j) & (a < j + k)]) >= 3))


if __name__ == "__main__":
    unittest.main()
