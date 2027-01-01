import unittest

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from impact_stats import bootstrap_map, holm, paired, resamples
from tune import augment
from tuned_model import EventCNN, Features


class ImpactTests(unittest.TestCase):
    def test_weighted_average_precision_with_ties(self):
        y = np.eye(3, dtype=bool).repeat(4, axis=0)
        weights = np.array([[1] * 12, [2, 0, 0, 2] * 3])
        scores = np.random.default_rng(42).integers(0, 3, size=y.shape)
        expected = [average_precision_score(y, scores, sample_weight=w) for w in weights]
        np.testing.assert_allclose(bootstrap_map(y, scores, weights), expected)

    def test_paired_statistics(self):
        y = np.eye(4, dtype=bool).repeat(8, axis=0)
        a = y.copy()
        b = y.copy()
        b[:, 0] = False
        groups = np.repeat(np.arange(4), 8)
        boot, swap = resamples(groups, 499)
        np.testing.assert_array_equal(boot[:, :8].sum(1), np.full(499, 8))
        change, low, high, p = paired(y, a, b, boot, swap)
        self.assertAlmostEqual(change, 1 - f1_score(y, b, average="macro"))
        self.assertAlmostEqual(low, .25)
        self.assertAlmostEqual(high, .25)
        self.assertLess(p, .05)
        self.assertEqual(paired(y, b, a, boot, swap)[0], -change)
        self.assertEqual(paired(y, a, a, boot, swap), (0., 0., 0., 1.))
        np.testing.assert_allclose(holm([.03, .01, .04, .8]), [.09, .04, .09, .8])

    def test_matched_variants(self):
        x = Features("both", 40)(torch.randn(2, 160000))
        self.assertEqual(x.shape, (2, 2, 496, 64))
        y = torch.zeros(2, 31, 10)
        before = x.clone()
        clean, events = augment(x, y, False, False)
        torch.testing.assert_close(clean, before)
        torch.testing.assert_close(events, y)
        for kwargs in (dict(windows=True), dict(pooling="linear"), dict(width=6)):
            net = EventCNN("both", kwargs.get("width", 16), .35,
                           pooling=kwargs.get("pooling", "smooth"), windows=kwargs.get("windows", False))
            logits, frames = net.logits(x)
            self.assertEqual(frames.shape, y.shape)
            self.assertTrue(torch.isfinite(logits).all())
            if "pooling" in kwargs:
                p = frames.sigmoid()
                torch.testing.assert_close(logits.sigmoid(), p.square().sum(1) / p.sum(1))
