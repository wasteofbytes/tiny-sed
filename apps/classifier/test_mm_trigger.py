import importlib.util
import itertools
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("ai_edge_litert"), "install edge-requirements.txt")
class TriggerTests(unittest.TestCase):
    def setUp(self):
        from mm_detect import Detector

        self.detector = Detector()

    def test_strict_cutoff_and_all_history_patterns(self):
        from mm_detect import features

        for n in range(2, 10):
            # One band for each of the 1,020 patterns in batches of seven.
            patterns = list(itertools.product([False, True], repeat=n))
            for i in range(0, len(patterns), 7):
                group = np.array(patterns[i : i + 7]).T
                power = np.ones((n + 1, 7))
                power[:-1, : group.shape[1]] = np.where(group, np.nextafter(1.0, 0.0), 1.0)
                power[-1] = 100
                y = self.detector.predict(features(power)[-1])
                expected = 100 / np.sort(power[:-1], axis=0)[n // 4] > 100
                np.testing.assert_array_equal(y, expected)

    def test_silence_release_and_reset(self):
        zero = np.zeros(7)
        loud = np.eye(7)[3]
        for _ in range(2):
            self.assertFalse(self.detector.push(zero)[1])
        hit, keep = self.detector.push(loud)
        np.testing.assert_array_equal(hit, loud)
        self.assertTrue(keep)
        self.assertEqual([self.detector.push(zero)[1] for _ in range(11)], [True] * 10 + [False])
        self.assertTrue(self.detector.push(loud)[1])
        self.detector.reset()
        self.assertFalse(self.detector.push(loud)[1])
        for bad in ([1] * 6, [-1] * 7, [np.nan] * 7):
            with self.assertRaises(ValueError):
                self.detector.push(bad)

    def test_causal_batch_and_stream(self):
        from mm_detect import features

        rng = np.random.default_rng(42)
        power = np.exp(rng.normal(size=(100, 7)) * 3)
        x = features(power)
        for i, p in enumerate(power):
            hit, _ = self.detector.push(p)
            expected = self.detector.predict(x[i]) if i >= 2 else np.zeros(7, bool)
            np.testing.assert_array_equal(hit, expected)
