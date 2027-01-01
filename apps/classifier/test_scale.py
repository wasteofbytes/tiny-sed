import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from evaluate_scale import qualifies
from prepare import CLASSES
from scale import MANIFEST, assign, balanced_orders
from train import targets
from wide import fetch_batches, splits


class ScaleTests(unittest.TestCase):
    def test_expanded_manifest_preserves_all_holdouts(self):
        original, val, test, check = splits()
        with MANIFEST.open() as f:
            train = list(csv.DictReader(f))
        self.assertEqual(len(train), 11071)
        self.assertEqual([r["path"] for r in train[:len(original)]], [r["path"] for r in original])
        videos = {Path(r["path"]).stem[:11] for r in train + val + test + check}
        self.assertEqual(len(videos), len(train) + 900)
        primary = assign(targets(train))
        self.assertEqual([CLASSES[i] for i in primary.tolist()], [r["primary"] for r in train])
        for seed in (42, 43):
            orders = balanced_orders(primary, 18, seed)
            self.assertEqual(orders.shape, (18, 4260))
            self.assertEqual(len(orders[:11].unique()), len(train))

    def test_batch_retries_and_stops_on_persistent_failure(self):
        with patch("wide.time.sleep") as wait, patch("wide.fetch") as fetch, patch("builtins.print"):
            fetch.side_effect = ["offline", None]
            fetch_batches([{"path": "clip"}])
            wait.assert_called_once_with(20)
            fetch.side_effect = None
            fetch.return_value = "offline"
            with self.assertRaisesRegex(RuntimeError, "resume"):
                fetch_batches([{"path": "clip"}])

    def test_equal_sampling_with_full_coverage(self):
        y = torch.eye(len(CLASSES)).repeat(2, 1)
        y = torch.cat((y, y[:1].repeat(5, 1)))
        y[1, 0] = 1
        primary = assign(y)
        self.assertEqual(primary[1], 1)
        self.assertEqual(y[1].sum(), 2)
        orders = balanced_orders(primary, 4, 42)
        torch.testing.assert_close(orders, balanced_orders(primary, 4, 42))
        self.assertFalse(torch.equal(orders, balanced_orders(primary, 4, 43)))
        for ids in orders:
            self.assertEqual(len(ids.unique()), len(ids))
            self.assertEqual(primary[ids].bincount().tolist(), [2] * len(CLASSES))
        self.assertEqual(len(orders.unique()), len(y))
        with self.assertRaises(ValueError):
            balanced_orders(primary, 3, 42)

    def test_promotion_requires_all_three_conditions(self):
        prior = dict(macro_f1=.6, exact_match=.4)
        main = dict(macro_f1=.61, exact_match=.4, previous=prior)
        check = dict(macro_f1=.6, previous=prior)
        self.assertTrue(qualifies(main, check))
        self.assertFalse(qualifies(dict(main, macro_f1=.6), check))
        self.assertFalse(qualifies(dict(main, exact_match=.39), check))
        self.assertFalse(qualifies(main, dict(check, macro_f1=.59)))
