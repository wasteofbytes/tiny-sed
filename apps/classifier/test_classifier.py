import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from evaluate import metrics
from evaluate_tuned import select
from infer import decide, load_model
from model import Classifier, LogMel, loss
from prepare import CLASSES, load_manifest, read_audio, validate, verify_audio
from train import thresholds
from tune import augment, event_targets
from tuned_model import EventCNN, Features
from wide import crop, splits


class ClassifierTests(unittest.TestCase):
    def test_wide_data_keeps_both_holdouts(self):
        train, val, test, check = splits()
        base = load_manifest(True)
        self.assertEqual(train[:2000], [r for r in base if r["split"] == "train"])
        self.assertEqual(val, [r for r in base if r["split"] == "validation"])
        self.assertEqual(test[:300], [r for r in base if r["split"] == "test"])
        self.assertEqual(len(test), 600)
        self.assertEqual(len(check), 100)
        labels = Counter(c for r in train for c in r["labels"].split("|"))
        self.assertEqual(labels, {c: 381 for c in CLASSES})

    def test_crop_keeps_targets_in_sync(self):
        torch.manual_seed(42)
        events = torch.zeros(32, 31, 10)
        events[::2, 0, 0] = events[1::2, -1, 1] = 1
        x = torch.zeros(32, 2, 496, 64)
        x[:, 0, :, :10] = events.repeat_interleave(16, 1)
        inputs, labels = crop(x, events, torch.randperm(len(x)))
        self.assertEqual(inputs.shape, (32, 2, 128, 64))
        torch.testing.assert_close(inputs[:, 0, :, :10], labels.repeat_interleave(16, 1))
        self.assertTrue((labels.sum((1, 2)) == 0).any())
        self.assertTrue((labels.sum((0, 1))[:2] > 0).all())
        model = EventCNN("both", 32, .35, pooling="linear")
        clip, frame = model.logits(inputs)
        self.assertEqual(frame.shape, labels.shape)
        self.assertEqual(clip.shape, labels.amax(1).shape)

    def test_expanded_data_preserves_holdouts(self):
        baseline = load_manifest()
        expanded = load_manifest(True)
        self.assertEqual(expanded[:len(baseline)], baseline)
        labels = Counter(c for r in expanded if r["split"] == "train" for c in r["labels"].split("|"))
        self.assertEqual(labels, {c: 216 for c in CLASSES})

    def test_event_boundaries_and_time_shift(self):
        events = {"a": [(0., .323, "Cough"), (.323, .324, "Bark"), (9.99, 10., "Bark")]}
        y = event_targets([{"path": "a"}], events)
        self.assertEqual(y.sum(), 3)
        self.assertEqual(y[0, 0, CLASSES.index("Cough")], 1)
        self.assertEqual(y[0, 1, CLASSES.index("Bark")], 1)
        self.assertEqual(y[0, -1, CLASSES.index("Bark")], 1)
        x = y.sum(2).repeat_interleave(16, 1)[:, None, :, None].repeat(1, 1, 1, 64)
        shifted, labels = augment(x, y)
        torch.testing.assert_close(shifted[:, 0, ::16].amax(-1), labels.sum(2))

    def test_tuned_inference(self):
        audio = torch.stack([torch.zeros(160000), torch.randn(160000)])
        members, expected = [], []
        for mode in ("log", "pcen", "both"):
            config = dict(mode=mode, width=16, dropout=0.25)
            net = EventCNN(**config).eval()
            members.append(dict(config=config, state=net.state_dict()))
            x = Features(mode)(audio)
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(net.logits(x)[1].shape, (2, 31, 10))
            expected.append(net(x))
        combined = load_model(dict(members=members, classes=CLASSES))
        torch.testing.assert_close(combined(audio), torch.stack(expected).mean(0))
        np.testing.assert_array_equal(decide(np.array([[.09, .04], [.8, .5], [.35, .15]]), .1, .5),
                                      [[False, False], [True, True], [True, False]])

    def test_selection_rejects_weaker_average(self):
        labels = torch.eye(10)
        checkpoints = {
            "strong": dict(val_map=1., validation=labels * .4, config={}, state={}),
            "weak": dict(val_map=.1, validation=1 - labels, config={}, state={}),
        }
        pack, trials = select(checkpoints, labels.numpy())
        self.assertEqual(pack["names"], ["strong"])
        self.assertEqual(trials[0]["macro_f1"], 1.)
        self.assertEqual(trials[0]["exact_match"], 1.)

    def test_selection_can_mix_generations(self):
        labels = torch.eye(10)
        checkpoints = {}
        for i, name in enumerate(("new", "old")):
            scores = labels.clone()
            scores[i, i] = 0.
            checkpoints[name] = dict(val_map=.91, validation=scores, config={}, state={})
        pack, trials = select(checkpoints, labels.numpy(), ["old"])
        self.assertEqual(pack["names"], ["old", "new"])
        self.assertEqual(len(trials), 3)
        self.assertEqual(trials[-1]["val_map"], 1.)

    def test_quota_and_leakage(self):
        rows = load_manifest()
        labels = Counter(c for r in rows if r["split"] == "train" for c in r["labels"].split("|"))
        self.assertEqual(labels, {c: 108 for c in CLASSES})
        rows[-1]["path"] = rows[0]["path"].replace("/train/", "/eval/")
        with self.assertRaises(ValueError):
            validate(rows)

    def test_waveform_leakage_across_distinct_videos(self):
        with TemporaryDirectory() as tmp, patch("prepare.DATA", Path(tmp)):
            rows = [{"path": "first.wav"}, {"path": "second.wav"}]
            for row in rows:
                sf.write(Path(tmp) / row["path"], np.full(159992, 0.1), 16000)
            samples = read_audio(Path(tmp) / "first.wav")
            self.assertEqual(len(samples), 160000)
            self.assertFalse(samples[-8:].any())
            with self.assertRaisesRegex(ValueError, "Duplicate waveform"):
                verify_audio(rows)

    def test_features_network_and_pooling(self):
        torch.manual_seed(42)
        model = Classifier().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 16946)
        x = LogMel()(torch.randn(2, 160000))
        self.assertEqual(x.shape, (2, 9, 197, 40))
        scores = model(x)
        self.assertEqual(scores.shape, (2, 10))
        self.assertTrue(((0 <= scores) & (scores <= 1)).all())
        parts = torch.stack([model(window) for window in x.split(1, dim=1)], 1)
        torch.testing.assert_close(scores, (parts * parts).sum(1) / parts.sum(1))

    def test_unknown_labels(self):
        scores = torch.tensor([[0.3, 0.6, 0.8]], requires_grad=True)
        loss(scores, torch.tensor([[0., -1., 1.]])).backward()
        self.assertEqual(scores.grad[0, 1], 0)
        self.assertGreater(scores.grad[0, 0], 0)
        self.assertLess(scores.grad[0, 2], 0)
        self.assertEqual(loss(scores, torch.full_like(scores, -1)).item(), 0)

    def test_thresholds_and_exact_match(self):
        y = torch.eye(10)
        y[0, 1] = 1
        scores = y * 0.2 + 0.1
        cuts = thresholds(y, scores).numpy()
        scores[0, 1] = 0.1
        results = metrics(y.numpy(), scores.numpy(), cuts, np.arange(10) == 0)
        self.assertAlmostEqual(results["exact_match"], 0.9)
        self.assertAlmostEqual(results["overlap_exact_match"], 0)
        self.assertAlmostEqual(results["micro_f1"], 20 / 21)
        self.assertAlmostEqual(results["macro_f1"], (9 + 2 / 3) / 10)
