"""Small synthetic checks, including the shipped Compact graph."""

import ctypes as ct
import importlib.util
import os
import shlex
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from edge_features import channels, mel
from edge_net import Student
from edge_train import aligned, orders, shift_targets
from prepare import CLASSES

HAS_LITERT = importlib.util.find_spec("ai_edge_litert") is not None


class EdgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)

    def test_features_use_only_samples_seen(self):
        wave = torch.randn(1, 320 * 48)
        prefix = channels(mel(wave[:, : 320 * 16], "64"))
        torch.testing.assert_close(prefix, channels(mel(wave, "64"))[:, :, :16])
        silence = channels(mel(wave * 0, "base"))
        self.assertTrue(silence.isfinite().all())

    def test_prefix_and_cadence(self):
        for config, bands in [
            ({}, 32),
            ({"width": 2}, 32),
            ({"hybrid": True}, 32),
            ({"compact": True}, 64),
            ({"slim": True}, 64),
            ({"dscnn": "base"}, 32),
            ({"dscnn": "64"}, 64),
        ]:
            model = Student(mode="both", **config).eval()
            x = torch.randn(2, 2, 64, bands)
            y = model(x)
            self.assertEqual(y.shape, (2, 4, 10))
            torch.testing.assert_close(model(x[:, :, :32]), y[:, :2])

    def test_targets_and_balancing(self):
        y = aligned([{"path": "x"}], {"x": [(0, 0.32, CLASSES[0]), (0.319, 0.321, CLASSES[1])]})
        self.assertEqual(y[0, :, 0].sum(), 1)
        self.assertEqual(y[0, :, 1].sum(), 2)
        shifted, _ = shift_targets(y, y, True)
        self.assertEqual(shifted[0, :4, 0].tolist(), [0, 1, 1, 0])
        primary = torch.arange(10).repeat_interleave(7)
        draws = orders(primary, 3, 3, 123)
        for indices in draws:
            self.assertEqual(primary[indices].bincount().tolist(), [3] * 10)
        self.assertEqual(len(torch.cat(draws).unique()), 70)

    def test_paper_window_alignment(self):
        from ds_cnn import mfcc, windows

        audio = torch.randn(1, 160000)
        frames = mfcc(audio)
        steps = windows(frames)
        self.assertEqual(steps.shape, (1, 31, 1, 49, 10))
        self.assertTrue((steps[0, 0, 0, :33] == 0).all())
        torch.testing.assert_close(steps[0, 0, 0, -16:], mfcc(audio[:, :5120])[0])
        # Drop the padded half-frame at the left of the isolated second.
        torch.testing.assert_close(steps[0, 3, 0], mfcc(audio[:, 14 * 320 : 64 * 320])[0, 1:])

    @unittest.skipUnless(HAS_LITERT, "install edge-requirements.txt")
    @torch.no_grad()
    def test_paper_layout_and_integer_export(self):
        from ds_cnn import WindowNet
        from edge_export import Stream, build
        from edge_quant import Folded

        for width, expected_macs in [(64, 2656640), (112, 4644640)]:
            net = WindowNet(width).eval()
            self.assertEqual([layer[0].groups for layer in net.layers], [1] + [width, 1] * 4)
            x = torch.randn(4, 1, 49, 10)
            self.assertEqual(net(x).shape, (4, 10))
            model = Folded(net)
            model(x, calibrate=True)
            blob, macs = build({}, model)
            self.assertEqual(macs, expected_macs)
            self.assertLessEqual(len(blob), 100 * 1024)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "model.tflite"
                path.write_bytes(blob)
                runtime = Stream(path)
                self.assertEqual(len(runtime.inputs), 1)
                self.assertTrue(
                    all(d["dtype"] in (np.int8, np.int32) for d in runtime.vm.get_tensor_details())
                )
                out = runtime.run(x.permute(0, 2, 3, 1).numpy())
                np.testing.assert_allclose(out, model(x).numpy(), atol=5 * model.steps[-1])

    @unittest.skipUnless(HAS_LITERT, "install edge-requirements.txt")
    def test_alert_is_matched_once_and_times_out(self):
        from edge_eval import event_metrics

        p = np.zeros((1, 12, 10))
        p[0, :2, 0] = 1
        p[0, 10:, 1] = 1
        result = event_metrics([[(0, 1, 0), (0.1, 2, 0), (0, 5, 1)]], p, 0.5)
        self.assertEqual((result["detected"], result["missed"], result["extra"]), (1, 2, 1))
        self.assertEqual(result["median_seconds"], 0.32)

    @unittest.skipUnless(HAS_LITERT, "install edge-requirements.txt")
    @torch.no_grad()
    def test_integer_export_and_stream_state(self):
        from edge_export import Stream, build
        from edge_quant import Folded

        for config, front in [
            ({}, "base"),
            ({"slim": True}, "64"),
            ({"compact": True}, "64"),
            ({"dscnn": "base"}, "base"),
            ({"dscnn": "64"}, "64"),
        ]:
            model = Folded(Student(mode="both", **config).eval())
            x = torch.randn(1, 2, 96, 32 if front == "base" else 64)
            model(x, calibrate=True)
            blob, macs = build({"front": front}, model)
            self.assertGreater(macs, 0)
            self.assertLessEqual(len(blob), 100 * 1024)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "network.tflite"
                path.write_bytes(blob)
                runtime = Stream(path)
                self.assertTrue(
                    all(d["dtype"] in (np.int8, np.int32) for d in runtime.vm.get_tensor_details())
                )
                a = x[0].permute(1, 2, 0).numpy()
                expected = runtime.run(a)
                actual = np.concatenate([runtime.run(a[:32]), runtime.run(a[32:], reset=False)])
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_allclose(expected, model(x)[0].numpy(), atol=5 * model.steps[-1])

    @unittest.skipUnless(HAS_LITERT, "install edge-requirements.txt")
    def test_shipped_c_matches_reference_kernels(self):
        from edge_export import Stream

        cc = shlex.split(os.environ.get("CC", "cc"))
        if not shutil.which(cc[0]):
            self.skipTest("C compiler unavailable")
        root = Path(__file__).parent / "mcu"
        graph = Stream(root / "compact" / "compact_qat.tflite", reference=True)
        rng = np.random.default_rng(42)
        with TemporaryDirectory() as folder:
            out = Path(folder) / "audio.so"
            subprocess.run(
                [
                    *cc,
                    "-std=c11",
                    "-O2",
                    "-Icompact",
                    "-DAUDIO_TEST",
                    "-fPIC",
                    "-shared",
                    "audio.c",
                    "-o",
                    str(out),
                ],
                cwd=root,
                check=True,
            )
            lib = ct.CDLL(str(out))
            lib.audio_invoke.argtypes = [ct.c_void_p, ct.c_void_p]
            lib.audio_reset()
            for _ in range(6):
                x = rng.integers(-127, 128, graph.inputs[0]["shape"], dtype=np.int8)
                logits = np.empty(10, dtype=np.int8)
                lib.audio_invoke(x.ctypes.data, logits.ctypes.data)
                np.testing.assert_array_equal(logits, graph.step(x).reshape(-1))


if __name__ == "__main__":
    unittest.main()
