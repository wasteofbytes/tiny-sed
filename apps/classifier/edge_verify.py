"""Rebuild one deployment and score its complete PCM-to-tags C implementation."""

import argparse
import ctypes as ct
import json
import subprocess
from pathlib import Path
from time import process_time_ns

import numpy as np
import torch

from edge_eval import aggregate, alerts, event_metrics, events, save
from edge_export import Stream
from edge_features import DATA, OUT
from edge_header import deploy
from edge_runtime import check_step, library, run_c
from infer import decide
from prepare import CLASSES, candidates, read_audio
from wide import splits


def timings(lib, stream):
    zero = np.zeros(320, "int16")
    block = np.zeros(stream.inputs[0]["shape"], "int8")
    logits = np.zeros(10, "int8")

    def profile(fn, x, y, count):
        a, b = ct.c_void_p(x.ctypes.data), ct.c_void_p(y.ctypes.data)
        lib.audio_reset()
        fn(a, b)
        start = process_time_ns()
        for _ in range(count):
            fn(a, b)
        return (process_time_ns() - start) / count / 1000

    return dict(
        frontend_us_per_frame=profile(lib.audio_quantize, zero, block, 1000),
        network_us_per_step=profile(lib.audio_invoke, block, logits, 100),
    )


def verify(name, kind, build_dir=OUT):
    ck, meta = deploy(name, kind, build_dir)
    verify_model(ck, meta, build_dir, OUT)


def verify_model(ck, meta, build_dir, root):
    stem = meta["model"]
    subprocess.run(["sh", "mcu/build.sh", str(build_dir)], check=True)
    lib = library(build_dir)
    stream = Stream(root / f"{stem}.tflite")
    ref_vm = Stream(root / f"{stem}.tflite", reference=True)
    rule = json.loads((root / stem / "validation.json").read_text())["rule"]
    live = meta["live"]
    _, val, main, check = splits()
    diff = np.array([check_step(ck, stream, read_audio(DATA / r["path"]), lib) for r in val[:20]])
    ref_errors = [check_step(ck, ref_vm, read_audio(DATA / r["path"]), lib)[-1] for r in val[:20]]
    result = dict(
        model=stem,
        static_bytes=lib.audio_ram(),
        host_cpu=timings(lib, stream),
        frontend_mean_lsb=diff[:, 0].mean(),
        frontend_max_lsb=diff[:, 1].max(),
        cnn_mean_lsb=diff[:, 2].mean(),
        cnn_max_lsb=diff[:, 3].max(),
        reference_cnn_max_lsb=max(ref_errors),
    )
    folder = root / (stem + "_c")
    ref = candidates("eval")
    for split, rows in [("", main), ("check", check)]:
        path = folder / split
        trace, scores, masks = zip(
            *(run_c(lib, read_audio(DATA / r["path"])) for r in rows), strict=True
        )
        probs = np.stack(trace)
        assert probs.shape == (len(rows), 31, 10)
        np.testing.assert_allclose(scores, aggregate(probs), atol=2e-6)
        tags = decide(np.array(scores), rule["minimum"], rule["relative"])
        np.testing.assert_array_equal(masks, tags @ (1 << np.arange(10)))
        save(path, rows, probs, rule, live, events(rows, ref))
        reference = np.load(root / stem / split / "frames.npy")
        other = decide(aggregate(reference), rule["minimum"], rule["relative"])
        result[split or "benchmark"] = dict(
            mean_abs_prob_error=float(abs(probs - reference).mean()),
            changed_tag_bits=int((tags != other).sum()),
            changed_clips=int((tags != other).any(1).sum()),
        )
    # Replay every sample, preserving all state and the 320 ms clock at file boundaries.
    audio = [
        run_c(lib, read_audio(DATA / r["path"]), reset=(i == 0))[0] for i, r in enumerate(main)
    ]
    streamed = np.concatenate(audio)
    assert len(streamed) == 18750
    timeline = [
        (10 * i + a, 10 * i + b, c)
        for i, items in enumerate(events(main, ref))
        for a, b, c in items
    ]
    result["continuous"] = []
    for threshold in (live, 0.8, 0.9):
        result["continuous"].append(event_metrics([timeline], streamed[None], threshold))
    for source in ("continuous", "home"):
        bg = np.load(DATA / "esc50" / (source + ".npy"), mmap_mode="r")
        seconds = len(bg) / 16000
        probs = run_c(lib, bg)[0]
        assert len(probs) == int(seconds / 0.32)
        for operating_point in result["continuous"]:
            threshold = operating_point["threshold"]
            count = alerts(probs[None], threshold)[0].sum(0)
            operating_point["natural" if source == "continuous" else source] = dict(
                seconds=seconds,
                steps=len(probs),
                alerts=int(count.sum()),
                alerts_per_minute=count.sum() * 60 / seconds,
                active_fraction=(probs >= threshold).any(1).mean(),
                by_class=dict(zip(CLASSES, count.tolist(), strict=True)),
            )
    (folder / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--build-dir", type=Path, default=OUT)
    p.add_argument("kind", choices=("ptq", "qat"))
    torch.set_num_threads(1)
    verify(**vars(p.parse_args()))
