"""Audit DS-CNN exports and compare the C implementations to the Compact benchmark."""

import json

import torch

from ds_cnn import OUT as WINDOWS
from edge_eval import compare_metrics, resource, write_csv
from edge_features import OUT as STREAMS
from edge_quant import folded, load_student

MODELS = [
    ("Compact", STREAMS, "compact"),
    ("DS-CNN-S", WINDOWS, "ds64"),
    ("DS-CNN-M112", WINDOWS, "ds112"),
    ("Stream-32", STREAMS, "ds32"),
    ("Stream-64", STREAMS, "ds64"),
]


def read(path):
    return json.loads(path.read_text())


def compare():
    paths = [root / (stem + "_qat_c") for _, root, stem in MODELS]
    metrics = compare_metrics(paths[0], paths[1:])
    for (name, root, stem), folder, row in zip(MODELS, paths, metrics, strict=True):
        info = read(folder / "verification.json")
        arm = read(folder / "cortex-m4f.json")
        size = (root / f"{stem}_qat.tflite").stat().st_size
        assert size <= 102400 and arm["arm_flash_bytes"] <= 102400
        if root == STREAMS:
            ck, net = load_student(stem)
            parameters = sum(p.numel() for p in net.parameters())
            macs = resource(ck, folded(stem, True)[1])["macs_step"]
        else:
            meta = read(folder / "model.json")
            parameters = meta["parameters"]
            macs = meta["macs"]
        live = info["continuous"][0]
        row.update(
            name=name,
            parameters=parameters,
            tflite_bytes=size,
            flash_bytes=arm["arm_flash_bytes"],
            ram_bytes=arm["ram_bound_bytes"],
            macs_per_second=macs / 0.32,
            validation_qat=read(root / f"{stem}_qat" / "validation.json")["macro_f1"],
            live_threshold=live["threshold"],
            live_hits=live["detected"],
            live_recall=live["recall"],
            live_precision=live["precision"],
            live_f1=live["event_f1"],
            live_p95_seconds=live["p95_seconds"],
            natural_alerts_min=live["natural"]["alerts_per_minute"],
            home_alerts_min=live["home"]["alerts_per_minute"],
        )
        for kind in ("fp32", "ptq", "qat"):
            row[kind + "_macro_f1"] = read(root / f"{stem}_{kind}" / "metrics.json")["macro_f1"]
        print(name, size, round(row["macro_f1"] * 100, 2), round(row["check_macro"] * 100, 2))
    write_csv(WINDOWS / "comparison.csv", metrics)


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare()
