"""Non-target environmental clips for a separate continuous nuisance-alert check."""

import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from prepare import DATA, download

ROOT = DATA / "esc50"
BASE = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/"
)
SOUNDS = ("rain", "sea_waves", "wind", "water_drops", "crackling_fire")


def get_audio(name):
    path = ROOT / (name + ".esc")
    download(BASE + "audio/" + name, path, 600000)
    x, rate = sf.read(path, dtype="float32")
    assert x.shape == (220500,) and rate == 44100
    return resample_poly(x, 160, 441)


def prepare(sounds, filename):
    download(BASE + "meta/esc50.csv", ROOT / "meta.csv", 300000)
    with (ROOT / "meta.csv").open() as f:
        names = [r["filename"] for r in csv.DictReader(f) if r["category"] in sounds]
    assert len(names) == 200 and all("/" not in n and n.endswith(".wav") for n in names)
    with ThreadPoolExecutor(4) as pool:
        x = np.concatenate(list(pool.map(get_audio, names)))
    np.save(ROOT / filename, np.clip(x, -1, 1))


if __name__ == "__main__":
    prepare(SOUNDS, "continuous.npy")
    prepare(
        ("footsteps", "keyboard_typing", "door_wood_knock", "vacuum_cleaner", "pouring_water"),
        "home.npy",
    )
