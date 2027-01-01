"""Run the learned MM trigger on PCM16 mono WAVs. Only NumPy and LiteRT are required."""

import argparse
import csv
import sys
import wave
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
MODEL = HERE / "mcu/mm100/mm100.tflite"
SPECIAL = "074000.000000000-d9ed4dc3a4f42e98.wav"
BINS = [6, 11, 22, 43, 86, 171, 342]
HANN = np.hanning(1025)[:-1]
# Upper edges of quarter-dB bins. Search preserves exact ties at the edges.
EDGES = 10.0 ** (np.arange(-127, 127) / 40)


def features(power, limit=9):
    """Build [block, lag, band, feature] INT8 inputs, oldest lag first."""
    p = np.asarray(power, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 7 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite nonnegative powers in seven bands")
    prior = np.lib.stride_tricks.sliding_window_view(
        np.pad(p, ((9, 0), (0, 0))), 10, axis=0
    ).transpose(0, 2, 1)[:, :-1]
    return encode(p[:, None], prior, np.minimum(np.arange(len(p)), limit))


def encode(current, prior, n):
    valid = np.arange(9)[None, :, None] >= 9 - n[:, None, None]
    ratio = np.divide(current, prior, out=np.ones_like(prior), where=prior > 0)
    ratio[(prior == 0) & (current > 0)] = np.inf
    q = np.searchsorted(EDGES, ratio) - 127
    x = np.empty((*prior.shape, 2), np.int8)
    x[..., 0] = np.where(valid, q, 0)
    x[..., 1] = valid * 40
    return x


def band_power(block, offset):
    """Use only the 1024-sample Hann frames fully inside this 100 ms block."""
    frames = np.lib.stride_tricks.sliding_window_view(block, 1024)[offset::512]
    x = (frames - frames.mean(1, keepdims=True)) * HANN / 32768
    power = np.abs(np.fft.rfft(x, axis=1)[:, :512]) ** 2 * (16 / (3 * 1024**2))
    return np.add.reduceat(power, BINS, axis=1).mean(0)


def wav_blocks(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            24000,
            1,
            2,
        ):
            raise ValueError("Expected 24 kHz mono PCM16")
        count = wav.getnframes() // 2400
        if not count:
            raise ValueError("WAV contains no full 100 ms block")
        # Match the viewer's original final-minute alignment for this recording only.
        start = wav.getnframes() % 2400 if Path(path).name == SPECIAL else 0
        offset = ((count - 600) * 2400) % 512 if Path(path).name == SPECIAL else 0
        wav.setpos(start)
        for i in range(count):
            block = np.frombuffer(wav.readframes(2400), dtype="<i2")
            if len(block) != 2400:
                raise ValueError("Truncated WAV")
            yield start / 24000 + i / 10, band_power(block, (offset - 2400 * i) % 512)


class Detector:
    def __init__(self, path=MODEL):
        self.vm = Interpreter(model_path=str(path), num_threads=1)
        self.vm.allocate_tensors()
        (inp,) = self.vm.get_input_details()
        (out,) = self.vm.get_output_details()
        if (
            tuple(inp["shape"]) != (1, 9, 7, 2)
            or tuple(out["shape"]) != (1, 1, 7, 1)
            or inp["dtype"] != np.int8
            or out["dtype"] != np.int8
            or not np.isclose(inp["quantization"][0], 1 / 40)
            or inp["quantization"][1]
            or out["quantization"][1]
        ):
            raise ValueError("Incompatible MM trigger model")
        self.input, self.output = inp["index"], out["index"]
        self.reset()

    def reset(self):
        self.history = np.zeros((1, 9, 7))
        self.n = 0
        self.remaining = 0

    def predict(self, x):
        self.vm.set_tensor(self.input, x[None])
        self.vm.invoke()
        return self.vm.get_tensor(self.output).reshape(7) > 0

    def push(self, power):
        """One vector of seven band powers in, seven hits and a save flag out."""
        p = np.asarray(power, dtype=np.float64)
        if p.shape != (7,) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Expected seven finite nonnegative band powers")
        x = encode(p, self.history, np.array([self.n]))[0]
        hits = self.predict(x) if self.n >= 2 else np.zeros(7, bool)
        self.history[0, :-1] = self.history[0, 1:]
        self.history[0, -1] = p
        self.n = min(9, self.n + 1)
        self.remaining = 11 if hits.any() else max(self.remaining - 1, 0)
        return hits, self.remaining > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", default=MODEL, type=Path)
    args = parser.parse_args()
    model = Detector(args.model)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["start_s", "decision_s", "state", *[f"band_{i + 1}" for i in range(7)]])
    for start, power in wav_blocks(args.wav):
        bands, keep = model.push(power)
        state = "hit" if bands.any() else "release" if keep else "off"
        out.writerow([f"{start:.3f}", f"{start + 0.1:.3f}", state, *bands.astype(int)])
