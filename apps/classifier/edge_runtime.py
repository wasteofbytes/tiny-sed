"""Host harness for the portable MCU implementation."""

import ctypes as ct

import numpy as np
import torch

from edge_features import OUT, channels, mel
from edge_net import select_view


class Result(ct.Structure):
    _fields_ = [
        ("live", ct.c_uint16),
        ("tags", ct.c_uint16),
        ("current", ct.c_float * 10),
        ("pooled", ct.c_float * 10),
    ]


def pcm(x):
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").reshape(-1, 320)


def library(directory=OUT):
    lib = ct.CDLL(str(directory / "audio.so"))
    lib.audio_push.argtypes = [ct.c_void_p, ct.POINTER(Result)]
    lib.audio_quantize.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.audio_invoke.argtypes = [ct.c_void_p, ct.c_void_p]
    return lib


def run_c(lib, waveform, reset=True):
    if reset:
        lib.audio_reset()
    res = Result()
    trace = []
    for frame in pcm(waveform):
        if lib.audio_push(frame.ctypes.data, ct.byref(res)):
            trace.append(res.current[:])
    return np.array(trace), np.array(res.pooled[:]), res.tags


def normalized(audio, ck):
    mean, std = ck["stats"]
    x = channels(mel(torch.from_numpy(audio), ck["front"])[:, :496])
    return select_view(((x - mean) / std).clamp(-5, 5), ck["config"]["mode"])


def check_step(ck, stream, audio, lib=None):
    if lib is None:
        lib = library()
    lib.audio_reset()
    block_shape = tuple(stream.inputs[0]["shape"])
    if block_shape[1] == 49:
        from ds_cnn import mfcc

        x = (
            ((mfcc(torch.from_numpy(audio[None])) - ck["mean"]) / ck["std"])
            .clamp(-5, 5)[0, :496]
            .numpy()
        )
    else:
        x = normalized(audio[None], ck)[0].permute(1, 2, 0).numpy()
    cq = np.empty(x.shape, np.int8)
    for frame, row in zip(pcm(audio)[: len(cq)], cq, strict=True):
        lib.audio_quantize(frame.ctypes.data, row.ctypes.data)
    expected = np.rint(x / stream.inputs[0]["quantization"][0]).clip(-127, 127).astype(np.int8)
    qerr = abs(expected.astype(float) - cq)
    stream.reset()
    lib.audio_reset()
    diff = []
    if block_shape[1] == 49:
        from ds_cnn import windows

        cq = windows(torch.from_numpy(cq[None])).contiguous().numpy()
    for block in cq.reshape(-1, *block_shape):
        buf = np.zeros(10, np.int8)
        lib.audio_invoke(block.ctypes.data, buf.ctypes.data)
        diff.append(abs(stream.step(block).flatten().astype(float) - buf))
    return qerr.mean(), qerr.max(), np.mean(diff), np.max(diff)
