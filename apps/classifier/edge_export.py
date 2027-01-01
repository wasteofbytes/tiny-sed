"""Write an integer-only TFLite step with explicit left-context state."""

import argparse

import flatbuffers
import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from edge_features import FRONTS, OUT
from edge_net import pad_left, pad_right
from edge_quant import folded, weight_scale


def obj(cls, **fields):
    value = cls()
    for key, field in fields.items():
        assert hasattr(value, key), key
        setattr(value, key, field)
    return value


def build(ck, model, *, spatial_head=False):
    graph = obj(fb.SubGraphT, name="step", inputs=[], outputs=[], tensors=[], operators=[])
    net = obj(
        fb.ModelT,
        version=3,
        operatorCodes=[],
        buffers=[fb.BufferT()],
        subgraphs=[graph],
        description="MM band trigger | 100 ms"
        if spatial_head
        else "AudioSet DS-CNN | 1 s"
        if model.window_shape
        else "AudioSet causal CNN | 320 ms",
    )
    codes = {}

    def tensor(name, shape, step=None, zero=0, data=None, axis=0, integer=False):
        idx = 0
        if data is not None:
            idx = len(net.buffers)
            net.buffers.append(
                obj(fb.BufferT, data=np.ascontiguousarray(data).flatten().view("uint8"))
            )
        quant = None
        if step is not None:
            scale = np.atleast_1d(step).astype("float32")
            quant = obj(
                fb.QuantizationParametersT,
                scale=scale,
                zeroPoint=np.full(len(scale), zero, dtype="int64"),
                quantizedDimension=axis,
            )
        graph.tensors.append(
            obj(
                fb.TensorT,
                name=name,
                shape=list(shape),
                buffer=idx,
                quantization=quant,
                type=fb.TensorType.INT32 if integer else fb.TensorType.INT8,
            )
        )
        return len(graph.tensors) - 1

    def op(name, inp, out, options, version):
        code = getattr(fb.BuiltinOperator, name)
        if name not in codes:
            codes[name] = len(net.operatorCodes)
            net.operatorCodes.append(
                obj(fb.OperatorCodeT, builtinCode=code, deprecatedBuiltinCode=code, version=version)
            )
        kind = getattr(fb.BuiltinOptions, type(options).__name__[:-1])
        graph.operators.append(
            obj(
                fb.OperatorT,
                opcodeIndex=codes[name],
                inputs=inp,
                outputs=[out],
                builtinOptions=options,
                builtinOptionsType=kind,
            )
        )
        return out

    h, w = model.window_shape or (16, FRONTS[ck["front"]][-1])
    x = tensor("features", [1, h, w, model.layers[0].in_channels], model.steps[0])
    graph.inputs.append(x)
    zero = 0
    macs = 0
    for i, c in enumerate(model.layers):
        step, next_step = model.steps[i : i + 2]
        kt, kf = c.kernel_size
        st, sf = c.stride
        if kt > 1 and not model.window_shape:
            state = tensor(f"history_{i}", [1, kt - st, w, c.in_channels], step, zero)
            graph.inputs.append(state)
            h += kt - st
            cat = tensor(f"context_{i}", [1, h, w, c.in_channels], step, zero)
            x = op("CONCATENATION", [state, x], cat, obj(fb.ConcatenationOptionsT, axis=1), 2)
            graph.outputs.append(x)
            if pad_right(c):
                left = pad_left(c, w)
                pads = np.array([[0, 0], [0, 0], [left, pad_right(c)], [0, 0]], dtype="int32")
                pad = tensor(f"pads_{i}", pads.shape, data=pads, integer=True)
                w += pad_right(c) + left
                dst = tensor(f"pad_{i}", [1, h, w, c.in_channels], step, zero)
                x = op("PAD", [x, pad], dst, fb.PadOptionsT(), 2)
        depth = c.groups > 1
        ws = weight_scale(c.weight).detach().numpy()
        wt = (
            (c.weight.detach().numpy() / ws[:, None, None, None])
            .round()
            .clip(-127, 127)
            .astype("int8")
        )
        wt = wt.transpose(1, 2, 3, 0) if depth else wt.transpose(0, 2, 3, 1)
        weight = tensor(f"w_{i}", wt.shape, ws, data=wt, axis=3 if depth else 0)
        bias = (c.bias.detach().numpy() / (step * ws)).round().astype("int32")
        b = tensor(f"b_{i}", bias.shape, step * ws, data=bias, integer=True)
        head = i == len(model.layers) - 1
        if model.window_shape and head and not spatial_head:
            dst = tensor("global_mean", [1, 1, 1, c.in_channels], step, zero)
            opts = obj(
                fb.Pool2DOptionsT,
                filterHeight=h,
                filterWidth=w,
                strideH=1,
                strideW=1,
                padding=fb.Padding.VALID,
            )
            x = op("AVERAGE_POOL_2D", [x], dst, opts, 2)
            h, w = 1, 1
        if model.window_shape:
            h, w = (h + st - 1) // st, (w + sf - 1) // sf
        else:
            h, w = (h - kt) // st + 1, (w - kf) // sf + 1
        macs += h * w * wt.size
        zero = 0 if head else -128
        dst = tensor("logits" if head else f"out_{i}", [1, h, w, c.out_channels], next_step, zero)
        opts = obj(
            fb.DepthwiseConv2DOptionsT if depth else fb.Conv2DOptionsT,
            strideH=st,
            strideW=sf,
            padding=fb.Padding.SAME if model.window_shape else fb.Padding.VALID,
            fusedActivationFunction=fb.ActivationFunctionType.NONE
            if head
            else fb.ActivationFunctionType.RELU,
        )
        if depth:
            opts.depthMultiplier = 1
        x = op("DEPTHWISE_CONV_2D" if depth else "CONV_2D", [x, weight, b], dst, opts, 3)
        if i in model.pool_layers:
            h, w = h // 2, w // 2
            dst = tensor(f"pool_{i}", [1, h, w, c.out_channels], next_step, zero)
            opts = obj(
                fb.Pool2DOptionsT,
                filterHeight=2,
                filterWidth=2,
                strideH=2,
                strideW=2,
                padding=fb.Padding.VALID,
            )
            x = op("MAX_POOL_2D", [x], dst, opts, 2)
    graph.outputs.insert(0, x)
    buf = flatbuffers.Builder(100000)
    buf.Finish(net.Pack(buf), file_identifier=b"TFL3")
    return bytes(buf.Output()), macs


class Stream:
    def __init__(self, path, *, reference=False):
        self.vm = Interpreter(
            model_path=str(path),
            num_threads=1,
            experimental_op_resolver_type=OpResolverType.BUILTIN_REF
            if reference
            else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        self.vm.allocate_tensors()
        self.inputs = self.vm.get_input_details()
        self.outputs = self.vm.get_output_details()
        self.initial = [
            np.full(t["shape"], t["quantization"][1], dtype=np.int8) for t in self.inputs[1:]
        ]
        self.reset()

    def reset(self):
        for t, a in zip(self.inputs[1:], self.initial, strict=True):
            self.vm.set_tensor(t["index"], a)

    def step(self, block):
        self.vm.set_tensor(self.inputs[0]["index"], block)
        self.vm.invoke()
        for src, dst in zip(self.outputs[1:], self.inputs[1:], strict=True):
            self.vm.set_tensor(
                dst["index"], self.vm.get_tensor(src["index"])[:, -dst["shape"][1] :]
            )
        return self.vm.get_tensor(self.outputs[0]["index"])

    def run(self, frames, reset=True):
        if reset:
            self.reset()
        step = self.inputs[0]["quantization"][0]
        q = np.clip(np.round(frames / step), -127, 127).astype("int8")
        q = q.reshape(-1, 1, *self.inputs[0]["shape"][1:])
        out = np.stack([self.step(block) for block in q])
        return out.mean((1, 2, 3)) * self.outputs[0]["quantization"][0]


def export(name, qat=False):
    ck, model = folded(name, qat)
    buf, macs = build(ck, model)
    path = OUT / (name + ("_qat" if qat else "_ptq") + ".tflite")
    path.write_bytes(buf)
    stream = Stream(path)
    print(
        path.name,
        len(buf),
        "bytes",
        macs,
        "MACs/step",
        sum(a.size for a in stream.initial),
        "history bytes",
    )
    return ck, model, stream


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--qat", action="store_true")
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))
