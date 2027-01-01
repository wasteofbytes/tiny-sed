"""Fold BN and simulate the INT8 kernels used by the streaming export."""

import argparse

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

from edge_features import DATA, OUT
from edge_net import Student, pad_left, pad_right, same, select_view
from edge_train import distill, orders, predict, shift_targets


def load_student(name):
    ck = torch.load(OUT / f"{name}.pt", weights_only=True)
    net = Student(**ck["config"]).eval()
    net.load_state_dict(ck["state"])
    return ck, net


def weight_scale(w):
    return w.detach().flatten(1).abs().amax(1).clamp_min(1e-6) / 127


def fake(x, step, zero=0):
    q = (x.detach() / step).round().clamp(-128 - zero, 127 - zero) * step
    return (q - x.detach()) + x


class Folded(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.pool_layers = net.pool_layers
        self.window_shape = getattr(net, "window_shape", None)
        self.layers = nn.ModuleList(
            [nn.utils.fuse_conv_bn_eval(l[0], l[1]) for l in net.layers] + [net.head]
        )
        self.steps = [5 / 127] + [0.0] * len(self.layers)

    def forward(self, x, calibrate=False):
        x = fake(x, self.steps[0])
        for i, c in enumerate(self.layers):
            w, b = c.weight, c.bias
            head = i == len(self.layers) - 1
            if self.window_shape:
                if head:
                    x = x.mean((2, 3), keepdim=True)
                    if not calibrate:
                        x = fake(x, self.steps[i], -128)
                else:
                    x = same(x, c)
            elif c.kernel_size[0] > 1:
                freq = pad_right(c)
                x = F.pad(x, (pad_left(c, x.size(3)), freq, c.kernel_size[0] - c.stride[0], 0))
            if not calibrate:
                ws = weight_scale(w)
                w = fake(w, ws[:, None, None, None])
                bs = self.steps[i] * ws
                b = b + ((b.detach() / bs).round() * bs - b.detach())
            x = F.conv2d(x, w, b, c.stride, groups=c.groups)
            if not head:
                x = x.relu()
            if i in self.pool_layers:
                x = F.max_pool2d(x, 2)
            if calibrate:
                self.steps[i + 1] = max(
                    self.steps[i + 1], float(x.abs().max()) / (127 if head else 255), 1e-6
                )
            else:
                x = fake(x, self.steps[i + 1], 0 if head else -128)
        return x.flatten(1) if self.window_shape else x.mean(-1).transpose(1, 2)


def folded(name, qat=False):
    ck, model = load_student(name)
    net = Folded(model)
    if qat:
        state = torch.load(OUT / f"{name}_qat.pt", weights_only=True)
        net.load_state_dict(state["state"])
        net.steps = state["steps"]
    else:
        features, _ = torch.load(DATA / f"edge_{ck['front']}.pt", mmap=True, weights_only=True)
        _y, primary, _, _ = torch.load(DATA / "edge_labels.pt", weights_only=True)
        ids = orders(primary, 1, 32, 137)[0]
        with torch.no_grad():
            for ix in ids.split(16):
                net(select_view(features[ix].float(), ck["config"]["mode"]), calibrate=True)
    return ck, net.eval()


def train_qat(name):
    torch.manual_seed(42)
    ck, net = folded(name)
    net.to(memory_format=torch.channels_last)
    x, _ = torch.load(DATA / f"edge_{ck['front']}.pt", mmap=True, weights_only=True)
    x = select_view(x, ck["config"]["mode"])
    y, primary, vy, manifest = torch.load(DATA / "edge_labels.pt", weights_only=True)
    teacher = torch.load(DATA / "edge_teacher.pt", weights_only=True)
    assert teacher["manifest"] == manifest
    y, tf = shift_targets(y, teacher["frame"], ck["config"].get("slim", False))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
    best = -1
    for epoch, indices in enumerate(orders(primary, 4, 150, 71), 1):
        net.train()
        for ids in indices.split(32):
            opt.zero_grad()
            logits = net(x[ids].float().contiguous(memory_format=torch.channels_last))
            loss = distill(
                logits,
                y[ids],
                teacher["clip"][ids],
                tf[ids],
                ck["options"]["weight"],
                ck["options"]["temp"],
            )
            loss.backward()
            opt.step()
        scores = predict(net, x[len(y) :])
        ap = float(average_precision_score(vy, scores))
        print(name, epoch, ap, flush=True)
        if ap > best:
            best = ap
            torch.save(
                dict(state=net.state_dict(), steps=net.steps, epoch=epoch, val_map=ap),
                OUT / f"{name}_qat.pt",
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    train_qat(parser.parse_args().name)
