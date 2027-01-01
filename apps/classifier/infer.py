"""Classify the first ten seconds of a 16 kHz mono WAV file."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Classifier, LogMel
from prepare import CLASSES, read_audio
from tuned_model import EventCNN, Features


class TunedPredictor(torch.nn.Module):
    def __init__(self, members):
        super().__init__()
        self.features = Features("both")
        self.models = torch.nn.ModuleList()
        self.modes = []
        for member in members:
            net = EventCNN(**member["config"]).to(memory_format=torch.channels_last)
            net.load_state_dict(member["state"])
            self.models.append(net)
            self.modes.append(member["config"]["mode"])

    def forward(self, audio):
        x = self.features(audio)
        views = {"log": x[:, :1], "pcen": x[:, 1:], "both": x}
        return torch.stack([net(views[m]) for net, m in zip(self.models, self.modes)]).mean(0)


def decide(scores, cutoffs, relative=0.):
    return scores >= np.maximum(cutoffs, relative * scores.max(axis=-1, keepdims=True))


def load_model(checkpoint):
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("Unexpected checkpoint class order")
    if "members" in checkpoint:
        return TunedPredictor(checkpoint["members"]).eval()
    model = Classifier().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["state"])
    return model.eval()


@torch.inference_mode()
def classify(path, checkpoint):
    x = torch.from_numpy(read_audio(path)).unsqueeze(0)
    if "members" not in checkpoint:
        x = LogMel()(x)
    scores = load_model(checkpoint)(x)[0].numpy()
    tags = decide(scores, checkpoint["thresholds"].numpy(), checkpoint.get("relative", 0.))
    return {"tags": [name for name, hit in zip(CLASSES, tags) if hit],
            "scores": dict(zip(CLASSES, scores.tolist()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    runs = Path(__file__).parent / "runs"
    candidates = (runs / "scale/promoted.pt", runs / "wide/best.pt", runs / "tuned/best.pt")
    default = next((p for p in candidates if p.is_file()), runs / "best.pt")
    parser.add_argument("--checkpoint", type=Path, default=default)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print(json.dumps(classify(args.wav, state), indent=2))
