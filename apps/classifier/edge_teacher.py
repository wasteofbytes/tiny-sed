"""Generate offline soft targets using only Architecture 001 training audio."""

import torch

from infer import load_model
from prepare import DATA
from scale import CACHE, OUT


@torch.inference_mode()
def generate():
    data = torch.load(CACHE, weights_only=True, mmap=True)
    teacher = load_model(torch.load(OUT / "promoted.pt", weights_only=True))
    clips, frames = [], []
    for i, x in enumerate(data["x"].split(16)):
        views = {"both": x, "log": x[:, :1], "pcen": x[:, 1:]}
        outputs = [m.logits(views[mode]) for m, mode in zip(teacher.models, teacher.modes)]
        clips.append(torch.stack([c.sigmoid() for c, f in outputs]).mean(0))
        frames.append(torch.stack([f.sigmoid() for c, f in outputs]).mean(0))
        if i % 100 == 0:
            print(i * 16, flush=True)
    torch.save(
        dict(clip=torch.cat(clips), frame=torch.cat(frames), manifest=data["manifest"]),
        DATA / "edge_teacher.pt",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate()
