"""Build and download a fixed AudioSet Strong split. No audio is stored in git."""
import argparse
import csv
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = ROOT / "manifest.csv"
REVISION = "0370c030af9b9400b6d13da0bd85d8ad197f0203"
BASE = f"https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10/resolve/{REVISION}/"
GOOGLE = "https://storage.googleapis.com/us_audioset/youtube_corpus/strong/"
TARGETS = {
    "/m/07pp_mv": "Alarm", "/m/05tny_": "Bark", "/m/01b_21": "Cough",
    "/m/014zdl": "Explosion", "/m/032s66": "Gunshot", "/m/01j3sz": "Laughter",
    "/m/03qc9zr": "Screaming", "/m/0912c9": "Vehicle horn",
    "/m/02rtxlg": "Whispering", "/m/01w250": "Whistling",
}
CLASSES = tuple(TARGETS.values())
MUSIC = {"/m/04rlf", "/m/015lz1", "/m/02fxyj", "/m/0l14jd",
         "/t/dd00003", "/t/dd00004", "/t/dd00005", "/t/dd00006"}
QUOTAS = {"train": 100, "validation": 20, "test": 30}


def download(url, dest, limit):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as r:
                body = r.read(limit + 1)
            if not 0 < len(body) <= limit:
                raise ValueError(f"Unexpected size for {dest}")
            if dest.suffix == ".wav":
                read_audio(BytesIO(body))
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            return
        except (OSError, ValueError, sf.LibsndfileError) as error:
            if attempt == 2:
                raise RuntimeError(f"Cannot download {dest}: {error}") from error
            time.sleep(2**attempt)


def read_audio(path):
    x, rate = sf.read(path, frames=160000, dtype="float32")
    if rate != 16000 or x.ndim != 1 or len(x) < 152000 or not np.isfinite(x).all():
        raise ValueError(f"Expected at least 9.5 seconds of mono 16 kHz audio in {path}")
    if len(x) < 160000:
        return np.pad(x, (0, 160000 - len(x)))
    return x


def candidates(source):
    strong = DATA / f"audioset_{source}_strong.tsv"
    events = DATA / f"{source}_events.csv"
    download(GOOGLE + strong.name, strong, 50_000_000)
    download(BASE + events.name, events, 3_000_000)
    blocked = set()
    annotations = defaultdict(list)
    with strong.open() as f:
        for segment, start, end, mid in csv.reader(f, delimiter="\t"):
            if mid in MUSIC:
                blocked.add(segment)
            if mid in TARGETS:
                annotations[segment].append((float(start), float(end), TARGETS[mid]))
    # Use the mirror only for WAV locations. Google supplies the event times and tags.
    with events.open() as f:
        paths = {row["path"]: Path(row["path"]).stem for row in csv.DictReader(f)}
    return {p: annotations[s] for p, s in paths.items() if s in annotations and s not in blocked}


def overlaps(events):
    return any(y != z and max(a, c) < min(b, d)
               for a, b, y in events for c, d, z in events)


def select(clips, split, rng):
    # Assign a clip to one quota while retaining every co-occurring tag.
    pool = defaultdict(list)
    for path, events in clips.items():
        labels = {e[2] for e in events}
        for label in sorted(labels):
            pool[label].append((path, labels))
    for group in pool.values():
        rng.shuffle(group)
    extra = Counter()
    for i in range(QUOTAS[split]):
        for label in sorted(CLASSES, key=lambda x: len(pool[x])):
            options = [(p, tags) for p, tags in pool[label] if p in clips]
            if split == "train":
                # About 8% of the source recordings have multiple target sounds.
                options = [(p, tags) for p, tags in options if len(tags) == (2 if i < 8 else 1)]
                if i < 8:
                    options.sort(key=lambda pair: sum(extra[t] for t in pair[1] if t != label))
            path, tags = options[0]
            extra.update(tags - {label})
            events = clips.pop(path)
            yield dict(split=split, path=path, primary=label, labels="|".join(sorted(tags)),
                       overlap=int(overlaps(events)))


def build():
    rng = random.Random(42)
    train = candidates("train")
    evaluation = candidates("eval")
    rows = [*select(train, "train", rng), *select(train, "validation", rng)]
    test = list(select(evaluation, "test", rng))
    # These two uploads duplicate validation audio 2VqKshkkHLU. Keep the same tags and overlap.
    for row in test:
        if Path(row["path"]).stem in {"sBDA78U_dps_90000", "RaC_D7KYVPw_90000"}:
            row["path"] = next(p for p, events in evaluation.items()
                               if {e[2] for e in events} == set(row["labels"].split("|"))
                               and overlaps(events) == row["overlap"])
            evaluation.pop(row["path"])
    return rows + test


def validate(rows, expanded=False):
    videos = set()
    for r in rows:
        source = "eval" if r["split"] == "test" else "train"
        if not re.fullmatch(rf"audio/{source}/\d{{2}}/[\w-]{{11}}_\d+\.wav", r["path"]):
            raise ValueError(r["path"])
        video = Path(r["path"]).stem[:11]
        tags = set(r["labels"].split("|"))
        if video in videos or r["primary"] not in tags or not tags <= set(CLASSES):
            raise ValueError(r)
        videos.add(video)
    counts = Counter((r["split"], r["primary"]) for r in rows)
    quotas = {**QUOTAS, "train": 200} if expanded else QUOTAS
    if counts != {(s, c): n for s, n in quotas.items() for c in CLASSES}:
        raise ValueError("Invalid split sizes or class quotas")


def load_manifest(expanded=False):
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    if expanded:
        with (ROOT / "extra.csv").open() as f:
            rows.extend(csv.DictReader(f))
    validate(rows, expanded)
    return rows


def fetch(row):
    path = row["path"]
    try:
        download(BASE + path, DATA / path, 600_000)
    except RuntimeError as error:
        return str(error)


def verify_audio(rows):
    seen = {}
    for row in rows:
        path = row["path"]
        audio = read_audio(DATA / path)
        if not audio.any():
            raise ValueError(f"Silent recording: {path}")
        digest = sha256(audio).digest()
        if digest in seen:
            raise ValueError(f"Duplicate waveform: {path} and {seen[digest]}")
        seen[digest] = path
    return seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Include the second 1,000 training files")
    args = parser.parse_args()
    rows = build()
    validate(rows)
    if MANIFEST.exists():
        if load_manifest() != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise SystemExit("Source data or sampling changed. Check the existing manifest.")
    else:
        with MANIFEST.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.expanded:
        rows = load_manifest(True)
        annotations = candidates("train")
        for r in rows:
            if r["split"] != "train":
                continue
            events = annotations[r["path"]]
            if {e[2] for e in events} != set(r["labels"].split("|")) or overlaps(events) != bool(int(r["overlap"])):
                raise ValueError(f"Annotation mismatch: {r['path']}")
    for split in QUOTAS:
        part = [r for r in rows if r["split"] == split]
        print(split, Counter(t for r in part for t in r["labels"].split("|")),
              "overlaps", sum(int(r["overlap"]) for r in part), flush=True)
    failed = []
    with ThreadPoolExecutor(5) as pool:
        for i, err in enumerate(pool.map(fetch, rows), 1):
            if err:
                failed.append(err)
            if i % 100 == 0:
                print(i, "checked,", len(failed), "failed", flush=True)
    if failed:
        raise SystemExit("\n".join(failed[:10]) + f"\n{len(failed)} failures. Rerun to resume.")
    verify_audio(rows)
