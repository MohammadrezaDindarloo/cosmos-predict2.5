"""The activation stream through time: hallucination boxes against normal moving boxes.

Same groups as detectors/stream_map (an event's box vs boxes of the same size and shape where nothing is wrong,
with as many moving tokens), followed from 6 slots before the onset to 3 after. Two curves per kind of box:
    change   no training: how much what blocks 10-12 write into a token changes from the slot before
             (1 - cosine of the writes, mean over the box's tokens and the 3 blocks; 0 = the same as 4 frames earlier)
    score    the block-12 detector of the map, trained at the onset slot only (other scenes), applied to every
             slot of the held-out boxes; in units of the training normal boxes' spread at the onset (0 = their mean)
Activations only.

    python -m research.detectors.stream_curves      # GPU if free
Output: outputs/research/results/stream_map/curves.csv (one row per test group and slot)
"""

import random

import torch

from research.detectors import bags, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.stream_map import DEVICE, OFFSETS, OUT, describe
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import train_probe

MIDDLE = [10, 11, 12]  # blocks whose writes are followed
DETECTOR_BLOCK = 12


def change(g: dict) -> list[float | None]:
    """Per slot of OFFSETS: 1 - cosine between each token's write and its write one slot earlier (MIDDLE blocks)."""
    anchor = g["last"] - g["onset"] + 1
    acts = torch.load(g["video"].run_dir / "activations.pt", mmap=True)["activations"]
    first, last = max(anchor + OFFSETS[0] - 1, 0), min(anchor + OFFSETS[-1], 23)
    h = {b: acts[(STEP, b)][first : last + 1, g["rows"], g["cols"]].float().flatten(1, 2) for b in [MIDDLE[0] - 1, *MIDDLE]}
    write = torch.stack([h[b] - h[b - 1] for b in MIDDLE])  # (blocks, slots, tokens, 256)
    out = []
    for o in OFFSETS:
        s = anchor + o
        if s - 1 < first or s > last:
            out.append(None)
            continue
        out.append(float(1 - torch.cosine_similarity(write[:, s - first], write[:, s - 1 - first], dim=-1).mean()))
    return out


def main():
    torch.set_num_threads(8)
    videos = []
    for video, labels, run_dir, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.labels, video.run_dir = labels, run_dir
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])
        videos.append(video)
    cache, rows = {}, []
    j0, b = OFFSETS.index(0), DETECTOR_BLOCK - 1
    for k, held_out in enumerate(by_event.folds(videos)):
        rng = random.Random(k)  # the same groups as stream_map
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        train = bags.groups(train_videos, [v for v in train_videos if v.positive.any()], rng, after=3)
        test = bags.groups(test_videos, [v for v in test_videos if v.positive.any()], rng, after=3)
        x = torch.stack([describe(g, cache)[b, j0] for g in train])
        y = torch.tensor([g["label"] == 1 for g in train])
        probe = train_probe(x.clone().to(DEVICE), y.to(DEVICE))
        normal = probe(x[~y].to(DEVICE)).cpu()
        mean, spread = normal.mean(), normal.std()
        for g in test:
            z = describe(g, cache)[b]  # (slots, features)
            score = ((probe(z.nan_to_num().to(DEVICE)).cpu() - mean) / spread).tolist()
            for j, (o, c) in enumerate(zip(OFFSETS, change(g))):
                rows.append({"fold": k, "video": g["video"].name, "kind": "hallucination" if g["label"] else "normal moving",
                             "slot": o, "change": c, "score": None if z[j].isnan().any() else score[j]})
        print(f"fold {k}: {len(test)} test groups", flush=True)
    four.write_csv(rows, OUT / "curves.csv")
    for measure in ["change", "score"]:
        print(measure, flush=True)
        for kind in ["hallucination", "normal moving"]:
            line = []
            for o in OFFSETS:
                vals = torch.tensor([r[measure] for r in rows if r["kind"] == kind and r["slot"] == o and r[measure] is not None])
                line.append(f"{vals.mean():.2f}" if len(vals) else "  - ")
            print(f"  {kind:14s} " + " ".join(x.rjust(6) for x in line), flush=True)


if __name__ == "__main__":
    main()
