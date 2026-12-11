"""The activation stream through the whole video: hallucination boxes against normal moving boxes.

Same groups as detectors/stream_map (an event's box vs NEGATIVES boxes of the same size and shape where nothing is
wrong around the onset, with as many moving tokens), each followed through every token slot of its video (frames
1-92). Two values per box and slot:
    change   no training: how much what blocks 10-12 write into a token changes from the slot before
             (1 - cosine of the writes, mean over the box's tokens and the 3 blocks; 0 = the same as 4 frames earlier)
    score    the block-12 detector of the map, trained at the onset slot only (other scenes), applied to every
             slot of the held-out boxes; in units of the training normal boxes' spread at the onset (0 = their mean)
A normal box's slot is "clean" when nothing wrong (an event, an ignore region or their neighbours) touches the box
there; an event box is followed through its aftermath too. Activations only.

    python -m research.detectors.stream_curves      # GPU if free
Output: outputs/research/results/stream_map/curves.csv (one row per test box and slot; offset = slot - onset slot)
"""

import random

import torch

from research.data.labels import events
from research.detectors import bags, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.stream_map import DEVICE, OFFSETS, OUT, describe
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import train_probe

MIDDLE = [10, 11, 12]  # blocks whose writes are followed
DETECTOR_BLOCK = 12


def through(g: dict) -> tuple[torch.Tensor, list[float | None]]:
    """Over slots 0-23: the block-12 write features of the box (as stream_map.describe), and the change of the
    MIDDLE blocks' writes from the slot before (None at slot 0)."""
    acts = torch.load(g["video"].run_dir / "activations.pt", mmap=True)["activations"]
    blocks = sorted({MIDDLE[0] - 1, *MIDDLE, DETECTOR_BLOCK - 1, DETECTOR_BLOCK})
    h = {b: acts[(STEP, b)][:, g["rows"], g["cols"]].float().flatten(1, 2) for b in blocks}  # (24, tokens, 256)
    write = h[DETECTOR_BLOCK] - h[DETECTOR_BLOCK - 1]
    size = write.norm(dim=-1, keepdim=True)
    x = torch.cat([write / size.clamp_min(1e-6), size / h[DETECTOR_BLOCK].norm(dim=-1, keepdim=True).clamp_min(1e-6)], -1)
    features = torch.cat([x.mean(1), x.amax(1)], -1)  # (24, 514)
    writes = torch.stack([h[b] - h[b - 1] for b in MIDDLE])  # (blocks, 24, tokens, 256)
    moved = 1 - torch.cosine_similarity(writes[:, 1:], writes[:, :-1], dim=-1).mean((0, 2))
    return features, [None, *moved.tolist()]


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
        event, name = -1, ""
        for g in test:
            if g["label"]:  # an event's box comes first, then its normal boxes
                event += 1
                e = events(g["video"].stem, g["video"].seed, g["video"].labels)[g["event"]]
                name = f"{g['video'].name}: {e['type']}, frames {e['frames'][0]}-{e['frames'][1]}"
            features, moved = through(g)
            score = ((probe(features.to(DEVICE)).cpu() - mean) / spread).tolist()
            anchor = g["last"] - g["onset"] + 1
            for slot in range(1, 24):
                rows.append({"fold": k, "event": f"{k}-{event}", "name": name, "video": g["video"].name, "kind": "hallucination" if g["label"] else "normal moving",
                             "slot": slot, "offset": slot - anchor, "clean": bool(g["label"]) or not g["video"].left_out[slot, g["rows"], g["cols"]].any().item(),
                             "change": moved[slot], "score": score[slot]})
        print(f"fold {k}: {len(test)} test groups", flush=True)
    four.write_csv(rows, OUT / "curves.csv")
    for measure in ["change", "score"]:
        print(measure, "(mean by slot from the onset)", flush=True)
        for kind in ["hallucination", "normal moving"]:
            line = []
            for o in range(-8, 9):
                vals = torch.tensor([r[measure] for r in rows if r["kind"] == kind and r["offset"] == o and r["clean"]])
                line.append(f"{vals.mean():.2f}" if len(vals) else "  - ")
            print(f"  {kind:14s} " + " ".join(x.rjust(6) for x in line), flush=True)

if __name__ == "__main__":
    main()
