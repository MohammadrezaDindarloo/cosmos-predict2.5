"""Where in the network and when: what each block writes into the stream, around a hallucination's onset.

The residual stream after block n+1 = the stream after block n + what block n+1 writes. So write(n) = h(n) -
h(n-1) (n = 1..27, denoising step 20; the stored 256 numbers are a linear projection, so this is the projection
of the write) is what block n decides about a token at that moment.
Groups as in detectors/bags (an event's box at its onset vs NEGATIVES boxes of the same size and shape where
nothing is wrong, with as many moving tokens). Each group is read at every slot from BEFORE slots before its
onset to AFTER slots after its first onset slot (0 = the onset slot, 4 frames per slot) and described, per block
and slot, by the mean and the max over its tokens of the write's direction (write/|write|) and its relative size
(|write| / |h|). One logistic regression per cell (block, slot), the 5 folds of detectors/events: AUROC of event
groups vs normal groups from new scenes, held out, pooled over the folds. Activations only.

With --pixels, the same map from the 3 pixel-motion cues of the final video instead (one row): does the
activations' rise at the onset only mirror a visible change?

    python -m research.detectors.stream_map [--pixels]      # GPU if free
Output: outputs/research/results/stream_map/auroc.csv (block x slot), counts.csv; pixels.csv with --pixels
"""

import argparse
import random

import torch

from research.data.paths import RESULTS
from research.detectors import bags, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import auroc, train_probe

OUT = RESULTS / "stream_map"
BEFORE, AFTER = 6, 3  # slots around the onset
OFFSETS = list(range(-BEFORE, AFTER + 1))
BLOCKS = 28
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe(g: dict, cache: dict) -> torch.Tensor:
    """(BLOCKS - 1, len(OFFSETS), 2 * 257) features of a group; NaN at slots outside the video."""
    key = (g["video"].name, g["rows"].start, g["cols"].start, g["last"], g["onset"])
    if key not in cache:
        anchor = g["last"] - g["onset"] + 1  # the first onset slot
        slots = [anchor + o for o in OFFSETS]
        inside = [s for s in slots if 0 <= s < 24]
        acts = torch.load(g["video"].run_dir / "activations.pt", mmap=True)["activations"]
        h = torch.stack([acts[(STEP, b)][inside[0] : inside[-1] + 1, g["rows"], g["cols"]].float() for b in range(BLOCKS)])
        h = h.flatten(2, 3)  # (blocks, slots, tokens, 256)
        write = h[1:] - h[:-1]
        size = write.norm(dim=-1, keepdim=True)
        x = torch.cat([write / size.clamp_min(1e-6), size / h[1:].norm(dim=-1, keepdim=True).clamp_min(1e-6)], -1)
        out = torch.full((BLOCKS - 1, len(OFFSETS), 2 * 257), float("nan"))
        out[:, [slots.index(s) for s in inside]] = torch.cat([x.mean(2), x.amax(2)], -1)
        cache[key] = out.half()
    return cache[key].float()


def pixels(g: dict, cache: dict) -> torch.Tensor:
    """(1, len(OFFSETS), 6) mean and max over the group's tokens of the 3 pixel-motion cues; NaN outside slots 1-23."""
    anchor = g["last"] - g["onset"] + 1
    out = torch.full((1, len(OFFSETS), 6), float("nan"))
    for j, o in enumerate(OFFSETS):
        if 1 <= anchor + o < 24:
            m = g["video"].g["motion"][anchor + o - 1, g["rows"], g["cols"]].flatten(0, 1).float()
            out[0, j] = torch.cat([m.mean(0), m.amax(0)])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pixels", action="store_true", help="pixel-motion cues instead of the activations")
    args = parser.parse_args()
    describe_ = pixels if args.pixels else describe
    rows_ = 1 if args.pixels else BLOCKS - 1
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, run_dir, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.labels, video.run_dir = labels, run_dir
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])
        videos.append(video)
    cache = {}
    scores = torch.full((0, rows_, len(OFFSETS)), float("nan"))
    labels = torch.zeros(0, dtype=torch.bool)
    for k, held_out in enumerate(by_event.folds(videos)):
        rng = random.Random(k)
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        train = bags.groups(train_videos, [v for v in train_videos if v.positive.any()], rng, after=AFTER)
        test = bags.groups(test_videos, [v for v in test_videos if v.positive.any()], rng, after=AFTER)
        x_train = torch.stack([describe_(g, cache) for g in train])
        x_test = torch.stack([describe_(g, cache) for g in test])
        y_train = torch.tensor([g["label"] == 1 for g in train])
        fold = torch.full((len(test), rows_, len(OFFSETS)), float("nan"))
        for b in range(rows_):
            for j in range(len(OFFSETS)):
                have = ~x_train[:, b, j, 0].isnan()
                if y_train[have].sum() < 10:
                    continue
                probe = train_probe(x_train[have, b, j].to(DEVICE), y_train[have].to(DEVICE))
                there = ~x_test[:, b, j, 0].isnan()
                fold[there, b, j] = probe(x_test[there, b, j].to(DEVICE)).cpu()
        scores = torch.cat([scores, fold])
        labels = torch.cat([labels, torch.tensor([g["label"] == 1 for g in test])])
        print(f"fold {k}: {int(y_train.sum())} event groups for training ({len(train)} in all), {sum(g['label'] for g in test)} to test", flush=True)
    table, counts = [], []
    for b in range(rows_):
        row, count = {"block": "pixels" if args.pixels else b + 1}, {"block": "pixels" if args.pixels else b + 1}
        for j, o in enumerate(OFFSETS):
            have = ~scores[:, b, j].isnan()
            row[f"slot {o:+d}"] = auroc(scores[have, b, j], labels[have]) if labels[have].any() and (~labels[have]).any() else float("nan")
            count[f"slot {o:+d}"] = int(labels[have].sum())
        table.append(row)
        counts.append(count)
    if args.pixels:
        four.write_csv(table, OUT / "pixels.csv")
    else:
        four.write_csv(table, OUT / "auroc.csv")
        four.write_csv(counts, OUT / "counts.csv")
    print("event groups per slot:", {k_: x for k_, x in counts[0].items() if k_ != "block"}, flush=True)
    print("block  " + " ".join(f"{o:+d}".rjust(5) for o in OFFSETS), flush=True)
    for row in table:
        print(f"{row['block']!s:>6}  " + " ".join(f"{row[f'slot {o:+d}']:.2f}".rjust(5) for o in OFFSETS), flush=True)


if __name__ == "__main__":
    main()
