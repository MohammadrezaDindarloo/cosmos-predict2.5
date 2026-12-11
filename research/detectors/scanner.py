"""The box detector as a scanner: slide boxes over the whole frame, the frame's score = its most suspicious box.

The group LSTM of detectors/bags (--input writes: what the middle blocks write, 8 frames before to 8 after),
trained exactly as there on event boxes against normal moving boxes of the same size and moment. On a new frame
it scores every box of SIZES (in tokens, sliding by half a box) and keeps the highest. The LSTM reads each token
on its own, so it runs once per frame and every box only pools it (its attention over the box's tokens).
Tested on the same windows and videos as detectors/frames (same folds, same clean moments), so the two compare:
    windows    AUROC of hallucination moments vs clean moments
    pointing   share of hallucination moments whose best box's centre lies in the event's box (chance: the
               event boxes' share of the frame)
    timeline   every moment of every held-out video; per video its highest score: AUROC hallucinated vs clean
Activations only.

--random N: also train on N boxes per event placed anywhere clean (not only on moving objects).

    python -m research.detectors.scanner [--random N] [--seed N]      # GPU
Output: outputs/research/results/frames/windows_scanner[_random]_seed<N>.csv, timeline_scanner[_random]_seed<N>.csv,
        looks_scanner[_random]_seed<N>.pt (per hallucination window: its box and the score of every box of boxes())
"""

import argparse
import random

import torch

from research.detectors import bags, frames, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.videos import sources
from research.probe.linear_probe import auroc

SIZES = [(8, 8), (12, 16), (16, 24), (24, 36), (32, 48)]  # box height x width in tokens (the events' boxes: 72-3124 tokens)


def boxes() -> tuple[torch.Tensor, list[tuple[int, int, int, int]]]:
    """(boxes, 3520) token masks of every box of SIZES, sliding by half a box (the last one touching the edge)."""
    masks, where = [], []
    for h, w in SIZES:
        rows = sorted({*range(0, 44 - h + 1, h // 2), 44 - h})
        cols = sorted({*range(0, 80 - w + 1, w // 2), 80 - w})
        for r in rows:
            for c in cols:
                m = torch.zeros(44, 80, dtype=torch.bool)
                m[r : r + h, c : c + w] = True
                masks.append(m.flatten())
                where.append((r, c, h, w))
    return torch.stack(masks), where


def random_boxes(videos: list, train_groups: list, rng: random.Random, n: int) -> list[dict]:
    """For each event group, n more normal boxes of its size at its moment, anywhere nothing is wrong (moving or
    not: a scanner meets every kind of box)."""
    out = []
    for g in [g for g in train_groups if g["label"] == 1]:
        h, w, found = g["rows"].stop - g["rows"].start, g["cols"].stop - g["cols"].start, 0
        for _ in range(bags.TRIES):
            c = rng.choice(videos)
            r0, c0 = rng.randrange(0, 44 - h + 1), rng.randrange(0, 80 - w + 1)
            r, k = slice(r0, r0 + h), slice(c0, c0 + w)
            if c.left_out[: g["last"] + bags.AROUND + 1, r, k].any():
                continue
            out.append({**g, "video": c, "event": -1, "rows": r, "cols": k, "label": 0})
            found += 1
            if found == n:
                break
    return out


def scan(model: bags.Detector, x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Every box's score: the model's own attention pooling restricted to the box's tokens (all slots)."""
    out, _ = model.lstm(model.mix(x.to(bags.DEVICE).float()))  # (3520, slots, width)
    logit = model.attention(out).squeeze(-1)  # (3520, slots)
    e = torch.exp(logit - logit.max())
    m = masks.to(bags.DEVICE).float()
    pooled = (m @ (e[..., None] * out).sum(1)) / (m @ e.sum(1))[:, None]
    return model.head(pooled).squeeze(-1).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="the model's start and the order of training")
    parser.add_argument("--random", type=int, default=0, help="per event, this many more normal boxes for training placed anywhere clean")
    args = parser.parse_args()
    tag = f"_scanner{'_random' if args.random else ''}_seed{args.seed}"
    torch.set_num_threads(8)
    videos = []
    for video, labels, run_dir, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.labels, video.run_dir = labels, run_dir
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])
        videos.append(video)
    masks, where = boxes()
    rows, timeline, looks = [], [], []
    for k, held_out in enumerate(by_event.folds(videos)):
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        rng = random.Random(k)  # the training groups exactly as detectors/bags --input writes
        train_groups = bags.groups(train_videos, [v for v in train_videos if v.positive.any()], rng, bags.AROUND)
        train_groups += random_boxes(train_videos, train_groups, random.Random(1000 + k), args.random)
        cut, cached = random.Random(k), {}
        for i, g in enumerate(train_groups):
            x = bags.writes(g)
            cached[i] = x[torch.tensor(sorted(cut.sample(range(len(x)), bags.CAP)))] if len(x) > bags.CAP else x
            g["index"] = i
        model = bags.train(train_groups, args.seed, len(bags.WRITE_BLOCKS) * 257, lambda g: (cached[g["index"]], cached[g["index"]].shape[1]))
        cached.clear()
        rng = random.Random(k)  # the test windows exactly as detectors/frames
        frames.windows(train_videos, [v for v in train_videos if v.positive.any()], rng)
        test = frames.windows(test_videos, [v for v in test_videos if v.positive.any()], rng)
        with torch.no_grad():
            for g in test:
                s = scan(model, bags.writes(g), masks)
                best = int(s.argmax())
                row = {"fold": k, "video": g["video"].name, "slot": g["last"], "label": g["label"], "score": float(s[best])}
                if g["box"] is not None:
                    r, c, h, w = where[best]
                    row["points into the box"] = bool(g["box"][r + h // 2, c + w // 2])
                    row["box share of the frame"] = float(g["box"].float().mean())
                    looks.append({"video": g["video"].name, "event": g["event"], "slot": g["last"], "box": g["box"], "scores": s.half()})
                rows.append(row)
            for v in test_videos:
                for anchor in range(1, 24):
                    s = scan(model, bags.writes(frames.window(v, anchor)), masks)
                    timeline.append({"fold": k, "video": v.name, "hallucinated": bool(v.positive.any()), "slot": anchor, "score": float(s.max()),
                                     "clean so far": frames.clean_until(v, min(anchor + bags.AROUND, 23))})
        print(f"fold {k}: {sum(g['label'] for g in train_groups)} event boxes for training; {sum(g['label'] for g in test)} hallucination "
              f"windows to test ({len(test)}); {len(masks)} boxes per frame", flush=True)
        four.write_csv(rows, frames.OUT / f"windows{tag}.csv")
        four.write_csv(timeline, frames.OUT / f"timeline{tag}.csv")
        torch.save(looks, frames.OUT / f"looks{tag}.pt")
    y = torch.tensor([r["label"] == 1 for r in rows])
    print(f"{int(y.sum())} hallucination windows vs {int((~y).sum())} clean windows (new scenes, held out): "
          f"AUROC {auroc(torch.tensor([r['score'] for r in rows]), y):.3f}", flush=True)
    hits = [r for r in rows if r["label"] == 1]
    print(f"pointing: the best box's centre is in the event's box for {sum(r['points into the box'] for r in hits) / len(hits):.0%} "
          f"of the hallucination windows (boxes cover {sum(r['box share of the frame'] for r in hits) / len(hits):.0%} of the frame)", flush=True)
    peak = {}
    for r in timeline:
        peak[r["video"]] = max(peak.get(r["video"], (-1e9, r["hallucinated"]))[0], r["score"]), r["hallucinated"]
    yv = torch.tensor([h for _, h in peak.values()])
    print(f"timeline: {int(yv.sum())} videos with a hallucination vs {int((~yv).sum())} clean, highest score per video: "
          f"AUROC {auroc(torch.tensor([s for s, _ in peak.values()]), yv):.3f}", flush=True)


if __name__ == "__main__":
    main()
