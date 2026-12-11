"""The group detector on whole frames: is a hallucination happening anywhere in the frame, and where?

detectors/bags with the box widened to the full frame (44 x 80 tokens). A window = every token of the frame
from AROUND slots before a moment to AROUND after it (the onset's -8..+8 frames), read as what the middle blocks
WRITE_BLOCKS write into the stream (bags.writes).
    hallucination windows: around each event's first onset slot; label 1
    clean windows: the same slots (so the moment in the video tells nothing) in videos where nothing is wrong
                   anywhere in the frame from slot 0 to the window's end (clean videos, or before any event);
                   NEGATIVES of them per event from the same side of the split; label 0
Same model as bags (one learned layer, LSTM through the slots, attention over every token and slot, one score).
Scenes held out in the 5 folds of detectors/events. Reported on the held-out new scenes:
    windows    AUROC of hallucination windows vs clean windows
    pointing   share of hallucination windows whose most-attended token lies in the event's box (and the share
               of the frame the boxes cover, what pointing at random would give)
    timeline   every moment of every held-out video scored; per video the highest score: AUROC of videos
               with a hallucination vs clean videos
Activations only.

--relative: every token's input minus the frame's median at that slot (what stands out within the scene).

    python -m research.detectors.frames [--relative] [--seed N]      # GPU; activations read from the recordings
Output: outputs/research/results/frames/windows[_relative]_seed<N>.csv, timeline[_relative]_seed<N>.csv,
        attention[_relative]_seed<N>.pt (per hallucination window: its box and the attention per token, 44 x 80)
"""

import argparse
import random

import torch

from research.data.labels import event_mask, events, onset
from research.data.paths import RESULTS
from research.detectors import bags, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.boxes import near
from research.detectors.videos import sources
from research.probe.linear_probe import auroc

OUT = RESULTS / "frames"
NEGATIVES = 4  # clean windows per event
FULL = {"rows": slice(0, 44), "cols": slice(0, 80)}


def window(v, anchor: int) -> dict:
    """The whole frame around slot `anchor`, as a bags group (onset = 1 slot, so bags.writes centres it there)."""
    return {"video": v, **FULL, "last": anchor, "onset": 1}


def clean_until(v, last: int) -> bool:
    return not v.left_out[: last + 1].any().item()


def windows(videos: list, positives: list, rng: random.Random) -> list[dict]:
    out = []
    for v in positives:
        for i, e in enumerate(events(v.stem, v.seed, v.labels)):
            anchor = int(event_mask(onset(e)).any((1, 2)).nonzero()[0])
            box = event_mask(onset(e))[anchor]  # (44, 80)
            out.append({**window(v, anchor), "label": 1, "event": i, "box": box})
            clean = [c for c in videos if clean_until(c, min(anchor + bags.AROUND, 23))]
            for c in rng.sample(clean, min(NEGATIVES, len(clean))):
                out.append({**window(c, anchor), "label": 0, "event": -1, "box": None})
    return out


RELATIVE = False  # set by --relative


def read(g: dict) -> torch.Tensor:
    """(3520 tokens, slots, features): bags.writes of the whole frame; with RELATIVE, minus the frame's median."""
    x = bags.writes(g)
    return (x.float() - x.float().median(0).values).half() if RELATIVE else x


def score(model, g: dict) -> tuple[float, torch.Tensor]:
    """The window's score and its attention summed over slots, per token (44 x 80)."""
    x = read(g)
    s, weight = model(x.to(bags.DEVICE), x.shape[1])
    return float(s), weight.view(-1, x.shape[1]).sum(1).view(44, 80).cpu()  # weight: (tokens * slots), token-major


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="the model's start and the order of training")
    parser.add_argument("--relative", action="store_true", help="each token's input minus the frame's median at that slot")
    args = parser.parse_args()
    global RELATIVE
    RELATIVE = args.relative
    tag = f"{'_relative' if args.relative else ''}_seed{args.seed}"
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, run_dir, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.labels, video.run_dir = labels, run_dir
        video.left_out = torch.cat([torch.zeros(1, 44, 80, dtype=torch.bool), near(video)])
        videos.append(video)
    rows, timeline, looks = [], [], []
    for k, held_out in enumerate(by_event.folds(videos)):
        rng = random.Random(k)
        train_videos = [v for v in videos if v.stem not in held_out]
        test_videos = [v for v in videos if v.stem in held_out and not v.name.startswith(("balls", "domino"))]
        train = windows(train_videos, [v for v in train_videos if v.positive.any()], rng)
        test = windows(test_videos, [v for v in test_videos if v.positive.any()], rng)
        for g in train:  # read once (~70 MB a window in memory): every epoch reuses them
            g["x"] = read(g)
        model = bags.train(train, args.seed, len(bags.WRITE_BLOCKS) * 257, lambda g: (g["x"], g["x"].shape[1]))
        for g in train:
            del g["x"]
        with torch.no_grad():
            for g in test:
                s, attention = score(model, g)
                row = {"fold": k, "video": g["video"].name, "slot": g["last"], "label": g["label"], "score": s}
                if g["box"] is not None:
                    peak = int(attention.flatten().argmax())
                    row["points into the box"] = bool(g["box"].flatten()[peak])
                    row["box share of the frame"] = float(g["box"].float().mean())
                    looks.append({"video": g["video"].name, "event": g["event"], "slot": g["last"], "box": g["box"], "attention": attention.half()})
                rows.append(row)
            for v in test_videos:  # every moment of every held-out video
                for anchor in range(1, 24):
                    s, _ = score(model, window(v, anchor))
                    timeline.append({"fold": k, "video": v.name, "hallucinated": bool(v.positive.any()), "slot": anchor, "score": s,
                                     "clean so far": clean_until(v, min(anchor + bags.AROUND, 23))})
        print(f"fold {k}: {sum(g['label'] for g in train)} hallucination windows for training ({len(train)} in all), "
              f"{sum(g['label'] for g in test)} to test ({len(test)})", flush=True)
        four.write_csv(rows, OUT / f"windows{tag}.csv")
        four.write_csv(timeline, OUT / f"timeline{tag}.csv")
        torch.save(looks, OUT / f"attention{tag}.pt")
    y = torch.tensor([r["label"] == 1 for r in rows])
    print(f"{int(y.sum())} hallucination windows vs {int((~y).sum())} clean windows (new scenes, held out): "
          f"AUROC {auroc(torch.tensor([r['score'] for r in rows]), y):.3f}", flush=True)
    hits = [r for r in rows if r["label"] == 1]
    print(f"pointing: the most-attended token is in the box for {sum(r['points into the box'] for r in hits) / len(hits):.0%} "
          f"of the hallucination windows (boxes cover {sum(r['box share of the frame'] for r in hits) / len(hits):.0%} of the frame)", flush=True)
    peak = {}
    for r in timeline:
        peak[r["video"]] = max(peak.get(r["video"], (-1e9, r["hallucinated"]))[0], r["score"]), r["hallucinated"]
    yv = torch.tensor([h for _, h in peak.values()])
    print(f"timeline: {int(yv.sum())} videos with a hallucination vs {int((~yv).sum())} clean, highest score per video: "
          f"AUROC {auroc(torch.tensor([s for s, _ in peak.values()]), yv):.3f}", flush=True)


if __name__ == "__main__":
    main()
