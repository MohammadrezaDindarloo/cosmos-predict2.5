"""Is a hallucination's box redder than the very same box where nothing happens? (box size cannot help)

"Found" = at least one red token in an event's box is easier for a big box than for a small object. So each
event's box (its onset slots, data/labels.onset) is compared with the same box, same size, at control places:
    same video   the box moved in time to slots with no event or ignore region near it (same place and scene)
    clean videos the box at the same place and slots in every clean video of the same fold
A token's rank: its score's rank among the training videos' normal moving-object tokens. A box is summarised
three ways: peak (its reddest token; grows with the box's size), share red (share of its tokens above 0.99) and
mean (its mean rank); the last two do not grow with the size.
Detector: blocks 4-24 at step 20 + motion (checks), on the 5 scene-group folds of detectors/events (clean scenes
held out too), scored on every token of the grid (cache/lstm_grids).
Reported: the AUROC of event boxes against control boxes for each summary (0.5 = no better than the same box
anywhere), and per cut-off of the peak: events found against control boxes marked.

    python -m research.detectors.boxes      # GPU if free
Output: outputs/research/results/boxes/per_event.csv, tradeoff.csv
"""

import torch

from research.data.labels import event_mask, events, ignore_mask, onset, token_labels
from research.data.paths import RESULTS
from research.data.tokens import dilate
from research.detectors import checks, lstm, relative
from research.detectors import events as by_event
from research.detectors import first_scenes as four
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import auroc

OUT = RESULTS / "boxes"
CUTS = [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]


def features(v, rows=slice(None)) -> torch.Tensor:
    return torch.cat([checks.directions(v, STEP, four.STREAM_BLOCKS, rows), checks.motion(v, rows)], 1)


def grid_ranks(v, probe, reference) -> torch.Tensor:
    """(23, H, W) rank of every token of the video (slots 1-23) among the reference scores."""
    x = v.g["x"][1:].float().flatten(3)  # unit directions per block, as in the token datasets
    z = torch.cat([x, v.g["motion"].float()], -1)
    return (torch.searchsorted(reference, probe(z.flatten(0, 2))).float() / len(reference)).view(x.shape[:3])


def near(v) -> torch.Tensor:
    """(23, H, W) tokens next to a hallucination or in a left-out region."""
    return dilate(token_labels(v.stem, v.seed, v.labels)) | ignore_mask(v.stem, v.seed, v.labels)


def placed(footprint: torch.Tensor, first: int, length: int) -> torch.Tensor:
    mask = torch.zeros(23, *footprint.shape, dtype=torch.bool)
    mask[first : first + length] = footprint
    return mask


SUMMARIES = {"peak": lambda r: float(r.max()), "share red": lambda r: float((r > 0.99).float().mean()), "mean": lambda r: float(r.mean())}


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, _, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.labels = labels
        videos.append(video)
    rows, event_boxes, control_boxes = [], {s: [] for s in SUMMARIES}, {s: [] for s in SUMMARIES}
    for k, held_out in enumerate(by_event.folds(videos)):
        train = [v for v in videos if v.stem not in held_out]
        probe = checks.fit(features, train)
        reference = torch.cat([probe(features(v, r))[v.data["moving"][r]] for v in train for r in [relative.training_rows(v)]]).sort().values
        test = [v for v in videos if v.stem in held_out]
        ranks = {v: grid_ranks(v, probe, reference) for v in test}
        left_out = {v: near(v) for v in test}
        clean = [v for v in test if not v.positive.any() and not left_out[v].all()]
        for v in test:
            for e in events(v.stem, v.seed, v.labels):
                box = event_mask(onset(e))[1:]
                if not box.any():
                    continue
                slots = box.any((1, 2)).nonzero().squeeze(1)
                first, length, footprint = int(slots[0]), len(slots), box.any(0)
                mine = ranks[v][box]
                controls = [ranks[v][m] for s in range(23 - length + 1) if abs(s - first) >= length
                            for m in [placed(footprint, s, length)] if not (m & left_out[v]).any()]
                controls += [ranks[c][box] for c in clean if not (box & left_out[c]).any()]
                new = not v.name.startswith(("balls", "domino"))
                row = {"fold": k, "video": v.name, "new scene": new, "event": f"{e['type']} f{e['frames'][0]}-{e['frames'][1]}",
                       "tokens": int(box.sum()), "controls": len(controls)}
                for name, summary in SUMMARIES.items():
                    row[name] = summary(mine)
                    row[f"{name}: share of controls below"] = float(torch.tensor([summary(c) < row[name] for c in controls]).float().mean()) if controls else float("nan")
                    if controls and new:
                        event_boxes[name].append(row[name])
                        control_boxes[name] += [summary(c) for c in controls]
                rows.append(row)
        print(f"fold {k}: {len(rows)} events", flush=True)
    four.write_csv(rows, OUT / "per_event.csv")
    ev, co = torch.tensor(event_boxes["peak"]), torch.tensor(control_boxes["peak"])
    print(f"{len(ev)} events in new scenes, {len(co)} control boxes", flush=True)
    y = torch.cat([torch.ones(len(ev), dtype=torch.bool), torch.zeros(len(co), dtype=torch.bool)])
    for name in SUMMARIES:
        print(f"AUROC event box vs the same box elsewhere, {name}: "
              f"{auroc(torch.cat([torch.tensor(event_boxes[name]), torch.tensor(control_boxes[name])]), y):.3f}", flush=True)
    tradeoff = [{"cut-off": c, "events found": float((ev > c).float().mean()), "same boxes elsewhere marked": float((co > c).float().mean())} for c in CUTS]
    four.write_csv(tradeoff, OUT / "tradeoff.csv")
    for row in tradeoff:
        print({k_: round(x, 3) for k_, x in row.items()}, flush=True)

if __name__ == "__main__":
    main()
