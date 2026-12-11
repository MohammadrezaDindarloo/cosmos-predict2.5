"""The best detector (all 28 blocks at step 20 + motion, detectors/checks.py) judged per event and per video.

Same 5 scene-group folds as checks and lstm, now with the clean scenes spread over the folds as well, so every
video is scored by a detector that never saw its scene. Each token's score is turned into its rank among the
training videos' normal moving-object tokens (0.99 = more unusual than 99% of them), so the cut-off means the
same in every fold; a token is flagged (red on the review page at 0.99) when its rank is above the cut-off.
Per event (its hallucinated tokens): found = at least one of its tokens flagged; found at onset = a token
flagged in its first token slot (its first ~4 frames).
Normal objects, for comparison: every connected region of normal moving-object tokens (token slots x rows x
columns) of a video, judged by the same rule: found = a false alarm.
The trade-off: events found, found at onset and normal objects marked at each cut-off, and the cut-offs that
find 80, 90 and 95% of the events.
Per video: the share of its tokens above 0.99; hallucinated videos against clean ones (AUROC).

    python -m research.detectors.events      # GPU if free
Output: outputs/research/results/events/per_event.csv, per_object.csv, per_video.csv, tradeoff.csv
"""

import random

import torch
from scipy import ndimage

from research.data.labels import events
from research.data.paths import RESULTS
from research.detectors import checks, lstm, relative
from research.detectors import first_scenes as four
from research.detectors.videos import STEP, sources
from research.probe.linear_probe import auroc
from research.probe.token_grid import GRID_H, GRID_W, frame_to_t

OUT = RESULTS / "events"
BLOCKS = list(range(28))


def features(v, rows=slice(None)) -> torch.Tensor:
    return torch.cat([checks.directions(v, STEP, BLOCKS, rows), checks.motion(v, rows)], 1)


def folds(videos) -> list[set[str]]:
    """lstm.folds for the hallucinated scenes, the clean scenes spread the same way."""
    out = [set(f) for f in lstm.folds(videos)]
    clean = sorted({v.stem for v in videos} - set().union(*out))
    random.Random(0).shuffle(clean)
    for i, stem in enumerate(clean):
        out[i % len(out)].add(stem)
    return out


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, labels, _, _, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.labels = labels
        videos.append(video)
    per_event, per_video, per_object = [], [], []
    for k, held_out in enumerate(folds(videos)):
        train = [v for v in videos if v.stem not in held_out]
        probe = checks.fit(features, train)
        moving = torch.cat([probe(features(v, r))[v.data["moving"][r]] for v in train for r in [relative.training_rows(v)]]).sort().values
        for v in [v for v in videos if v.stem in held_out]:
            rank = torch.searchsorted(moving, probe(features(v))).float() / len(moving)
            labelled = v.positive | v.data["moving"] | v.data["random"]
            if not labelled.any():  # left out entirely (unclear from start to end)
                continue
            new = not v.name.startswith(("balls", "domino"))
            grid = torch.zeros(23 * GRID_H * GRID_W, dtype=torch.long)
            grid[v.data["index"][v.data["moving"]]] = 1
            regions = torch.from_numpy(ndimage.label(grid.view(23, GRID_H, GRID_W).numpy())[0]).flatten()[v.data["index"]]
            for r in regions[v.data["moving"]].unique().tolist():
                mine = v.data["moving"] & (regions == r)
                per_object.append({"fold": k, "video": v.name, "tokens": int(mine.sum()), "peak": float(rank[mine].max())})
            per_video.append({"fold": k, "video": v.name, "new scene": new, "hallucinated": bool(v.positive.any()),
                              "share above 0.99": float((rank[labelled] > 0.99).float().mean())})
            slot = v.data["index"] // (GRID_H * GRID_W) + 1  # token slot of each dataset token (slot 0 = input)
            for i, e in enumerate(events(v.stem, v.seed, v.labels)):
                mine = v.positive & (v.data["track"] == i)
                if not mine.any():
                    continue
                onset = mine & (slot == max(frame_to_t(e["frames"][0]), 1))
                per_event.append({"fold": k, "video": v.name, "new scene": new, "event": f"{e['type']} f{e['frames'][0]}-{e['frames'][1]}",
                                  "type": e["type"], "tokens": int(mine.sum()), "peak": float(rank[mine].max()),
                                  "onset peak": float(rank[onset].max()) if onset.any() else 0.0})
        print(f"fold {k}: {len(per_event)} events, {len(per_video)} videos", flush=True)
    four.write_csv(per_event, OUT / "per_event.csv")
    four.write_csv(per_video, OUT / "per_video.csv")
    four.write_csv(per_object, OUT / "per_object.csv")
    peaks = torch.tensor([r["peak"] for r in per_event if r["new scene"]])
    onsets = torch.tensor([r["onset peak"] for r in per_event if r["new scene"]])
    objects = torch.tensor([r["peak"] for r in per_object])
    cuts = [0.9, 0.95, 0.98, 0.99, 0.995, 0.999] + [float(peaks.quantile(1 - p)) for p in [0.8, 0.9, 0.95]]
    tradeoff = [{"cut-off": round(c, 4), "events found": float((peaks > c).float().mean()), "found at onset": float((onsets > c).float().mean()),
                 "normal objects marked": float((objects > c).float().mean())} for c in sorted(cuts)]
    four.write_csv(tradeoff, OUT / "tradeoff.csv")
    print(f"{len(peaks)} events in new scenes, {len(objects)} normal moving objects", flush=True)
    for row in tradeoff:
        print({k_: round(x, 3) for k_, x in row.items()}, flush=True)
    hall = torch.tensor([r["share above 0.99"] for r in per_video if r["hallucinated"]])
    clean = torch.tensor([r["share above 0.99"] for r in per_video if not r["hallucinated"]])
    y = torch.cat([torch.ones(len(hall), dtype=torch.bool), torch.zeros(len(clean), dtype=torch.bool)])
    print(f"videos: {len(hall)} hallucinated, {len(clean)} clean; AUROC {auroc(torch.cat([hall, clean]), y):.3f}", flush=True)


if __name__ == "__main__":
    main()
