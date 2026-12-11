"""Three checks of whether the activations hold more than motion.

1. blocks     the direction detector reading blocks 4-24 (as before), the deep blocks 20-27, or all 28
2. steps      the same detector at denoising steps 1, 15, 20, 35 (step 1: the video is still mostly noise)
3. seeds      balls, same input: hallucinated tokens of seeds 0 and 3 against the tokens at the same places
              and slots in seeds 1 and 2, which have no hallucination (scene and most motion shared)
As a classifier (score > 0, the cut-off training sets): share of hallucinated tokens caught, share of
moving tokens flagged, and of the flagged tokens (hallucinated or moving) the share that is hallucinated.
Logistic regression as before, scenes held out in the 5 groups of lstm/run.py; the 3 pixel-motion cues of
the final video are the reference. AUROC vs normal moving objects and false alarms (share of moving tokens
flagged) when 80% of the hallucinated tokens are caught.

    python -m research.detectors.checks      # GPU if free, else CPU
Output: outputs/research/results/checks/per_scene.csv, seeds.csv
"""

import numpy as np
import torch

from research.data.paths import RESULTS
from research.detectors import first_scenes as four
from research.detectors import lstm, relative
from research.detectors.videos import sources
from research.probe.linear_probe import auroc, pooled_auroc, train_probe

OUT = RESULTS / "checks"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BLOCK_SETS = {"blocks 4-24": four.STREAM_BLOCKS, "deep 20-27": list(range(20, 28)), "all 28": list(range(28))}


def directions(video, step: int, blocks: list[int], rows=slice(None)) -> torch.Tensor:
    x = video.traj(step)[rows][:, blocks] if isinstance(rows, slice) else video.data["traj"][rows][:, video.data["steps"].index(step), blocks].float()
    return (x / x.norm(dim=-1, keepdim=True)).flatten(1)


def motion(video, rows=slice(None)) -> torch.Tensor:
    return video.f["motion"][rows].float()


def variants():
    """(name, features(video, rows))."""
    out = [("motion", motion)]
    for name, blocks in BLOCK_SETS.items():
        out.append((f"{name}, step 20", lambda v, r=slice(None), b=blocks: directions(v, 20, b, r)))
        out.append((f"{name}, step 20 + motion", lambda v, r=slice(None), b=blocks: torch.cat([directions(v, 20, b, r), motion(v, r)], 1)))
    for step in [1, 15, 35]:
        for name, blocks in BLOCK_SETS.items():
            out.append((f"{name}, step {step}", lambda v, r=slice(None), b=blocks, s=step: directions(v, s, b, r)))
    return out


def fit(features, videos):
    rows = [relative.training_rows(v) for v in videos]
    x = torch.cat([features(v, r) for v, r in zip(videos, rows)]).to(DEVICE)
    y = torch.cat([v.positive[r] for v, r in zip(videos, rows)]).to(DEVICE)
    probe = train_probe(x, y)
    return lambda z: probe(z.to(DEVICE)).cpu()


def scored(score, v) -> dict:
    out = {f"vs {n}": auroc(score[v.positive | v.data[n]], v.positive[v.positive | v.data[n]]) for n in ["moving", "random"]}
    out["false alarms at 80% caught"] = float((score[v.data["moving"]] >= score[v.positive].quantile(0.2)).float().mean())
    flagged = score > 0  # as a classifier: the cut-off the training set out (both classes weighted equally)
    out["caught"] = float(flagged[v.positive].float().mean())
    out["moving flagged"] = float(flagged[v.data["moving"]].float().mean())
    out["flagged that are hallucinated"] = float(flagged[v.positive].sum() / max(int(flagged[v.positive | v.data["moving"]].sum()), 1))
    return out


def seeds_check(videos) -> list[dict]:
    """Balls: hallucinated tokens (seeds 0, 3) vs the same places and slots in seeds 1, 2 (no hallucination)."""
    balls = [v for v in videos if v.name.startswith("balls")]
    train = [v for v in videos if not v.name.startswith("balls")]
    hallucinated, clean = [v for v in balls if v.positive.any()], [v for v in balls if not v.positive.any()]
    rows = []
    for name, blocks in [("motion", None), *BLOCK_SETS.items()]:
        if blocks is None:
            features = motion
            grid = lambda v: v.g["motion"].float()  # noqa: E731  (23, H, W, 3)
        else:
            features = lambda v, r=slice(None), b=blocks: directions(v, 20, b, r)  # noqa: E731
            grid = None
        probe = fit(features, train)
        for h in hallucinated:
            index = h.data["index"][h.positive]  # positions in the (23, H, W) grid
            pos = probe(features(h)[h.positive])
            for c in clean:
                if grid is not None:
                    neg = probe(grid(c).flatten(0, 2)[index])
                else:  # activations at the same places in the clean seed, read from its recording
                    neg = probe(same_places(c, index, blocks))
                rows.append({"detector": name, "hallucinated": h.name, "clean": c.name,
                             "AUROC": auroc(torch.cat([pos, neg]), torch.cat([torch.ones(len(pos), dtype=torch.bool), torch.zeros(len(neg), dtype=torch.bool)]))})
                print(rows[-1], flush=True)
    return rows


def same_places(video, index, blocks) -> torch.Tensor:
    """Directions (len(index), len(blocks) * 256) of a four-step video at grid positions `index`, step 20."""
    acts = torch.load(video.run_dir / "activations.pt", mmap=True)["activations"]
    x = torch.stack([acts[(20, b)][1:].flatten(0, 2)[index].float() for b in blocks], 1)
    x = x @ video.projection if video.projection is not None else x  # recordings now hold 256 numbers per token
    return (x / x.norm(dim=-1, keepdim=True)).flatten(1)


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, _, run_dir, projection, _ in sources():
        name = f"{video.stem}_seed{video.seed}.pt"
        video.f = torch.load(relative.FEATURES / name, mmap=True)
        video.g = torch.load(lstm.GRIDS / name, mmap=True)
        video.run_dir, video.projection = run_dir, projection
        videos.append(video)
    rows, pooled = [], {name: [] for name, _ in variants()}
    for k, held_out in enumerate(lstm.folds(videos)):
        train = [v for v in videos if v.stem not in held_out]
        test = [v for v in videos if v.stem in held_out and v.positive.any()]
        for name, features in variants():
            probe = fit(features, train)
            for v in test:
                score = probe(features(v))
                rows.append({"fold": k, "scene": v.name, "new scene": not v.name.startswith(("balls", "domino")), "detector": name, **scored(score, v)})
                if rows[-1]["new scene"]:
                    keep = v.positive | v.data["moving"]
                    pooled[name].append((score[keep], v.positive[keep]))
            print(k, name, flush=True)
        four.write_csv(rows, OUT / "per_scene.csv")
    for name, _ in variants():
        mine = [r for r in rows if r["detector"] == name and r["new scene"]]
        print("new scenes", name, {k: round(float(np.mean([r[k] for r in mine])), 3) for k in ["vs moving", "false alarms at 80% caught", "caught", "moving flagged", "flagged that are hallucinated"]}, flush=True)
        print("pooled over new scenes, vs moving:", name, round(pooled_auroc(pooled[name]), 3), flush=True)
    seeds = seeds_check(videos)
    four.write_csv(seeds, OUT / "seeds.csv")
    for name in ["motion", *BLOCK_SETS]:
        print("seeds", name, round(float(np.mean([r["AUROC"] for r in seeds if r["detector"] == name])), 3), flush=True)


if __name__ == "__main__":
    main()
