"""Shortcut audit: how much of the hallucination detector could be motion, position or appearance?

Every labelled video (four-step + recorded scan videos), held out one scene at a time (a scene = one input;
balls and domino have 4 seeds each), trained on all other scenes. Three classifiers, same training tokens
(hallucinated vs normal moving objects + random background), same logistic regression:
    surface      pixel cues only: motion against the static background, change from the previous frame,
                 brightness, texture, time and position of the token
    motion       the three motion cues alone        where/when   time and position alone
    activations  the direction detector (residual stream, blocks 4-24, denoising step 20)
    both         surface cues + activations
Scored by AUROC on the held-out scene, against normal moving objects and against random background, and
"motion-matched": hallucinated vs moving tokens only within the same band of motion (5 bands of the
hallucinated tokens' change from the previous frame), so motion alone cannot separate them.

    python -m research.detectors.shortcut      # probes on the GPU if there is one
Output: outputs/research/results/shortcut/per_scene.csv
"""

import imageio.v3 as iio
import numpy as np
import torch

from research.data.paths import RESULTS
from research.data.tokens import MOTION_THRESHOLD
from research.detectors import first_scenes as four
from research.detectors.videos import STEP, sources
from research.probe.detectors import direction
from research.probe.linear_probe import auroc, pooled_auroc, train_probe
from research.probe.token_grid import FRAMES_PER_TOKEN, GRID_H, GRID_T, GRID_W, PIXELS_PER_TOKEN

OUT = RESULTS / "shortcut"
SURFACE = ["moving share", "change vs background", "change vs previous frame", "brightness", "texture",
           "time", "row", "column", "distance from centre row", "distance from centre column"]
BANDS = 5


def surface_features(video_path) -> torch.Tensor:
    """(T-1, H, W, len(SURFACE)) pixel cues per token, from the final video (slot 0, the input, dropped)."""
    video = iio.imread(video_path).astype(np.float32) / 255  # (93, 704, 1280, 3)

    def per_token(x):  # (frames, 704, 1280) -> (frames, H, W)
        return x.reshape(len(x), GRID_H, PIXELS_PER_TOKEN, GRID_W, PIXELS_PER_TOKEN).mean((2, 4))

    vs_background = np.abs(video - np.median(video[::4], axis=0)).max(3)
    previous = np.zeros_like(vs_background)
    previous[1:] = np.abs(video[1:] - video[:-1]).max(3)
    gray = video.mean(3)
    cues = [per_token(vs_background > MOTION_THRESHOLD), per_token(vs_background), per_token(previous), per_token(gray), per_token(gray**2)]
    rows, cols = np.meshgrid(np.linspace(0, 1, GRID_H), np.linspace(0, 1, GRID_W), indexing="ij")
    out = np.zeros((GRID_T - 1, GRID_H, GRID_W, len(SURFACE)), np.float32)
    for t in range(1, GRID_T):  # slot t covers frames 4t-3 .. 4t
        frames = slice(FRAMES_PER_TOKEN * t - 3, FRAMES_PER_TOKEN * t + 1)
        moving, background, change, bright, square = (c[frames] for c in cues)
        texture = np.sqrt(np.clip(square.mean(0) - bright.mean(0) ** 2, 0, None))
        out[t - 1] = np.stack([moving.max(0), background.mean(0), change.mean(0), bright.mean(0), texture,
                               np.full_like(rows, t / (GRID_T - 1)), rows, cols, np.abs(rows - 0.5), np.abs(cols - 0.5)], -1)
    return torch.from_numpy(out)


def motion_matched(score: torch.Tensor, motion: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> float:
    """AUROC of positives vs negatives within bands of equal motion, weighted by the positives per band."""
    edges = motion[positive].quantile(torch.linspace(0, 1, BANDS + 1))
    total, weight = 0.0, 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (motion >= lo) & (motion <= hi)
        pos, neg = positive & band, negative & band
        if pos.sum() >= 5 and neg.sum() >= 5:
            keep = pos | neg
            total += auroc(score[keep], pos[keep]) * int(pos.sum())
            weight += int(pos.sum())
    return total / weight if weight else float("nan")


def main():
    torch.set_num_threads(8)  # leave cores for the generation run
    OUT.mkdir(parents=True, exist_ok=True)
    videos = []
    for video, _, run_dir, _, _ in sources():
        video.surface = surface_features(run_dir / "video.mp4").flatten(0, 2)[video.data["index"]]
        video.scene = video.stem
        videos.append(video)
        print(f"[{video.name}] surface cues done", flush=True)
    activations = lambda v: direction(v.traj(STEP)[:, four.STREAM_BLOCKS]).flatten(1)  # noqa: E731
    features = {  # name: (columns of [surface cues, activations], features of a video)
        "surface": (slice(0, len(SURFACE)), lambda v: v.surface),
        "motion": (slice(0, 3), lambda v: v.surface[:, :3]),
        "where/when": (slice(5, len(SURFACE)), lambda v: v.surface[:, 5:]),
        "activations": (slice(len(SURFACE), None), activations),
        "both": (slice(0, None), lambda v: torch.cat([v.surface, activations(v)], 1)),
    }
    # the training tokens of every video, built once; a held-out scene drops its rows, a feature set takes its columns
    tokens = torch.cat([torch.cat([v.surface, activations(v)], 1)[v.labelled(("moving",))] for v in videos])
    labels = torch.cat([v.positive[v.labelled(("moving",))] for v in videos])
    scenes = [v.scene for v in videos]
    owner = torch.cat([torch.full((int(v.labelled(("moving",)).sum()),), i) for i, v in enumerate(videos)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, pooled = [], {name: [] for name in features}
    for scene in sorted(set(scenes)):
        test = [v for v in videos if v.scene == scene and v.positive.any()]
        if not test:
            continue
        train = torch.tensor([s != scene for s in scenes])[owner]
        for name, (cols, feature) in features.items():
            probe = train_probe(tokens[:, cols][train].to(device), labels[train].to(device))
            for v in test:
                score = probe(feature(v).to(device)).cpu()
                motion = v.surface[:, SURFACE.index("change vs previous frame")]
                row = {"scene": v.name, "features": name}
                for negatives in ["moving", "random"]:
                    keep = v.positive | v.data[negatives]
                    row[f"vs {negatives}"] = auroc(score[keep], v.positive[keep])
                keep = v.positive | v.data["moving"]
                if not v.name.startswith(("balls", "domino")):
                    pooled[name].append((score[keep], v.positive[keep]))
                row["vs moving, motion-matched"] = motion_matched(score, motion, v.positive, v.data["moving"])
                rows.append(row)
                print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
    four.write_csv(rows, OUT / "per_scene.csv")
    for name in features:
        mine = [r for r in rows if r["features"] == name]
        print(name, {k: round(float(np.nanmean([r[k] for r in mine])), 3) for k in mine[0] if k.startswith("vs")},
              "pooled over new scenes, vs moving:", round(pooled_auroc(pooled[name]), 3), flush=True)


if __name__ == "__main__":
    main()
