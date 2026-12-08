"""Step sweep analysis: at which (denoising step, block) can a linear probe read the hallucination,
and is that before the hallucination is visible in the model's predicted video?

1. Probe AUROC for every (step, block), with the paper's two features
   (Damirchi et al. 2026: direction h/|h| and motion h_b - h_{b-1}, read at the labelled tokens):
     within scene: balls-collide; train on one hallucinated + one clean seed, test on the other pair (both ways)
     across scene: train on all 4 balls-collide seeds, test on the 4 block-domino seeds
2. Visibility sheets: for each labelled hallucination, the predicted video at every recorded step,
   cropped around the hallucination at its middle frame, next to the final video.

Labels come from experiments/phyground/labels.json (same inputs and seeds, so the same videos).

    python -m research.experiments.step_sweep.analyze
Writes outputs/research/step_sweep/analysis/{auroc.csv, auroc.png, visible/*.jpg}
"""

import json
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from research.experiments.step_sweep.run import BLOCKS, INPUTS, OUT, SEEDS, STEPS
from research.probe.linear_probe import auroc, train_probe
from research.probe.token_grid import GRID_H, GRID_T, GRID_W, frame_to_t, pixel_box_to_tokens

LABELS = Path("research/experiments/phyground/labels.json")
ANALYSIS = OUT / "analysis"
BALLS, BLOCKS_SCENE = INPUTS
WITHIN_FOLDS = [([0, 1], [3, 2]), ([3, 2], [0, 1])]  # (train, test) seeds of balls-collide
NEGATIVE_FRACTION = 0.25  # keep a fixed random quarter of the normal tokens (AUROC is unchanged in expectation)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def events(stem: str, seed: int) -> list[dict]:
    """Labelled hallucinations of one video ([] if clean)."""
    label = json.loads(LABELS.read_text())[stem][f"seed{seed}"]
    return [] if label == "clean" else [e for e in label if e["frames"] and e["box"]]


def token_labels(stem: str, seed: int) -> torch.Tensor:
    """(T-1, H, W) bool, True on hallucinated tokens. Slot 0 (the input image) is left out everywhere."""
    y = torch.zeros(GRID_T, GRID_H, GRID_W, dtype=torch.bool)
    for e in events(stem, seed):
        h, w = pixel_box_to_tokens(*e["box"])
        t = slice(frame_to_t(e["frames"][0]), frame_to_t(e["frames"][1]) + 1)
        y[t, h, w] = True
    return y[1:]


class Video:
    """Labels and recorded activations of one run, with a fixed subsample of negative tokens."""

    def __init__(self, stem: str, seed: int):
        self.acts = torch.load(OUT / stem / f"seed{seed}/activations.pt", mmap=True)["activations"]
        y = token_labels(stem, seed).flatten()
        keep = torch.rand(y.shape, generator=torch.Generator().manual_seed(seed)) < NEGATIVE_FRACTION
        self.index = torch.nonzero(y | keep).squeeze(1)
        self.y = y[self.index].to(DEVICE)

    def tokens(self, step: int, block: int) -> torch.Tensor:
        return self.acts[(step, block)][1:].flatten(0, 2)[self.index].to(DEVICE).float()

    def features(self, step: int, block: int) -> dict[str, torch.Tensor]:
        h = self.tokens(step, block)
        feats = {"direction": h / h.norm(dim=1, keepdim=True)}
        if block > 0:
            feats["motion"] = h - self.tokens(step, block - 1)
        return feats


def probe_auroc(train: list, test: list, name: str) -> float:
    """Train on (features, labels) pairs, return AUROC on the test pairs."""
    probe = train_probe(torch.cat([f[name] for f, _ in train]), torch.cat([y for _, y in train]))
    return auroc(probe(torch.cat([f[name] for f, _ in test])), torch.cat([y for _, y in test]))


def auroc_table(videos: dict) -> list[dict]:
    rows = []
    for step in STEPS:
        for block in BLOCKS:
            feats = {key: (v.features(step, block), v.y) for key, v in videos.items()}
            row = {"step": step, "block": block}
            for name in ["direction", "motion"]:
                if name not in feats[(BALLS, 0)][0]:
                    continue
                within = [probe_auroc([feats[(BALLS, s)] for s in tr], [feats[(BALLS, s)] for s in te], name) for tr, te in WITHIN_FOLDS]
                row[f"within_{name}"] = sum(within) / len(within)
                row[f"across_{name}"] = probe_auroc([feats[(BALLS, s)] for s in SEEDS], [feats[(BLOCKS_SCENE, s)] for s in SEEDS], name)
            rows.append(row)
            print(", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    return rows


def plot(rows: list[dict]):
    columns = ["within_direction", "within_motion", "across_direction", "across_motion"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, column in zip(axes, columns):
        grid = np.full((len(STEPS), len(BLOCKS)), np.nan)
        for r in rows:
            grid[STEPS.index(r["step"]), r["block"]] = r.get(column, np.nan)
        im = ax.imshow(grid, vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set(title=column.replace("_", ", "), xlabel="block", yticks=range(len(STEPS)), yticklabels=STEPS)
    axes[0].set_ylabel("denoising step")
    fig.colorbar(im, ax=axes, label="probe AUROC")
    fig.savefig(ANALYSIS / "auroc.png", dpi=150, bbox_inches="tight")


def visibility_sheets(margin: int = 48, size: int = 200):
    """One image per labelled hallucination: crop at its middle frame, predicted video per step + final."""
    (ANALYSIS / "visible").mkdir(parents=True, exist_ok=True)
    for stem in INPUTS:
        for seed in SEEDS:
            run_dir = OUT / stem / f"seed{seed}"
            for i, e in enumerate(events(stem, seed)):
                frame = sum(e["frames"]) // 2
                x0, y0, x1, y1 = e["box"]
                crop = (max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, 1280), min(y1 + margin, 704))
                paths = [(f"step {s}", run_dir / "predicted" / f"step{s:02d}.mp4") for s in STEPS] + [("final", run_dir / "video.mp4")]
                tiles = [Image.fromarray(iio.imread(path, index=frame)).crop(crop) for _, path in paths]
                for tile in tiles:
                    tile.thumbnail((size, size))
                width, height = tiles[0].size
                sheet = Image.new("RGB", (width * len(paths), height + 16), "white")
                draw = ImageDraw.Draw(sheet)
                for j, ((name, _), tile) in enumerate(zip(paths, tiles)):
                    sheet.paste(tile, (j * width, 16))
                    draw.text((j * width + 4, 2), name, fill="black")
                kind = e["type"].split()[0].replace("/", "-")
                sheet.save(ANALYSIS / "visible" / f"{stem[:40]}_seed{seed}_{i}_{kind}_f{frame}.jpg", quality=90)


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    visibility_sheets()
    videos = {(stem, seed): Video(stem, seed) for stem in INPUTS for seed in SEEDS}
    rows = auroc_table(videos)
    keys = list(rows[-1].keys())
    lines = [",".join(keys)] + [",".join(f"{r.get(k, float('nan')):.4f}" if k not in ("step", "block") else str(r[k]) for k in keys) for r in rows]
    (ANALYSIS / "auroc.csv").write_text("\n".join(lines) + "\n")
    plot(rows)


if __name__ == "__main__":
    main()
