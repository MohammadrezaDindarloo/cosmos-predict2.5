"""Figures for the four-step analysis (reads the CSVs written by analyze.py).

    fig0_shortcut.png    trained against background only vs also against moving objects (object detector?)
    fig1_denoising.png   detector AUROC at denoising steps 1, 15, 20, 35   (when in the denoising?)
    fig2_network.png     linear probe AUROC for every (step, block)        (where in the network?)
    fig3_video_time.png  detector score at each event's place, per slot    (when in the video?)
    fig4_shared.png      same hallucination direction in both scenes?
    fig6_visible.jpg     each event cropped from the model's predicted video at every step (when is it visible?)
    fig5_maps.png        detector map on the predicted frame, per event and step (what it looks like)

    python -m research.experiments.four_steps.figures
"""

import csv
from collections import defaultdict

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from research.experiments.four_steps.analyze import ANALYSIS, Video, held_out_detector, load_videos
from research.experiments.four_steps.dataset import DIM, LABELS
from research.experiments.four_steps.run import OUT, STEPS
from research.experiments.phyground.labels import events
from research.experiments.step_sweep.analyze import visibility_sheets
from research.experiments.step_sweep.run import BLOCKS
from research.probe.recorder import random_projection
from research.probe.token_grid import GRID_H, GRID_W, PIXELS_PER_TOKEN, frame_to_t

# Reference palette (dataviz skill): categorical slots for detectors, one blue ramp for the ordered steps.
DETECTOR_COLORS = {"direction": "#257de0", "region": "#f47230", "motion (BiLSTM)": "#00b894", "all three": "#191919"}
STEP_COLORS = dict(zip(STEPS, ["#b7d3f5", "#6fa8ec", "#257de0", "#0b3f80"]))
GRAY, TEXT_SECONDARY = "#9c9c9c", "#666666"
METRICS = ["leave-one-out vs random", "leave-one-out vs moving", "cross-scene vs random", "cross-scene vs moving"]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": "#191919"})


def read_csv(name: str) -> list[dict]:
    with open(ANALYSIS / name) as f:
        return [{k: (v if k in ("feature", "detector", "video", "event", "trained against") else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def chance_line(ax):
    ax.axhline(0.5, color=GRAY, lw=1, ls=":", zorder=0)
    ax.text(ax.get_xlim()[1], 0.5, " chance", va="center", ha="left", color=TEXT_SECONDARY, fontsize=8)


def fig_shortcut():
    rows = read_csv("shortcut.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    colors = {"random": "#257de0", "random + moving": "#f47230"}
    for ax, protocol in zip(axes, ["leave-one-out", "cross-scene"]):
        for trained, color in colors.items():
            for negatives, style in [("random", "-"), ("moving", "--")]:
                points = [(r["step"], r[f"{protocol} vs {negatives}"]) for r in rows if r["trained against"] == trained and f"{protocol} vs {negatives}" in r]
                if points:
                    ax.plot(*zip(*points), color=color, ls=style, lw=2, marker="o", ms=5, label=f"trained vs {trained}; tested vs {negatives}")
        ax.set(title=protocol, xlabel="denoising step (of 36)", xticks=STEPS, ylim=(0.3, 1.0))
        chance_line(ax)
    axes[0].set_ylabel("AUROC (direction detector)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("Object detector or hallucination detector? (dashed = tested against other moving objects)", x=0.01, y=1.04, ha="left")
    fig.savefig(ANALYSIS / "fig0_shortcut.png", dpi=160, bbox_inches="tight")


def fig_denoising():
    rows = read_csv("detectors.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, metric in zip(axes, METRICS):
        for name, color in DETECTOR_COLORS.items():
            points = [(r["step"], r[metric]) for r in rows if r["detector"] == name]
            ax.plot(*zip(*points), color=color, lw=2, marker="o", ms=5, label=name)
        ax.set(title=metric, xlabel="denoising step (of 36)", xticks=STEPS, ylim=(0.4, 1.0))
        chance_line(ax)
    axes[0].set_ylabel("AUROC (hallucinated vs normal tokens)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("When in the denoising can the hallucination be read? (trajectory detectors, tested on unseen videos)", x=0.01, y=1.04, ha="left")
    fig.savefig(ANALYSIS / "fig1_denoising.png", dpi=160, bbox_inches="tight")


def fig_network():
    rows = read_csv("grid.csv")
    fig, axes = plt.subplots(2, 4, figsize=(14, 4.6), sharex=True, sharey=True)
    for i, feature in enumerate(["direction", "motion"]):
        for j, metric in enumerate(METRICS):
            grid = np.full((len(STEPS), len(BLOCKS)), np.nan)
            for r in rows:
                if r["feature"] == feature:
                    grid[STEPS.index(int(r["step"])), int(r["block"])] = r[metric]
            im = axes[i, j].imshow(grid, vmin=0.5, vmax=1.0, cmap="Blues", aspect="auto")
            axes[i, j].set(yticks=range(len(STEPS)), yticklabels=STEPS)
            if i == 0:
                axes[i, j].set_title(metric)
            if i == 1:
                axes[i, j].set_xlabel("DiT block")
        axes[i, 0].set_ylabel(f"{feature}\ndenoising step")
    fig.colorbar(im, ax=axes, label="AUROC (linear probe on one block)", shrink=0.8)
    fig.suptitle("Where in the network is the hallucination readable? (white = chance)", x=0.01, y=1.0, ha="left")
    fig.savefig(ANALYSIS / "fig2_network.png", dpi=160, bbox_inches="tight")


def fig_video_time():
    rows = read_csv("timeline.csv")
    curves = defaultdict(list)
    for r in rows:
        curves[(r["video"], r["event"])].append(r)
    keys = sorted({k for k in curves})
    fig, axes = plt.subplots(2, (len(keys) + 1) // 2, figsize=(3.2 * ((len(keys) + 1) // 2), 5.4), sharey=True, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        first, last = curves[key][0]["first_frame"], curves[key][0]["last_frame"]
        ax.axvspan(first, last, color="#f2a600", alpha=0.25, lw=0)
        for step in STEPS:
            points = sorted((4 * r["slot"] - 1.5, r["score"]) for r in curves[key] if r["step"] == step)  # slot -> its middle frame
            ax.plot(*zip(*points), color=STEP_COLORS[step], lw=2, label=f"step {step}")
        ax.set(title=f"{key[0]}: {key[1].split(' ', 1)[1]}", xlim=(0, 93), ylim=(0.3, 1.02), xlabel="video frame")
        ax.axhline(0.5, color=GRAY, lw=1, ls=":", zorder=0)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("detector score at the event's place\n(share of normal moving objects it beats)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("When in the video does the detector fire? (yellow = labelled hallucination frames)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ANALYSIS / "fig3_video_time.png", dpi=160, bbox_inches="tight")


def fig_shared():
    rows = read_csv("shared.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for step in STEPS:
        points = [(r["block"], r["cosine"]) for r in rows if r["step"] == step]
        ax.plot(*zip(*points), color=STEP_COLORS[step], lw=2, label=f"step {step}")
    blocks = sorted({r["block"] for r in rows})
    chance = [max(r["chance"] for r in rows if r["block"] == b) for b in blocks]
    ax.fill_between(blocks, [-c for c in chance], chance, color=GRAY, alpha=0.25, lw=0, label="chance (shuffled labels, 95%)")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set(xlabel="DiT block", ylabel="cosine(balls direction, domino direction)")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(ANALYSIS / "fig4_shared.png", dpi=160, bbox_inches="tight")


def slot_trajectories(video: Video, step: int, slot: int, projection: torch.Tensor) -> torch.Tensor:
    """All 3520 tokens of one slot, every block, projected like the dataset: (H*W, 28, 256)."""
    acts = torch.load(OUT / video.stem / f"seed{video.seed}" / "activations.pt", mmap=True)["activations"]
    return torch.stack([acts[(step, b)][slot].flatten(0, 1).float() @ projection for b in BLOCKS], 1)


def fig_maps(videos: list[Video]):
    """Rows: events. Columns: denoising steps. Each cell: the model's predicted frame at that step, with the
    held-out detector's score map on top (bright = beats more normal tokens) and the label box."""
    projection = random_projection(DIM, seed=0)
    cells = [(v, e) for v in videos for e in events(v.stem, v.seed, LABELS)]
    fig, axes = plt.subplots(len(cells), len(STEPS), figsize=(2.6 * len(STEPS), 1.55 * len(cells)), squeeze=False)
    for j, step in enumerate(STEPS):
        detectors = {v.name: held_out_detector(videos, v, step) for v in videos if v.positive.any()}
        for i, (video, e) in enumerate(cells):
            frame = sum(e["frames"]) // 2
            image = iio.imread(OUT / video.stem / f"seed{video.seed}" / "predicted" / f"step{step:02d}.mp4", index=frame)
            score, share_beaten = detectors[video.name]
            heat = share_beaten(score(slot_trajectories(video, step, frame_to_t(frame), projection))).reshape(GRID_H, GRID_W).numpy()
            heat = np.kron(heat, np.ones((PIXELS_PER_TOKEN, PIXELS_PER_TOKEN)))
            ax = axes[i, j]
            ax.imshow(image)
            overlay = np.zeros((*heat.shape, 4))
            overlay[..., 0], overlay[..., 3] = 0.93, np.clip((heat - 0.8) * 4, 0, 0.8)  # red, stronger = beats more
            ax.imshow(overlay)
            x0, y0, x1, y1 = e["box"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00b894", lw=1.2))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"step {step}")
            if j == 0:
                ax.set_ylabel(f"{video.name}\n{e['type']} f{frame}", fontsize=8)
        print(f"maps step {step} done", flush=True)
    fig.suptitle("Detector map on the model's predicted frame at the event (green box = label; red = more unusual than 80-100% of normal moving objects)", x=0.01, y=1.0, ha="left")
    fig.tight_layout()
    fig.savefig(ANALYSIS / "fig5_maps.png", dpi=130, bbox_inches="tight")


def fig_visible():
    """Stack the per-event crops (predicted video at each step + final video) into one image."""
    visibility_sheets(OUT, STEPS, ANALYSIS / "visible", LABELS, margin=96)
    sheets = [Image.open(p) for p in sorted((ANALYSIS / "visible").glob("*.jpg"))]
    out = Image.new("RGB", (max(s.width for s in sheets), sum(s.height for s in sheets)), "white")
    y = 0
    for sheet in sheets:
        out.paste(sheet, (0, y))
        y += sheet.height
    out.save(ANALYSIS / "fig6_visible.jpg", quality=90)


def main():
    torch.set_num_threads(8)
    fig_shortcut()
    fig_denoising()
    fig_network()
    fig_video_time()
    fig_shared()
    fig_visible()
    fig_maps(load_videos())


if __name__ == "__main__":
    main()
