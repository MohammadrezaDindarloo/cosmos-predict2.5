"""3D picture of the activation stream over blocks and time at a hallucination.

For one labelled video, at denoising step 20, every block 0-27 and every token slot (4 frames): how much the
activations change from the slot before, 1 - cos(h_t, h_t-1) per token, divided by that block's typical
change in the video (its median over all tokens, so blocks are comparable: 1 = typical), averaged over
    left    the tokens inside the event's box (all slots, so before, during and after the event)
    middle  normal moving-object tokens of the same video (the reference)
    right   left minus middle
The event's frames are marked on the time axis; below, the right panel again as a flat map.

    python -m research.experiments.stream.figure mechanics_72
Output: outputs/research/stream/<stem>.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from research.experiments.four_steps import analyze as four
from research.experiments.phyground_scan import analyze as scan
from research.experiments.phyground_scan.record import LABELS, RECORDED
from research.experiments.phyground.labels import entry
from research.probe.token_grid import GRID_H, GRID_W, frame_to_t

OUT = four.OUT.parent / "stream"
STEP = 20
BLUE = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#1b64be", "#84b9f3", "#efefef", "#f3a08c", "#c33a1f"])


def change(stem: str) -> np.ndarray:
    """(28 blocks, 23 slots, H, W): 1 - cosine between each token and the same place one slot earlier."""
    acts = torch.load(RECORDED / stem / "seed0" / "activations.pt", mmap=True)["activations"]
    out = []
    for block in range(28):
        x = acts[(STEP, block)].float()
        x = x / x.norm(dim=-1, keepdim=True)
        out.append((1 - (x[1:] * x[:-1]).sum(-1)).numpy())
    return np.stack(out)


def masks(stem: str) -> tuple[np.ndarray, np.ndarray]:
    """(23, H, W) event box tokens (every slot) and normal moving-object tokens."""
    video = scan.ScanVideo(stem)
    box = np.zeros(23 * GRID_H * GRID_W, bool)
    moving = np.zeros_like(box)
    index = video.data["index"].numpy()
    box[index[video.data["track"].numpy() >= 0]] = True
    moving[index[video.data["moving"].numpy()]] = True
    return box.reshape(23, GRID_H, GRID_W), moving.reshape(23, GRID_H, GRID_W)


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "mechanics_72"
    OUT.mkdir(parents=True, exist_ok=True)
    c = change(stem)
    c = c / np.median(c.reshape(28, -1), axis=1)[:, None, None, None]  # 1 = the block's typical change
    box, moving = masks(stem)
    at_event = np.stack([[c[b, t][box[t]].mean() for t in range(23)] for b in range(28)])
    normal = np.stack([[c[b, t][moving[t]].mean() if moving[t].any() else np.nan for t in range(23)] for b in range(28)])
    event = entry(stem, 0, LABELS)["events"][0]
    first, last = frame_to_t(event["frames"][0]), frame_to_t(event["frames"][1])

    slots = np.arange(1, 24)
    frames = 4 * slots  # last frame of each slot
    T, B = np.meshgrid(frames, np.arange(28))
    top = np.nanmax([at_event, normal])
    fig = plt.figure(figsize=(18, 11), dpi=150)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.6, 1])
    diff = at_event - normal
    span = np.nanmax(abs(diff))
    panels = [
        (at_event, "At the hallucination (inside the label box)", BLUE, plt.Normalize(0, top)),
        (normal, "Normal moving objects, same video", BLUE, plt.Normalize(0, top)),
        (diff, "Difference (hallucination minus normal)", DIVERGING, TwoSlopeNorm(0, -span, span)),
    ]
    for i, (z, title, cmap, norm) in enumerate(panels):
        ax = fig.add_subplot(grid[0, i], projection="3d")
        ax.plot_surface(T, B, np.nan_to_num(z), facecolors=cmap(norm(np.nan_to_num(z))), rstride=1, cstride=1, linewidth=0.2, edgecolor="#ffffff55", shade=False)
        zlo = min(0, np.nanmin(z))
        for slot in range(first, last + 1):  # the event's slots, as a band on the floor
            ax.plot([4 * slot] * 2, [0, 27], [zlo] * 2, color="#c33a1f", linewidth=2.5)
        ax.set_xlabel("frame (time)", labelpad=8)
        ax.set_ylabel("block (depth)", labelpad=8)
        ax.set_zlabel("change vs 4 frames earlier\n(1 = typical for the block)" if i < 2 else "difference", labelpad=10)
        ax.set_title(title, fontsize=11, pad=4)
        ax.view_init(elev=28, azim=-58)
        if i < 2:
            ax.set_zlim(0, top)
    flat = fig.add_subplot(grid[1, :])
    image = flat.imshow(diff, origin="lower", aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -span, span), extent=(2, 94, -0.5, 27.5))
    flat.axvspan(event["frames"][0], event["frames"][1], ymin=0, ymax=1, fill=False, edgecolor="#c33a1f", linewidth=2)
    flat.set_xlabel("frame (time)")
    flat.set_ylabel("block (depth)")
    flat.set_title("Difference as a map: red = activations change more at the hallucination than on normal moving objects (red frame = labelled event)", fontsize=11)
    fig.colorbar(image, ax=flat, fraction=0.02, pad=0.01)
    fig.suptitle(f"{stem}: {event['description']} (frames {event['frames'][0]}-{event['frames'][1]}, red lines on the floor)  ·  denoising step {STEP}", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    print(OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
