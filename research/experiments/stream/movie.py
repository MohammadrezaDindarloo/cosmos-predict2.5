"""Movie of the activation stream at a hallucination: one movie frame per video frame, four panels.

    top left      the generated video, label box drawn (bright while the event is on)
    top right     where the activations jump: per token, change vs 4 frames earlier, deep blocks 20-27
                  (each block divided by its typical change, 1 = typical), whole frame
    bottom left   that change in every block 0-27 at this moment: inside the label box vs normal moving objects
    bottom right  the block x time difference map of figure.py, with a cursor at this moment
Same quantity as figure.py (denoising step 20).

    python -m research.experiments.stream.movie mechanics_72
Output: outputs/research/stream/<stem>.mp4 and .gif
"""

import sys

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from research.experiments.phyground.labels import entry  # noqa: E402
from research.experiments.phyground_scan.record import LABELS, RECORDED  # noqa: E402
from research.experiments.stream.figure import BLUE, DIVERGING, OUT, change, masks  # noqa: E402
from research.probe.token_grid import frame_to_t  # noqa: E402

DEEP = slice(20, 28)
HALLUCINATION, NORMAL = "#f47230", "#257de0"  # categorical slots 2 and 1


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "mechanics_72"
    video = iio.imread(RECORDED / stem / "seed0" / "video.mp4")
    c = change(stem)
    c = c / np.median(c.reshape(28, -1), axis=1)[:, None, None, None]
    box, moving = masks(stem)
    at_event = np.array([[c[b, t][box[t]].mean() for t in range(23)] for b in range(28)])
    normal = np.array([[c[b, t][moving[t]].mean() if moving[t].any() else np.nan for t in range(23)] for b in range(28)])
    diff = at_event - normal
    span = np.nanmax(abs(diff))
    deep = c[DEEP].mean(0)  # (23, H, W)
    event = entry(stem, 0, LABELS)["events"][0]
    x0, y0, x1, y1 = event["box"]
    top_bar = np.nanmax([at_event, normal])

    fig = plt.figure(figsize=(14, 8.4), dpi=100)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.28, wspace=0.12, left=0.06, right=0.98, top=0.9, bottom=0.07)
    ax_video, ax_map = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_bars, ax_time = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    frames = []
    for f in range(len(video)):
        t = frame_to_t(f)  # token slot; slot 0 is the input frame (no change yet)
        on = event["frames"][0] <= f <= event["frames"][1]
        for ax in (ax_video, ax_map, ax_bars, ax_time):
            ax.clear()
        ax_video.imshow(video[f])
        ax_video.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=HALLUCINATION, linewidth=3.5 if on else 1.2, linestyle="-" if on else "--"))
        ax_video.set_title(f"video, frame {f}" + ("  ·  HALLUCINATION\n" + event["description"] if on else "\n"), fontsize=10, color="#c33a1f" if on else "black")
        ax_video.axis("off")

        ax_map.imshow(deep[t - 1] if t else np.zeros_like(deep[0]), cmap=BLUE, vmin=0, vmax=4, extent=(0, 1280, 704, 0))
        ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=HALLUCINATION, linewidth=2))
        ax_map.set_title("where the activations jump (deep blocks 20-27)\nchange vs 4 frames earlier, 1 = typical", fontsize=10)
        ax_map.axis("off")

        blocks = np.arange(28)
        if t:
            ax_bars.bar(blocks - 0.2, at_event[:, t - 1], width=0.38, color=HALLUCINATION, label="inside the label box")
            ax_bars.bar(blocks + 0.2, normal[:, t - 1], width=0.38, color=NORMAL, label="normal moving objects")
        ax_bars.set_ylim(0, top_bar)
        ax_bars.set_xlim(-0.8, 27.8)
        ax_bars.set_xlabel("block (depth)")
        ax_bars.set_ylabel("change vs 4 frames earlier (1 = typical)")
        ax_bars.set_title("the stream through the blocks at this moment", fontsize=10)
        if t:
            ax_bars.legend(loc="upper left", fontsize=9, frameon=False)
        ax_bars.grid(axis="y", color="#e6e6e6")
        ax_bars.set_axisbelow(True)

        ax_time.imshow(diff, origin="lower", aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -span, span), extent=(2, 94, -0.5, 27.5))
        ax_time.axvspan(*event["frames"], fill=False, edgecolor="#c33a1f", linewidth=1.5)
        ax_time.axvline(f, color="black", linewidth=2)
        ax_time.set_xlabel("frame (time)")
        ax_time.set_ylabel("block (depth)")
        ax_time.set_title("box minus normal over the whole video (red = more change at the hallucination)", fontsize=10)

        fig.suptitle(f"{stem}: the activation stream at a hallucination  ·  denoising step 20", fontsize=12)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    OUT.mkdir(parents=True, exist_ok=True)
    frames = np.stack(frames)
    h, w = (np.array(frames.shape[1:3]) // 16) * 16
    iio.imwrite(OUT / f"{stem}.mp4", frames[:, :h, :w], fps=6, codec="libx264")
    iio.imwrite(OUT / f"{stem}.gif", frames[:, ::2, ::2], duration=1000 / 6, loop=0)
    print(OUT / f"{stem}.mp4")


if __name__ == "__main__":
    main()
