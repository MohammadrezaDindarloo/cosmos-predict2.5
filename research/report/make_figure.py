"""Figure for the one-page report: the locality test (bus sign erased) in 3 rows x 4 columns.

    row 1: video generated from the original image
    row 2: video generated from the image with the sign erased (same seed)
    row 3: per-token activation change between the two runs in the first block (block 0)
    row 4: the same in the last block (block 27); both at the first denoising step

    source cosmos_env.sh
    python -m research.report.make_figure      # writes research/report/fig_locality.pdf
"""

from pathlib import Path

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from research.archive.locality_test.analyze import relative_change
from research.data.paths import ARCHIVE
from research.probe.token_grid import FRAMES_PER_TOKEN, pixel_box_to_tokens

RUNS = ARCHIVE / "locality_test"
OUT = Path(__file__).parent / "fig_locality.pdf"
SHOW_T = [0, 6, 23]  # token time slots (t=0 is the input image, t=23 the last frames)
STEP, BLOCKS = 0, [0, 27]


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 8})
    acts = {n: torch.load(RUNS / n / "activations.pt", mmap=True) for n in ("original", "sign_erased")}
    changes = [relative_change(acts["original"]["activations"][(STEP, b)],
                               acts["sign_erased"]["activations"][(STEP, b)]) for b in BLOCKS]
    vmax = torch.quantile(changes[-1].flatten()[::31], 0.995).item()  # same colour scale for both rows
    videos = {n: iio.imread(RUNS / n / "video.mp4") for n in acts}
    x0, y0, x1, y1 = acts["original"]["sign_box"]
    h, w = pixel_box_to_tokens(x0, y0, x1, y1)

    fig, axes = plt.subplots(4, len(SHOW_T), figsize=(5.4, 3.6), gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    labels = ["Original", "Sign erased"] + [f"Block {b}\nstep 1" for b in BLOCKS]  # denoising step 1 = index 0
    for col, t in enumerate(SHOW_T):
        frame = t * FRAMES_PER_TOKEN if t else 0
        for row, name in enumerate(videos):
            axes[row, col].imshow(videos[name][frame])
            if t == 0:  # mark the edited region on the input image only (the bus moves later)
                axes[row, col].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.8))
        for row, change in enumerate(changes, start=2):
            axes[row, col].imshow(change[t], vmin=0, vmax=vmax, cmap="magma")
            axes[row, col].add_patch(plt.Rectangle((w.start - 0.5, h.start - 0.5), w.stop - w.start,
                                                   h.stop - h.start, fill=False, ec="cyan", lw=0.8))
        axes[0, col].set_title("input image" if t == 0 else f"generated frame {frame}", fontsize=8, pad=2)
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
