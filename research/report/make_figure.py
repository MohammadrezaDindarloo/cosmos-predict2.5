"""Figures for the report.

fig_locality.pdf: the locality test (bus sign erased) in 4 rows x 3 columns:
    row 1: video generated from the original image
    row 2: video generated from the image with the sign erased (same seed)
    row 3: per-token activation change between the two runs in the first block (block 0)
    row 4: the same in the last block (block 27); both at the first denoising step

fig_map.pdf: block x time map (detectors/stream_map): AUROC of one detector per block and moment.
fig_scanner.pdf: where the scanner (detectors/scanner --random 8) looks at hallucinations picked at random.
fig_time.pdf: the scanner's frame score around the onset vs clean videos (review page data, videos.frame_model).

    source cosmos_env.sh
    python -m research.report.make_figure      # writes the three figures into research/report/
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
HERE = Path(__file__).parent
OUT = HERE / "fig_locality.pdf"
SHOW_T = [0, 6, 23]  # token time slots (t=0 is the input image, t=23 the last frames)
STEP, BLOCKS = 0, [0, 27]


def locality():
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


def stream_map():
    """Rows = blocks 1-27, columns = 4-frame steps around the onset; colour = AUROC (0.5 = guessing)."""
    import csv

    import numpy as np

    from research.detectors.stream_map import OUT as MAP

    rows = list(csv.DictReader((MAP / "auroc.csv").open()))
    cols = [c for c in rows[0] if c != "block"]
    a = np.array([[float(r[c]) for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    im = ax.imshow(a, cmap="Blues", vmin=0.5, vmax=0.85, aspect="auto")
    offsets = [int(c.split()[1]) * 4 for c in cols]
    ax.set_xticks(range(len(cols)), ["onset" if o == 0 else f"{o:+d}" for o in offsets])
    ax.set_yticks(range(0, len(rows), 3), [rows[i]["block"] for i in range(0, len(rows), 3)])
    ax.set_xlabel("frames from the hallucination's onset")
    ax.set_ylabel("block")
    j0 = offsets.index(0)
    ax.add_patch(plt.Rectangle((j0 - 0.5, -0.5), 1, len(rows), fill=False, ec="black", lw=0.8))
    b, j = np.unravel_index(a.argmax(), a.shape)
    ax.text(j, b, f"{a[b, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="AUROC")
    fig.savefig(HERE / "fig_map.pdf", bbox_inches="tight", pad_inches=0.01)


def scanner(examples: int = 6):
    """The frame at each picked onset, colour = the best box over each token (scaled per frame), white = the most
    suspicious box (what the scanner reports), green = the labelled box. The same pick as the review page."""
    import random

    from research.detectors import frames
    from research.detectors import scanner as scan
    from research.detectors.videos import sources

    found = sorted(frames.OUT.glob("looks_scanner_random_seed*.pt"))
    looks = torch.load(found[len(found) // 2])
    picked = random.Random(0).sample(looks, examples)
    masks, where = scan.boxes()
    run_dirs = {v.name: d for v, _, d, *_ in sources()}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.55), gridspec_kw={"wspace": 0.03, "hspace": 0.16})
    for ax, look in zip(axes.flat, picked):
        frame = iio.imread(run_dirs[look["video"]] / "video.mp4", index=4 * look["slot"] - 1)
        s = look["scores"].float()
        s = (s - s.min()) / (s.max() - s.min())
        heat = torch.where(masks, s[:, None], torch.tensor(0.0)).max(0).values.view(44, 80).numpy()
        ax.imshow(frame.mean(-1), cmap="gray", extent=(0, 80, 44, 0))
        ax.imshow(heat, cmap="inferno", alpha=0.5, extent=(0, 80, 44, 0), vmin=0, vmax=1)
        r = look["box"].any(1).nonzero().squeeze(1)
        c = look["box"].any(0).nonzero().squeeze(1)
        ax.add_patch(plt.Rectangle((int(c[0]), int(r[0])), int(c[-1]) - int(c[0]) + 1, int(r[-1]) - int(r[0]) + 1, fill=False, ec="#00e08a", lw=1.2))
        y, x, h, w = where[int(look["scores"].float().argmax())]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="white", lw=1.2))
        inside = bool(look["box"][y + h // 2, x + w // 2])
        ax.set_title(f"frames {4 * look['slot'] - 3}-{4 * look['slot']}: {'found' if inside else 'missed'}", fontsize=7, pad=2,
                     color="#007a4d" if inside else "#c0282d")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(HERE / "fig_scanner.pdf", bbox_inches="tight", pad_inches=0.01, dpi=200)


def through_time():
    """The scanner's frame score lined up on each onset (mean, middle half) against clean videos at the same moments."""
    from research.views.review.videos import frame_model

    f = frame_model()
    x = f["offsets"]
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for kind, colour, name in [("clean", "#8a939c", "clean videos, same moments"), ("box", "#00a86b", "frames with a hallucination")]:
        m = [v[0] if v else None for v in f["aligned"][kind]]
        lo = [v[1] if v else None for v in f["aligned"][kind]]
        hi = [v[2] if v else None for v in f["aligned"][kind]]
        ax.fill_between(x, lo, hi, color=colour, alpha=0.18, lw=0)
        ax.plot(x, m, color=colour, lw=1.5, marker="o", ms=2.5, label=name)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xticks([o for o in x if o % 8 == 0], ["onset" if o == 0 else f"{o:+d}" for o in x if o % 8 == 0])
    ax.set_xlabel("frames from the hallucination's onset")
    ax.set_ylabel("scanner score")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "fig_time.pdf", bbox_inches="tight", pad_inches=0.01)
    print(f["best"], f["events"])


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 8})
    locality()
    stream_map()
    scanner()
    through_time()
    print(f"saved figures in {HERE}")


if __name__ == "__main__":
    main()
