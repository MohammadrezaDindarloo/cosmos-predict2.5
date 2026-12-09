"""Locality test, step 2: where do the activations change when we erase the sign?

Per token we compute the relative change of the block output (2048 features):
    change = ||a_original - a_other|| / ||a_original||
    other = sign_erased      -> effect of the edit
    other = original_repeat  -> noise floor (should be ~0 if the GPU run is deterministic)

Writes to outputs/research/archive/locality_test/analysis/:
    summary.csv            mean change inside vs outside the sign tokens, per step and block
    heatmaps_step{S}.png   change maps on the token grid (sign box drawn in cyan)

    python -m research.archive.locality_test.analyze
"""

import csv

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from research.data.paths import ARCHIVE
from research.probe.token_grid import FRAMES_PER_TOKEN, pixel_box_to_tokens, region_mask

RUNS = ARCHIVE / "locality_test"
OUT = RUNS / "analysis"
SHOW_T = [0, 1, 3, 6, 12, 23]  # token time slots to plot; t=0 is the input image
EARLY_T = slice(1, 6)  # generated frames 1-20: the bus has barely moved, so the sign is still in its box


def relative_change(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(T, H, W, D) x 2 -> (T, H, W)"""
    a, b = a.float(), b.float()
    return (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)


def load(name: str) -> dict:
    return torch.load(RUNS / name / "activations.pt")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original, repeat, erased = load("original"), load("original_repeat"), load("sign_erased")
    blocks, steps = original["blocks"], original["steps"]

    # Token regions: the sign, and "outside" = everything except the sign plus a 1-token margin
    h, w = pixel_box_to_tokens(*original["sign_box"])
    inside = region_mask(h, w)
    outside = ~region_mask(slice(h.start - 1, h.stop + 1), slice(w.start - 1, w.stop + 1))

    videos = {name: iio.imread(RUNS / name / "video.mp4") for name in ("original", "sign_erased")}

    rows = []
    for step in steps:
        fig, axes = plt.subplots(2 + len(blocks), len(SHOW_T), figsize=(3 * len(SHOW_T), 1.9 * (2 + len(blocks))))
        maps = {b: relative_change(original["activations"][(step, b)], erased["activations"][(step, b)]) for b in blocks}
        vmax = torch.quantile(torch.stack(list(maps.values())).flatten()[::97], 0.995).item()

        for col, t in enumerate(SHOW_T):
            frame = 0 if t == 0 else t * FRAMES_PER_TOKEN
            for row, name in enumerate(videos):
                axes[row, col].imshow(videos[name][frame])
                axes[row, col].set_title(f"{name}  frame {frame}  (t={t})", fontsize=8)
            for row, b in enumerate(blocks, start=2):
                ax = axes[row, col]
                ax.imshow(maps[b][t], vmin=0, vmax=vmax, cmap="magma")
                ax.add_patch(plt.Rectangle((w.start - 0.5, h.start - 0.5), w.stop - w.start, h.stop - h.start,
                                           fill=False, edgecolor="cyan", linewidth=1))
                if col == 0:
                    ax.set_ylabel(f"block {b}", fontsize=9)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"Relative activation change, original vs sign_erased, denoising step {step} "
                     f"(colour max = {vmax:.2f})")
        fig.tight_layout()
        fig.savefig(OUT / f"heatmaps_step{step}.png", dpi=110)
        plt.close(fig)

        for b in blocks:
            edit = maps[b]
            noise = relative_change(original["activations"][(step, b)], repeat["activations"][(step, b)])
            rows.append({
                "step": step,
                "block": b,
                "inside_t0": edit[0][inside[0]].mean().item(),
                "outside_t0": edit[0][outside[0]].mean().item(),
                "inside_early": edit[EARLY_T][inside[EARLY_T]].mean().item(),
                "outside_early": edit[EARLY_T][outside[EARLY_T]].mean().item(),
                "outside_all": edit[outside].mean().item(),
                "noise_floor": noise.mean().item(),
            })

    with open(OUT / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'step':>4} {'block':>5} | {'in t0':>7} {'out t0':>7} | {'in early':>8} {'out early':>9} | "
          f"{'out all':>7} | {'noise':>7}")
    for r in rows:
        print(f"{r['step']:>4} {r['block']:>5} | {r['inside_t0']:7.3f} {r['outside_t0']:7.3f} | "
              f"{r['inside_early']:8.3f} {r['outside_early']:9.3f} | {r['outside_all']:7.3f} | {r['noise_floor']:7.4f}")
    print(f"\nWrote {OUT}/summary.csv and heatmaps_step*.png")


if __name__ == "__main__":
    main()
