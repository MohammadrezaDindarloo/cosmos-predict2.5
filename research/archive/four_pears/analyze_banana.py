"""Four pears, seed 6: do the activations show the banana that vanished from the colander?

In seed 6 the banana lying in the colander disappears in full view between frames 31 and 32
(token slot t=8), while nothing touches it. We compare seed 6 with other seeds of the same input:

    reference seeds 0, 2, 4, 7  the banana stays in the colander, uncovered, through frame 44
    seed 5 (control)            the colander is empty too, but for a real reason: the robot lifted
                                the banana out (frame ~20)
    seed 6 (hallucination)      the colander is empty because the banana vanished

Score per token = distance to the nearest reference seed at the same token, relative to the
reference's norm:  min_r ||a - a_r|| / ||a_r||. Reference seeds are scored leave-one-out,
so their scores show the normal spread between seeds.

    python -m research.archive.four_pears.analyze_banana
Writes outputs/research/archive/four_pears/analysis/banana_{curves,maps}.png and prints a table.
"""


import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from research.data.paths import ARCHIVE
from research.probe.token_grid import FRAMES_PER_TOKEN, pixel_box_to_tokens

RUNS = ARCHIVE / "four_pears"
OUT = RUNS / "analysis"
REFERENCE = [0, 2, 4, 7]
CONTROL, HALLUCINATED = 5, 6
BANANA_BOX = (585, 545, 780, 645)  # x0, y0, x1, y1: the banana in the colander (left part; the held banana stays above)
TABLE_BOX = (64, 480, 320, 640)  # empty table, left of the colander: nothing happens here in any seed
AFTER = slice(8, 12)  # token slots 8-11 = frames 29-44: banana gone in seed 6, still there in the references
BEFORE = slice(1, 7)  # token slots 1-6 = frames 1-24: banana in the colander in seeds 6 and references
MAP_T = [6, 9]  # token slots shown in the score maps (before / after the vanish)


def nearest_reference_distance(a: torch.Tensor, refs: list[torch.Tensor]) -> torch.Tensor:
    """(..., D) and list of (..., D) -> (...): relative distance to the closest reference."""
    a = a.float()
    return torch.stack([(a - r.float()).norm(dim=-1) / r.float().norm(dim=-1).clamp_min(1e-6) for r in refs]).min(0).values


def score(acts: dict, seed: int, key: tuple, index) -> torch.Tensor:
    """Score of one seed at the tokens acts[seed][key][index], against the other reference seeds."""
    refs = [acts[r][key][index] for r in REFERENCE if r != seed]
    return nearest_reference_distance(acts[seed][key][index], refs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = REFERENCE + [CONTROL, HALLUCINATED]
    acts = {s: torch.load(RUNS / f"seed{s}" / "activations.pt", mmap=True)["activations"] for s in seeds}
    steps = sorted({k[0] for k in acts[HALLUCINATED]})
    blocks = sorted({k[1] for k in acts[HALLUCINATED]})
    banana = pixel_box_to_tokens(*BANANA_BOX)
    table = pixel_box_to_tokens(*TABLE_BOX)

    # 1) Mean score per token slot in the banana region, every step x block
    fig, axes = plt.subplots(len(steps), len(blocks), figsize=(3.2 * len(blocks), 2.6 * len(steps)), sharex=True)
    print(f"{'step':>4} {'block':>5} | banana after (t 8-11): {'refs':>6} {'ctrl5':>6} {'hall6':>6} | "
          f"banana before: {'hall6':>6} | table after: {'hall6':>6}")
    for i, step in enumerate(steps):
        for j, block in enumerate(blocks):
            key = (step, block)
            curves = {s: score(acts, s, key, (slice(None), *banana)).mean(dim=(1, 2)) for s in seeds}
            ax = axes[i, j]
            for s in REFERENCE:
                ax.plot(curves[s], color="grey", lw=0.8, label="reference (0,2,4,7)" if s == REFERENCE[0] else None)
            ax.plot(curves[CONTROL], color="tab:blue", lw=1.2, label="seed 5: banana lifted (real)")
            ax.plot(curves[HALLUCINATED], color="tab:red", lw=1.5, label="seed 6: banana vanished")
            ax.axvspan(AFTER.start - 0.5, AFTER.stop - 0.5, color="red", alpha=0.08)
            ax.set_title(f"step {step}, block {block}", fontsize=9)
            if i == len(steps) - 1:
                ax.set_xlabel("token time slot t")

            refs_after = torch.stack([curves[s][AFTER].mean() for s in REFERENCE]).mean().item()
            table_after = score(acts, HALLUCINATED, key, (AFTER, *table)).mean().item()
            print(f"{step:>4} {block:>5} | {'':>22} {refs_after:6.3f} {curves[CONTROL][AFTER].mean():6.3f} "
                  f"{curves[HALLUCINATED][AFTER].mean():6.3f} | {'':>14} {curves[HALLUCINATED][BEFORE].mean():6.3f} | "
                  f"{'':>12} {table_after:6.3f}")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Banana region: distance to the nearest reference seed (red band = banana gone in seed 6)")
    fig.tight_layout()
    fig.savefig(OUT / "banana_curves.png", dpi=110)
    plt.close(fig)

    # 2) Full-frame score maps for seed 6 and seed 5 before / after the vanish (last step, every block)
    step = steps[-1]
    video = iio.imread(RUNS / f"seed{HALLUCINATED}" / "video.mp4")
    rows = [("seed 6 video", None)] + [(f"seed 6, block {b}", (HALLUCINATED, b)) for b in blocks] \
        + [(f"seed 5, block {blocks[-1]}", (CONTROL, blocks[-1]))]
    fig, axes = plt.subplots(len(rows), len(MAP_T), figsize=(3.2 * len(MAP_T), 1.9 * len(rows)))
    for col, t in enumerate(MAP_T):
        for row, (label, which) in enumerate(rows):
            ax = axes[row, col]
            if which is None:
                ax.imshow(video[t * FRAMES_PER_TOKEN])
                ax.set_title(f"frame {t * FRAMES_PER_TOKEN} (t={t})", fontsize=9)
            else:
                seed, block = which
                ax.imshow(score(acts, seed, (step, block), t), vmin=0, vmax=1.0, cmap="magma")
                ax.add_patch(plt.Rectangle((banana[1].start - 0.5, banana[0].start - 0.5), banana[1].stop - banana[1].start,
                                           banana[0].stop - banana[0].start, fill=False, ec="cyan", lw=0.8))
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Distance to nearest reference seed, step {step} (cyan = banana in colander)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "banana_maps.png", dpi=110)
    plt.close(fig)
    print(f"\nWrote {OUT}/banana_curves.png and banana_maps.png")


if __name__ == "__main__":
    main()
