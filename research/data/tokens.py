"""Token dataset from the four-step recording: one small file per video for all later analyses.

For a chosen set of tokens we keep the full trajectory through the network, compressed:
    traj   (N, 4 steps, 28 blocks, 256)  float16, every block output times the fixed random projection
Which tokens (slot 0, the input image, is never used):
    hallucinated   inside a labelled event box, at the event's slots              -> positives
    moving         on a moving object (pixels differ from the static background),
                   not hallucinated, not next to an event, not in an ignore region -> hard negatives
    random         a random 5 % of all tokens, not next to an event or ignored    -> ordinary negatives
    track          the event box at every slot (to follow an event's place through video time)
and, separately, every token of slot 0 (the input image) as `input_traj`, to compare against.

    python -m research.data.tokens      # ~1 min per video, CPU only; skips done ones
Labels: labels.json next to this file (this run's videos, relabelled tightly, with ignore regions).
Writes outputs/research/data/tokens/<stem>_seed<k>.pt (delete a file to rebuild it after relabelling)
"""

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from research.data.first_scenes import INPUTS, OUT, SEEDS, STEPS
from research.data.labels import event_mask, events, ignore_mask, token_labels
from research.data.paths import LABELS as LABEL_DIR
from research.data.paths import TOKENS
from research.data.record import BLOCKS
from research.probe.recorder import random_projection
from research.probe.token_grid import FRAMES_PER_TOKEN, GRID_H, GRID_T, GRID_W, PIXELS_PER_TOKEN

LABELS = LABEL_DIR / "first_scenes.json"
DATASET = TOKENS
DIM = 256
RANDOM_FRACTION = 0.05
MOTION_THRESHOLD = 0.15  # pixel differs from the static background by more than this (0-1, any channel)
MOVING_FRACTION = 0.25  # a token is "moving" if this share of its pixels moves in some frame of its slot


def moving_tokens(video_path) -> torch.Tensor:
    """(T, H, W) bool: tokens on moving objects, from the final video (background = median frame)."""
    video = iio.imread(video_path).astype(np.float32) / 255  # (93, 704, 1280, 3)
    moving = np.abs(video - np.median(video[::4], axis=0)).max(3) > MOTION_THRESHOLD
    share = moving.reshape(len(video), GRID_H, PIXELS_PER_TOKEN, GRID_W, PIXELS_PER_TOKEN).mean((2, 4))
    mask = np.zeros((GRID_T, GRID_H, GRID_W), dtype=bool)
    for t in range(1, GRID_T):  # slot t covers frames 4t-3 .. 4t
        mask[t] = (share[FRAMES_PER_TOKEN * t - 3 : FRAMES_PER_TOKEN * t + 1] > MOVING_FRACTION).any(0)
    return torch.from_numpy(mask)


def dilate(mask: torch.Tensor) -> torch.Tensor:
    """Grow a (T, H, W) mask by one token in every direction."""
    return torch.nn.functional.max_pool3d(mask[None, None].float(), 3, stride=1, padding=1)[0, 0].bool()


def build(stem: str, seed: int, projection: torch.Tensor | None, root: Path = OUT, labels: Path = LABELS, out: Path = DATASET):
    """projection: 2048 -> DIM matrix, or None if the recording is already compressed to DIM."""
    run_dir = root / stem / f"seed{seed}"
    y = token_labels(stem, seed, labels)  # (T-1, H, W), slot 0 dropped
    near = dilate(y) | ignore_mask(stem, seed, labels)
    moving = moving_tokens(run_dir / "video.mp4")[1:] & ~near
    random = (torch.rand(y.shape, generator=torch.Generator().manual_seed(seed)) < RANDOM_FRACTION) & ~near
    track = torch.full(y.shape, -1, dtype=torch.int8)  # event number at its box, every slot
    for i, e in enumerate(events(stem, seed, labels)):
        track[event_mask(e, all_slots=True)[1:]] = i
    index = torch.nonzero((y | moving | random | (track >= 0)).flatten()).squeeze(1)

    acts = torch.load(run_dir / "activations.pt", mmap=True)["activations"]
    traj = torch.empty(len(index), len(STEPS), len(BLOCKS), DIM, dtype=torch.float16)
    input_traj = torch.empty(GRID_H * GRID_W, len(STEPS), len(BLOCKS), DIM, dtype=torch.float16)
    compress = (lambda x: x.float() @ projection) if projection is not None else (lambda x: x)  # noqa: E731
    for s, step in enumerate(STEPS):
        for b, block in enumerate(BLOCKS):
            tokens = acts[(step, block)]
            traj[:, s, b] = compress(tokens[1:].flatten(0, 2)[index]).half()
            input_traj[:, s, b] = compress(tokens[0].flatten(0, 1)).half()
    flat = lambda m: m.flatten()[index]  # noqa: E731
    torch.save(
        {
            "traj": traj,
            "input_traj": input_traj,
            "hallucinated": flat(y),
            "moving": flat(moving),
            "random": flat(random),
            "track": flat(track),
            "index": index,  # position in the (T-1) x H x W grid
            "steps": STEPS,
            "blocks": BLOCKS,
        },
        out / f"{stem}_seed{seed}.pt",
    )
    print(f"[{stem} seed {seed}] {len(index)} tokens: {int(y.sum())} hallucinated, {int(flat(moving).sum())} moving, {int(flat(random).sum())} random", flush=True)


def main():
    torch.set_num_threads(8)  # leave cores for the generation run and other jobs
    DATASET.mkdir(parents=True, exist_ok=True)
    projection = random_projection(DIM, seed=0)
    saved = (OUT / "run.log").read_text(errors="ignore")  # activations.pt exists before it is fully written
    labels = json.loads(LABELS.read_text())
    for stem in INPUTS:
        for seed in SEEDS:
            labelled = f"seed{seed}" in labels.get(stem, {})
            if labelled and f"[{stem} seed {seed}] saved" in saved and not (DATASET / f"{stem}_seed{seed}.pt").exists():
                build(stem, seed, projection)


if __name__ == "__main__":
    main()
