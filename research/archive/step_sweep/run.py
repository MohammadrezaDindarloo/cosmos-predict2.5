"""Step sweep: at which denoising step is a hallucination decided, and where is it readable?

Re-runs the two cleanest PhyGround scenes (seeds 0-3, the same videos as experiments/phyground,
so labels.json applies) and records, at 9 denoising steps spread over the 36:
  - all 28 DiT blocks, every token compressed 2048 -> 256 numbers (random projection, seed 0)
  - the model's predicted final video at that step (to see when the hallucination becomes visible)

    source cosmos_env.sh
    python -m research.archive.step_sweep.run     # ~12 min and ~11 GB per video, 8 videos

Output per run: outputs/research/archive/step_sweep/<stem>/seed<k>/
    video.mp4                 final video
    activations.pt            {"activations": {(step, block): (T, H, W, 256) bf16}, "blocks", "steps", "dim", "projection_seed"}
    predicted/step<NN>.mp4    predicted final video at each recorded step
"""

from research.data.first_scenes import INPUTS, SEEDS
from research.data.paths import ARCHIVE
from research.data.record import BLOCKS, record  # noqa: F401  (BLOCKS: imported by analyze.py)

OUT = ARCHIVE / "step_sweep"
STEPS = [3, 7, 11, 15, 19, 23, 27, 31, 35]
DIM = 256


def main():
    record(OUT, STEPS, DIM, INPUTS, SEEDS)


if __name__ == "__main__":
    main()
