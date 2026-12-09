"""Step sweep: at which denoising step is a hallucination decided, and where is it readable?

Re-runs the two cleanest PhyGround scenes (seeds 0-3, the same videos as experiments/phyground,
so labels.json applies) and records, at 9 denoising steps spread over the 36:
  - all 28 DiT blocks, every token compressed 2048 -> 256 numbers (random projection, seed 0)
  - the model's predicted final video at that step (to see when the hallucination becomes visible)

    source cosmos_env.sh
    python -m research.experiments.step_sweep.run     # ~12 min and ~11 GB per video, 8 videos

Output per run: outputs/research/step_sweep/<stem>/seed<k>/
    video.mp4                 final video
    activations.pt            {"activations": {(step, block): (T, H, W, 256) bf16}, "blocks", "steps", "dim", "projection_seed"}
    predicted/step<NN>.mp4    predicted final video at each recorded step
"""

import json
from pathlib import Path

import torch
from cosmos_oss.init import init_environment

from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.prediction import PredictionRecorder, decode, text_encoder_on_cpu
from research.probe.recorder import FEATURES, BlockRecorder, random_projection

SOURCE = Path("outputs/research/sources/phyground")
OUT = Path("outputs/research/step_sweep")
INPUTS = [
    "0032_perspective-center_trimmed-balls-collide",  # seed 0: ball splits; seed 3: blue turns yellow; 1, 2 clean
    "0035_perspective-center_trimmed-block-domino",  # all 4 seeds: blocks appear / change colour / stand up again
]
SEEDS = [0, 1, 2, 3]
BLOCKS = list(range(28))
STEPS = [3, 7, 11, 15, 19, 23, 27, 31, 35]
DIM, PROJECTION_SEED = 256, 0


def record(out: Path, steps: list[int], dim: int | None, inputs: list[str] = INPUTS, seeds: list[int] = SEEDS):
    """Generate every inputs x seeds video, recording all blocks at `steps` and the predicted video.

    dim: compress every token to this many numbers, or None to keep all 2048.
    """
    init_environment()
    prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
    projection = random_projection(dim, PROJECTION_SEED) if dim else None
    pipe = load_pipeline()
    for stem in inputs:
        for seed in seeds:
            run_dir = out / stem / f"seed{seed}"
            if (run_dir / "activations.pt").exists():
                continue
            (run_dir / "predicted").mkdir(parents=True, exist_ok=True)
            frame = load_frame(SOURCE / "first_images" / f"{stem}.jpg")
            with (
                BlockRecorder(pipe.model.net, BLOCKS, steps, projection) as blocks,
                PredictionRecorder(pipe.model.net, steps) as predictions,
            ):
                video = generate(pipe, frame, prompts[stem], seed=seed)
            save_video(video, run_dir / "video")
            with text_encoder_on_cpu(pipe):
                for step, latent in predictions.latents.items():
                    save_video(decode(pipe, latent), run_dir / "predicted" / f"step{step:02d}")
            meta = {"blocks": BLOCKS, "steps": steps, "dim": dim or FEATURES, "projection_seed": PROJECTION_SEED if dim else None}
            torch.save({"activations": blocks.activations, **meta}, run_dir / "activations.pt")
            print(f"[{stem} seed {seed}] saved", flush=True)


def main():
    record(OUT, STEPS, DIM)


if __name__ == "__main__":
    main()
