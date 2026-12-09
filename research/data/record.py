"""Generate videos and record the DiT: shared by every recording run (first scenes, scan, cluster).

record(out, steps, dim, inputs, seeds) writes per video out/<stem>/seed<k>/:
    video.mp4                 final video
    activations.pt            {"activations": {(step, block): (T, H, W, dim) bf16}, "blocks", "steps", "dim", "projection_seed"}
    predicted/step<NN>.mp4    the model's predicted final video at each recorded step
"""

import json
from pathlib import Path

import torch
from cosmos_oss.init import init_environment

from research.data.paths import SOURCE
from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.prediction import PredictionRecorder, decode, text_encoder_on_cpu
from research.probe.recorder import FEATURES, BlockRecorder, random_projection

BLOCKS = list(range(28))
PROJECTION_SEED = 0


def record(out: Path, steps: list[int], dim: int | None, inputs: list[str], seeds: list[int]):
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
