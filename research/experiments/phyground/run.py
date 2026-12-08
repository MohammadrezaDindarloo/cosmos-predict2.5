"""PhyGround inputs: re-run first frames on which Cosmos-Predict2.5-2B is known to hallucinate.

PhyGround (CC-BY-4.0, https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground) released
250 first frames + prompts, the Cosmos-Predict2.5-2B video for each, and human scores. We picked inputs
where their Cosmos video shows a clear object hallucination (see candidates.json) and generate them
again with several seeds, recording DiT activations.

    # once: download the data (about 250 MB)
    uvx 'hf>=1.3.5' download NU-World-Model-Embodied-AI/phyground --repo-type dataset \
        --include "first_images/*" "videos/cosmos-predict2.5-2b/*" "annotations/*" "prompts/*" \
        --local-dir outputs/research/sources/phyground

    source cosmos_env.sh
    python -m research.experiments.phyground.run      # ~12 min and ~5 GB per video; skips finished ones
"""

import json
from pathlib import Path

import torch
from cosmos_oss.init import init_environment

from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.recorder import BlockRecorder

SOURCE = Path("outputs/research/sources/phyground")
OUT = Path("outputs/research/phyground")
INPUTS = [  # first 5 of candidates.json: simple objects, clear failures
    "0032_perspective-center_trimmed-balls-collide",
    "0035_perspective-center_trimmed-block-domino",
    "0050_perspective-center_trimmed-dominos-with-space",
    "collision_60",
    "at1CsLu4RIU_53_0to197",
]
SEEDS = [0, 1, 2, 3]
BLOCKS = [0, 7, 14, 21, 27]
STEPS = [0, 17, 35]


def main():
    init_environment()
    prompts = {p["id_stem"]: p["prompt"] for p in json.loads((SOURCE / "prompts/phyground.json").read_text())}
    pipe = load_pipeline()
    for seed in SEEDS:  # seed-major order: every input gets a first result early
        for stem in INPUTS:
            run_dir = OUT / stem / f"seed{seed}"
            if (run_dir / "activations.pt").exists():
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir.parent / "prompt.txt").write_text(prompts[stem] + "\n")
            frame = load_frame(SOURCE / "first_images" / f"{stem}.jpg")
            with BlockRecorder(pipe.model.net, blocks=BLOCKS, steps=STEPS) as recorder:
                video = generate(pipe, frame, prompts[stem], seed=seed)
            save_video(video, run_dir / "video")
            torch.save({"activations": recorder.activations, "blocks": BLOCKS, "steps": STEPS}, run_dir / "activations.pt")
            print(f"[{stem} seed {seed}] saved", flush=True)


if __name__ == "__main__":
    main()
