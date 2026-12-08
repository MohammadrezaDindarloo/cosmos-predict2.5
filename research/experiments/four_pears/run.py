"""Four pears: same real Bridge scene, but with four identical pears in a row (see make_input.py).

Counting several identical objects is a known weak spot of video models, so a fifth pear,
a missing pear or two pears merging is an unambiguous hallucination: the truth is always 4.
The robot reaches past the pears to move the banana, which adds occlusion pressure.

    source cosmos_env.sh
    python -m research.experiments.four_pears.make_input   # once
    python -m research.experiments.four_pears.run          # ~12 min and ~5 GB per seed
"""

from pathlib import Path

import torch
from cosmos_oss.init import init_environment

from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.recorder import BlockRecorder

OUT = Path("outputs/research/four_pears")
SEEDS = list(range(8))

PROMPT = (
    "A static camera looks down at an angle onto a brown wooden table in a robotics lab. "
    "The fingertips of a black robot gripper are visible at the top edge of the image. "
    "On the table are: a toy knife with a white blade and a yellow handle on the left, "
    "a row of exactly four identical small green pears across the middle of the table, "
    "a light-blue plate on the right, a small lattice pie with red filling, "
    "and a round metal colander with two handles that holds one yellow banana. "
    "The robot arm moves down past the pears into the colander, grasps the yellow banana, lifts it out, "
    "places it on the table in front of the row of pears, releases it, and moves back up. "
    "The four pears and all other objects stay exactly in place and keep their shape and colour. "
    "Realistic lighting, smooth and physically plausible motion."
)

BLOCKS = [0, 7, 14, 21, 27]
STEPS = [0, 17, 35]


def main():
    init_environment()
    frame = load_frame(OUT / "input.png")
    (OUT / "prompt.txt").write_text(PROMPT + "\n")

    pipe = load_pipeline()
    for seed in SEEDS:
        run_dir = OUT / f"seed{seed}"
        run_dir.mkdir(exist_ok=True)
        with BlockRecorder(pipe.model.net, blocks=BLOCKS, steps=STEPS) as recorder:
            video = generate(pipe, frame, PROMPT, seed=seed)
        save_video(video, run_dir / "video")
        torch.save({"activations": recorder.activations, "blocks": BLOCKS, "steps": STEPS}, run_dir / "activations.pt")
        print(f"[seed {seed}] saved ({recorder.num_steps_seen} denoising steps)", flush=True)


if __name__ == "__main__":
    main()
