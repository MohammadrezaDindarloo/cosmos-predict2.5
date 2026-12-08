"""Bridge banana: look for object hallucinations in a real robot pick-and-place scene.

Input: frame 0 of a real Bridge-dataset clip. A robot arm moves a banana from a metal
colander onto the table. Every other object (knife, pear, plate, pastry, colander) should
stay where it is, so any of them vanishing / moving / duplicating / changing is a hallucination.

We generate the same scene with several seeds and record DiT activations for each.

    source cosmos_env.sh
    python -m research.experiments.bridge_banana.run      # ~12 min and ~5 GB per seed
"""

from pathlib import Path

import torch
import torchvision
from cosmos_oss.init import init_environment

from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.recorder import BlockRecorder

SOURCE_VIDEO = "assets/action_conditioned/basic/bridge/videos/test/12/rgb.mp4"
SEEDS = list(range(8))

# Describes exactly what is in the first frame, so prompt and image do not conflict.
PROMPT = (
    "A static camera looks down at an angle onto a brown wooden table in a robotics lab. "
    "The fingertips of a black robot gripper are visible at the top edge of the image. "
    "On the table are: a toy knife with a white blade and a yellow handle on the left, "
    "a small green pear near the back, a light-blue plate on the right, a small lattice pie with red filling, "
    "and a round metal colander with two handles that holds one yellow banana. "
    "The robot arm moves down into the colander, grasps the yellow banana, lifts it out, "
    "places it on the table between the knife and the pear, releases it, and moves back up. "
    "All other objects stay exactly in place and keep their shape and colour. "
    "Realistic lighting, smooth and physically plausible motion."
)

BLOCKS = [0, 7, 14, 21, 27]
STEPS = [0, 17, 35]

OUT = Path("outputs/research/bridge_banana")


def main():
    init_environment()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_frame(SOURCE_VIDEO, video_frame=0)
    torchvision.io.write_png(frame, str(OUT / "input.png"))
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
