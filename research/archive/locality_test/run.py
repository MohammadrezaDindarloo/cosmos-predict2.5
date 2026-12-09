"""Locality test, step 1: generate videos and record DiT activations.

Question: if we change one region of the input image, do the activations change
mostly at the tokens of that region? (i.e. is there a pixel <-> token correspondence?)

Three image2world runs, same prompt and same seed:
    original         the bus terminal photo
    original_repeat  identical run again -> measures GPU run-to-run noise (the "noise floor")
    sign_erased      the destination sign "...87D" painted over with its background colour

Run from the repo root (takes ~40 min, writes ~16 GB):
    source cosmos_env.sh
    python -m research.archive.locality_test.run
Then:
    python -m research.archive.locality_test.analyze
"""

from pathlib import Path

import torch
import torchvision
from cosmos_oss.init import init_environment

from research.data.paths import ARCHIVE
from research.probe.pipeline import generate, load_frame, load_pipeline, save_video
from research.probe.recorder import BlockRecorder

IMAGE = "assets/base/bus_terminal.jpg"
PROMPT = Path("assets/base/bus_terminal.txt").read_text().strip()
SEED = 0

# Sign text in the 704x1280 model frame: x 720-816, y 288-320  ->  tokens w 45-50, h 18-19
SIGN_BOX = (720, 288, 816, 320)  # x0, y0, x1, y1

BLOCKS = [0, 7, 14, 21, 27]  # first, ..., last of the 28 DiT blocks
STEPS = [0, 17, 35]  # first, middle, last of the 36 denoising steps

OUT = ARCHIVE / "locality_test"


def erase_box(frame: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
    """Paint a box with its background colour (median of its darker half; the text is the bright half)."""
    x0, y0, x1, y1 = box
    pixels = frame[:, y0:y1, x0:x1].reshape(3, -1).float()
    brightness = pixels.mean(dim=0)
    background = pixels[:, brightness <= brightness.median()].median(dim=1).values
    edited = frame.clone()
    edited[:, y0:y1, x0:x1] = background.round().to(torch.uint8)[:, None, None]
    return edited


def main():
    init_environment()
    original = load_frame(IMAGE)
    inputs = {
        "original": original,
        "original_repeat": original,
        "sign_erased": erase_box(original, SIGN_BOX),
    }

    pipe = load_pipeline()
    for name, frame in inputs.items():
        run_dir = OUT / name
        run_dir.mkdir(parents=True, exist_ok=True)
        torchvision.io.write_png(frame, str(run_dir / "input.png"))

        with BlockRecorder(pipe.model.net, blocks=BLOCKS, steps=STEPS) as recorder:
            video = generate(pipe, frame, PROMPT, seed=SEED)

        assert recorder.num_steps_seen > max(STEPS), f"only {recorder.num_steps_seen} steps were run"
        save_video(video, run_dir / "video")
        torch.save(
            {"activations": recorder.activations, "blocks": BLOCKS, "steps": STEPS, "sign_box": SIGN_BOX},
            run_dir / "activations.pt",
        )
        print(f"[{name}] saved video + {len(recorder.activations)} activation maps "
              f"({recorder.num_steps_seen} denoising steps seen)")


if __name__ == "__main__":
    main()
