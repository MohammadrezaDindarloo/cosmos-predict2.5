"""Thin helpers around the Cosmos image2world pipeline (no Cosmos code is changed)."""

from pathlib import Path

import imageio.v3 as iio
import torch
import torchvision
from PIL import Image

from cosmos_predict2._src.imaginaire.visualize.video import save_img_or_video
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference, resize_input
from cosmos_predict2.config import DEFAULT_MODEL_KEY, MODEL_CHECKPOINTS

HEIGHT, WIDTH = 704, 1280
NUM_FRAMES = 93


def load_pipeline() -> Video2WorldInference:
    """Load the default model (2B/post-trained). The 7B text encoder is moved to CPU after use,
    otherwise the RTX 5090 (32 GB) runs out of memory."""
    ckpt = MODEL_CHECKPOINTS[DEFAULT_MODEL_KEY]
    return Video2WorldInference(
        experiment_name=ckpt.experiment,
        ckpt_path=ckpt.s3.uri,  # resolved to the Hugging Face download, same as examples/inference.py
        s3_credential_path="",
        offload_text_encoder=True,
    )


def load_frame(path: str | Path, video_frame: int = 0) -> torch.Tensor:
    """Image file (or one frame of an .mp4) -> uint8 tensor (3, 704, 1280), resized/cropped like Cosmos does."""
    if str(path).endswith(".mp4"):
        img = torch.from_numpy(iio.imread(path, index=video_frame)).permute(2, 0, 1)
    else:
        img = torchvision.transforms.functional.pil_to_tensor(Image.open(path).convert("RGB"))
    return resize_input(img[None], [HEIGHT, WIDTH])[0]


def generate(pipe: Video2WorldInference, frame: torch.Tensor, prompt: str, seed: int, num_steps: int = 35):
    """image2world: frame (3, H, W) uint8 -> video (3, T, H, W) float in [0, 1]."""
    # Cosmos expects (1, 3, T, H, W): the input image as frame 0, zeros for the frames to generate.
    video_in = torch.zeros(1, 3, NUM_FRAMES, HEIGHT, WIDTH, dtype=torch.uint8)
    video_in[0, :, 0] = frame
    video = pipe.generate_vid2world(
        prompt=prompt,
        input_path=video_in,
        num_video_frames=NUM_FRAMES,
        num_latent_conditional_frames=1,
        resolution=f"{HEIGHT},{WIDTH}",
        seed=seed,
        num_steps=num_steps,
    )
    return ((1.0 + video[0]) / 2).clamp(0, 1).cpu()


def save_video(video: torch.Tensor, path_without_ext: str | Path):
    save_img_or_video(video, str(path_without_ext), fps=16)
