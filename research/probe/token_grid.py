"""Map video pixels <-> DiT token positions for Cosmos-Predict2.5 (2B, 720p).

    pixels  (93 frames, 704, 1280)
      | VAE (Wan2.1): /4 in time, /8 in space   (frame 0 is encoded on its own)
    latent  (24, 88, 160)
      | patchify: 2x2 in space, 1 in time
    tokens  (T=24, H=44, W=80)  -> every DiT block keeps exactly this grid

So one token covers a 16x16 pixel square over ~4 frames.
"""

import torch

PIXELS_PER_TOKEN = 16  # 8 (VAE) * 2 (patch)
FRAMES_PER_TOKEN = 4  # VAE temporal compression

GRID_T, GRID_H, GRID_W = 24, 44, 80


def frame_to_t(frame: int) -> int:
    """Pixel frame index -> token time index. Frame 0 has its own slot, then 4 frames per slot."""
    return 0 if frame == 0 else (frame + FRAMES_PER_TOKEN - 1) // FRAMES_PER_TOKEN


def pixel_box_to_tokens(x0: int, y0: int, x1: int, y1: int) -> tuple[slice, slice]:
    """Pixel box [x0, x1) x [y0, y1) -> (h_slice, w_slice) of all tokens it touches."""
    h = slice(y0 // PIXELS_PER_TOKEN, (y1 - 1) // PIXELS_PER_TOKEN + 1)
    w = slice(x0 // PIXELS_PER_TOKEN, (x1 - 1) // PIXELS_PER_TOKEN + 1)
    return h, w


def region_mask(h: slice, w: slice, t: slice = slice(None)) -> torch.Tensor:
    """Boolean mask of shape (T, H, W) that is True inside the given token region."""
    mask = torch.zeros(GRID_T, GRID_H, GRID_W, dtype=torch.bool)
    mask[t, h, w] = True
    return mask
