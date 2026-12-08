"""Four pears: build the input image by copying the real pear of the Bridge frame three times.

The result is a real scene with exactly four identical pears in a row, so the ground truth
is known: there must always be four pears, at the same places, in every generated frame.

    source cosmos_env.sh
    python -m research.experiments.four_pears.make_input
"""

from pathlib import Path

import cv2
import numpy as np

from research.probe.pipeline import load_frame

SOURCE_VIDEO = "assets/action_conditioned/basic/bridge/videos/test/12/rgb.mp4"
PEAR_BOX = (750, 160, 875, 285)        # x0, y0, x1, y1 around the real pear (incl. shadow), 704x1280 frame
PEAR_X_SHIFTS = [-330, -165, 165]       # horizontal offsets of the three copies (real pear stays)
GREEN_HSV = ((33, 60, 90), (50, 255, 255))

OUT = Path("outputs/research/four_pears")


def paste_mask(patch_bgr):
    """Soft mask: the pear (green pixels) grown a little and feathered, so the edge blends in."""
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, *GREEN_HSV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    return cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32)[..., None] / 255


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_frame(SOURCE_VIDEO, video_frame=0).permute(1, 2, 0).numpy()  # H, W, 3 RGB
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    x0, y0, x1, y1 = PEAR_BOX
    patch = image[y0:y1, x0:x1].astype(np.float32)
    alpha = paste_mask(image[y0:y1, x0:x1])
    for dx in PEAR_X_SHIFTS:
        target = image[y0:y1, x0 + dx:x1 + dx].astype(np.float32)
        image[y0:y1, x0 + dx:x1 + dx] = (alpha * patch + (1 - alpha) * target).astype(np.uint8)

    cv2.imwrite(str(OUT / "input.png"), image)
    print(f"saved {OUT / 'input.png'}")


if __name__ == "__main__":
    main()
