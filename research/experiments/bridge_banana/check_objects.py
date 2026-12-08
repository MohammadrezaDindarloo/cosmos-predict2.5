"""Bridge banana: automatically flag object hallucinations by colour.

The colourful objects are easy to segment on the brown table:
    yellow  -> knife handle + banana  (expected: 2 blobs)
    green   -> pear                   (expected: 1 blob)
    blue    -> plate                  (expected: 1 blob)

For every frame we count the blobs of each colour. A hallucination candidate is a count
that differs from frame 0 for >= MIN_FRAMES frames in a row (short flickers are ignored),
while the robot arm is not covering that area (covered objects cannot be judged).

    python -m research.experiments.bridge_banana.check_objects [runs_dir]
Writes <runs_dir>/seed*/objects.csv and prints a summary (default runs_dir: outputs/research/bridge_banana).
Expected counts come from frame 0, so it also works for edited scenes (e.g. four_pears: 4 green blobs).
Colour thresholds drift with lighting: treat flags as candidates and confirm them by eye.
"""

import csv
import sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/research/bridge_banana")

# OpenCV HSV ranges (H: 0-179, S/V: 0-255), measured on the input frame
COLOURS = {
    "yellow": ((18, 120, 150), (32, 255, 255)),
    "green": ((33, 60, 90), (50, 255, 255)),
    "blue": ((88, 55, 150), (110, 255, 255)),  # S >= 55: the plate (S~66), not the grey arm panel (S~41)
}
MIN_BLOB_AREA = 400  # pixels; used for frame 0
# In later frames a blob counts only if it is >= 40% of the smallest frame-0 object of that colour.
# This drops fragments (an object split by the arm, colour reflections, the knife handle's hue drifting
# into "green") but still catches a real duplicated or new object.
MIN_RELATIVE_AREA = 0.4
MIN_FRAMES = 4  # a count change must last >= 4 frames (= one token time slot)
ARM_DARK_V = 60  # arm pixels: darker than this (black parts) ...
ARM_GREY_S = 50  # ... or less saturated than this (grey / white parts)


def blobs(frame_hsv: np.ndarray, colour: str, min_area: float = MIN_BLOB_AREA) -> list[dict]:
    """Connected components of one colour: list of {area, cx, cy, box}."""
    lo, hi = COLOURS[colour]
    mask = cv2.inRange(frame_hsv, np.array(lo), np.array(hi))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    return [
        {"area": int(stats[i, cv2.CC_STAT_AREA]), "cx": float(centroids[i][0]), "cy": float(centroids[i][1]),
         "box": tuple(int(v) for v in stats[i, :4])}  # x, y, w, h
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]


def arm_covers(frame_hsv: np.ndarray, first_hsv: np.ndarray, box: tuple[int, int, int, int],
               threshold: float = 0.3) -> bool:
    """True if the robot arm is over a large part of the box.

    Arm pixel = changed since frame 0 AND (dark or grey/white). The arm is black, grey and white;
    a vanished object would instead show the brown (strongly coloured) table, so it is not "covered".
    """
    x, y, w, h = box
    now = frame_hsv[y:y + h, x:x + w].astype(int)
    before = first_hsv[y:y + h, x:x + w].astype(int)
    changed = (np.abs(now[..., 2] - before[..., 2]) > 40) | (np.abs(now[..., 1] - before[..., 1]) > 40)
    arm_like = (now[..., 2] < ARM_DARK_V) | (now[..., 1] < ARM_GREY_S)
    return now.size > 0 and (changed & arm_like).mean() > threshold


def check_video(path: Path) -> tuple[list[dict], list[str]]:
    frames = iio.imread(path)
    hsv = [cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames]
    reference = {c: blobs(hsv[0], c) for c in COLOURS}  # what frame 0 contains
    min_area = {c: MIN_RELATIVE_AREA * min(b["area"] for b in reference[c]) for c in COLOURS}

    rows = []
    for i, frame in enumerate(hsv):
        row = {"frame": i}
        for c in COLOURS:
            found = blobs(frame, c, min_area[c])
            # an object from frame 0 is "covered" if the arm is over its original box
            covered = any(arm_covers(frame, hsv[0], ref["box"]) for ref in reference[c])
            row[f"{c}_count"] = len(found)
            row[f"{c}_expected"] = len(reference[c])
            row[f"{c}_covered"] = covered
            row[f"{c}_blobs"] = " ".join(f"({b['cx']:.0f},{b['cy']:.0f},{b['area']})" for b in found)
        rows.append(row)

    # Flag count changes that last >= MIN_FRAMES consecutive frames and are not explained by covering
    flags = []
    for c in COLOURS:
        run_start = None
        for row in rows + [None]:
            bad = row is not None and not row[f"{c}_covered"] and row[f"{c}_count"] != row[f"{c}_expected"]
            if bad and run_start is None:
                run_start = row
            elif not bad and run_start is not None:
                end = (row["frame"] if row else len(rows)) - 1
                if end - run_start["frame"] + 1 >= MIN_FRAMES:
                    flags.append(f"{c}: {run_start[f'{c}_count']} blobs instead of {run_start[f'{c}_expected']} "
                                 f"in frames {run_start['frame']}-{end}")
                run_start = None
    return rows, flags


def main():
    for run_dir in sorted(RUNS.glob("seed*")):
        video = run_dir / "video.mp4"
        if not video.exists():
            continue
        rows, flags = check_video(video)
        with open(run_dir / "objects.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"{run_dir.name}: " + ("; ".join(flags) if flags else "no count changes"))


if __name__ == "__main__":
    main()
