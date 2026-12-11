"""Every labelled video with a token dataset: the 8 first-scene videos and the labelled PhyGround videos (scan, cluster)
the user has checked on the review page (numbers 1 to REVIEWED; later videos have only Claude's labels)."""

import json

from research.data.paths import FIRST_SCENES
from research.data.paths import LABELS as LABEL_DIR
from research.data.tokens import LABELS as FIRST_LABELS
from research.detectors import first_scenes, scan

STEP = 20  # the denoising step the detectors read (best for new scenes)
REVIEWED = 130  # the review page's videos 1..REVIEWED have the user's labels


def reviewed(stem: str) -> bool:
    return json.loads((LABEL_DIR / "numbers.json").read_text()).get(stem, REVIEWED + 1) <= REVIEWED


def sources():
    """(video, labels file, recording folder, projection, training videos) for every labelled video.
    projection is None: every recording now holds 256 numbers per token (the first scenes were compressed after recording)."""
    old = first_scenes.load_videos()
    new = [v for v in scan.load_scan() if reviewed(v.stem)]
    for v in old:
        yield v, FIRST_LABELS, FIRST_SCENES / v.stem / f"seed{v.seed}", None, [o for o in old if o is not v]
    for v in new:
        yield v, v.labels, v.run_dir, None, old + [o for o in new if o is not v]
