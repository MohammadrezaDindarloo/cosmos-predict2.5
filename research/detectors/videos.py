"""Every labelled video with a token dataset: the 8 first-scene videos and the labelled scan videos."""

from research.data.paths import FIRST_SCENES
from research.data.record import PROJECTION_SEED
from research.data.scan_record import LABELS as SCAN_LABELS
from research.data.scan_record import RECORDED
from research.data.tokens import DIM
from research.data.tokens import LABELS as FIRST_LABELS
from research.detectors import first_scenes, scan
from research.probe.recorder import random_projection

STEP = 20  # the denoising step the detectors read (best for new scenes)


def sources():
    """(video, labels file, recording folder, projection or None, training videos) for every labelled video."""
    old = first_scenes.load_videos()
    new = scan.load_scan()
    projection = random_projection(DIM, seed=PROJECTION_SEED)
    for v in old:
        yield v, FIRST_LABELS, FIRST_SCENES / v.stem / f"seed{v.seed}", projection, [o for o in old if o is not v]
    for v in new:
        yield v, SCAN_LABELS, RECORDED / v.stem / f"seed{v.seed}", None, old + [o for o in new if o is not v]
