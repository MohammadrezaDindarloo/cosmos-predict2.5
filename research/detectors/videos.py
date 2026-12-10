"""Every labelled video with a token dataset: the 8 first-scene videos and the labelled PhyGround videos (scan, cluster)."""

from research.data.paths import FIRST_SCENES
from research.data.tokens import LABELS as FIRST_LABELS
from research.detectors import first_scenes, scan

STEP = 20  # the denoising step the detectors read (best for new scenes)


def sources():
    """(video, labels file, recording folder, projection, training videos) for every labelled video.
    projection is None: every recording now holds 256 numbers per token (the first scenes were compressed after recording)."""
    old = first_scenes.load_videos()
    new = scan.load_scan()
    for v in old:
        yield v, FIRST_LABELS, FIRST_SCENES / v.stem / f"seed{v.seed}", None, [o for o in old if o is not v]
    for v in new:
        yield v, v.labels, v.run_dir, None, old + [o for o in new if o is not v]
