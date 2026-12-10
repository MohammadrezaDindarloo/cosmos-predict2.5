"""First scenes: the 8 labelled videos the detector was first built on (balls-collide and block-domino,
seeds 0-3), recorded with all 28 blocks at four denoising steps. They were first recorded with all 2048 features
and later compressed to 256 with the fixed projection (seed 0), like every other recording:
   1  nothing visible yet: a probe that works here is using a shortcut, not the hallucination
  15  earliest step where the hallucination exists and is readable
  20  best step for transfer to a new scene
  35  last step: best within scene, and where the motion signal is strongest

    source cosmos_env.sh
    python -m research.data.first_scenes     # ~13 min and ~5 GB disk per video, 8 videos

Output per run: outputs/research/data/recordings/first_scenes/<stem>/seed<k>/ (layout: data/record.py).
"""

from research.data.paths import FIRST_SCENES
from research.data.record import record

OUT = FIRST_SCENES
INPUTS = [
    "0032_perspective-center_trimmed-balls-collide",  # seed 0: ball splits; seed 3: blue turns yellow; 1, 2 clean
    "0035_perspective-center_trimmed-block-domino",  # all 4 seeds: blocks appear / change colour / stand up again
]
SEEDS = [0, 1, 2, 3]
STEPS = [1, 15, 20, 35]

if __name__ == "__main__":
    record(OUT, STEPS, 256, INPUTS, SEEDS)
