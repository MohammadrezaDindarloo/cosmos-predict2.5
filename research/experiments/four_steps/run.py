"""Four steps, full size: the recording we analyse the detector on.

Same 8 labelled videos as the step sweep (balls-collide and block-domino, seeds 0-3), all 28 blocks,
all 2048 features (no compression), at the four steps chosen from the sweep:
   1  nothing visible yet: a probe that works here is using a shortcut, not the hallucination
  15  earliest step where the hallucination exists and is readable
  20  best step for transfer to a new scene
  35  last step: best within scene, and where the motion signal is strongest

    source cosmos_env.sh
    python -m research.experiments.four_steps.run     # ~13 min, ~39 GB disk and ~39 GB RAM per video, 8 videos

Output per run: outputs/research/four_steps/<stem>/seed<k>/ (same layout as step_sweep, dim 2048).
"""

from pathlib import Path

from research.experiments.step_sweep.run import record

OUT = Path("outputs/research/four_steps")
STEPS = [1, 15, 20, 35]

if __name__ == "__main__":
    record(OUT, STEPS, dim=None)
