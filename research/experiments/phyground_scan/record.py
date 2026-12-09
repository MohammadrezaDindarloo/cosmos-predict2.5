"""PhyGround scan, stage 2: generate the screened videos again with the same seed, now recording.

Takes every input that labels.json marks with events (hallucinated) and up to CLEAN_COUNT clean ones (as
extra normal scenes). Records like experiments/four_steps: all 28 blocks at steps 1, 15, 20, 35, plus the
predicted video, but compressed to 256 numbers per token with the same fixed projection that
four_steps/dataset.py applies (seed 0), so the analysis code can be reused as is (~5 GB instead of 39 GB per video).
Labels added while it runs are picked up at the end of each round.

    source cosmos_env.sh
    python -m research.experiments.phyground_scan.record     # ~13 min per video; skips finished ones
Output: outputs/research/phyground_scan/recorded/<stem>/seed0/
"""

import json
from pathlib import Path

from research.experiments.four_steps.run import STEPS
from research.experiments.phyground_scan.run import OUT, SEED
from research.experiments.step_sweep.run import record

LABELS = Path(__file__).with_name("labels.json")
RECORDED = OUT / "recorded"
DIM = 256
CLEAN_COUNT = 6


def todo() -> list[str]:
    """Inputs still to record: 8 hallucinated ones, the clean ones, then the remaining hallucinated ones
    (so an early stop still leaves clean scenes to compare against)."""
    labels = {k: v[f"seed{SEED}"] for k, v in json.loads(LABELS.read_text()).items() if k != "_note"}
    hallucinated = [stem for stem, v in labels.items() if isinstance(v, dict) and v["events"]]
    clean = [stem for stem, v in labels.items() if v == "clean"][:CLEAN_COUNT]
    return [stem for stem in hallucinated[:8] + clean + hallucinated[8:] if not (RECORDED / stem / f"seed{SEED}" / "activations.pt").exists()]


def main():
    while stems := todo():
        record(RECORDED, STEPS, DIM, stems, [SEED])


if __name__ == "__main__":
    main()
