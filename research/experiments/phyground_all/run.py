"""Every other PhyGround input, recorded on a cluster: video + activations, one shard per array task.

All PhyGround inputs not run on the PC yet (the 5 of experiments/phyground and the 50 of phyground_scan),
seed 0, recorded like phyground_scan/record.py: all 28 blocks at denoising steps 1, 15, 20, 35 (256 numbers
per token, projection seed 0), the predicted video at those steps and the final video (~5 GB per input).
Which ones hallucinate is decided afterwards from the videos, as for the scan.

    python -m research.experiments.phyground_all.run --list                 # the inputs, in order
    python -m research.experiments.phyground_all.run --shard 3 --shards 8   # inputs 3, 11, 19, ...; skips done ones
On Slurm the shard comes from the job array (SLURM_ARRAY_TASK_ID / _COUNT): see research/cluster/.
Output: outputs/research/phyground_all/<stem>/seed0/
"""

import argparse
import json
import os
from pathlib import Path

from research.experiments.four_steps.run import STEPS
from research.experiments.phyground.run import INPUTS as FIRST
from research.experiments.phyground.run import SOURCE
from research.experiments.phyground_scan.run import COUNT, SEED, lowest_persistence
from research.experiments.step_sweep.run import record

OUT = Path("outputs/research/phyground_all")
DIM = 256


def inputs() -> list[str]:
    """PhyGround inputs not run on the PC, lowest human persistence score first."""
    done = set(FIRST) | set(lowest_persistence(COUNT))
    ranked = json.loads((SOURCE / "cosmos2b_persistence_rank.json").read_text())
    return [r["video"] for r in ranked if r["video"] not in done]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="print the inputs and exit")
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    args = parser.parse_args()
    stems = inputs()
    if args.list:
        print("\n".join(stems), f"\n{len(stems)} inputs", sep="")
        return
    mine = stems[args.shard :: args.shards]
    print(f"shard {args.shard}/{args.shards}: {len(mine)} inputs", flush=True)
    record(OUT, STEPS, DIM, mine, [SEED])


if __name__ == "__main__":
    main()
