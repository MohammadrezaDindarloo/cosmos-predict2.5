"""Every other PhyGround input, recorded on a cluster: video + activations, one shard per array task.

All PhyGround inputs not run on the PC yet (the 5 of experiments/phyground and the 50 of phyground_scan),
seed 0, recorded like phyground_scan/record.py: all 28 blocks at denoising steps 1, 15, 20, 35 (256 numbers
per token, projection seed 0), the predicted video at those steps and the final video (~5 GB per input).
Which ones hallucinate is decided afterwards from the videos, as for the scan. Each input is recorded only
while the disk has room (MIN_FREE, MAX_GB), so a shared scratch filesystem is never filled.

    python -m research.data.cluster --list                 # the inputs, in order
    python -m research.data.cluster --shard 3 --shards 8   # inputs 3, 11, 19, ...; skips done ones
    ... --out outputs/research/data/recordings/cluster   # on the PC
    ... --work /disk/scratch/me/job      # record on the node's local disk, move each finished input to OUT
On Slurm the shard comes from the job array (SLURM_ARRAY_TASK_ID / _COUNT): see research/cluster/.
Output: outputs/research/phyground_all/<stem>/seed0/
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from research.archive.phyground.run import INPUTS as FIRST
from research.data.first_scenes import STEPS
from research.data.paths import ROOT, SOURCE
from research.data.record import record
from research.data.scan import COUNT, SEED, lowest_persistence

OUT = ROOT / "phyground_all"  # on the cluster; collected to data/recordings/cluster on the PC
DIM = 256
MIN_FREE = 0.10  # stop when the filesystem holding OUT has less than 10% free (shared cluster scratch)
MAX_GB = 1100  # and when this project's recordings reach 1.1 TB (195 inputs x 4.6 GB = 0.9 TB)


def room_left() -> bool:
    disk = shutil.disk_usage(OUT)
    mine = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e9
    ok = disk.free / disk.total > MIN_FREE and mine < MAX_GB
    if not ok:
        print(f"stopping: {disk.free / disk.total:.0%} of the disk free, {mine:.0f} GB recorded", flush=True)
    return ok


def while_room(stems: list[str]):
    """The stems, checked for disk space before each one (record() iterates lazily)."""
    for stem in stems:
        if not room_left():
            return
        yield stem


def staged(stems, work: Path):
    """The stems not finished in OUT, each recorded in `work` and moved to OUT once the next one is asked
    for (record() iterates lazily), so the shared filesystem only sees whole finished files."""
    previous = None
    for stem in stems:
        if previous:
            shutil.move(work / previous, OUT / previous)
            previous = None
        if (OUT / stem / f"seed{SEED}" / "activations.pt").exists():
            continue
        shutil.rmtree(OUT / stem, ignore_errors=True)  # an unfinished copy from an interrupted move
        previous = stem
        yield stem
    if previous:
        shutil.move(work / previous, OUT / previous)


def inputs() -> list[str]:
    """PhyGround inputs not run on the PC, lowest human persistence score first."""
    done = set(FIRST) | set(lowest_persistence(COUNT))
    ranked = json.loads((SOURCE / "cosmos2b_persistence_rank.json").read_text())
    return [r["video"] for r in ranked if r["video"] not in done]


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="print the inputs and exit")
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--work", type=Path, help="record here (node-local disk) and move finished inputs to OUT")
    parser.add_argument("--shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    parser.add_argument("--out", type=Path, default=OUT, help="where finished inputs go (PC: data/recordings/cluster)")
    args = parser.parse_args()
    OUT = args.out
    stems = inputs()
    if args.list:
        print("\n".join(stems), f"\n{len(stems)} inputs", sep="")
        return
    mine = stems[args.shard :: args.shards]
    print(f"shard {args.shard}/{args.shards}: {len(mine)} inputs", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        record(args.work, STEPS, DIM, staged(while_room(mine), args.work), [SEED])
    else:
        record(OUT, STEPS, DIM, while_room(mine), [SEED])


if __name__ == "__main__":
    main()
