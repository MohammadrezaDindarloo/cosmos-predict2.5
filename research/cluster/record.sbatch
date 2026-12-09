#!/bin/bash
# One array task = one shard of experiments/phyground_all (about 13 min per input on an RTX 5090).
#   sbatch --array=0-23%8 research/cluster/record.sbatch     # 24 shards, at most 8 GPUs at once
#   sbatch --array=0 --export=ALL,SHARDS=24 ...              # one shard alone (test)
# Run from the repo root. Logs: logs/slurm/
#SBATCH --job-name=cosmos-record
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
export FFMPEG_LIB="${FFMPEG_LIB:-$HOME/sharedscratch/cosmos-predict2.5/ffmpeg6/lib}"  # FFmpeg 6 for decord (conda-forge, user level)
source research/cluster/env.sh
nvidia-smi -L
python -m research.experiments.phyground_all.run --shard "$SLURM_ARRAY_TASK_ID" --shards "${SHARDS:-$SLURM_ARRAY_TASK_COUNT}"
