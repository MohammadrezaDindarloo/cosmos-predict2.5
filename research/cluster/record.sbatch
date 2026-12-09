#!/bin/bash
# One array task = one shard of experiments/phyground_all (~13 min per input on an RTX 5090, ~27 on an A40).
# The 195 inputs are split into 24 shards; each cluster takes its own shards (no shared disk between them):
#   dmog: sbatch --array=0-11 --export=ALL,SHARDS=24 research/cluster/record.sbatch
#   mlp:  sbatch --array=12-23%4 --export=ALL,SHARDS=24 --partition=ICF-Free --gres=gpu:nvidia_l40s:1 research/cluster/record.sbatch
#   test: sbatch --array=0 --export=ALL,SHARDS=195 ...    (input 0 alone)
# Run from the repo root. Logs: logs/slurm/
#SBATCH --job-name=cosmos-record
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
source research/cluster/env.sh
nvidia-smi -L
python -m research.experiments.phyground_all.run --shard "$SLURM_ARRAY_TASK_ID" --shards "${SHARDS:-$SLURM_ARRAY_TASK_COUNT}"
