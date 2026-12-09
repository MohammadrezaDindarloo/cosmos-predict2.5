#!/bin/bash
# One array task = one shard of experiments/phyground_all (~13 min per input on an RTX 5090, ~27 on an A40).
# The 195 inputs are split into 24 shards; each cluster takes its own shards (no shared disk between them):
#   dmog: sbatch --array=0-11 --export=ALL,SHARDS=24 research/cluster/record.sbatch
#   mlp:  sbatch --array=12-23%4 --export=ALL,SHARDS=24,NODE_LOCAL=1 --partition=ICF-Free --gres=gpu:nvidia_l40s:1 research/cluster/record.sbatch
#   test: sbatch --array=0 --export=ALL,SHARDS=195 ...    (input 0 alone)
# NODE_LOCAL=1 (mlp, whose home is a slow shared Lustre): everything the job reads or writes heavily is on
# the node's local disk. $NODE_ENV (environment from setup_node.sbatch + weights) is unpacked once per node
# and reused by later jobs there (remove it with cleanup_node.sbatch at the end); the job's own work folder is
# deleted on exit; each finished input is moved to $COSMOS_SCRATCH as whole files.
# Run from the repo root. Logs: logs/slurm/
#SBATCH --job-name=cosmos-record
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
echo "node $(hostname -s)"
WORK=()
if [ "${NODE_LOCAL:-0}" = 1 ]; then
    COSMOS_SCRATCH="${COSMOS_SCRATCH:-$HOME/cosmos-predict2.5-data}"
    NODE_ENV="/disk/scratch/$USER/cosmos-env"  # fixed path: the venv holds absolute paths
    mkdir -p "$NODE_ENV" && df -h /disk/scratch | tail -1
    (
        flock 9
        [ -f "$NODE_ENV/.ready" ] || {
            tar -xf "$COSMOS_SCRATCH/node-env.tar" -C "$NODE_ENV"
            cp -r "$COSMOS_SCRATCH/hf-cache" "$NODE_ENV/"
            touch "$NODE_ENV/.ready"
        }
    ) 9>"$NODE_ENV/.lock"
    JOB="/disk/scratch/$USER/cosmos-job-$SLURM_JOB_ID"
    trap 'rm -rf "$JOB"' EXIT
    export COSMOS_VENV="$NODE_ENV/venv" COSMOS_FFMPEG="$NODE_ENV/ffmpeg6" HF_HUB_CACHE="$NODE_ENV/hf-cache"
    WORK=(--work "$JOB")
fi
source research/cluster/env.sh
nvidia-smi -L
python -m research.experiments.phyground_all.run --shard "$SLURM_ARRAY_TASK_ID" --shards "${SHARDS:-$SLURM_ARRAY_TASK_COUNT}" "${WORK[@]}" &
wait $!  # in the background so the EXIT trap also runs when Slurm stops the job
