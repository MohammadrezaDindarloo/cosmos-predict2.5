#!/bin/bash
# mlp, once: build the Python environment and FFmpeg 6 on a compute node's local disk and pack them into one
# file, $COSMOS_SCRATCH/node-env.tar, which record.sbatch (NODE_LOCAL=1) unpacks on each node it runs on.
# Nothing heavy runs on the login node; the shared Lustre home only receives that one file.
#   sbatch --partition=ICF-Free --gres=gpu:nvidia_l40s:1 research/cluster/setup_node.sbatch
# Built at the same fixed path record.sbatch uses (the venv holds absolute paths), then removed. Logs: logs/slurm/
#SBATCH --job-name=cosmos-setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
COSMOS_SCRATCH="${COSMOS_SCRATCH:-$HOME/cosmos-predict2.5-data}"
NODE_ENV="/disk/scratch/$USER/cosmos-env"
echo "node $(hostname -s)"
[ ! -e "$NODE_ENV" ] || { echo "$NODE_ENV exists on this node: run cleanup_node.sbatch here first"; exit 1; }
mkdir -p "$NODE_ENV" && df -h /disk/scratch | tail -1
trap 'rm -rf "$NODE_ENV"' EXIT
export UV_PROJECT_ENVIRONMENT="$NODE_ENV/venv" UV_PYTHON_INSTALL_DIR="$NODE_ENV/python" UV_CACHE_DIR="$NODE_ENV/uv-cache"
uv sync --extra=cu130
CONDA_PKGS_DIRS="$NODE_ENV/pkgs" /opt/conda/bin/conda create -y -q -p "$NODE_ENV/ffmpeg6" -c conda-forge --override-channels "ffmpeg=6"
COSMOS_VENV="$NODE_ENV/venv" COSMOS_FFMPEG="$NODE_ENV/ffmpeg6" source research/cluster/env.sh
python -c "import torch, decord; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'decord ok')"
tar -cf "$COSMOS_SCRATCH/node-env.tar.part" -C "$NODE_ENV" venv python ffmpeg6
mv "$COSMOS_SCRATCH/node-env.tar.part" "$COSMOS_SCRATCH/node-env.tar"
ls -lh "$COSMOS_SCRATCH/node-env.tar"
