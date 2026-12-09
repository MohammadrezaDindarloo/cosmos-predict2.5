#!/bin/bash
# mlp, at the end: remove this project's files from one compute node's local disk. One job per node used
# (the nodes are printed at the top of every record log: grep -h '^node ' logs/slurm/cosmos-record-*):
#   sbatch --partition=ICF-Free --nodelist=scotia03 research/cluster/cleanup_node.sbatch
#SBATCH --job-name=cosmos-cleanup
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
echo "node $(hostname -s)"
rm -rf "/disk/scratch/$USER/cosmos-env" /disk/scratch/$USER/cosmos-job-*
rmdir "/disk/scratch/$USER" 2>/dev/null
ls -la "/disk/scratch/$USER" 2>&1; df -h /disk/scratch | tail -1
