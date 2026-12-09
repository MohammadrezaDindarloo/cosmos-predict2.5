# cosmos-predict2.5 on a cluster: rules for the Claude Code agent

The user's PC sends you tasks through `ops claude <cluster> "..."` (repo `cluster-ops` on the PC).
This repo is NVIDIA Cosmos-Predict2.5 plus the user's research in `research/` (read
`research/README.md`): generate videos with the 2B image2world model and record the DiT's internal
activations, to find where and when the model hallucinates. On the cluster you only **record**
(GPU jobs); labelling and analysis happen on the PC.

## Rules (on top of the cluster's own CLAUDE.md one folder up)
- Never edit Cosmos files (everything outside `research/`). Edit `research/` only if the task says so,
  and never commit or push unless told to.
- Everything heavy goes through Slurm (`research/cluster/record.sbatch`); the login node is only for
  `git`, `uv sync`, `sbatch`, `squeue`, reading logs.
- Large data lives on scratch, not in the home quota: `outputs/` in this repo is a symlink to
  `~/sharedscratch/cosmos-predict2.5/outputs`, and model weights go to `$HF_HUB_CACHE` (set by
  `research/cluster/env.sh`).
- There is no Hugging Face token on the cluster: the weights were copied from the PC into
  `$HF_HUB_CACHE` and jobs run with `HF_HUB_OFFLINE=1`. If a file is missing, report it; do not
  log in to Hugging Face.

## Setup (once per cluster; skip the steps already done)
    cd ~/repos/cosmos-predict2.5
    uv sync --extra=cu130                         # Python 3.13, torch 2.9 + CUDA 13 wheels
    mkdir -p logs/slurm ~/sharedscratch/cosmos-predict2.5/outputs
    ln -sfn ~/sharedscratch/cosmos-predict2.5/outputs outputs
    ls outputs/research/sources/phyground/first_images | wc -l    # 250: the inputs, copied from the PC
`decord` needs FFmpeg 6 shared libraries (`libavformat.so.60`). If `python -c "import decord"` fails
for that reason, install FFmpeg 6 at user level (e.g. micromamba into `~/sharedscratch/ffmpeg6`) and
export `FFMPEG_LIB=<that env>/lib` before sourcing `research/cluster/env.sh` (add the export to the
sbatch file's environment, not to `env.sh`).

## Jobs
    python -m research.experiments.phyground_all.run --list       # the 195 inputs (login node is fine)
    sbatch --array=0 --export=ALL,SHARDS=195 research/cluster/record.sbatch   # test: input 0 alone
    sbatch --array=0-23%8 research/cluster/record.sbatch                      # all: 24 shards, 8 GPUs at most
A finished input has `outputs/research/phyground_all/<stem>/seed0/activations.pt` and a
`[<stem> seed 0] saved` line in its Slurm log; a rerun skips finished inputs, so resubmitting the
same array after a crash or time-out is safe. Logs: `logs/slurm/`.

## Report
End every task with: jobs submitted (ids), inputs finished so far (count of `activations.pt`),
failures with the error lines from the log, and what you need from the user.
