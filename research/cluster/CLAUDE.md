# cosmos-predict2.5 on a cluster: rules for the Claude Code agent

The user's PC sends you tasks through `ops claude <cluster> "..."` (repo `cluster-ops` on the PC).
This repo is NVIDIA Cosmos-Predict2.5 plus the user's research in `research/` (read
`research/README.md`): generate videos with the 2B image2world model and record the DiT's internal
activations, to find where and when the model hallucinates. On the cluster you only **record**
(GPU jobs); labelling and analysis happen on the PC.

## Rules (on top of the cluster's own CLAUDE.md one folder up)
- Never edit Cosmos files (everything outside `research/`). Edit `research/` only if the task says so,
  and never commit or push unless told to.
- Everything heavy goes through Slurm; the login node is only for `git`, `sbatch`, `squeue`, `scancel`,
  reading single log files (and `uv sync` on dmog). Never scan the shared filesystem recursively
  (`du`, `find`, `ls -R` over `~` or `$COSMOS_SCRATCH`): on mlp it loads the head node and Lustre for everyone.
- Keep the cluster clean: this project owns exactly the paths in **Footprint** below. Create
  nothing anywhere else (no files in `~`, `~/repos`, the scratch top level, no new conda envs
  or global installs); temporary files go to the job's `$TMPDIR` or under `$COSMOS_SCRATCH/tmp` and are
  deleted when done. If something new is needed, put it under `$COSMOS_SCRATCH` and add it to Footprint.
- There is no Hugging Face token on the cluster: the weights were copied from the PC into
  `$HF_HUB_CACHE` and jobs run with `HF_HUB_OFFLINE=1`. If a file is missing, report it; do not
  log in to Hugging Face.

## Footprint (everything this project has on the cluster)
    ~/repos/cosmos-predict2.5/            the repo; .venv (uv), logs/slurm/; outputs -> $COSMOS_SCRATCH/outputs
    $COSMOS_SCRATCH (set by research/cluster/env.sh):
        dmog ~/sharedscratch/cosmos-predict2.5/    mlp ~/cosmos-predict2.5-data/
        outputs/research/...              inputs (data/sources/phyground) and recordings (phyground_all)
        hf-cache/                         model weights, copied from the PC
        ffmpeg6/                          conda-forge FFmpeg 6 for decord (dmog)
        node-env.tar                      mlp: venv + Python + FFmpeg 6 in one file (setup_node.sbatch)
    mlp compute nodes, /disk/scratch/$USER/ (node-local disk, used only by jobs):
        cosmos-env/                       node-env.tar unpacked + the weights; reused by later jobs on the node
        cosmos-job-<jobid>/               one job's work folder, deleted when the job exits
    ~/.cache/uv                           uv's download cache (shared with other uv projects)
`git status` stays empty: `outputs` and `logs/` are in `.git/info/exclude`.
Remove everything: `rm -rf ~/repos/cosmos-predict2.5 $COSMOS_SCRATCH` (only when the user asks, after
collecting). Conda installs use `CONDA_PKGS_DIRS=$COSMOS_SCRATCH/tmp/pkgs` and delete that folder after,
so no download cache is left elsewhere (on dmog an older 2.3 GB cache in ~/miniconda3/pkgs stays: the
user decided to keep it for now). On mlp also run `cleanup_node.sbatch` on every node used (see its header).

## Setup (once per cluster; skip the steps already done)
mlp: its home is a slow shared Lustre, so nothing is built there: only the light steps below (`mkdir`, `ln`,
`.git/info/exclude`), then `sbatch --partition=ICF-Free --gres=gpu:nvidia_l40s:1 research/cluster/setup_node.sbatch`
builds the environment on a compute node into `$COSMOS_SCRATCH/node-env.tar`; record jobs use `NODE_LOCAL=1`.
dmog:
    cd ~/repos/cosmos-predict2.5
    uv sync --extra=cu130                         # Python 3.13, torch 2.9 + CUDA 13 wheels
    source research/cluster/env.sh                # sets $COSMOS_SCRATCH
    mkdir -p logs/slurm $COSMOS_SCRATCH/outputs && ln -sfn $COSMOS_SCRATCH/outputs outputs
    printf 'outputs\nlogs/\n' >> .git/info/exclude
    ls outputs/research/data/sources/phyground/first_images | wc -l    # 250: the inputs, copied from the PC
Moving to a checkout where the recorder is `research/data/cluster.py` (it was `experiments/phyground_all/run.py`):
the inputs moved too, so with no job of ours running: `mkdir -p outputs/research/data && mv outputs/research/sources
outputs/research/data/sources` (a rename, no copy). Recordings stay in `outputs/research/phyground_all`.
`decord` needs FFmpeg 6 shared libraries (`libavformat.so.60`). If `python -c "import decord"` fails
for that reason, install FFmpeg 6 at user level into `$COSMOS_SCRATCH/ffmpeg6` (conda-forge `ffmpeg=6`;
`env.sh` adds its `lib/` to `LD_LIBRARY_PATH`). On the login node `import decord` still fails (no `libcuda.so.1`):
check it inside a GPU job.

## Jobs
    python -m research.data.cluster --list       # the 195 inputs (login node is fine)
    sbatch --array=0 --export=ALL,SHARDS=195 research/cluster/record.sbatch   # test: input 0 alone
The 195 inputs are 24 shards; each cluster records its own (they share no disk), see the commands at
the top of `record.sbatch`: dmog shards 0-11 (2 GPUs per user), mlp shards 12-23 (L40S, ICF-Free).
A finished input has `outputs/research/phyground_all/<stem>/seed0/activations.pt` and a
`[<stem> seed 0] saved` line in its Slurm log; a rerun skips finished inputs, so resubmitting the
same array after a crash or time-out is safe. Logs: `logs/slurm/`.

## Storage: never fill the shared disk, delete after collecting
- One input is ~4.6 GB; all 195 are ~0.9 TB, split over two clusters. `research/data/cluster.py` checks before
  every input and stops when the filesystem has <10% free or this project holds 1.1 TB. Never raise
  those limits, never copy recordings around on the cluster, and report the free space in every report
  (`df -h $COSMOS_SCRATCH`, `du -sh $COSMOS_SCRATCH`).
- Collecting (driven from the PC): the small files first (each `video.mp4`, ~1 MB) for screening; then,
  for the inputs the user labels, small token datasets built here by a CPU job; those go to the PC.
- When the PC has confirmed it holds what it needs, delete the recordings
  (`outputs/research/phyground_all`), then, when the user says the cluster work is finished, the whole
  footprint (`rm -rf` the two folders above, and `~/.cache/uv` only if nothing else uses uv).

## Report
End every task with: jobs submitted (ids), inputs finished so far (count of `activations.pt`),
failures with the error lines from the log, and what you need from the user.
