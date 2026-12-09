# Source from the repo root on a cluster, as cosmos_env.sh on the PC:  source research/cluster/env.sh
# The CUDA 13 libraries come from the nvidia-*-cu13 pip wheels (no system CUDA toolkit needed).
# Everything big (outputs, weights copied from the PC, FFmpeg) lives in one folder, $COSMOS_SCRATCH:
#   dmog: ~/sharedscratch/cosmos-predict2.5      mlp: ~/cosmos-predict2.5-data
if [ -z "${COSMOS_SCRATCH:-}" ]; then
    if [ -d "$HOME/sharedscratch" ]; then COSMOS_SCRATCH="$HOME/sharedscratch/cosmos-predict2.5"; else COSMOS_SCRATCH="$HOME/cosmos-predict2.5-data"; fi
fi
export COSMOS_SCRATCH
source "${COSMOS_VENV:-.venv}/bin/activate"  # mlp jobs: a copy on the node's local disk (record.sbatch)
_CU13="$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13"))')"
export CUDA_HOME="$_CU13"
_FFMPEG="${COSMOS_FFMPEG:-$COSMOS_SCRATCH/ffmpeg6}/lib"  # FFmpeg 6 for decord (conda-forge, user level)
export LD_LIBRARY_PATH="$_CU13/lib${FFMPEG_LIB:+:$FFMPEG_LIB}:$_FFMPEG${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$COSMOS_SCRATCH/hf-cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"  # weights were copied from the PC: no token on the cluster
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset _CU13 _FFMPEG
