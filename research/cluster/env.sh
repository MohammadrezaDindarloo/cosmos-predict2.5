# Source from the repo root on a cluster, as cosmos_env.sh on the PC:  source research/cluster/env.sh
# The CUDA 13 libraries come from the nvidia-*-cu13 pip wheels (no system CUDA toolkit needed);
# model weights go to the big scratch filesystem, not the home quota.
source .venv/bin/activate
_CU13="$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13"))')"
export CUDA_HOME="$_CU13"
export LD_LIBRARY_PATH="$_CU13/lib${FFMPEG_LIB:+:$FFMPEG_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/sharedscratch/hf-cache}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset _CU13
