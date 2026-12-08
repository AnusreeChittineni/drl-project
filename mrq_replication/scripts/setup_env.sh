#!/bin/bash
# One-time environment setup on PACE. Run from the repo root, ideally on an interactive GPU node:
#   salloc -p <gpu partition> --gres=gpu:1 -t 1:00:00   (then)   bash mrq_replication/scripts/setup_env.sh
# The conda env lives in scratch by default because $HOME has a small quota.
set -euo pipefail

ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mrq}

module load anaconda3
eval "$(conda shell.bash hook)"
if [[ ! -d "$ENV_PREFIX" ]]; then
    conda create -y -p "$ENV_PREFIX" python=3.11
fi
conda activate "$ENV_PREFIX"
export PIP_CACHE_DIR=$HOME/scratch/.pip_cache

export PYTHONNOUSERSITE=1
# CUDA 12.8 build of torch: needed for the Blackwell GPUs on ICE, and works on the older ones (L40S, RTX 6000).
# This is the build the pixel runs used (torch 2.7.1+cu128, full list in scripts/pip_freeze.txt).
pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
pip install -r MRQ-modified/MRQ-OG/requirements.txt "gymnasium[mujoco]"

MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python - <<'EOF'
import torch, gymnasium, dm_control, ale_py, mujoco
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
print('gymnasium', gymnasium.__version__, '| mujoco', mujoco.__version__, '| ale_py', ale_py.__version__)
import gymnasium as gym
gym.make('HalfCheetah-v4').reset(seed=0); print('Gym mujoco OK')
gym.register_envs(ale_py); gym.make('ALE/Pong-v5').reset(seed=0); print('Atari OK')
from dm_control import suite
env = suite.load('walker', 'walk'); env.reset(); print('DMC OK')
print('render shape', env.physics.render(84, 84, camera_id=0).shape, '(DMC-visual EGL OK)')
EOF
