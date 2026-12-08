#!/bin/bash
# One-time environment setup for MSc.Q (MR.Q extended to chemistry).
# Run from the repo root on a login node (needs internet):
#   bash MSc.Q/setup_env.sh
# The env lives in scratch because $HOME has a small quota.
set -euo pipefail

ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mscq}

module load anaconda3
eval "$(conda shell.bash hook)"
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-$HOME/scratch/conda_pkgs}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$HOME/scratch/.pip_cache}

if [[ ! -d "$ENV_PREFIX" ]]; then
    conda create -y -p "$ENV_PREFIX" python=3.11
fi
conda activate "$ENV_PREFIX"

# CUDA build of torch (bundled CUDA runtime works with the cluster drivers; no module needed).
pip install --no-input "torch>=2.3.0" --index-url https://download.pytorch.org/whl/cu121
# RDKit wheels on PyPI are self-contained (no conda-forge needed).
pip install --no-input "rdkit>=2024.3.1" "numpy>=1.26,<3" "gymnasium>=1.0.0" "scipy>=1.11" "matplotlib>=3.8"

python - <<'EOF'
import torch, numpy, rdkit
from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, RDConfig
import os, sys
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
print('numpy', numpy.__version__, '| rdkit', rdkit.__version__)
m = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
print('aspirin QED', round(QED.qed(m), 4), 'logP', round(Crippen.MolLogP(m), 3))
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer
print('aspirin SA', round(sascorer.calculateScore(m), 3), '(SA_Score contrib OK)')
EOF
echo "MSc.Q env ready at $ENV_PREFIX"
