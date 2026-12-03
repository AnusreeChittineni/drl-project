#!/bin/bash
# Run the MSc.Q smoke test on a compute node. Submit from the MSc.Q directory:
#   sbatch scripts/run_smoke.sbatch
# Gate the real arrays on it so a broken commit cannot burn the allocation:
#   SM=$(sbatch --parsable scripts/run_smoke.sbatch)
#   sbatch --dependency=afterok:$SM --array=1-N%16 scripts/run_mscq.sbatch jobs/phase0.txt
#SBATCH --job-name=mscq_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x_%j.out

set -euo pipefail

REPO=${SLURM_SUBMIT_DIR}
ENV_PREFIX=${ENV_PREFIX:-$HOME/scratch/envs/mscq}
SCRATCH=${SCRATCH_DIR:-$HOME/scratch/mscq_smoke}

mkdir -p "$REPO/slurm_logs" "$SCRATCH"
echo "Host $(hostname) at $(date)"

unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_PREFIX"

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import rdkit; print('rdkit', rdkit.__version__)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$REPO"
python scripts/smoke_test.py --tmp "$SCRATCH/run_${SLURM_JOB_ID}"
echo "smoke test exit: $?"
