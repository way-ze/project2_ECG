#!/bin/bash
#SBATCH --job-name=task4_ensemble
#SBATCH --partition=l40s
#SBATCH --qos=l40s-30min
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=log/task4_ensemble_%j.out
#SBATCH --error=log/task4_ensemble_%j.err
# CPU-only: the ensemble only averages saved predictions (needs output/task{2_resnet,3_xgboost}_preds.npz).
# If the partition refuses jobs without a GPU, add: #SBATCH --gres=gpu:1

# Run from the repository root:
#   mkdir -p log output
#   sbatch task_4.sbatch

set -euo pipefail

echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo "Workdir  : $(pwd)"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ground
set -u

which python
python -u task_4_ensemble.py

echo "Finished : $(date)"
