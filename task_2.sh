#!/bin/bash
#SBATCH --job-name=task2_resnet
#SBATCH --output=log/task2_resnet_%j.out
#SBATCH --error=log/task2_resnet_%j.err
#SBATCH --time=01:00:00
#SBATCH --qos=gpu6hours
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo "Workdir  : $(pwd)"

# Load/activate conda environment
# module load Miniconda3
eval "$(conda shell.bash hook)"
conda activate physionet2012

which python
nvidia-smi || true

# Run full Task 2 ResNet experiment (10 folds x 9 HPs, max 200 epochs, patience 15)
python -u task_2_resnet.py

echo "Finished : $(date)"
