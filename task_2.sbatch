#!/bin/bash
#SBATCH --job-name=task2_resnet
#SBATCH --partition=l40s
#SBATCH --qos=l40s-30min
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=log/task2_resnet_%j.out
#SBATCH --error=log/task2_resnet_%j.err

# Run from the repository root after creating log/:
#   mkdir -p log output
#   sbatch task_2.sbatch

set -euo pipefail

echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Node     : $(hostname)"
echo "Started  : $(date)"
echo "Workdir  : $(pwd)"

N_VISIBLE=$(nvidia-smi -L | wc -l)
N_ALLOC=${SLURM_GPUS_ON_NODE:-1}
echo "Visible GPUs: $N_VISIBLE  allocated: $N_ALLOC  CUDA_VISIBLE_DEVICES(slurm): ${CUDA_VISIBLE_DEVICES:-unset}"

if [ "$N_VISIBLE" -gt "$N_ALLOC" ]; then
    GPU_IDX=${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}
    if [ -z "$GPU_IDX" ]; then
        GPU_IDX=$(scontrol show job -d "$SLURM_JOB_ID" | grep -oP 'GRES=gpu[^(]*\(IDX:\K[0-9,-]+' || true)
    fi
    if [ -z "$GPU_IDX" ]; then
        echo "Devices not constrained and no Slurm GPU index found, aborting"; exit 1
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$GPU_IDX
    echo "Unconstrained node: overriding CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# Activate the conda environment (temporarily disable `set -u` for conda's hooks)
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ground
set -u

which python

# Sanity-check CUDA visibility and free GPU memory before training
python - <<'EOF' || exit 1
import sys, torch
if not torch.cuda.is_available():
    sys.exit("No CUDA GPU visible, aborting")
p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
print(f"torch cuda:0 -> {p.name}, bus {p.pci_bus_id:#x}, {free/2**30:.1f}/{total/2**30:.1f} GiB free")
if free < 0.8 * total:
    sys.exit("Assigned GPU is already in use, aborting")
EOF

# Run full Task 2 ResNet experiment (10 folds x 9 HPs, max 200 epochs, patience 15)
python -u task_2_resnet.py

echo "Finished : $(date)"
