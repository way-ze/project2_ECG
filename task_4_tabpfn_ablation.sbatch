#!/bin/bash
#SBATCH --job-name=task4_tabpfn_ablation
#SBATCH --partition=l40s
#SBATCH --qos=l40s-30min
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=log/task4_tabpfn_ablation_%j.out
#SBATCH --error=log/task4_tabpfn_ablation_%j.err

# Before submitting on sciCORE (one-time setup on the login node):
#   conda activate ground
#   pip install tabpfn
#   python -c "from tabpfn import TabPFNClassifier; import numpy as np; TabPFNClassifier(device='cpu', n_estimators=1).fit(np.zeros((10,2)), np.array([0,1]*5))"
#   (pre-caches TabPFN 3.5 weights in ~/.cache in case compute nodes lack internet)
#
# Then submit from the repository root:
#   mkdir -p log output
#   sbatch task_4_tabpfn_ablation.sbatch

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

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ground
set -u

which python

# Sanity-check CUDA visibility and free GPU memory before running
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

# Track B ablation: context size. Same script and settings as the final TabPFN run, but the context is a
# stratified, nested subsample of the 8 training folds (seed 42 + k). The full context (9,600 rows) is the
# final run itself (output/task4_tabpfn.json) and is not repeated.
for N in 500 1000 2000 4000; do
    echo "=== context size ${N} rows ==="
    python -u task_4_tabpfn.py --max-train-rows "${N}" \
        --output "output/task4_tabpfn_ctx${N}.json" \
        --preds-output "output/task4_tabpfn_ctx${N}_preds.npz"
done

# Summary table + figure over all context sizes (needs output/task4_tabpfn.json for the full context)
python -u task_4_tabpfn_ablation.py

echo "Finished : $(date)"
