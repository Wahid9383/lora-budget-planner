#!/bin/bash
#SBATCH --job-name=lora-budget
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
# Submit from the repository root and add your own account and partition, e.g.
#   sbatch -A ACCOUNT -p PARTITION jobs/gpu.sbatch scripts/run_primary.py --length 512 --output artifacts/primary512
set -euo pipefail
srun --ntasks=1 --cpu-bind=cores .venv/bin/python "$@"
