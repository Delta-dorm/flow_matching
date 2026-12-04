#!/usr/bin/env bash
#SBATCH --job-name=flow-matching
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
# Activate your existing torch environment BEFORE sbatch; add partition/account as sbatch flags.
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
# Slurm selects the allocated GPU through CUDA_VISIBLE_DEVICES; preserve it.
bash learning_lab/scripts/server_run.sh learning_lab/configs/server.json "runs/slurm-${SLURM_JOB_ID}"
