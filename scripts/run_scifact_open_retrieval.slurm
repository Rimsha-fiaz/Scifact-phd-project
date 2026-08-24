#!/bin/bash
#SBATCH --job-name=sfopen_retrieval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/x2l44/citation-faithfulness-pr1/outputs/scifact_open_retrieval/logs/notebook27_retrieval_%j.out
#SBATCH --error=/home/x2l44/citation-faithfulness-pr1/outputs/scifact_open_retrieval/logs/notebook27_retrieval_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

export TMPDIR="/tmp/citation-faithfulness-${USER}-sfopen-${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

cleanup() {
    rm -rf "${TMPDIR}"
}
trap cleanup EXIT

"/home/x2l44/.conda/envs/citation-faithfulness/bin/python3.11"     "/home/x2l44/citation-faithfulness-pr1/scripts/scifact_open_retrieval_worker.py"     --execute
