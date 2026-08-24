#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=cf-pr1-nb11
#SBATCH --output=/home/x2l44/citation-faithfulness-pr1/slurm_logs/nb11_%j.out
#SBATCH --error=/home/x2l44/citation-faithfulness-pr1/slurm_logs/nb11_%j.err

set -euo pipefail

cd /home/x2l44/citation-faithfulness-pr1

TOKEN=$(
    /home/x2l44/.conda/envs/citation-faithfulness/bin/python \
    -c 'import secrets; print(secrets.token_hex(32))'
)

NODE=$(hostname)

echo "JUPYTER_URL=http://${NODE}:8892/lab?token=${TOKEN}"
echo "NODE=${NODE}"
echo "JOB=${SLURM_JOB_ID}"
echo "GPU=${CUDA_VISIBLE_DEVICES}"

exec /home/x2l44/.conda/envs/citation-faithfulness/bin/jupyter lab \
    --no-browser \
    --ip=0.0.0.0 \
    --port=8892 \
    --ServerApp.port_retries=0 \
    --ServerApp.allow_remote_access=True \
    --ServerApp.root_dir=/home/x2l44/citation-faithfulness-pr1 \
    --IdentityProvider.token="${TOKEN}"
