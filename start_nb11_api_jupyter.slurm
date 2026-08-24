#!/bin/bash
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --job-name=cf-pr1-api
#SBATCH --output=/home/x2l44/citation-faithfulness-pr1/slurm_logs/nb11_api_%j.out
#SBATCH --error=/home/x2l44/citation-faithfulness-pr1/slurm_logs/nb11_api_%j.err

set -euo pipefail

cd /home/x2l44/citation-faithfulness-pr1

export OPENAI_API_KEY="$(
    cat "$HOME/.config/openai/api_key"
)"

if [[ "$OPENAI_API_KEY" != sk-* ]]; then
    echo "ERROR: Valid OpenAI API key was not loaded."
    exit 1
fi

TOKEN=$(
    /home/x2l44/.conda/envs/citation-faithfulness/bin/python \
    -c 'import secrets; print(secrets.token_hex(32))'
)

NODE=$(hostname)

echo "JUPYTER_URL=http://${NODE}:8893/lab?token=${TOKEN}"
echo "NODE=${NODE}"
echo "JOB=${SLURM_JOB_ID}"
echo "OPENAI_API_KEY_LOADED=YES"

exec /home/x2l44/.conda/envs/citation-faithfulness/bin/jupyter lab \
    --no-browser \
    --ip=0.0.0.0 \
    --port=8893 \
    --ServerApp.port_retries=0 \
    --ServerApp.allow_remote_access=True \
    --ServerApp.root_dir=/home/x2l44/citation-faithfulness-pr1 \
    --IdentityProvider.token="${TOKEN}"
