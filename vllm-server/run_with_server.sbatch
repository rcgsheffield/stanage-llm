#!/usr/bin/env bash
#
# Run YOUR script against a vLLM OpenAI-compatible server that lives only as
# long as this GPU job. The server starts on 127.0.0.1 with a random per-job
# API key, your command runs with OPENAI_BASE_URL / OPENAI_API_KEY / MODEL /
# RUN_DIR set, and the GPU is released as soon as your command finishes.
#
# Submit from the repo root ON A LOGIN NODE (after scripts/setup.sh and
# scripts/download_model.sh for the model):
#
#   sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/multi_turn.py
#   sbatch vllm-server/run_with_server.sbatch --model Qwen/Qwen2.5-14B-Instruct \
#       -- python3 my_agent.py --input data.jsonl --out results.jsonl
#
# Everything after `--` is your command. Anything before it is passed to
# scripts/with_server.sh (--model, --revision). Override sbatch resources on
# the command line, e.g. `sbatch --time=24:00:00 --gres=gpu:h100:1 --cpus-per-task=12 ...`.
#
# Watch it:   squeue --me
# Output:     /mnt/parscratch/users/$USER/vllm/vllm-server.<jobid>.out
# Run files:  /mnt/parscratch/users/$USER/vllm/server-runs/<jobid>/
#
#SBATCH --job-name=vllm-server
#SBATCH --partition=gpu             # single GPU partition on Stanage; GPU type is set by --gres below
#SBATCH --qos=gpu                   # required for the GPU partitions on Stanage
#SBATCH --gres=gpu:a100:1           # one A100 (80 GB); or gpu:h100:1 / gpu:h100nvl:1 / gpu:rtx6000:1
#SBATCH --cpus-per-task=8           # documented per-GPU minimum for A100 (H100/H100 NVL: 12, RTX PRO 6000: 24)
#SBATCH --mem=82G                   # documented per-GPU minimum host RAM for A100/H100 (H100 NVL: 96G, RTX PRO 6000: 100G)
#SBATCH --time=04:00:00             # batch jobs may run up to 96:00:00
# SIGTERM 2 minutes before the walltime, so the driver can stop cleanly and
# the server is shut down before SLURM kills the job.
#SBATCH --signal=B:TERM@120
#SBATCH --output=/mnt/parscratch/users/%u/vllm/vllm-server.%j.out
##SBATCH --mail-user=you@sheffield.ac.uk
##SBATCH --mail-type=END,FAIL

set -euo pipefail

if [[ ! -f vllm-server/scripts/with_server.sh ]]; then
  echo "ERROR: submit this from the repo root (vllm-server/scripts/with_server.sh not found in $PWD)." >&2
  exit 1
fi

exec bash vllm-server/scripts/with_server.sh "$@"
