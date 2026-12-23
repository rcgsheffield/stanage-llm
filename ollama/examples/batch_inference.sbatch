#!/usr/bin/env bash
#
# Non-interactive batch inference over a dataset of prompts.
#
# This is the "scale past interactive" path: submit it and walk away. It grabs
# a GPU, starts the model, runs every prompt in common/data/prompts.jsonl through
# it, writes the answers to fastdata, and shuts the server down.
#
# Submit from the repo root ON A LOGIN NODE (after running ollama/scripts/00_setup.sh):
#
#     sbatch ollama/examples/batch_inference.sbatch                  # bundled sample prompts
#     sbatch ollama/examples/batch_inference.sbatch my_prompts.jsonl # your own data
#     sbatch --array=0-3 ollama/examples/batch_inference.sbatch my_prompts.jsonl
#                                    # split across 4 jobs, one GPU each
#     sbatch --export=ALL,RUN_NAME=exp1 ollama/examples/batch_inference.sbatch my_prompts.jsonl
#                                    # named run: submit the same command again to resume it
#
# Watch it with:   squeue --me
# Cancel it with:  scancel <job-id>
#
# --- SLURM resource request -------------------------------------------------
#SBATCH --job-name=llm-batch
#SBATCH --partition=gpu             # single GPU partition on Stanage; GPU type is set by --gres below
#SBATCH --qos=gpu                   # required for the GPU partitions on Stanage
#SBATCH --gres=gpu:a100:1          # one A100 (80 GB); or gpu:h100:1 / gpu:h100nvl:1 / gpu:rtx6000:1
                                    # (other types need more CPUs/RAM: see the per-GPU minimums in ollama/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --mem=82G                   # ~ one A100's worth of host RAM
#SBATCH --time=01:00:00             # batch jobs may run up to 96:00:00
# Uncomment to be emailed when the job ends or fails:
##SBATCH --mail-user=you@sheffield.ac.uk
##SBATCH --mail-type=END,FAIL
# Written next to server.log/results.*.jsonl (this job's other output) rather
# than the submission directory, so a run's files stay together. SLURM writes
# this file itself, before ollama/config.sh is sourced below, so it can't
# reference $PARSCRATCH -- SLURM's own %u/%j substitution is used instead.
#SBATCH --output=/mnt/parscratch/users/%u/ollama/llm-batch.%j.out
# Run again if the node fails (Stanage doesn't requeue jobs by default). The
# job keeps its id, so it finds its results file and skips finished prompts.
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

# results.*.jsonl holds every prompt and completion verbatim, so don't let the
# default umask (0022) make it world-readable on the shared fastdata
# filesystem. Contained to this job -- the sbatch script runs in its own
# process.
#
# NOTE: this does NOT cover the --output file declared above. slurmstepd opens
# llm-batch.%j.out before this line runs, using the umask recorded when you
# ran sbatch. That file is kept private only by $OLLAMA_DIR being mode 700
# (see ollama/scripts/00_setup.sh); submit with `umask 077 && sbatch ...` if you want
# its own mode tightened as well.
umask 077

# SLURM starts the job in the directory you submitted from (the repo root).
source ollama/config.sh

# Results go to fastdata, keyed by job id (or RUN_NAME, if set) so runs don't
# clobber each other. Prompts already answered in that file are skipped.
INPUT="${1:-common/data/prompts.jsonl}"
RUN="${RUN_NAME:-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}"
if [[ ! "$RUN" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: RUN_NAME may only contain letters, digits, '.', '_' and '-' (got '$RUN')." >&2
  exit 1
fi

# In a job array, task i of n runs every n-th prompt and writes its own file.
# The shard count is in the file name so that resuming a named run with a
# different array size starts afresh instead of mixing two different splits.
SHARD=0
NUM_SHARDS=1
OUT="$OLLAMA_DIR/results.$RUN.jsonl"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  SHARD=$(( SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN ))
  NUM_SHARDS="$SLURM_ARRAY_TASK_COUNT"
  if (( SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1 != NUM_SHARDS )); then
    echo "ERROR: the job array must be contiguous, e.g. --array=0-3 (not 0-6:2 or 1,3,5)." >&2
    exit 1
  fi
  OUT="$OLLAMA_DIR/results.$RUN.${SHARD}of${NUM_SHARDS}.jsonl"
fi

echo "Job $SLURM_JOB_ID running $MODEL on $(hostname)"
apptainer exec --nv "$OLLAMA_SIF" nvidia-smi -L || true

# Start the server (this defines the `stop_ollama` helper too).
source ollama/scripts/start_ollama.sh

python3 ollama/examples/batch_infer.py "$INPUT" "$OUT" \
  --shard-index "$SHARD" --num-shards "$NUM_SHARDS"

# Always stop the server so the node is left clean.
stop_ollama

echo "Results written to $OUT"
