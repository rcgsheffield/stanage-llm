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

echo "Job $SLURM_JOB_ID running $MODEL on $(hostname)"
apptainer exec --nv "$OLLAMA_SIF" nvidia-smi -L || true

# Start the server (this defines the `stop_ollama` helper too).
source ollama/scripts/start_ollama.sh

# Run inference. Results go to fastdata, keyed by job id so runs don't clobber.
OUT="$OLLAMA_DIR/results.$SLURM_JOB_ID.jsonl"
INPUT="${1:-common/data/prompts.jsonl}"
python3 ollama/examples/batch_infer.py "$INPUT" "$OUT"

# Always stop the server so the node is left clean.
stop_ollama

echo "Results written to $OUT"
