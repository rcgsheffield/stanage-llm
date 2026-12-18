#!/usr/bin/env bash
#
# ONE-TIME SETUP for the job-scoped vLLM server example. Run it ONCE, as a
# CPU job, from the repo root on a Stanage login node:
#
#   sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
#          --wrap="bash vllm-server/scripts/setup.sh"
#
# Add --lm-eval to also build the lm-evaluation-harness client environment
# used by examples/lm_eval.sbatch:
#
#   sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
#          --wrap="bash vllm-server/scripts/setup.sh --lm-eval"
#
# Everything goes into fastdata ($PARSCRATCH/vllm):
#   1. The pinned vLLM container image (~10 GB; this is the slow part) and
#      the torchcodec overlay -- shared with workflows/snakemake-vllm/, so
#      skipped if that example's setup already ran.
#   2. Optionally (--lm-eval), a Python virtual environment with
#      lm-evaluation-harness, from requirements-lm-eval.txt.
#
# Model weights are NOT downloaded here: use scripts/download_model.sh for
# each model you want to serve. Safe to re-run; finished steps are skipped.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EX="$(cd "$HERE/.." && pwd)"
# shellcheck source=../config.sh
source "$EX/config.sh"

LM_EVAL=0
for arg in "$@"; do
  case "$arg" in
    --lm-eval) LM_EVAL=1 ;;
    *) echo "Usage: setup.sh [--lm-eval]" >&2; exit 2 ;;
  esac
done

SETUP_CMD='sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash vllm-server/scripts/setup.sh"'
_check_running_in_slurm_job "$SETUP_CMD" || exit 1

if ! command -v apptainer >/dev/null 2>&1; then
  echo "ERROR: 'apptainer' not found on $(hostname). It is only installed on" >&2
  echo "       Stanage worker nodes. From a login node, run:" >&2
  echo "         $SETUP_CMD" >&2
  exit 1
fi
if [[ ! -d /mnt/parscratch ]]; then
  echo "ERROR: /mnt/parscratch not found. This script must run on Stanage." >&2
  exit 1
fi

# --- 1. Fastdata directories, container image, torchcodec overlay -------------
_vllm_prepare_dirs "$VLLM_DIR/models" "$VLLM_SERVER_RUNS" || exit 1
_vllm_pull_image || exit 1
echo
_vllm_install_overlay || exit 1
echo

# --- 2. lm-evaluation-harness client (optional) ------------------------------
if (( LM_EVAL )); then
  _load_vllm_python_module
  if [[ -x "$VLLM_LM_EVAL_ENV/bin/lm_eval" ]]; then
    echo "==> lm-eval environment already present: $VLLM_LM_EVAL_ENV (re-syncing packages)"
  else
    echo "==> Creating Python virtual environment at $VLLM_LM_EVAL_ENV ($(python --version)) ..."
    python -m venv "$VLLM_LM_EVAL_ENV"
  fi
  PIP_CACHE_DIR="$VLLM_CACHE_DIR/pip" \
    "$VLLM_LM_EVAL_ENV/bin/python" -m pip install --quiet -r "$EX/requirements-lm-eval.txt"
  echo "==> $("$VLLM_LM_EVAL_ENV/bin/lm_eval" --help >/dev/null 2>&1 && echo "lm_eval ready" || echo "lm_eval NOT working") in $VLLM_LM_EVAL_ENV"
  echo
fi

echo "Setup complete. Next, from the repo root on a login node, download a model:"
echo "  sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 --wrap=\"bash vllm-server/scripts/download_model.sh\""
echo "then run a driver script against a job-scoped server:"
echo "  sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/multi_turn.py"
