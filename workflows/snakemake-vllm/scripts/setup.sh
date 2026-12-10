#!/usr/bin/env bash
#
# ONE-TIME SETUP for the Snakemake + vLLM batch workflow. Run it ONCE, as a
# CPU job, from the repo root on a Stanage login node:
#
#   sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
#          --wrap="bash workflows/snakemake-vllm/scripts/setup.sh"
#
# It does two things, both into fastdata ($PARSCRATCH/vllm):
#   1. Pulls the pinned vLLM container image (~10 GB; this is the slow part).
#   2. Creates a Python virtual environment (module Python + venv, as the
#      Stanage Python docs recommend) with Snakemake and its SLURM executor
#      plugin -- the "controller" side of the workflow.
#
# Model weights are NOT downloaded here: the workflow's download_model step
# fetches whichever model config.yaml names, so changing models needs no
# re-setup. Safe to re-run; finished steps are skipped.
#
# The Python module is VLLM_PYTHON_MODULE in common/vllm.sh (override it with
# an env var if the default stops resolving).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WF="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$WF/../.." && pwd)"
# shellcheck source=../config.sh
source "$ROOT/workflows/snakemake-vllm/config.sh"

SETUP_CMD='sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash workflows/snakemake-vllm/scripts/setup.sh"'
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
# Shared with vllm-server/ (see common/vllm.sh), so they are skipped if that
# example's setup already ran.
_vllm_prepare_dirs "$VLLM_DIR/runs" || exit 1
_vllm_pull_image || exit 1
echo
_vllm_install_overlay || exit 1
echo

# --- 2. Controller environment ----------------------------------------------
_load_vllm_python_module
if [[ -x "$VLLM_ENV/bin/snakemake" ]]; then
  echo "==> Environment already present: $VLLM_ENV (re-syncing packages)"
else
  echo "==> Creating Python virtual environment at $VLLM_ENV ($(python --version)) ..."
  # No --system-site-packages: keep the controller isolated from packages
  # bundled with the Python module.
  python -m venv "$VLLM_ENV"
fi
# pip cache on fastdata too, so the env doesn't fill the home quota.
PIP_CACHE_DIR="$VLLM_CACHE_DIR/pip" \
  "$VLLM_ENV/bin/python" -m pip install --quiet -r "$WF/requirements.txt"
echo "==> Snakemake $("$VLLM_ENV/bin/snakemake" --version) ready in $VLLM_ENV"

echo
echo "Setup complete. Next, from the repo root on a login node:"
echo "  sbatch workflows/snakemake-vllm/run_workflow.sbatch"
echo "or with your own data/model:"
echo "  sbatch workflows/snakemake-vllm/run_workflow.sbatch --config input=my_prompts.jsonl run_name=exp1"
