#!/usr/bin/env bash
#
# Download a model's weights to fastdata ($HF_HOME) and record the exact
# commit SHA, so server jobs can load it offline. Run it as a CPU job, from
# the repo root on a login node, once per model (or revision):
#
#   sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 \
#          --wrap="bash vllm-server/scripts/download_model.sh"
#   sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 \
#          --wrap="bash vllm-server/scripts/download_model.sh --model Qwen/Qwen2.5-14B-Instruct"
#
# Defaults to MODEL / MODEL_REVISION from vllm-server/config.sh. Gated models
# (Llama, Gemma, ...) need a Hugging Face token saved in $HF_HOME/token (mode
# 600; see the README). Don't rely on `export HF_TOKEN`: Stanage sets
# SBATCH_EXPORT, so your login environment does not reach the job.
# Already-downloaded files are skipped, so re-running is cheap.

set -euo pipefail
umask 077

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../config.sh
source "$ROOT/vllm-server/config.sh"

while (($#)); do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) MODEL_REVISION="$2"; shift 2 ;;
    *) echo "Usage: download_model.sh [--model HF_REPO_ID] [--revision REV]" >&2; exit 2 ;;
  esac
done

DOWNLOAD_CMD="sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 --wrap=\"bash vllm-server/scripts/download_model.sh --model $MODEL\""
_check_running_in_slurm_job "$DOWNLOAD_CMD" || exit 1

if [[ ! -f "$VLLM_SIF" ]]; then
  echo "ERROR: vLLM image not found at $VLLM_SIF. Run setup first:" >&2
  echo '  sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash vllm-server/scripts/setup.sh"' >&2
  exit 1
fi

OUT="$(_vllm_model_json "$MODEL" "$MODEL_REVISION")"
mkdir -p "$(dirname "$OUT")" "$HF_HOME"

# The vLLM image ships huggingface_hub, so the download runs in the same
# pinned software stack as the server.
_vllm_container_env
apptainer exec --bind /mnt/parscratch "$VLLM_SIF" \
  python3 "$ROOT/common/download_model.py" "$MODEL" "$MODEL_REVISION" "$OUT"

echo "Recorded $OUT:"
cat "$OUT"
echo
echo "Next, from the repo root on a login node:"
echo "  sbatch vllm-server/run_with_server.sbatch --model $MODEL --revision $MODEL_REVISION -- python3 vllm-server/examples/multi_turn.py"
