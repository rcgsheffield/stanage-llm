#!/usr/bin/env bash
#
# Start a vLLM OpenAI-compatible server for the lifetime of ONE command, then
# shut it down. Run inside a GPU job -- normally via run_with_server.sbatch:
#
#   bash vllm-server/scripts/with_server.sh [--model M] [--revision R] -- COMMAND [ARGS...]
#
# 1. Starts `vllm serve` from the pinned image, on 127.0.0.1 and a free port,
#    requiring a random per-job API key. Weights load offline from $HF_HOME
#    at the commit recorded by scripts/download_model.sh.
# 2. Waits for /health and logs how long the model took to load.
# 3. Runs COMMAND with OPENAI_BASE_URL, OPENAI_API_KEY, MODEL and RUN_DIR
#    exported, so any OpenAI-compatible client works unchanged.
# 4. Stops the server when COMMAND exits, fails, or the job is cancelled or
#    near its walltime, and writes $RUN_DIR/run_metadata.json.
#
# Exits with COMMAND's exit code (or non-zero if the server never came up).

set -euo pipefail
umask 077

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../config.sh
source "$ROOT/vllm-server/config.sh"

usage() {
  echo "Usage: with_server.sh [--model HF_REPO_ID] [--revision REV] -- COMMAND [ARGS...]" >&2
  exit 2
}
while (($#)); do
  case "$1" in
    --model) [[ $# -ge 2 ]] || usage; MODEL="$2"; shift 2 ;;
    --revision) [[ $# -ge 2 ]] || usage; MODEL_REVISION="$2"; shift 2 ;;
    --) shift; break ;;
    -h | --help) usage ;;
    -*) echo "ERROR: unknown option $1 (put your command after --)" >&2; usage ;;
    *) break ;;
  esac
done
(($#)) || { echo "ERROR: no command given to run against the server." >&2; usage; }
DRIVER_ARGV=("$@")

# --- Pre-flight -----------------------------------------------------------------
_check_running_in_slurm_job "sbatch vllm-server/run_with_server.sbatch -- COMMAND" || exit 1

if ! command -v apptainer >/dev/null 2>&1; then
  echo "ERROR: 'apptainer' not found on $(hostname); submit this as a GPU job." >&2
  exit 1
fi
if [[ ! -f "$VLLM_SIF" || ! -d "$VLLM_OVERLAY_DIR/torchcodec" ]]; then
  echo "ERROR: one-time setup not done (no $VLLM_SIF or torchcodec overlay)." >&2
  echo "       From a login node, in the repo root, run:" >&2
  echo '         sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash vllm-server/scripts/setup.sh"' >&2
  exit 1
fi
SIF_STATUS="$(_vllm_sif_status)"
if [[ "$SIF_STATUS" == mismatch ]]; then
  echo "ERROR: $VLLM_SIF is not the pinned VLLM_IMAGE ($VLLM_IMAGE)." >&2
  echo "       Re-run setup to pull it:" >&2
  echo '         sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash vllm-server/scripts/setup.sh"' >&2
  exit 1
elif [[ "$SIF_STATUS" == unknown ]]; then
  echo "WARNING: can't verify $VLLM_SIF matches VLLM_IMAGE (pulled before setup" >&2
  echo "         recorded the source). run_metadata.json will say so." >&2
fi
MODEL_JSON="$(_vllm_model_json "$MODEL" "$MODEL_REVISION")"
if [[ ! -f "$MODEL_JSON" ]]; then
  echo "ERROR: $MODEL@$MODEL_REVISION has not been downloaded ($MODEL_JSON missing)." >&2
  echo "       GPU jobs load weights offline. From a login node, in the repo root, run:" >&2
  echo "         sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 --wrap=\"bash vllm-server/scripts/download_model.sh --model $MODEL --revision $MODEL_REVISION\"" >&2
  exit 1
fi
MODEL_SHA="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' "$MODEL_JSON")"

# Tensor parallelism across every GPU SLURM gave this job.
N_GPUS=1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=, read -r -a _gpus <<<"$CUDA_VISIBLE_DEVICES"
  N_GPUS=${#_gpus[@]}
  unset _gpus
fi

TOOL_PARSER="${VLLM_TOOL_PARSER:-$(_vllm_tool_parser_for "$MODEL")}"
[[ "$TOOL_PARSER" == "none" ]] && TOOL_PARSER=""

RUN_ID="${SLURM_JOB_ID:-$$}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
RUN_DIR="$VLLM_SERVER_RUNS/$RUN_ID"
mkdir -p "$RUN_DIR"
SERVER_LOG="$RUN_DIR/server.log"

PORT="$(_stanage_pick_free_port)"
# The key is passed to the server only through its environment
# (APPTAINERENV_VLLM_API_KEY -> VLLM_API_KEY), never as a command-line
# argument: any user on the node can read other processes' argv with `ps`,
# but not their environment.
API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"

SERVE_ARGS=(
  "$MODEL"
  --revision "$MODEL_SHA"
  --served-model-name "$MODEL"
  --host 127.0.0.1
  --port "$PORT"
  --max-model-len "$VLLM_SERVER_MAX_MODEL_LEN"
  --gpu-memory-utilization "$VLLM_SERVER_GPU_MEM_UTIL"
  --tensor-parallel-size "$N_GPUS"
  --enable-prefix-caching
)
if [[ -n "$TOOL_PARSER" ]]; then
  SERVE_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
fi
if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
  read -r -a _extra <<<"$VLLM_SERVE_EXTRA_ARGS"
  SERVE_ARGS+=("${_extra[@]}")
  unset _extra
fi

# --- Shutdown and provenance (always run on exit) --------------------------------
SERVER_PID=""
DRIVER_PID=""
DRIVER_RC=""
LOAD_SECONDS=""
STARTED="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"

write_metadata() {
  local git_commit
  git_commit="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)"
  META_STARTED="$STARTED" META_LOAD="$LOAD_SECONDS" META_RC="$DRIVER_RC" \
  META_GIT="$git_commit" META_MODEL_JSON="$MODEL_JSON" \
  META_SERVE_ARGS="$(printf '%s\n' "${SERVE_ARGS[@]}")" \
  META_TOOL_PARSER="$TOOL_PARSER" META_N_GPUS="$N_GPUS" META_SIF_STATUS="$SIF_STATUS" \
    python3 - "$RUN_DIR/run_metadata.json" "${DRIVER_ARGV[@]}" <<'PY' || true
import json
import os
import socket
import sys
from datetime import datetime, timezone

env = os.environ.get
out, argv = sys.argv[1], sys.argv[2:]
with open(env("META_MODEL_JSON"), encoding="utf-8") as f:
    model = json.load(f)
meta = {
    "created": env("META_STARTED"),
    "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "slurm_job_id": env("SLURM_JOB_ID"),
    "slurm_array_task_id": env("SLURM_ARRAY_TASK_ID"),
    "node": socket.gethostname(),
    "git_commit": env("META_GIT") or None,
    "model": model,
    "settings": {
        "container_image": env("VLLM_IMAGE") or env("VLLM_SIF"),
        # True when the SIF's recorded source matches the pin; False if it
        # was pulled before setup recorded its source and can't be checked.
        "container_image_verified": env("META_SIF_STATUS") == "match",
        "server_args": [a for a in env("META_SERVE_ARGS", "").split("\n") if a],
        "tool_call_parser": env("META_TOOL_PARSER") or None,
        "n_gpus": int(env("META_N_GPUS", "1")),
    },
    "server_load_seconds": int(env("META_LOAD")) if env("META_LOAD") else None,
    "driver_command": argv,
    "driver_exit_code": int(env("META_RC")) if env("META_RC") else None,
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY
}

stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "==> Stopping vLLM server"
    # The server runs in its own process group (setsid below), so this also
    # reaches vLLM's engine worker processes.
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  fi
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}

on_exit() {
  local rc=$?
  stop_server
  write_metadata
  echo "==> Run directory: $RUN_DIR"
  exit "$rc"
}

# SIGTERM arrives on `scancel` and, with `#SBATCH --signal=B:TERM@120`, two
# minutes before the walltime. Pass it on to the driver so it can stop
# cleanly (examples/*.py append each result as it finishes, so nothing done
# is lost), but kill it after VLLM_SERVER_DRIVER_GRACE seconds so there is
# still time to stop the server and write run_metadata.json before SLURM
# kills the job. Then exit with the driver's code; on_exit stops the server.
on_signal() {
  trap '' TERM INT
  echo "==> Received termination signal; stopping driver and server" >&2
  if [[ -n "$DRIVER_PID" ]]; then
    kill -TERM -- "-$DRIVER_PID" 2>/dev/null || true
    local waited=0
    while kill -0 "$DRIVER_PID" 2>/dev/null && (( waited < VLLM_SERVER_DRIVER_GRACE )); do
      sleep 1
      waited=$((waited + 1))
    done
    if kill -0 "$DRIVER_PID" 2>/dev/null; then
      echo "==> Driver still running after ${VLLM_SERVER_DRIVER_GRACE}s; killing it" >&2
      kill -KILL -- "-$DRIVER_PID" 2>/dev/null || true
    fi
    DRIVER_RC=0
    wait "$DRIVER_PID" 2>/dev/null || DRIVER_RC=$?
    # Anything the command left behind in its group.
    kill -KILL -- "-$DRIVER_PID" 2>/dev/null || true
    DRIVER_PID=""
  fi
  # No driver yet (signal during server startup): DRIVER_RC stays empty, so
  # run_metadata.json records driver_exit_code: null.
  exit "${DRIVER_RC:-143}"
}
trap on_exit EXIT
trap on_signal TERM INT

# --- Start the server ----------------------------------------------------------
echo "==> Job ${SLURM_JOB_ID:-local} on $(hostname): serving $MODEL @ ${MODEL_SHA:0:12} on $N_GPUS GPU(s)"
[[ -n "$TOOL_PARSER" ]] && echo "    Tool calling on (parser: $TOOL_PARSER)"
echo "    Server log: $SERVER_LOG"

_vllm_container_env
export APPTAINERENV_VLLM_API_KEY="$API_KEY"
# Server only: weights are read from $HF_HOME at the pinned SHA, never fetched.
export APPTAINERENV_HF_HUB_OFFLINE=1
setsid apptainer exec --nv --bind /mnt/parscratch "$VLLM_SIF" \
  vllm serve "${SERVE_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
# Don't leak the server-only variables into the driver (which might start
# containers of its own).
unset APPTAINERENV_VLLM_API_KEY APPTAINERENV_HF_HUB_OFFLINE

T0=$SECONDS
echo -n "==> Waiting for the server (up to ${VLLM_SERVER_STARTUP_TIMEOUT}s)"
until curl -fsS -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo
    echo "ERROR: vLLM server exited during startup. Last lines of $SERVER_LOG:" >&2
    tail -n 40 "$SERVER_LOG" >&2
    exit 1
  fi
  if (( SECONDS - T0 >= VLLM_SERVER_STARTUP_TIMEOUT )); then
    echo
    echo "ERROR: server not ready after ${VLLM_SERVER_STARTUP_TIMEOUT}s. See $SERVER_LOG," >&2
    echo "       or raise VLLM_SERVER_STARTUP_TIMEOUT for a large model." >&2
    exit 1
  fi
  echo -n "."
  sleep 5
done
LOAD_SECONDS=$(( SECONDS - T0 ))
echo
echo "==> Server ready after ${LOAD_SECONDS}s at http://127.0.0.1:$PORT/v1"

# --- Run the driver --------------------------------------------------------------
export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENAI_API_KEY="$API_KEY"
export MODEL RUN_DIR
echo "==> Running: ${DRIVER_ARGV[*]}"
# In the background + `wait`, so the TERM trap can run while it works; in
# its own process group (setsid, like the server), so on_signal reaches any
# processes the command starts, e.g. a `bash -c` wrapper's children.
setsid "${DRIVER_ARGV[@]}" &
DRIVER_PID=$!
DRIVER_RC=0
wait "$DRIVER_PID" || DRIVER_RC=$?
DRIVER_PID=""
echo "==> Driver finished with exit code $DRIVER_RC"
exit "$DRIVER_RC"
