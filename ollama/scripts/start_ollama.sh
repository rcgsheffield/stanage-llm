# shellcheck shell=bash
# Start the Ollama server inside the container, on a GPU node.
#
# Run this INSIDE an interactive GPU session, and SOURCE it (don't execute it)
# so the server keeps running in your shell and you get the `chat` helper:
#
#   source ollama/scripts/start_ollama.sh
#   chat                       # opens an interactive chat with $MODEL
#   chat "Summarise this: ..."  # or send a one-off prompt
#
# Interactive GPU use is discouraged on Stanage except for short smoke tests /
# debugging -- keep it to <= 1 h and use ollama/examples/batch_inference.sbatch for
# real work. Get a GPU session first with:
#   srun --partition=gpu --qos=gpu --gres=gpu:a100:1 --mem=82G --cpus-per-task=8 --time=01:00:00 --pty bash
#
# Refuses to run outside a SLURM job (i.e. on a login node) -- see
# _check_running_in_slurm_job in ollama/config.sh.
#
# This script is written to be safe to `source`: it does not enable `set -e`
# (which would kill your interactive shell on any error) and cleans up after
# itself via the `stop_ollama` helper.

# Resolve repo root whether sourced from repo root or from scripts/.
_STANAGE_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_STANAGE_ROOT="$(cd "$_STANAGE_HERE/../.." && pwd)"
# shellcheck source=../config.sh
source "$_STANAGE_ROOT/ollama/config.sh"

_check_running_in_slurm_job \
  "srun --partition=gpu --qos=gpu --gres=gpu:a100:1 --mem=82G --cpus-per-task=8 --time=01:00:00 --pty bash" \
  || return 1 2>/dev/null || exit 1

_check_ollama_host_loopback || return 1 2>/dev/null || exit 1

# Warns only -- see ollama/config.sh. Never blocks the session.
_check_fastdata_perms

# Unique per session/job on this node (SLURM job ID under srun/sbatch, else
# this shell's own PID). Passed into the container below so stop_ollama.sh
# and the idle watchdog can find THIS session's server (via
# _ollama_session_server_pids) and never touch another concurrent job's
# server on a shared node.
export OLLAMA_STANAGE_TAG="${SLURM_JOB_ID:-$$}"

# The command prefix shared by the server and the client. --nv exposes the
# GPU; -B /mnt/parscratch is explicit for clarity/portability (Stanage already
# auto-binds $HOME, /mnt/parscratch and temp dirs into containers).
_ollama() {
  apptainer exec --nv -B /mnt/parscratch \
    --env OLLAMA_MODELS="$OLLAMA_MODELS" \
    --env OLLAMA_HOST="$OLLAMA_HOST" \
    --env OLLAMA_STANAGE_TAG="$OLLAMA_STANAGE_TAG" \
    "$OLLAMA_SIF" ollama "$@"
}

if [[ ! -f "$OLLAMA_SIF" ]]; then
  echo "ERROR: container image not found at $OLLAMA_SIF" >&2
  echo "       Run setup first (README step 2):" >&2
  echo "         sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 --wrap="bash ollama/scripts/00_setup.sh"" >&2
  return 1 2>/dev/null || exit 1
fi

# Confirm we actually have a GPU (catches forgetting --gres / wrong node).
if ! apptainer exec --nv "$OLLAMA_SIF" nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: no GPU visible. Are you in a GPU session (srun ... --gres=gpu:a100:1)?" >&2
  echo "         Continuing on CPU -- this will be very slow." >&2
fi

# Scope the log by job id (or PID outside a SLURM job) so concurrent
# interactive sessions/batch jobs don't clobber each other's log.
export OLLAMA_LOG="$OLLAMA_DIR/server.${SLURM_JOB_ID:-$$}.log"

# The server logs every API request it handles, so the log is as sensitive as
# the prompts you send. Pre-create it 0600 inside a SUBSHELL: this file is
# sourced, so a bare `umask 077` would persist for the rest of your
# interactive shell and silently change the mode of everything else you go on
# to create. The `>` redirect below truncates without altering the mode.
( umask 077; : >"$OLLAMA_LOG" )

echo "==> Starting Ollama server (model: $MODEL) ..."
_ollama serve >"$OLLAMA_LOG" 2>&1 &
export OLLAMA_SERVER_PID=$!

echo -n "==> Waiting for server to be ready"
_ready=0
for _ in $(seq 1 60); do
  if curl -fsS "http://$OLLAMA_HOST" >/dev/null 2>&1; then _ready=1; break; fi
  echo -n "."
  sleep 1
done
echo
if [[ "$_ready" != "1" ]]; then
  echo "ERROR: server did not start. See $OLLAMA_LOG" >&2
  return 1 2>/dev/null || exit 1
fi

# Convenience helpers for the interactive session.
chat() { _ollama run "$MODEL" "$@"; }
stop_ollama() { bash "$_STANAGE_ROOT/ollama/scripts/stop_ollama.sh"; }

# Idle watchdog (on by default, opt out with OLLAMA_IDLE_TIMEOUT=0): if
# nothing has hit the Ollama API for $OLLAMA_IDLE_TIMEOUT minutes, stop the
# server and (under SLURM) cancel the job so the GPU is released even if the
# user walked away. $OLLAMA_LOG's mtime is used as the activity signal -- the
# server logs every API request it handles, so a stale log means an idle
# session.
_start_idle_watchdog() {
  local timeout_s=$(( OLLAMA_IDLE_TIMEOUT * 60 ))
  # In a job array, one task's SLURM_JOB_ID equals the array's own id, and
  # `scancel` on that id cancels EVERY task. <array>_<task> names just this one.
  local job="${SLURM_JOB_ID:-}"
  [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] && job="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  (
    while kill -0 "$OLLAMA_SERVER_PID" 2>/dev/null; do
      sleep 60
      local last idle
      last=$(stat -c %Y "$OLLAMA_LOG" 2>/dev/null || echo 0)
      idle=$(( $(date +%s) - last ))
      if (( idle >= timeout_s )); then
        {
          echo "==> No Ollama activity for ${OLLAMA_IDLE_TIMEOUT}m -- stopping server."
          [[ -n "$job" ]] && echo "==> Cancelling SLURM job $job to release the GPU."
        } | tee -a "$OLLAMA_LOG" >&2
        # Only THIS session's server -- never an unscoped pkill, which would
        # also kill your other jobs' servers on a shared node.
        # shellcheck disable=SC2046  # word-splitting the PID list is intended
        kill $(_ollama_session_server_pids "$OLLAMA_STANAGE_TAG") 2>/dev/null
        [[ -n "$job" ]] && scancel "$job"
        break
      fi
    done
  ) &
  export OLLAMA_WATCHDOG_PID=$!
}

echo "==> Ready. The API is at http://$OLLAMA_HOST"
echo "    chat                 # interactive chat with $MODEL"
echo '    chat "your prompt"   # single prompt'
echo "    stop_ollama          # stop the server when you are done"
echo "    Log: $OLLAMA_LOG"

if [[ ! "${OLLAMA_IDLE_TIMEOUT:-0}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: OLLAMA_IDLE_TIMEOUT must be a non-negative integer (minutes), got '${OLLAMA_IDLE_TIMEOUT}'." >&2
  return 1 2>/dev/null || exit 1
elif [[ "${OLLAMA_IDLE_TIMEOUT:-0}" -gt 0 ]]; then
  _start_idle_watchdog
  echo "    Idle watchdog active: auto-quit after ${OLLAMA_IDLE_TIMEOUT}m with no activity."
fi
