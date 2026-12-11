#!/usr/bin/env bash
# Settings shared by every example. Sourced by ollama/config.sh and
# common/vllm.sh -- you normally never source this directly.

# --- Where everything lives -------------------------------------------------
# Fastdata (/mnt/parscratch) has no quota, is fast (Lustre), and is reachable
# from BOTH the login nodes and the worker/GPU nodes. Your home directory
# (/users/$USER) is only 50 GB, so model weights and container images must
# NOT go there.
export PARSCRATCH="/mnt/parscratch/users/$USER"

# Keep Apptainer's build/pull cache off home too.
export APPTAINER_CACHEDIR="$PARSCRATCH/apptainer/cache"

# Refuse to run outside a SLURM job. Apptainer is only installed on Stanage's
# worker nodes, not the login nodes, and login nodes are shared and not meant
# for sustained compute anyway. SLURM_JOB_ID is set by both srun and sbatch
# and unset on a bare login-node shell, so its absence is a reliable "not in
# a job" signal. $1 is the command the caller should suggest instead.
# Override with STANAGE_ALLOW_NO_SLURM=1 for local/off-Stanage testing.
# Called by 00_setup.sh and start_ollama.sh.
_check_running_in_slurm_job() {
  local hint="$1"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    return 0
  fi
  if [[ "${STANAGE_ALLOW_NO_SLURM:-0}" == "1" ]]; then
    echo "WARNING: no SLURM_JOB_ID detected, but continuing because" >&2
    echo "         STANAGE_ALLOW_NO_SLURM=1." >&2
    return 0
  fi
  echo "ERROR: no active SLURM job detected (SLURM_JOB_ID is unset)." >&2
  echo "       You appear to be on a login node ($(hostname)), where" >&2
  echo "       Apptainer is not installed. Start a job with (from the repo root):" >&2
  echo "         $hint" >&2
  echo "       Set STANAGE_ALLOW_NO_SLURM=1 to override (e.g. local testing)." >&2
  return 1
}

# Print a free TCP port on 127.0.0.1, chosen by the OS. Used by the Ollama
# and vLLM server scripts so two jobs co-scheduled on the same physical node
# (Stanage doesn't guarantee exclusive node allocation) don't collide on a
# fixed port. This is collision AVOIDANCE only, not a security boundary: a
# random port doesn't stop a co-located user from finding it, since a
# loopback port scan takes seconds. See "Security" in README.md.
_stanage_pick_free_port() {
  python3 - <<'PY'
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}
