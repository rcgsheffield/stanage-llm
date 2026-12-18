#!/usr/bin/env bash
# Settings and setup helpers shared by the vLLM examples
# (workflows/snakemake-vllm/ and vllm-server/). Sourced by their config.sh
# files -- you normally never source this directly. Everything stays on
# fastdata (see common.sh). Override any variable by exporting it first.

_COMMON_VLLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$_COMMON_VLLM_DIR/common.sh"
unset _COMMON_VLLM_DIR

export VLLM_DIR="$PARSCRATCH/vllm"
# The image is ~10 GB, almost all of it the CUDA/PyTorch stack vLLM needs.
# One big file read by every GPU job is what fastdata is for (no quota); it
# isn't backed up, but setup can always re-pull it. A group can share one copy
# (e.g. under /usr/local/community, the Stanage area for shared software) by
# exporting VLLM_SIF=/path/to/vllm.sif before running anything.
export VLLM_SIF="${VLLM_SIF:-$VLLM_DIR/vllm.sif}"

# Pinned by digest, same convention as OLLAMA_IMAGE. This is the multi-arch
# index digest of vllm/vllm-openai:v0.32.0-cu129 -- the CUDA 12.9 build, which
# runs on a wider range of host NVIDIA drivers than the default CUDA 13 tags.
# Bump it for a newer vLLM; setup then re-pulls (see _vllm_pull_image). Tags:
# https://hub.docker.com/r/vllm/vllm-openai/tags
export VLLM_IMAGE="docker://vllm/vllm-openai@sha256:bc0445dac61accbf1c3b17fbb524a71eee0b1b32f55ba45952095e3be8991c3f"

# Overlay for a bug in the image above: it ships torchcodec 0.17.0 built for
# CUDA 13 (needs libnvrtc.so.13 / libcudart.so.13), but the image is CUDA 12.9,
# so `import vllm` fails. vLLM's requirements only say `torchcodec >= 0.14`, so
# the image build picked up the CUDA 13 wheel. Setup installs this CUDA 12.9
# build of torchcodec (a few MB, --no-deps) into VLLM_OVERLAY_DIR on fastdata,
# and every container command puts that directory first on PYTHONPATH.
# Drop both once a newer image fixes it (check with `import torchcodec`).
export VLLM_OVERLAY_DIR="$VLLM_DIR/pylibs"
export VLLM_TORCHCODEC_SPEC="${VLLM_TORCHCODEC_SPEC:-torchcodec==0.16.0+cu129}"
export VLLM_TORCHCODEC_INDEX="${VLLM_TORCHCODEC_INDEX:-https://download.pytorch.org/whl/cu129}"

# Compile caches (pip, torch.compile, Triton, vLLM): several GB written on
# first use, so keep them off the 50 GB home directory.
export VLLM_CACHE_DIR="$VLLM_DIR/cache"

# Hugging Face weights cache. vLLM loads safetensors from the HF Hub, not
# Ollama's GGUF blobs, so models are downloaded separately into here.
export HF_HOME="$PARSCRATCH/huggingface"

# Python module used to build host-side virtual environments (the Snakemake
# controller, the lm-eval client). Snakemake needs Python >= 3.11.
#
# This must be an architecture-independent Python: venv Pythons also run on
# the *GPU* nodes (AMD EPYC), while the login/CPU nodes are Intel. The
# `Python/*` modules in the el9 tree are built for the Intel CPUs and die with
# "Illegal instruction" (SIGILL) on the GPU nodes, so use Anaconda3, which
# lives in the arch-independent `common` tree. A venv is tied to the
# interpreter that built it: after changing the module, delete the venv and
# re-run setup.
export VLLM_PYTHON_MODULE="${VLLM_PYTHON_MODULE:-Anaconda3/2025.06-1}"

# Load VLLM_PYTHON_MODULE. Batch shells don't always inherit the `module`
# function, so source the init script first if needed.
_load_vllm_python_module() {
  if ! type module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh 2>/dev/null ||
      source /etc/profile.d/lmod.sh 2>/dev/null || true
  fi
  module load "$VLLM_PYTHON_MODULE"
}

# --- Setup helpers (called by each example's scripts/setup.sh) --------------

# Create every fastdata level we own as mode 700 (one level at a time,
# because `mkdir -p -m` only applies the mode to the last component). Prompts,
# completions and logs live under $VLLM_DIR, on a cluster-wide filesystem.
# Existing directories are left alone, as in ollama/scripts/00_setup.sh, but
# an open $VLLM_DIR is warned about.
_vllm_prepare_dirs() {
  local dir mode
  umask 077
  for dir in "$PARSCRATCH" "$VLLM_DIR" "$VLLM_CACHE_DIR" "$VLLM_DIR/tmp" \
             "$VLLM_OVERLAY_DIR" "$HF_HOME" \
             "$PARSCRATCH/apptainer" "$APPTAINER_CACHEDIR" "$@"; do
    if [[ ! -d "$dir" ]]; then
      mkdir -m 700 "$dir" 2>/dev/null || [[ -d "$dir" ]] || {
        echo "ERROR: could not create $dir" >&2
        return 1
      }
    fi
  done

  mode="$(stat -c %a "$VLLM_DIR")"
  if (( 8#$mode & 8#77 )) && [[ "${STANAGE_ALLOW_OPEN_FASTDATA:-0}" != "1" ]]; then
    echo "WARNING: $VLLM_DIR is mode $mode -- other users can read your" >&2
    echo "         prompts and results. Fix with: chmod -R go-rwx '$VLLM_DIR'" >&2
  fi
}

# The image reference a SIF was pulled from is recorded next to it, in
# "$VLLM_SIF.source", so jobs can check the SIF matches the VLLM_IMAGE pin
# (hashing a 10 GB SIF on every job would be too slow). Prints "match",
# "mismatch" (with the recorded reference on stderr) or "unknown" (a SIF
# pulled before this file existed, or a shared one whose .source you can't read).
_vllm_sif_status() {
  local source_file="$VLLM_SIF.source" recorded
  if [[ ! -r "$source_file" ]]; then
    echo unknown
    return 0
  fi
  recorded="$(<"$source_file")"
  if [[ "$recorded" == "$VLLM_IMAGE" ]]; then
    echo match
  else
    echo "    $VLLM_SIF was pulled from $recorded" >&2
    echo mismatch
  fi
}

# Pull VLLM_IMAGE to VLLM_SIF unless that exact image is already there. A SIF
# pulled from an older pin is replaced. One pulled before the .source file
# existed is kept, with a warning, as re-pulling costs ~30 min.
_vllm_pull_image() {
  local status=missing
  [[ -f "$VLLM_SIF" ]] && status="$(_vllm_sif_status)"
  case "$status" in
    match)
      echo "==> Image already present: $VLLM_SIF (matches the pin, skipping pull)" ;;
    unknown)
      echo "==> Image already present: $VLLM_SIF (skipping pull)"
      echo "WARNING: can't tell which image $VLLM_SIF was pulled from (no" >&2
      echo "         $VLLM_SIF.source). Delete the SIF and re-run setup to" >&2
      echo "         make sure it matches $VLLM_IMAGE." >&2 ;;
  esac
  if [[ "$status" == missing || "$status" == mismatch ]]; then
    [[ "$status" == mismatch ]] && echo "==> $VLLM_SIF does not match the pinned VLLM_IMAGE; re-pulling."
    if [[ ! -w "$(dirname "$VLLM_SIF")" ]]; then
      echo "ERROR: $VLLM_SIF is missing or out of date, and $(dirname "$VLLM_SIF")" >&2
      echo "       is not writable. If VLLM_SIF points at a shared copy, ask its" >&2
      echo "       owner to re-run setup, or unset VLLM_SIF to use your own fastdata." >&2
      return 1
    fi
    echo "==> Pulling $VLLM_IMAGE (~10 GB, can take 30+ minutes) ..."
    # A killed earlier pull leaves a .partial behind, which apptainer refuses
    # to overwrite.
    rm -f "$VLLM_SIF.partial"
    # Unpacking the layers needs >10 GB of temp space and writes many small
    # files. Node-local scratch ($TMPDIR, XFS, no quota, deleted at job end)
    # is the right place: Lustre fastdata is slow for small files and lacks
    # xattr support. Fall back to fastdata if $TMPDIR is unset/unwritable;
    # override with VLLM_PULL_TMPDIR. The final SIF still lands on fastdata.
    local pull_tmp="${VLLM_PULL_TMPDIR:-${TMPDIR:-}}"
    if [[ -z "$pull_tmp" || ! -d "$pull_tmp" || ! -w "$pull_tmp" ]]; then
      pull_tmp="$VLLM_DIR/tmp"
    fi
    echo "    (unpacking layers in $pull_tmp)"
    # --disable-cache: the image is pinned by digest, so a layer cache in
    # APPTAINER_CACHEDIR would never be reused -- just ~10 GB of duplicate
    # small files on fastdata.
    # mksquashfs sizes its buffers from the node's *total* RAM, not the SLURM
    # cgroup limit, so on a big node it overruns --mem and is OOM-killed (exit
    # 137) at the "Creating SIF file" step. Cap its memory and threads.
    APPTAINER_MKSQUASHFS_MEM="${VLLM_MKSQUASHFS_MEM:-4G}" \
    APPTAINER_MKSQUASHFS_PROCS="${VLLM_MKSQUASHFS_PROCS:-2}" \
    APPTAINER_TMPDIR="$pull_tmp" \
      apptainer pull --disable-cache "$VLLM_SIF.partial" "$VLLM_IMAGE" || return 1
    # Explicit `|| return 1`: callers run this as `_vllm_pull_image || exit 1`,
    # which turns off errexit inside the function.
    mv "$VLLM_SIF.partial" "$VLLM_SIF" || return 1
    printf '%s\n' "$VLLM_IMAGE" >"$VLLM_SIF.source" || return 1
    # Same mode as the SIF, so a group that shares the SIF can read it too.
    chmod --reference="$VLLM_SIF" "$VLLM_SIF.source" || return 1
    echo "==> Image saved to $VLLM_SIF"
  fi
  echo "==> vLLM version in image:"
  # Stanage binds $HOME into containers; ignore any `pip install --user`
  # packages in ~/.local so they cannot shadow the image's own vLLM.
  PYTHONNOUSERSITE=1 apptainer exec "$VLLM_SIF" python3 -c "import vllm; print('    ', vllm.__version__)" ||
    echo "    (import check failed without a GPU -- re-check inside a GPU job)" >&2
}

# Install the torchcodec overlay (see VLLM_TORCHCODEC_SPEC above) with the
# image's own pip, so the wheel matches its Python.
_vllm_install_overlay() {
  if [[ -d "$VLLM_OVERLAY_DIR/torchcodec" ]]; then
    echo "==> torchcodec overlay already present: $VLLM_OVERLAY_DIR"
    return 0
  fi
  echo "==> Installing $VLLM_TORCHCODEC_SPEC into $VLLM_OVERLAY_DIR ..."
  PYTHONNOUSERSITE=1 PIP_CACHE_DIR="$VLLM_CACHE_DIR/pip" \
    apptainer exec --bind /mnt/parscratch "$VLLM_SIF" \
    pip install --quiet --no-deps --target "$VLLM_OVERLAY_DIR" \
      --index-url "$VLLM_TORCHCODEC_INDEX" "$VLLM_TORCHCODEC_SPEC"
}

# Export the environment every vLLM container command needs, as
# APPTAINERENV_* so it reaches the container without appearing on any command
# line: caches on fastdata, ~/.local ignored, the torchcodec overlay first on
# PYTHONPATH. The Snakefile sets the same variables in its shell.prefix.
_vllm_container_env() {
  export APPTAINERENV_PYTHONNOUSERSITE=1
  export APPTAINERENV_PYTHONPATH="$VLLM_OVERLAY_DIR"
  export APPTAINERENV_HF_HOME="$HF_HOME"
  export APPTAINERENV_XDG_CACHE_HOME="$VLLM_CACHE_DIR"
  export APPTAINERENV_VLLM_CACHE_ROOT="$VLLM_CACHE_DIR/vllm"
  export APPTAINERENV_TRITON_CACHE_DIR="$VLLM_CACHE_DIR/triton"
}

# Path of the JSON file recording the exact commit SHA downloaded for model
# $1 at revision $2 (written by common/download_model.py).
_vllm_model_json() {
  local model="$1" revision="$2"
  echo "$VLLM_DIR/models/${model//\//--}@${revision//\//--}.json"
}
