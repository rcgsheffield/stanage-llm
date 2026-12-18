#!/usr/bin/env bash
# Configuration for the job-scoped vLLM server example (vllm-server/).
# Sourced by the scripts in vllm-server/scripts/; you can also source it to
# get the variables in your own shell. Override any setting with sbatch's
# --export (Stanage sets SBATCH_EXPORT, so a plain `VAR=value sbatch` or
# `export VAR` does NOT reach the job), e.g.
#
#   sbatch --export=ALL,VLLM_SERVER_MAX_MODEL_LEN=16384 vllm-server/run_with_server.sbatch -- ...
#
# MODEL and MODEL_REVISION are easier to set with --model / --revision after
# the script name.
#
# The vLLM image, torchcodec overlay, Hugging Face cache and Python module are
# shared with workflows/snakemake-vllm/ and set in common/vllm.sh.

_VLLM_SERVER_CONF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/vllm.sh
source "$_VLLM_SERVER_CONF_DIR/../common/vllm.sh"
unset _VLLM_SERVER_CONF_DIR

# --- Which model to serve ---------------------------------------------------
# A Hugging Face repo id (safetensors weights, NOT an Ollama tag). Download it
# once with scripts/download_model.sh before submitting a server job.
export MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
# Branch, tag or commit SHA. download_model.sh resolves it to an exact commit
# SHA, and the server job loads that SHA offline.
export MODEL_REVISION="${MODEL_REVISION:-main}"

# --- Server settings ----------------------------------------------------------
# Context length (prompt + completion, tokens). Longer contexts need more GPU
# memory for the KV cache; agents with long histories may need more.
export VLLM_SERVER_MAX_MODEL_LEN="${VLLM_SERVER_MAX_MODEL_LEN:-8192}"
# Fraction of each GPU's memory vLLM takes for weights + KV cache. The driver
# script shares the node, so it must NOT load its own model on the same GPU.
export VLLM_SERVER_GPU_MEM_UTIL="${VLLM_SERVER_GPU_MEM_UTIL:-0.90}"
# Seconds to wait for the server to answer /health before giving up. Covers
# reading the weights from fastdata and compiling CUDA graphs. Measured on one
# A100: 65-150 s for 7B-32B models (cold compile cache is the slow case).
export VLLM_SERVER_STARTUP_TIMEOUT="${VLLM_SERVER_STARTUP_TIMEOUT:-600}"
# Seconds your command gets to exit after SIGTERM (scancel, or the walltime
# warning) before it is killed. This plus up to 30 s to stop the server must
# fit inside the 120 s of `--signal=B:TERM@120` in run_with_server.sbatch.
export VLLM_SERVER_DRIVER_GRACE="${VLLM_SERVER_DRIVER_GRACE:-60}"
# Tool-calling parser for OpenAI-style `tools=[...]` requests. Left empty it
# is chosen from the model name (see _vllm_tool_parser_for below); set it to
# "none" to turn tool calling off, or to any parser vLLM knows
# (https://docs.vllm.ai/en/latest/features/tool_calling.html).
export VLLM_TOOL_PARSER="${VLLM_TOOL_PARSER:-}"
# Any other `vllm serve` flags, space-separated, e.g.
#   VLLM_SERVE_EXTRA_ARGS="--max-num-seqs 512 --quantization awq"
export VLLM_SERVE_EXTRA_ARGS="${VLLM_SERVE_EXTRA_ARGS:-}"

# Per-job run directories (server log, run_metadata.json, default outputs).
export VLLM_SERVER_RUNS="$VLLM_DIR/server-runs"

# Virtual environment for the lm-evaluation-harness client
# (examples/lm_eval.sbatch), built by `scripts/setup.sh --lm-eval`.
export VLLM_LM_EVAL_ENV="$VLLM_DIR/lm-eval-env"

# Print the tool-call parser to use for model $1, or nothing if unknown.
# Only families whose chat templates support tools in vLLM's docs are listed.
_vllm_tool_parser_for() {
  case "$1" in
    *Qwen2.5* | *Qwen3* | *QwQ*) echo hermes ;;
    *Llama-3.1* | *Llama-3.2* | *Llama-3.3*) echo llama3_json ;;
  esac
}
