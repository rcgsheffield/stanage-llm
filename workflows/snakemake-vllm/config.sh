#!/usr/bin/env bash
# Configuration for the vLLM batch workflow (workflows/snakemake-vllm/).
# Sourced by run_workflow.sbatch and scripts/setup.sh. The Ollama scripts do
# not use it. Everything stays on fastdata (see common.sh).
#
#   source workflows/snakemake-vllm/config.sh
#
# The vLLM image, torchcodec overlay, Hugging Face cache and Python module are
# shared with vllm-server/ and set in common/vllm.sh.

_VLLM_CONF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../common/vllm.sh
source "$_VLLM_CONF_DIR/../../common/vllm.sh"
unset _VLLM_CONF_DIR

# Python virtual environment (venv) holding Snakemake + its SLURM executor
# plugin (the workflow's controller side; vLLM itself lives in the container).
# Built from VLLM_PYTHON_MODULE (see common/vllm.sh for why it must be
# Anaconda3); setup and the controller job both load it. Snakemake's SLURM
# plugin also runs this venv's Python on the GPU nodes.
export VLLM_ENV="$VLLM_DIR/env"
