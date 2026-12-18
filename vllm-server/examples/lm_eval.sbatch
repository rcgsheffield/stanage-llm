#!/usr/bin/env bash
#
# Evaluate a model with EleutherAI's lm-evaluation-harness, pointed at this
# job's own vLLM server -- an example of plugging in a third-party tool that
# already speaks the OpenAI API.
#
# One-time: build the lm-eval client environment (CPU job, from a login node):
#
#   sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
#          --wrap="bash vllm-server/scripts/setup.sh --lm-eval"
#
# Then, from the repo root on a login node:
#
#   sbatch vllm-server/examples/lm_eval.sbatch                             # gsm8k, all 1319 questions
#   sbatch --export=ALL,LM_EVAL_LIMIT=50 vllm-server/examples/lm_eval.sbatch   # quick smoke test
#   LM_EVAL_TASKS=gsm8k,ifeval MODEL=meta-llama/Llama-3.1-8B-Instruct \
#       sbatch --export=ALL vllm-server/examples/lm_eval.sbatch
#
# Pass settings with --export as above: Stanage sets SBATCH_EXPORT, so a
# plain `LM_EVAL_LIMIT=50 sbatch ...` is silently ignored. --export splits on
# commas, so for a value containing one, set it before sbatch and pass
# --export=ALL (which overrides SBATCH_EXPORT), as in the last example.
#
# Only generation tasks (generate_until) work against a chat-completions API;
# multiple-choice tasks that need log-probabilities of the prompt do not.
# Task datasets are downloaded from the Hugging Face Hub on first use into
# $HF_HOME on fastdata. Results: $RUN_DIR/lm-eval/ (see the job output).
#
#SBATCH --job-name=vllm-lm-eval
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=82G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/mnt/parscratch/users/%u/vllm/vllm-lm-eval.%j.out

set -euo pipefail

if [[ ! -f vllm-server/config.sh ]]; then
  echo "ERROR: submit this from the repo root (vllm-server/config.sh not found in $PWD)." >&2
  exit 1
fi
# shellcheck source=../config.sh
source vllm-server/config.sh

if [[ ! -x "$VLLM_LM_EVAL_ENV/bin/lm_eval" ]]; then
  echo "ERROR: lm-eval environment not found. From a login node, run:" >&2
  echo '  sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 --wrap="bash vllm-server/scripts/setup.sh --lm-eval"' >&2
  exit 1
fi
_load_vllm_python_module
export PATH="$VLLM_LM_EVAL_ENV/bin:$PATH"

export LM_EVAL_TASKS="${LM_EVAL_TASKS:-gsm8k}"
export LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-}"
export LM_EVAL_CONCURRENCY="${LM_EVAL_CONCURRENCY:-32}"

# Single-quoted on purpose: OPENAI_BASE_URL, MODEL and RUN_DIR only exist
# once with_server.sh has started the server, so the inner shell expands
# them. The per-job API key stays off argv: in lm-eval 0.4.13,
# local-chat-completions reads OPENAI_API_KEY from the environment
# (LocalCompletionsAPI.api_key) and sends it as "Authorization: Bearer ...".
# Re-check this if you bump the lm-eval pin.
exec bash vllm-server/scripts/with_server.sh -- bash -c '
  args=(
    --model local-chat-completions
    --model_args "model=$MODEL,base_url=$OPENAI_BASE_URL/chat/completions,num_concurrent=$LM_EVAL_CONCURRENCY,max_retries=3,tokenized_requests=False"
    --apply_chat_template
    --tasks "$LM_EVAL_TASKS"
    --output_path "$RUN_DIR/lm-eval"
    --log_samples
  )
  if [[ -n "$LM_EVAL_LIMIT" ]]; then
    args+=(--limit "$LM_EVAL_LIMIT")
  fi
  exec lm_eval "${args[@]}"
'
