# Job-scoped vLLM server: agents, multi-turn and eval harnesses

Run **your own script** against a [vLLM](https://docs.vllm.ai/)
OpenAI-compatible server that exists only for one SLURM job. The job starts
the server on the GPU node, runs your command with `OPENAI_BASE_URL`,
`OPENAI_API_KEY` and `MODEL` set, then shuts the server down. The GPU is
released as soon as your script finishes, not when the walltime runs out.

```bash
sbatch vllm-server/run_with_server.sbatch -- python3 my_agent.py --input data.jsonl
```

The same [Security](../README.md#security) rules apply: **no restricted or
sensitive data** on Stanage.

## When to use this example

| Your workload | Use |
| --- | --- |
| Trying a model, chatting, a few prompts | [`ollama/`](../ollama/README.md) |
| A large, fixed list of independent prompts | [`workflows/snakemake-vllm/`](../workflows/snakemake-vllm/README.md) (offline engine, fastest) |
| **The next prompt depends on earlier responses**: agents and tool use (ReAct loops, code-executing agents), multi-agent or social simulations, retrieval-augmented generation (RAG), generate → critique → revise, LLM-as-judge | **this example** |
| **Code that already talks to an OpenAI-compatible API**: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [Inspect](https://inspect.aisi.org.uk/), [DSPy](https://dspy.ai/), LangChain / LlamaIndex, or code written for a commercial API | **this example**: change `base_url` and `model`, nothing else |

Ollama can serve these too, but it has no continuous batching, so many
concurrent conversations are slow. vLLM batches concurrent requests on the
GPU. Keep plenty of requests in flight (threads or `asyncio`), as the bundled
examples do.

A long-lived *shared* server is a bad fit for a cluster (it holds an idle
GPU, has no access control and is hard to find; see the
[Snakemake README](../workflows/snakemake-vllm/README.md#why-vllm-in-process-not-a-shared-server)).
Here the server's lifetime is one batch job, it listens only on the node's
loopback interface, and it requires a random per-job API key.

## How it works

```mermaid
sequenceDiagram
    participant J as run_with_server.sbatch (GPU job)
    participant S as vllm serve (container)
    participant D as your command
    J->>S: start on 127.0.0.1:<free port>, per-job API key, weights offline
    J->>S: poll /health until ready (logs load time)
    J->>D: run with OPENAI_BASE_URL, OPENAI_API_KEY, MODEL, RUN_DIR
    D->>S: /v1/chat/completions (many at once)
    D-->>J: exits (or job is cancelled / near walltime)
    J->>S: stop server, write run_metadata.json
```

- The server runs from the **same pinned image** as `snakemake-vllm`
  (`VLLM_IMAGE` in [`common/vllm.sh`](../common/vllm.sh)). It uses the same
  `HF_HOME` and torchcodec overlay, so one setup serves both examples.
- Weights are downloaded once by a **CPU job**, pinned to an exact commit SHA.
  The GPU job then loads them with `HF_HUB_OFFLINE=1`, so no GPU time is
  spent downloading.
- [`scripts/with_server.sh`](scripts/with_server.sh) does the work;
  [`run_with_server.sbatch`](run_with_server.sbatch) is a thin wrapper around
  it that holds the `#SBATCH` resource request.

## Quick start

All commands run from the repo root on a Stanage **login node**.

**1. One-time setup** (CPU job, ~30–60 min, mostly pulling the ~10 GB image;
skipped steps are instant if you already set up `snakemake-vllm`):

```bash
sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
       --wrap="bash vllm-server/scripts/setup.sh"
```

Add `--lm-eval` inside the `--wrap` quotes to also build the
lm-evaluation-harness client environment (see
[Evaluation harnesses](#evaluation-harnesses)).

**2. Download a model** (CPU job, once per model):

```bash
sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 \
       --wrap="bash vllm-server/scripts/download_model.sh"                       # default: Qwen/Qwen2.5-7B-Instruct
sbatch --mem=16G --cpus-per-task=2 --time=02:00:00 \
       --wrap="bash vllm-server/scripts/download_model.sh --model Qwen/Qwen2.5-14B-Instruct"
```

Gated models (Llama, Gemma, …) need a Hugging Face token saved on fastdata
first (see [Gated models](../workflows/snakemake-vllm/README.md#gated-models)).

**3. Run a driver against a job-scoped server:**

```bash
sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/multi_turn.py
sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/tool_agent.py
squeue --me
```

Job output is in `/mnt/parscratch/users/$USER/vllm/vllm-server.<jobid>.out`.
Results, the server log and provenance are in
`/mnt/parscratch/users/$USER/vllm/server-runs/<jobid>/`.

## Bringing your own script

Everything after `--` is run as-is inside the job, from the repo root:

```bash
sbatch vllm-server/run_with_server.sbatch -- python3 my_agent.py --input data.jsonl --out results.jsonl
sbatch vllm-server/run_with_server.sbatch --model Qwen/Qwen2.5-14B-Instruct -- python3 my_agent.py
sbatch --export=ALL,VLLM_SERVER_MAX_MODEL_LEN=16384 vllm-server/run_with_server.sbatch -- bash my_pipeline.sh
```

Stanage sets `SBATCH_EXPORT` in your login environment, so variables you set
or `export` before `sbatch` do **not** reach the job. Use `--model` /
`--revision`, or `sbatch --export=ALL,VAR=value,...`.

Your command sees these environment variables:

| Variable | Value |
| --- | --- |
| `OPENAI_BASE_URL` | `http://127.0.0.1:<port>/v1` |
| `OPENAI_API_KEY` | Random key for this job only |
| `MODEL` | The served model name (the Hugging Face repo id). Pass it as `model=` |
| `RUN_DIR` | `/mnt/parscratch/users/$USER/vllm/server-runs/<jobid>[_<task>]/`, private to you |

The official `openai` Python package reads `OPENAI_BASE_URL` and
`OPENAI_API_KEY` itself, so existing code usually needs only `model=os.environ["MODEL"]`:

```python
import os
from openai import OpenAI

client = OpenAI()  # uses OPENAI_BASE_URL and OPENAI_API_KEY
resp = client.chat.completions.create(
    model=os.environ["MODEL"],
    messages=[{"role": "user", "content": "Hello"}],
)
```

Things to know:

- **Python environment.** The bundled examples use only the standard library
  and run with the node's `python3`. If your script needs packages
  (`openai`, `langchain`, …), build a venv with the Anaconda module, as
  `scripts/setup.sh --lm-eval` does, because the `Python/*` modules crash on
  the GPU nodes (see `VLLM_PYTHON_MODULE` in [`common/vllm.sh`](../common/vllm.sh)).
  Then activate it in your command:
  `-- bash -c 'module load Anaconda3/2025.06-1 && source ~/my-venv/bin/activate && python my_agent.py'`.
- **Concurrency is what makes this fast.** Sending one request at a time
  leaves most of the GPU idle. Use a thread pool or `asyncio` with tens to
  hundreds of requests in flight.
- **GPU memory.** The server takes `VLLM_SERVER_GPU_MEM_UTIL` (90 %) of every
  GPU in the job. Your script must not load its own model onto the same GPU.
  CPU-side work (retrieval, tools, embedding with a small CPU model) is fine.
- **Walltime.** Batch jobs can run for at most 96 h. For long simulations,
  write each result as soon as it is ready and skip finished ids on restart,
  as the examples do with `--out`. Then a resubmitted job carries on where
  the last one stopped. The job asks SLURM for `SIGTERM` 2 minutes before
  the walltime (`--signal=B:TERM@120`) and passes it on to your command,
  so it can finish in-flight work. Your command has `VLLM_SERVER_DRIVER_GRACE`
  (60) seconds to exit before it is killed, leaving time to stop the server
  and write `run_metadata.json`.
- **Exit code.** The job exits with your command's exit code, so
  `--mail-type=FAIL` and `sacct` reflect whether your script succeeded.

## Bundled examples

| Example | What it shows |
| --- | --- |
| [`examples/multi_turn.py`](examples/multi_turn.py) | Answer → critique → revise for every prompt, 32 conversations at once. Saves the final answer, the full transcript and token counts. |
| [`examples/tool_agent.py`](examples/tool_agent.py) | A minimal tool-calling loop using the OpenAI `tools` API with a safe calculator tool, over [arithmetic word problems](examples/data/arithmetic.jsonl). |
| [`examples/lm_eval.sbatch`](examples/lm_eval.sbatch) | A third-party harness, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), pointed at the job's server. |

The two Python examples share [`examples/oai_client.py`](examples/oai_client.py),
a ~150-line standard-library client. It provides a retrying chat call, a thread
pool, append-as-you-go output and resume support. Common options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | `common/data/prompts.jsonl` (multi_turn), `examples/data/arithmetic.jsonl` (tool_agent) | JSONL, one `{"id", "prompt"}` per line (optionally `"system"`) |
| `--out` | `$RUN_DIR/<example>.jsonl` | Output JSONL. Records already in it are skipped: **pass a fixed `--out` to resume across jobs** |
| `--concurrency` | 32 | Requests in flight |
| `--max-tokens`, `--temperature` | 512, 0.7 | Sampling, per request |
| `--shard-index`, `--num-shards` | From `SLURM_ARRAY_TASK_*` | Process every n-th record (see [Scaling out](#scaling-out-with-a-job-array)) |
| `--max-steps` (tool_agent) | 8 | Model turns per record before giving up |

## Tool calling

vLLM only parses tool calls if the server is started with a **tool-call
parser** that matches the model's chat template. `with_server.sh` picks one
from the model name:

| Model family | Parser |
| --- | --- |
| Qwen2.5, Qwen3, QwQ | `hermes` |
| Llama 3.1 / 3.2 / 3.3 | `llama3_json` |
| Anything else | Off |

To override it, set `VLLM_TOOL_PARSER=<parser>`; to turn tool calling off,
set `VLLM_TOOL_PARSER=none`. The supported parsers are listed in
[vLLM's tool-calling docs](https://docs.vllm.ai/en/latest/features/tool_calling.html).
Small models (< 7B) call tools unreliably.

## Evaluation harnesses

[`examples/lm_eval.sbatch`](examples/lm_eval.sbatch) runs lm-evaluation-harness
with its `local-chat-completions` backend. Build its environment once, then submit it:

```bash
sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
       --wrap="bash vllm-server/scripts/setup.sh --lm-eval"
sbatch --export=ALL,LM_EVAL_LIMIT=50 vllm-server/examples/lm_eval.sbatch   # quick check: 50 questions
sbatch vllm-server/examples/lm_eval.sbatch                                  # full gsm8k
LM_EVAL_TASKS=gsm8k,ifeval sbatch --export=ALL vllm-server/examples/lm_eval.sbatch   # value has a comma, see below
```

`--export` splits on commas, so a value that contains one is set before
`sbatch` and passed with a bare `--export=ALL`, which overrides Stanage's
`SBATCH_EXPORT`. Results go to `$RUN_DIR/lm-eval/`, and task datasets are cached in `HF_HOME`
on fastdata. Only generation tasks work through a chat API; multiple-choice
tasks scored by log-likelihood need the prompt's log-probabilities, which
chat completions don't return. The version is pinned in
[`requirements-lm-eval.txt`](requirements-lm-eval.txt).

Other OpenAI-compatible tools plug in the same way: install them in a venv,
then run them after `--` with `base_url=$OPENAI_BASE_URL` and `model=$MODEL`.
Wrap the command in `bash -c '...'` so those variables are expanded inside
the job, as `lm_eval.sbatch` does.

## Scaling out with a job array

One server handles many concurrent conversations. To use several GPUs in
parallel, submit a **job array**. Each task gets its own GPU and server and
processes every n-th record:

```bash
sbatch --array=0-3 vllm-server/run_with_server.sbatch -- \
    python3 vllm-server/examples/multi_turn.py --input my.jsonl
cat /mnt/parscratch/users/$USER/vllm/server-runs/<jobid>_*/multi_turn.jsonl > results.jsonl
```

The examples read `SLURM_ARRAY_TASK_ID` / `SLURM_ARRAY_TASK_COUNT` and each
task writes to its own `RUN_DIR`. The array must be contiguous (`0-3`, not
`0-6:2` or `1,3,5`); otherwise pass `--shard-index` and `--num-shards` yourself. Your own driver can do the same. For a
large dataset of *independent* prompts,
[`snakemake-vllm`](../workflows/snakemake-vllm/README.md) is the better tool.

## Configuration

Set in [`config.sh`](config.sh); override any of them with
`sbatch --export=ALL,VAR=value,...` (not `VAR=value sbatch`, see
[Bringing your own script](#bringing-your-own-script)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Hugging Face repo id (also `--model`) |
| `MODEL_REVISION` | `main` | Branch, tag or SHA; must match what you downloaded (also `--revision`) |
| `VLLM_SERVER_MAX_MODEL_LEN` | 8192 | Context length (prompt + completion) |
| `VLLM_SERVER_GPU_MEM_UTIL` | 0.90 | Fraction of GPU memory vLLM takes |
| `VLLM_SERVER_STARTUP_TIMEOUT` | 600 | Seconds to wait for `/health` |
| `VLLM_SERVER_DRIVER_GRACE` | 60 | Seconds your command gets to exit after `SIGTERM` before it is killed |
| `VLLM_TOOL_PARSER` | auto | See [Tool calling](#tool-calling) |
| `VLLM_SERVE_EXTRA_ARGS` | empty | Extra `vllm serve` flags, e.g. `--max-num-seqs 512` |

GPU type, count and walltime are `#SBATCH` lines in
[`run_with_server.sbatch`](run_with_server.sbatch), and can be overridden on the
command line, e.g. `sbatch --gres=gpu:a100:2 --time=24:00:00 vllm-server/run_with_server.sbatch -- ...`.
With more than one GPU, the server splits the model across all of them
(tensor parallelism); only do this for models too big for one GPU. See the
[model/VRAM table](../workflows/snakemake-vllm/README.md#choosing-a-model-and-gpu).
Keep `--mem` and `--cpus-per-task` at the documented per-GPU minimums
multiplied by the number of GPUs.

Measured on one A100 (80 GB) at the default 8192-token context, the server was
ready after 65–150 s. A 32B model (e.g. `Qwen/Qwen2.5-32B-Instruct`) fits, but
leaves only ~32k tokens of KV cache, so only about 4 requests run at once
and the rest queue. For 32B, use `--gres=gpu:a100:2` (with
`--mem=164G --cpus-per-task=16`), `--gres=gpu:h100nvl:1` (with `--mem=96G
--cpus-per-task=12`) or `--gres=gpu:rtx6000:1` (with `--mem=100G
--cpus-per-task=24`), or lower
`VLLM_SERVER_MAX_MODEL_LEN` and `--concurrency`.

## Security

- The server listens on **127.0.0.1 only**, on a port chosen at random per
  job, so jobs sharing a node don't collide. This is not access control:
  other users on the same node can reach loopback ports.
- It therefore **requires a random per-job API key**. The key is passed to
  the server through its environment, never on a command line, because
  command lines are visible to every user on the node via `ps`. Your command
  receives it as `OPENAI_API_KEY`; don't print or log it.
- On a shared GPU node, other users' jobs run on the same machine. If you
  want the node to yourself, add `--exclusive` (this costs more queue time).
  Neither measure makes restricted or sensitive data acceptable on Stanage.
- The server log, outputs and `run_metadata.json` are written mode `600` in
  `RUN_DIR` (directories `700`), on fastdata. They contain your prompts and
  completions in plaintext.

## Where things live

```
/mnt/parscratch/users/$USER/
├── vllm/
│   ├── vllm.sif(.source), pylibs/, cache/  # shared with snakemake-vllm (see common/vllm.sh)
│   ├── models/<org>--<name>@<rev>.json # pinned commit SHA per downloaded model
│   ├── lm-eval-env/                    # lm-eval client venv (setup.sh --lm-eval)
│   ├── vllm-server.<jobid>.out         # job output: start here
│   └── server-runs/<jobid>[_<task>]/
│       ├── server.log                  # vLLM server log
│       ├── run_metadata.json           # model + SHA, image, repo commit, server args, driver command + exit code, load time
│       └── multi_turn.jsonl, ...       # example outputs (default --out)
└── huggingface/                        # model weights and datasets (HF_HOME)
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `one-time setup not done` | Run the setup job (Quick start, step 1). |
| `... has not been downloaded` | Run `download_model.sh` for that model **and revision** (step 2). |
| `vLLM server exited during startup` | Read the log tail printed in the job output. Common causes: CUDA out of memory (lower `VLLM_SERVER_MAX_MODEL_LEN`, use a smaller model or more GPUs), a model architecture this vLLM doesn't support, or `libnvrtc.so.13` (torchcodec overlay missing: delete `$VLLM_DIR/pylibs` and re-run setup). |
| `server not ready after 600s` | Usually a hang: read `server.log`. A model much larger than 32B, or on several GPUs, may need a higher `VLLM_SERVER_STARTUP_TIMEOUT`. |
| A setting you set before `sbatch` was ignored (e.g. `LM_EVAL_LIMIT`, `MODEL`) | Stanage's `SBATCH_EXPORT` stops it reaching the job. Use `sbatch --export=ALL,VAR=value ...` or `--model`. |
| Download job `OUT_OF_MEMORY` | Use at least `--mem=16G`, as documented. |
| HTTP 401 from the server | Your client isn't sending `OPENAI_API_KEY`. |
| HTTP 404 `model does not exist` | Pass `model=$MODEL` exactly (the repo id). |
| Tool calls come back as plain text | Tool calling is off for this model, or the parser doesn't match. Set `VLLM_TOOL_PARSER` (see [Tool calling](#tool-calling)). |
| Job ended at walltime | Resubmit with the same `--out`; finished records are skipped. Or ask for a longer `--time` (max 96 h). |

## To check on Stanage

This item from the design ([issue #61](https://github.com/rcgsheffield/stanage-llm/issues/61))
still needs measuring on real hardware:

- [ ] Throughput of the examples at different `--concurrency` values.
