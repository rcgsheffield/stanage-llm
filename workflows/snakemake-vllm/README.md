# Batch LLM inference at scale: Snakemake + vLLM

A batch-first alternative to the Ollama scripts in the repo root, for running
an open-weight LLM over **a dataset** of prompts: thousands to millions of
records, unattended, resumable.

| | Ollama path (repo root) | This workflow |
| --- | --- | --- |
| Best for | Trying a model, small batches, GGUF/quantised Ollama models | Datasets, reproducible research runs |
| Engine | `ollama serve` + one HTTP request per prompt | vLLM loaded **in-process**, whole shard in one call (continuous batching) |
| Throughput | Modest: Ollama doesn't do continuous batching | Typically several times higher on the same GPU |
| Scale-out | One GPU job | Input split into shards, one GPU job per shard, run in parallel |
| Failure | Rerun everything | Rerun only failed shards |
| Models | Ollama library tags (`llama3.1:8b`) | Hugging Face repo ids (`Qwen/Qwen2.5-7B-Instruct`) |

The same [Security](../../README.md#security) rules apply: **no restricted or
sensitive data** on Stanage. Prompts and results are written in plaintext under
`/mnt/parscratch/users/$USER/vllm/`, which setup creates as mode `700`.

## Why vLLM in-process, not a shared server?

Loading model weights takes seconds to minutes, so it's tempting to keep one
long-running server for many jobs to share. On a shared HPC cluster that
backfires:

- the server holds an idle GPU until its walltime runs out;
- its API has no authentication on a multi-user node;
- other jobs have to find it on whatever node it landed on.

Instead, each GPU job loads the model **once** and pushes thousands of prompts
through vLLM's offline `LLM` engine. The load time is a small fixed cost per
shard, and the GPU is released the moment the shard finishes.

If each prompt depends on earlier responses (agents, multi-turn
conversations, evaluation harnesses), or your code already talks to an
OpenAI-compatible API, use [`vllm-server/`](../../vllm-server/README.md)
instead: it runs a server whose lifetime is one batch job, with an API key,
so it avoids the problems above.

## How it works

```mermaid
flowchart LR
    subgraph C["Controller job (CPU, run_workflow.sbatch)"]
        D[download_model<br/>pin exact commit SHA]
        S[split<br/>validate + shard input]
        M[merge<br/>results.jsonl + run_metadata.json]
    end
    subgraph G["GPU jobs (one per shard)"]
        I1[infer shard 00000]
        I2[infer shard 00001]
        I3[infer ...]
    end
    S --> I1 & I2 & I3
    D --> I1 & I2 & I3
    I1 & I2 & I3 --> M
```

- **Controller**: [`run_workflow.sbatch`](run_workflow.sbatch) is a small CPU
  job running [Snakemake](https://snakemake.readthedocs.io/) with the
  [SLURM executor plugin](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html).
  It holds no GPU.
- **download_model** runs in the controller job and fetches the weights into
  `$HF_HOME` on fastdata. It resolves `revision` to an exact commit SHA, and
  every shard then loads that SHA **offline** (`HF_HUB_OFFLINE=1`).
- **infer** is the only rule submitted to SLURM: one GPU job per shard
  ([`scripts/infer.py`](scripts/infer.py)).
- **Every rule runs inside one pinned container**, the vLLM image set by
  `VLLM_IMAGE` in [`common/vllm.sh`](../../common/vllm.sh), so the whole run uses
  a fixed software stack.
- Changing the model, sampling or vLLM settings re-runs the affected shards.
  Unchanged, finished shards are never redone.

## Quick start

All commands run from the repo root on a Stanage **login node**.

**1. One-time setup** (CPU job, ~30–60 min, mostly pulling the ~10 GB image):

```bash
sbatch --mem=16G --cpus-per-task=4 --time=03:00:00 \
       --wrap="bash workflows/snakemake-vllm/scripts/setup.sh"
```

This pulls the vLLM image to `/mnt/parscratch/users/$USER/vllm/vllm.sif`. It
also creates a Python virtual environment with Snakemake and its SLURM
plugin, using the cluster's `Anaconda3` module and `venv` (the `Python` modules crash on the AMD GPU nodes, see [`common/vllm.sh`](../../common/vllm.sh)), as the
[Stanage Python docs](https://docs.hpc.shef.ac.uk/en/latest/stanage/software/apps/python.html)
recommend. The module is `VLLM_PYTHON_MODULE` in
[`common/vllm.sh`](../../common/vllm.sh). A venv is tied to the Python that built
it, so if you change that module, delete `/mnt/parscratch/users/$USER/vllm/env`
and re-run setup.

> **Why ~10 GB, and where it is stored.** Almost all of the image is the
> CUDA/PyTorch stack that vLLM needs, so installing vLLM with pip wouldn't be
> much smaller and would create tens of thousands of small files instead of one.
> The SIF, weights and results all go on
> [fastdata](https://docs.hpc.shef.ac.uk/en/latest/hpc/filestore.html)
> (`/mnt/parscratch`): it has no quota and suits large files read by many nodes,
> but it is **not backed up**. That's fine for the image, which setup can pull
> again, but copy any results you want to keep. To share one image across a group,
> pull it once to a shared location (e.g. under `/usr/local/community`) and have
> everyone submit with `sbatch --export=ALL,VLLM_SIF=/that/path/vllm.sif ...`. The pull's temporary unpack
> (many small files) uses the job's node-local scratch (`$TMPDIR`), which is
> faster than fastdata for small files, and falls back to
> `$VLLM_DIR/tmp` if that is unavailable. Set `VLLM_PULL_TMPDIR` to choose
> another location.

**2. Run the bundled sample prompts** with the tiny default model:

```bash
sbatch workflows/snakemake-vllm/run_workflow.sbatch
squeue --me           # one llm-workflow job, plus a GPU job per running shard
```

Results land in `/mnt/parscratch/users/$USER/vllm/runs/default/`:

| File | Contents |
| --- | --- |
| `results.jsonl` | One line per input record, in input order: `id`, `prompt` (or `messages`), `response`, `finish_reason`, `prompt_tokens`, `completion_tokens` |
| `run_metadata.json` | Provenance: model + commit SHA, sampling and vLLM settings, container image, git commit of this repo, token totals (settings under `settings`) |
| `logs/` | Per-step logs; `infer.NNNNN.log` reports model-load time and tokens/s |

**3. Your own data and model**:

```bash
sbatch workflows/snakemake-vllm/run_workflow.sbatch \
    --config input=/mnt/parscratch/users/$USER/data/my_prompts.jsonl \
             run_name=exp1 model=Qwen/Qwen2.5-7B-Instruct
```

Anything after the script name is passed to `snakemake`, so `-n` (dry run:
show what would run) and `--config key=value` both work. For settings you
reuse, edit [`config.yaml`](config.yaml) instead. Every key is documented
there.

## Input format

JSONL, one record per line, each with a unique `id` and either:

```json
{"id": "1", "prompt": "Summarise this abstract: ..."}
{"id": "2", "prompt": "...", "system": "You are a careful annotator."}
{"id": "3", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]}
```

The existing [`common/data/prompts.jsonl`](../../common/data/prompts.jsonl) works as-is.
Bad JSON, missing fields and duplicate ids stop the run before any GPU is
requested.

## Choosing a model and GPU

vLLM loads Hugging Face **safetensors** repos, not Ollama/GGUF models. VRAM is
the limit: unquantised (bf16) weights take about 2 GB per billion parameters,
plus room for the KV cache.

| `model` | Weights | `gpu_type` / `n_gpus` |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B-Instruct` (default) | ~1 GB | any / 1 |
| `Qwen/Qwen2.5-7B-Instruct` | ~15 GB | any / 1 |
| `Qwen/Qwen2.5-14B-Instruct` | ~30 GB | any / 1 |
| `Qwen/Qwen2.5-32B-Instruct` | ~65 GB | `h100nvl` or `rtx6000` / 1, or `a100` / 2 |
| `Qwen/Qwen2.5-72B-Instruct-AWQ` (4-bit) | ~40 GB | `a100` / 1 |

`n_gpus > 1` splits one model across GPUs (tensor parallelism). Only use it
when the model doesn't fit on one GPU, and prefer `a100` for it: the
`rtx6000` GPUs are linked by PCIe rather than NVLink, which makes
multi-GPU runs slower. For more throughput on a model that
fits, use more shards instead: they run in parallel on separate GPUs.

### Gated models

Gated models (Llama, Gemma, ...): accept the licence on huggingface.co and
create a read token. Save it once as `token` in the Hugging Face cache on
fastdata (`HF_HOME`), where the download step finds it. Do this on a login
node; the token is read without echoing and never goes on a command line:

```bash
(umask 077; mkdir -p /mnt/parscratch/users/$USER/huggingface
 read -rsp 'Hugging Face token: ' t; echo; printf '%s' "$t" > /mnt/parscratch/users/$USER/huggingface/token)
sbatch workflows/snakemake-vllm/run_workflow.sbatch --config model=meta-llama/Llama-3.1-8B-Instruct
```

`export HF_TOKEN=...` before `sbatch` does **not** work on Stanage: the login
environment sets `SBATCH_EXPORT`, so your shell's variables don't reach the
job. The token is never written to the logs or results.

## Tuning

- **`shard_size`**: each GPU job pays for start-up and model loading once. Use
  shards of thousands of prompts for real runs, so that each generates for at
  least 10 times as long as the rest of its job takes. To see the load and
  generation times, run
  `grep "model load" /mnt/parscratch/users/$USER/vllm/runs/<run_name>/logs/infer.*.log`.
  To see how long each whole job took, run `sacct -X --format=JobID,JobName,Elapsed,State`
  (today's jobs; add `--starttime=YYYY-MM-DD` for older ones). The overhead is
  the elapsed time minus the generation time.
- **`runtime_min`**: the walltime each shard asks for. Shorter requests are
  easier to schedule, so set it a little above the time your shards really
  take (see [Reducing queue time](../../README.md#reducing-queue-time)). A failed shard is retried once with double the walltime, capped at
  `runtime_max_min` (default 96 h, the Stanage batch maximum).
- **Parallelism**: `jobs: 12` in
  [`profiles/stanage/config.yaml`](profiles/stanage/config.yaml) caps how many
  shard jobs are queued or running at once. It matches Stanage's limit of 12
  GPUs per user, so one run can use your whole allowance; add `--jobs 4`, say,
  to the `sbatch` command to leave some free.
- **Structured output**: set `json_schema` in `config.yaml` to force every
  response to be valid JSON matching the schema. Useful for classification and
  extraction.
- **Shared prompt prefixes** (a long instruction reused across records) are
  cached automatically (`enable_prefix_caching: true`).
- **Custom model code**: `*.py` files are downloaded, but `trust_remote_code`
  is not enabled, so models that need it are not supported.
- **Reproducibility**: `sampling.seed` is fixed by default, and the model
  commit and container digest are recorded. For the most deterministic output,
  set `temperature: 0`.

## Resuming and re-running

- **Controller hit its walltime, or a shard failed?** Resubmit the same
  command. Finished shards are kept, and only missing or failed ones run.
- **Cancelling a run?** `scancel` on the controller job can leave its shard jobs
  in the queue. Check `squeue --me` and `scancel` those too, especially before
  resubmitting.
- **"Directory cannot be locked"** means an earlier controller was killed
  hard. Check `squeue --me` that it has really gone, then run the same
  command once with `--unlock` added, and once more without it.
- **A new experiment?** Use a new `run_name` so earlier results are kept.

## Known image issue: torchcodec overlay

The pinned image ships a `torchcodec` built for CUDA 13, which cannot load in a
CUDA 12.9 image, so `import vllm` fails (`libnvrtc.so.13: cannot open shared
object file`). Setup therefore installs a CUDA 12.9 `torchcodec`
(`VLLM_TORCHCODEC_SPEC` in [`common/vllm.sh`](../../common/vllm.sh); a few MB)
into `/mnt/parscratch/users/$USER/vllm/pylibs`, and every rule puts that
directory first on `PYTHONPATH`. Remove the overlay when a newer image no longer
needs it (check `import torchcodec` inside the image).

## Where things live

Everything is under `/mnt/parscratch/users/$USER` (fastdata, mode `700`):

```
vllm/
├── vllm.sif                 # pinned container image (VLLM_SIF)
├── vllm.sif.source          # image reference it was pulled from
├── env/                     # controller venv: Snakemake + SLURM plugin (VLLM_ENV)
├── pylibs/                  # torchcodec overlay (VLLM_OVERLAY_DIR)
├── cache/                   # pip, Triton and vLLM compile caches
├── slurm-logs/              # SLURM plugin job logs
├── llm-workflow.<jobid>.out # controller output: start here when a run stalls
└── runs/<run_name>/
    ├── model.json           # model + exact commit SHA
    ├── shards/NNNNN.jsonl   # split input
    ├── out/NNNNN.jsonl      # per-shard results
    ├── logs/                # per-step logs
    ├── results.jsonl        # merged output, in input order
    └── run_metadata.json    # provenance
huggingface/                 # model weights (HF_HOME), shared across runs
```

Variables (override with `sbatch --export=ALL,VAR=value ...`; a plain `export` does not reach the job on Stanage): `VLLM_ENV` is set in
[`config.sh`](config.sh); the rest are shared with
[`vllm-server/`](../../vllm-server/README.md) and set in
[`common/vllm.sh`](../../common/vllm.sh): `VLLM_DIR`, `VLLM_SIF`, `VLLM_IMAGE`,
`VLLM_PYTHON_MODULE`, `VLLM_OVERLAY_DIR`, `VLLM_TORCHCODEC_SPEC`,
`VLLM_TORCHCODEC_INDEX`, `HF_HOME`, and for setup only `VLLM_PULL_TMPDIR`,
`VLLM_MKSQUASHFS_MEM` (default `4G`) and `VLLM_MKSQUASHFS_PROCS` (default `2`).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `one-time setup not done` | Run the setup job (Quick start, step 1) and wait for it to finish. |
| `'apptainer' not found` / `no active SLURM job` running `setup.sh` | You ran it on a login node. Submit it with `sbatch --wrap` as shown above. |
| Setup killed with exit 137 at "Creating SIF file" | `mksquashfs` ran out of memory. Raise `--mem` or lower `VLLM_MKSQUASHFS_MEM`. |
| `partial` image left behind after a failed pull | Safe to re-run setup: it deletes the `.partial` file first. |
| `libnvrtc.so.13: cannot open shared object file` | The torchcodec overlay is missing. Delete `$VLLM_DIR/pylibs` and re-run setup (see [Known image issue](#known-image-issue-torchcodec-overlay)). |
| `Input file not found`, or a validation error before any GPU job | Fix the path or the record the message names (see [Input format](#input-format)). Check `logs/split.log`. |
| Download step fails with 401/403 | Gated model: accept its licence and save your token in `$HF_HOME/token` (see [Gated models](#gated-models)). |
| Shard job fails with CUDA out of memory | Lower `vllm.max_model_len` or `gpu_memory_utilization`, use a smaller model, or a larger `gpu_type` / `n_gpus`. See `logs/infer.NNNNN.log`. |
| Shard hits its walltime | The retry doubles it automatically. If it still fails, use a smaller `shard_size` or a larger `runtime_min`. |
| Jobs stay pending | `squeue --me --start`. GPU queues can be long; the controller waits (resubmit it if its 24 h walltime runs out). |
| Which log do I read? | Controller: `llm-workflow.<jobid>.out`. Per step: `runs/<run_name>/logs/`. SLURM-level: `slurm-logs/`. |

## Upgrading vLLM

Change `VLLM_IMAGE` in [`common/vllm.sh`](../../common/vllm.sh) to a newer
digest from [Docker Hub](https://hub.docker.com/r/vllm/vllm-openai/tags) and
re-run setup. Setup records the image it pulled in `vllm.sif.source`, sees that
the pin changed and re-pulls; jobs refuse to run on a SIF that doesn't match
the pin. A SIF pulled before this check existed has no `.source` file: setup
and jobs warn, and you can delete it to re-pull. The default is
a `-cu129` (CUDA 12.9) build, chosen because it runs on a wider range of host
GPU drivers than the CUDA 13 builds.
