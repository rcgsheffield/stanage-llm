"""Minimal OpenAI-compatible chat client and concurrent JSONL runner.

Standard library only, Python 3.9+, so the examples run with the GPU node's
own `python3` and need no virtual environment. Shared by multi_turn.py and
tool_agent.py; your own driver can use the `openai` package instead, which
reads the same OPENAI_BASE_URL / OPENAI_API_KEY variables.

Connection settings come from the environment set by
vllm-server/scripts/with_server.sh: OPENAI_BASE_URL, OPENAI_API_KEY, MODEL.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Set by SIGTERM (scancel, or the walltime warning): workers stop starting new
# records, in-flight ones finish and are written, then the run exits.
STOP = threading.Event()


class Stopped(Exception):
    """Raised by chat() once STOP is set, so a multi-turn record in flight
    stops at its next turn instead of running every remaining turn."""


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(
            f"${name} is not set. Run this inside a server job:\n"
            "  sbatch vllm-server/run_with_server.sbatch -- python3 " + sys.argv[0]
        )
    return value


def chat(messages: list, *, retries: int = 3, timeout: float = 600, **params) -> dict:
    """POST /chat/completions and return the parsed JSON response.

    `params` are passed through (max_tokens, temperature, tools, ...).
    Connection errors and 5xx responses are retried with backoff; 4xx errors
    (a bad request) are raised immediately.
    """
    if STOP.is_set():
        raise Stopped
    url = _env("OPENAI_BASE_URL").rstrip("/") + "/chat/completions"
    body = json.dumps({"model": _env("MODEL"), "messages": messages, **params}).encode()
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + _env("OPENAI_API_KEY"),
    }
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code < 500 or attempt == retries:
                raise RuntimeError(f"HTTP {e.code}: {detail}") from None
        # OSError covers URLError, connection errors and read timeouts
        # (socket.timeout is not a TimeoutError before Python 3.10);
        # HTTPException covers e.g. IncompleteRead.
        except (OSError, http.client.HTTPException):
            if attempt == retries:
                raise
        if STOP.wait(2**attempt):
            raise Stopped
    raise AssertionError("unreachable")


def add_common_args(parser: argparse.ArgumentParser, default_input: str, name: str) -> None:
    run_dir = os.environ.get("RUN_DIR")
    parser.add_argument("--input", default=default_input,
                        help="JSONL with one {\"id\", \"prompt\"} per line (default: %(default)s)")
    parser.add_argument("--out", default=str(Path(run_dir) / f"{name}.jsonl") if run_dir else None,
                        required=not run_dir,
                        help="Output JSONL. Records already in it are skipped, so pass the "
                             f"same --out to resume (default: $RUN_DIR/{name}.jsonl)")
    parser.add_argument("--concurrency", type=int, default=32,
                        help="Requests in flight at once; vLLM batches them on the GPU "
                             "(default: %(default)s)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    # Job-array support: task i of n processes every n-th record. Defaults
    # come from SLURM, so `sbatch --array=0-3 ...` needs no extra flags.
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    task_min = os.environ.get("SLURM_ARRAY_TASK_MIN", "0")
    # The defaults assume a contiguous array (--array=0-N or 1-N); for a
    # stepped or listed one, pass both flags yourself.
    parser.add_argument("--shard-index", type=int,
                        default=int(task) - int(task_min) if task else 0,
                        help="This task's shard, 0..num-shards-1 (default: from "
                             "SLURM_ARRAY_TASK_ID - SLURM_ARRAY_TASK_MIN)")
    parser.add_argument("--num-shards", type=int,
                        default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")),
                        help="Total shards (default: SLURM_ARRAY_TASK_COUNT, or 1). "
                             "Job arrays must be contiguous, e.g. --array=0-3")


def load_records(path: str, shard_index: int, num_shards: int) -> list:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        sys.exit(f"shard index {shard_index} is not in 0..{num_shards - 1}. Job arrays "
                 "must be contiguous (e.g. --array=0-3); otherwise pass --shard-index "
                 "and --num-shards yourself.")
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "id" not in rec or "prompt" not in rec:
                sys.exit(f"{path}:{lineno}: each record needs \"id\" and \"prompt\"")
            records.append(rec)
    return [r for i, r in enumerate(records) if i % num_shards == shard_index]


def done_ids(path: str) -> set:
    """Ids already written to `path`. A truncated last line (job killed
    mid-write) is ignored, so that record is simply redone."""
    ids = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(str(json.loads(line)["id"]))
                except (ValueError, KeyError):
                    # Truncated or malformed line: leave the id out so the
                    # record is redone.
                    pass
    return ids


def run_all(records: list, fn: Callable[[dict], dict], out_path: str, concurrency: int) -> int:
    """Call fn(record) for every record not yet in out_path, `concurrency` at
    a time, appending each result as soon as it is ready. Returns the number
    of failed records (reported on stderr, not written, so a rerun retries
    them)."""
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())

    done = done_ids(out_path)
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{len(records)} record(s) in this shard, {len(records) - len(todo)} already "
          f"done, {len(todo)} to run with concurrency {concurrency}", flush=True)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    # Outputs hold prompts and completions verbatim on cluster-wide fastdata:
    # create the file 0600 whatever the caller's umask.
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)

    def guarded(rec: dict):
        return None if STOP.is_set() else fn(rec)

    failed = written = 0
    t0 = time.monotonic()
    with os.fdopen(fd, "a", encoding="utf-8") as out, ThreadPoolExecutor(concurrency) as pool:
        futures = {pool.submit(guarded, rec): rec for rec in todo}
        for fut in as_completed(futures):
            rec = futures[fut]
            try:
                result = fut.result()
            except Stopped:  # stopped mid-record by SIGTERM; a rerun redoes it
                continue
            except Exception as e:  # noqa: BLE001 -- report and keep going
                failed += 1
                print(f"[{rec['id']}] FAILED: {e}", file=sys.stderr, flush=True)
                continue
            if result is None:  # skipped after SIGTERM
                continue
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            if written % 100 == 0:
                print(f"  {written}/{len(todo)} done", flush=True)

    rate = written / max(time.monotonic() - t0, 1e-9)
    print(f"Wrote {written} record(s) to {out_path} ({rate:.2f}/s); {failed} failed", flush=True)
    if STOP.is_set():
        print("Stopped early by SIGTERM; rerun with the same --out to finish.", flush=True)
    return failed
