#!/usr/bin/env python3
"""Run a model over a JSONL file of prompts and write a JSONL of results.

Reads records like {"id": "1", "prompt": "..."} and writes
{"id": "1", "prompt": "...", "response": "..."} for each.

Usage:
    python3 ollama/examples/batch_infer.py INPUT.jsonl OUTPUT.jsonl \\
        [--shard-index I --num-shards N]

Resumable: prompts already answered in OUTPUT.jsonl are skipped, and ones that
failed are tried again. With --num-shards N, only every N-th prompt is run
(starting from the I-th), so N job-array tasks can share one input file.

Model and server address come from the environment (MODEL, OLLAMA_HOST),
set by ollama/config.sh. Uses the `openai` client if available, otherwise the
standard library -- see query_api.py for details.
"""
import argparse
import json
import os
import sys
import urllib.request
from collections import Counter

MODEL = os.environ.get("MODEL", "gemma3:270m")
HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
BASE_URL = f"http://{HOST}"


def ask(prompt: str) -> str:
    try:
        from openai import OpenAI

        client = OpenAI(base_url=f"{BASE_URL}/v1", api_key="ollama")
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content
    except ImportError:
        payload = json.dumps(
            {"model": MODEL, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())["response"]


def record_key(record: dict) -> str:
    """Identify a prompt by its whole input record, so a changed prompt is
    redone and records without an "id" still work."""
    return json.dumps(
        {k: v for k, v in record.items() if k not in ("response", "error")},
        sort_keys=True,
    )


def load_finished(path: str) -> list[dict]:
    """Successful results already in `path`. Leaves out failed prompts and a
    last line cut short by the job being killed, so both are redone."""
    finished = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "response" in record and "error" not in record:
                    finished.append(record)
    return finished


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help='JSONL with one {"id", "prompt"} per line')
    parser.add_argument("output", help="JSONL of results; reuse it to resume")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be between 0 and --num-shards - 1")
    in_path, out_path = args.input, args.output

    # The results file holds every prompt and completion verbatim, and lands on
    # Stanage's cluster-wide fastdata area. Create it 0600 rather than
    # inheriting the umask, so it stays private even when this script is run by
    # hand (outside the sbatch job, which sets umask 077 itself).
    def private_file(path: str, flags: int) -> int:
        return os.open(path, flags, 0o600)

    # Rewrite the output with only its finished results, then append to it.
    # Replacing the file in one step means a crash here can't lose any.
    finished = load_finished(out_path)
    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "w", opener=private_file) as ftmp:
        ftmp.writelines(json.dumps(record) + "\n" for record in finished)
    os.replace(tmp_path, out_path)
    done = Counter(record_key(record) for record in finished)
    if finished:
        print(f"Resuming: {len(finished)} result(s) already in {out_path}", flush=True)

    error_count = prompt_num = 0
    with open(in_path) as fin, open(out_path, "a", opener=private_file) as fout:
        for line_num, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            prompt_num += 1
            if (prompt_num - 1) % args.num_shards != args.shard_index:
                continue
            try:
                record = json.loads(line)
                key = record_key(record)
                if done[key] > 0:
                    done[key] -= 1
                    continue
                record["response"] = ask(record["prompt"])
            except Exception as exc:  # noqa: BLE001 - keep going: one bad line must not abort the batch
                error_count += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = {"raw_line": line}
                record["error"] = str(exc)
                fout.write(json.dumps(record) + "\n")
                fout.flush()
                print(
                    f"[error] line={line_num} id={record.get('id', '?')}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            print(f"[done] id={record.get('id', '?')}", flush=True)

    print(f"Wrote results to {out_path} ({error_count} error(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
