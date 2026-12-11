#!/usr/bin/env python3
"""Multi-turn self-refine: answer, critique, revise -- for every prompt, concurrently.

Each record is a three-turn conversation in which every turn depends on the
model's previous reply. That is why this needs a server rather than the
offline batch engine in workflows/snakemake-vllm/. Many conversations run at
once (--concurrency), so vLLM's continuous batching keeps the GPU busy.

Run inside a server job (from the repo root):

    sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/multi_turn.py
    sbatch vllm-server/run_with_server.sbatch -- \\
        python3 vllm-server/examples/multi_turn.py --input my.jsonl --out /mnt/parscratch/users/$USER/vllm/exp1.jsonl

Input: JSONL of {"id", "prompt"} (optionally "system"). Output: one line per
record with the final answer, the full transcript and token counts. Results
are appended as they finish, and ids already in --out are skipped, so a job
that hit its walltime resumes where it stopped when resubmitted with the
same --out.
"""

from __future__ import annotations

import argparse
import sys

import oai_client

# The follow-up user turns after the model's first answer. Edit these to
# change the loop (e.g. add a fact-checking round).
FOLLOW_UPS = [
    (
        "Critique your answer above: list any errors, omissions or unclear points. "
        "Do not rewrite it yet."
    ),
    (
        "Now write an improved final answer that addresses your critique. "
        "Reply with the final answer only."
    ),
]


def converse(rec: dict, max_tokens: int, temperature: float) -> dict:
    messages = []
    if rec.get("system"):
        messages.append({"role": "system", "content": rec["system"]})
    messages.append({"role": "user", "content": rec["prompt"]})

    prompt_tokens = completion_tokens = 0
    finish_reason = None
    for follow_up in [None, *FOLLOW_UPS]:
        if follow_up:
            messages.append({"role": "user", "content": follow_up})
        resp = oai_client.chat(messages, max_tokens=max_tokens, temperature=temperature)
        choice = resp["choices"][0]
        messages.append({"role": "assistant", "content": choice["message"]["content"]})
        finish_reason = choice.get("finish_reason")
        usage = resp.get("usage") or {}
        prompt_tokens += usage.get("prompt_tokens") or 0
        completion_tokens += usage.get("completion_tokens") or 0

    return {
        "id": rec["id"],
        "prompt": rec["prompt"],
        "response": messages[-1]["content"],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": messages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    oai_client.add_common_args(parser, "common/data/prompts.jsonl", "multi_turn")
    args = parser.parse_args()

    records = oai_client.load_records(args.input, args.shard_index, args.num_shards)
    failed = oai_client.run_all(
        records,
        lambda rec: converse(rec, args.max_tokens, args.temperature),
        args.out,
        args.concurrency,
    )
    return 1 if failed or oai_client.STOP.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
