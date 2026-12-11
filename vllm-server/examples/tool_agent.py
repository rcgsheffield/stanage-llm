#!/usr/bin/env python3
"""A minimal tool-calling agent: the model may call a calculator until it answers.

Shows the OpenAI `tools` API against the job's vLLM server: the model asks
for a tool call, this script runs it and sends back the result, and the loop
repeats until the model replies in plain text (or --max-steps is reached).
Many agents run at once (--concurrency).

The server must have tool calling on. with_server.sh turns it on
automatically for Qwen2.5/Qwen3 (`hermes` parser) and Llama 3.1-3.3
(`llama3_json`); for other models set VLLM_TOOL_PARSER (see the README).

Run inside a server job (from the repo root):

    sbatch vllm-server/run_with_server.sbatch -- python3 vllm-server/examples/tool_agent.py

Input: JSONL of {"id", "prompt"}; defaults to a few arithmetic word problems.
Output: one line per record with the final answer, the number of tool calls
and the full message trace. Resumable with the same --out, like multi_turn.py.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import sys

import oai_client

SYSTEM = (
    "You are a careful assistant. Use the calculator tool for every arithmetic "
    "step rather than calculating in your head. When you are done, reply with "
    "the final answer in one sentence."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression, e.g. '(12.5 * 4) / 3'. "
                           "Supports + - * / // % ** and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The expression to evaluate"}
                },
                "required": ["expression"],
            },
        },
    }
]

# --- The tool -------------------------------------------------------------------
# Model output is untrusted input: never pass it to eval(). This walks the
# parsed expression and allows only numbers and arithmetic operators.
# Largest magnitude any step may produce. Without it, nested powers such as
# ((9**99)**99)**99 fit in 200 characters but build integers with millions
# of digits and stall or exhaust the driver.
_MAX_ABS = 1e300

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (
            abs(right) > 100
            or (abs(left) > 1 and abs(right) * math.log10(abs(left)) > math.log10(_MAX_ABS))
        ):
            raise ValueError("exponent too large")
        result = _OPS[type(node.op)](left, right)
        if abs(result) > _MAX_ABS:
            raise ValueError("result too large")
        return result
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    if len(expression) > 200:
        return "error: expression too long"
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as e:
        return f"error: {e}"


TOOL_FUNCTIONS = {"calculator": lambda args: calculator(str(args.get("expression", "")))}


# --- The agent loop ---------------------------------------------------------------
def run_agent(rec: dict, max_steps: int, max_tokens: int, temperature: float) -> dict:
    messages = [
        {"role": "system", "content": rec.get("system", SYSTEM)},
        {"role": "user", "content": rec["prompt"]},
    ]
    tool_calls = prompt_tokens = completion_tokens = 0
    answer, finish_reason = None, None

    for _ in range(max_steps):
        resp = oai_client.chat(messages, tools=TOOLS, tool_choice="auto",
                               max_tokens=max_tokens, temperature=temperature)
        usage = resp.get("usage") or {}
        prompt_tokens += usage.get("prompt_tokens") or 0
        completion_tokens += usage.get("completion_tokens") or 0
        choice = resp["choices"][0]
        msg, finish_reason = choice["message"], choice.get("finish_reason")
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content"),
                         **({"tool_calls": calls} if calls else {})})
        if not calls:
            answer = msg.get("content")
            break
        for call in calls:
            tool_calls += 1
            # A parser can return a malformed call: answer it with an error
            # the model can see, as for an unknown tool, rather than failing
            # the whole record.
            if not isinstance(call, dict):
                call = {}
            func = call.get("function")
            if not isinstance(func, dict):
                func = {}
            name = func.get("name")
            fn = TOOL_FUNCTIONS.get(name) if isinstance(name, str) else None
            try:
                args = json.loads(func.get("arguments") or "{}")
                result = fn(args) if fn else f"error: unknown tool {name!r}"
            except (ValueError, TypeError, AttributeError) as e:
                result = f"error: bad arguments: {e}"
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
    else:
        finish_reason = "max_steps"

    return {
        "id": rec["id"],
        "prompt": rec["prompt"],
        "response": answer,
        "finish_reason": finish_reason,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "messages": messages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    oai_client.add_common_args(parser, "vllm-server/examples/data/arithmetic.jsonl", "tool_agent")
    parser.add_argument("--max-steps", type=int, default=8,
                        help="Model turns per record before giving up (default: %(default)s)")
    args = parser.parse_args()

    records = oai_client.load_records(args.input, args.shard_index, args.num_shards)
    failed = oai_client.run_all(
        records,
        lambda rec: run_agent(rec, args.max_steps, args.max_tokens, args.temperature),
        args.out,
        args.concurrency,
    )
    return 1 if failed or oai_client.STOP.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
