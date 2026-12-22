"""Token windows to calibrate an instruct checkpoint on: web text next to conversations in the checkpoint's own chat
template (tool calls in its native format, prompted function calling, constrained instructions, arithmetic), since the
template's special tokens and the calls' syntax never occur in web text and a value outside a fit's range breaks a run.

    python -m perseus.examples.llama.pool --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --T 512 --out pool.npy

Writes OUT.npy (every source's windows in pairs: OUT[::2] and OUT[1::2] hold the same mix, tune.py's `centre` fits the
first and holds out the second), OUT_fit.npy and OUT_held.npy (those halves, for calibrate --tokens and ref --tokens)
and OUT.json (sources, lengths). Each window starts with the BOS and holds at most --T tokens; a conversation longer
than that is left out, not cut. The sources are public training data, none of them a benchmark's test set:

- `web`: OpenWebText (Skylion007/openwebtext), the documents hf.text_windows takes, cut at T;
- `calls`: NousResearch/hermes-function-calling-v1, one function call given as the template's tool call;
- `prompted`: Team-ACE/ToolACE, functions in the system prompt, calls as text, several turns;
- `instruct`: allenai/tulu-3-sft-personas-instruction-following, answers under verifiable constraints;
- `math`: openai/gsm8k's training split.

The system prompt is SYSTEM unless the source has its own: a template's default can be longer than an encrypted
context (Ministral 3's takes 530 tokens).
"""
from __future__ import annotations

import argparse
import ast
import json
import os

import numpy as np

from . import hf

SYSTEM = "You are a helpful assistant."
SOURCES = {     # name -> (dataset, revision, file)
    "calls": ("NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
              "func-calling-singleturn.json"),
    "prompted": ("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734", "data.json"),
    "instruct": ("allenai/tulu-3-sft-personas-instruction-following", "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
                 "data/train-00000-of-00001.parquet"),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train-00000-of-00001.parquet"),
}


def _records(name):
    from huggingface_hub import hf_hub_download
    repo, rev, fn = SOURCES[name]
    path = hf_hub_download(repo, fn, repo_type="dataset", revision=rev)
    if fn.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _call(text: str):
    """The one tool call of a hermes answer, (name, arguments), or None."""
    if text.count("<tool_call>") != 1:
        return None
    body = text.split("<tool_call>")[1].split("</tool_call>")[0].strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            c = parse(body)
            return c["name"], c["arguments"]
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue
    return None


def conversation(name: str, r: dict):
    """(messages, tools) of a source's record, or None when it does not have the source's shape."""
    system = {"role": "system", "content": SYSTEM}
    if name == "calls":
        turns = {t["from"]: t["value"] for t in r["conversations"]}
        call, tools = _call(turns.get("gpt", "")), r.get("tools")
        if call is None or not tools or "human" not in turns:
            return None
        fn = {"name": call[0], "arguments": call[1]}
        return [system, {"role": "user", "content": turns["human"]},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": fn}]}
                ], json.loads(tools) if isinstance(tools, str) else tools
    if name == "prompted":
        turns = [t for t in r["conversations"]]
        roles = [t["from"] for t in turns]
        if any(x not in ("user", "assistant", "tool") for x in roles) or roles[:2] != ["user", "assistant"]:
            return None
        # a tool's result comes back as the user's turn: the prompted format has no tool role
        return [{"role": "system", "content": r["system"]}] + [
            {"role": "assistant" if t["from"] == "assistant" else "user", "content": t["value"]} for t in turns], None
    if name == "instruct":
        return [system] + [{"role": m["role"], "content": m["content"]} for m in r["messages"]], None
    if name == "math":
        return [system, {"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}], None
    raise ValueError(f"no source {name!r}")


def encode(tok, messages, tools=None, prompt=False):
    """Token ids of a conversation in the tokenizer's chat template (`prompt`: up to where the answer starts)."""
    out = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=prompt, return_dict=True,
                                  date_string="26 Jul 2024")            # Llama's template writes today's date
    return [int(t) for t in out["input_ids"]]


def chat_windows(tok, name: str, n: int, T: int, seed: int = 0, min_tokens: int = 48):
    """`n` conversations of a source, 48 to T tokens each, in a seeded order."""
    recs = _records(name)
    out = []
    for i in np.random.default_rng(seed).permutation(len(recs)):
        c = conversation(name, recs[i])
        if c is None:
            continue
        try:
            ids = encode(tok, *c)
        except Exception as e:               # a template refuses what its model does not support (two calls at once)
            if "jinja" not in type(e).__module__:
                raise
            continue
        if min_tokens <= len(ids) <= T:
            out.append(ids)
        if len(out) == n:
            return out
    raise ValueError(f"{name}: {len(out)} of {n} conversations fit {T} tokens")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="arch.MODELS alias, HF name or directory (default: hf.NAME)")
    ap.add_argument("--T", type=int, default=512, help="the longest window")
    ap.add_argument("--mix", default="web=32,calls=32,prompted=24,instruct=24,math=16", metavar="SOURCE=N,...",
                    help="windows per source, both halves together")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    hf.select(a.model)
    tok = hf.tokenizer()
    parts = {}
    for kv in a.mix.split(","):
        name, n = kv.split("=")
        n = 2 * ((int(n) + 1) // 2)
        parts[name] = ([[int(t) for t in w] for w in hf.text_windows(n, a.T)] if name == "web"
                       else chat_windows(tok, name, n, a.T, a.seed))
    order = [(name, i) for i in range(0, max(map(len, parts.values())), 2) for name in parts if i < len(parts[name])]
    rows = [(name, parts[name][j]) for name, i in order for j in (i, i + 1)]
    bad = [name for name, w in rows if w[0] != tok.bos_token_id or tok.bos_token_id in w[1:]]
    if bad:
        raise ValueError(f"windows of {sorted(set(bad))} do not start with one BOS")
    stem = a.out[:-4] if a.out.endswith(".npy") else a.out
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    for suffix, sel in (("", rows), ("_fit", rows[::2]), ("_held", rows[1::2])):
        arr = np.empty(len(sel), dtype=object)
        arr[:] = [np.asarray(w, dtype=np.int64) for _, w in sel]
        np.save(stem + suffix + ".npy", arr, allow_pickle=True)
    meta = {"model": hf.NAME, "T": a.T, "mix": a.mix, "seed": a.seed, "sources": {k: v[0] for k, v in SOURCES.items()},
            "windows": [{"source": name, "tokens": len(w)} for name, w in rows]}
    with open(stem + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    for name, w in parts.items():
        ls = sorted(map(len, w))
        print(f"[pool] {name:9s} {len(w)} windows, {ls[0]}..{ls[-1]} tokens (median {ls[len(ls) // 2]})")
    print(f"[pool] {sum(len(w) for _, w in rows)} tokens -> {stem}.npy, _fit, _held")


if __name__ == "__main__":
    main()
