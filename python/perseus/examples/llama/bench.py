"""An instruct checkpoint on tool-calling tasks (BFCL v4, single turn): the original model's greedy answers (stage A)
and the approximated plaintext mirror's (stage B, ref.mirrored) on the same prompts.

    python -m perseus.examples.llama.bench tasks --model M --data BFCL_DATA_DIR --per-category 50 --out tasks.jsonl
    python -m perseus.examples.llama.bench run --model M --tasks tasks.jsonl --configs CFG --out run.jsonl [--shard 0/4]
                                               [--answers a*.jsonl]      # A alone: the same without --configs
    python -m perseus.examples.llama.bench report run*.jsonl --tasks tasks.jsonl [--bfcl SITE_PACKAGES]

`tasks` fixes the prompts as token ids, so the encrypted run (stage C) takes the very same ones: --prompt template, the
checkpoint's chat template with its native tool format; --prompt bfcl, BFCL's own system prompt with the calls written
[name(arg=value), ...]. Llama 3.2 takes the second one, as BFCL's handler for it and Meta's prompt documentation do (its
chat template is Llama 3.1's: under it the 3B writes every number as a string and fails most tasks). `run` generates A's answers, then runs both models over prompt + answer: per answer
token the KL(original || mirror) and whether the mirror picks the same token. The mirror's own greedy answer is A's up to
the first token it picks differently; only from there on it is generated. `report` scores with BFCL's own AST checker
(bfcl-eval, --bfcl: where it is installed when not importable) and prints one table per checkpoint.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import sys
import time
import types

import numpy as np

from . import hf
from .pool import SYSTEM, encode

CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance")
# BFCL's parameter types -> JSON schema's (bfcl_eval.constants.type_mappings.GORILLA_TO_OPENAPI)
TYPES = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
         "bool": "boolean", "array": "array", "list": "array", "dict": "object", "object": "object", "tuple": "array",
         "any": "string", "byte": "integer", "short": "integer", "long": "integer", "double": "number", "char": "string",
         "ArrayList": "array", "Array": "array", "HashMap": "object", "Hashtable": "object", "Queue": "array",
         "Stack": "array", "Any": "string", "String": "string", "Bigint": "integer"}


# ── tasks ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def _schema(p):
    """A BFCL parameter description as JSON schema (its type names mapped, recursively)."""
    if not isinstance(p, dict):
        return p
    out = {k: v for k, v in p.items()}
    if isinstance(out.get("type"), str):
        out["type"] = TYPES.get(out["type"], "string")
    for k in ("properties",):
        if isinstance(out.get(k), dict):
            out[k] = {n: _schema(v) for n, v in out[k].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = _schema(out["items"])
    return out


def tool(fn: dict) -> dict:
    """A BFCL function as the chat template's tool."""
    return {"type": "function", "function": {"name": fn["name"], "description": fn["description"],
                                             "parameters": {**_schema(fn["parameters"]), "type": "object"}}}


def bfcl_tasks(data: str, category: str):
    """[{id, category, messages, functions, answer}] of one BFCL category."""
    rows = [json.loads(x) for x in open(os.path.join(data, f"BFCL_v4_{category}.json"), encoding="utf-8")]
    path = os.path.join(data, "possible_answer", f"BFCL_v4_{category}.json")
    truth = {} if not os.path.exists(path) else {
        r["id"]: r["ground_truth"] for r in (json.loads(x) for x in open(path, encoding="utf-8"))}
    return [{"id": r["id"], "category": category, "messages": r["question"][0], "functions": r["function"],
             "answer": truth.get(r["id"])} for r in rows]


def _no_vendors():
    """bfcl_eval's model table imports every vendor's client: only the one flag its checker reads is supplied."""
    name = "bfcl_eval.constants.model_config"
    if name not in sys.modules:
        stub = types.ModuleType(name)
        stub.MODEL_CONFIG_MAPPING = {"m": types.SimpleNamespace(underscore_to_dot=False)}
        sys.modules[name] = stub


def bfcl_prompt(r, site: str | None = None) -> str:
    """A task as BFCL sends it to a Llama 3 checkpoint (bfcl_eval's LlamaHandler): its system prompt with the functions
    as it describes them, the plain header format without the chat template's dates."""
    if site and site not in sys.path:
        sys.path.append(site)
    _no_vendors()
    from bfcl_eval.model_handler.utils import system_prompt_pre_processing_chat_model
    from bfcl_eval.utils import add_language_specific_hint_to_function_doc
    e = add_language_specific_hint_to_function_doc([{"id": r["id"], "function": copy.deepcopy(r["functions"])}])[0]
    msgs = system_prompt_pre_processing_chat_model(copy.deepcopy(r["messages"]), e["function"], r["id"])
    return "<|begin_of_text|>" + "".join(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
                                         for m in msgs) + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def make_tasks(a):
    hf.select(a.model)
    tok = hf.tokenizer()
    if a.prompt == "bfcl" and hf.arch().family != "llama":
        sys.exit("[bench] --prompt bfcl writes Llama 3's header format")
    out, skipped = [], {}
    for c in a.categories.split(","):
        rows = bfcl_tasks(a.data, c)
        order = np.random.default_rng(a.seed).permutation(len(rows)) if a.per_category else range(len(rows))
        n = 0
        for i in order:
            r = rows[int(i)]
            if a.prompt == "bfcl":
                ids = [int(t) for t in tok(bfcl_prompt(r, a.bfcl), add_special_tokens=False)["input_ids"]]
            else:
                msgs = r["messages"] if r["messages"][0]["role"] == "system" else [{"role": "system", "content": SYSTEM}] + r["messages"]
                ids = encode(tok, msgs, [tool(f) for f in r["functions"]], prompt=True)
            if a.max_prompt and len(ids) > a.max_prompt:
                skipped[c] = skipped.get(c, 0) + 1
                continue
            out.append({**r, "model": hf.NAME, "prompt": ids})
            n += 1
            if a.per_category and n == a.per_category:
                break
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    ls = sorted(len(r["prompt"]) for r in out)
    print(f"[bench] {len(out)} tasks, prompts {ls[0]}..{ls[-1]} tokens (median {ls[len(ls) // 2]}, sum {sum(ls)}); "
          f"longer than {a.max_prompt or 'no limit'}: {sum(skipped.values())} {skipped} -> {a.out}")


# ── the two models ──────────────────────────────────────────────────────────────────────────────────────────────────

def checkpoint(name, dtype="float32"):
    """(model, tokenizer, its stop tokens, the padding token)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    hf.select(name)
    model, tok = hf.load_model(dtype), hf.tokenizer()
    eos = model.generation_config.eos_token_id
    eos = {int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos])} | {tok.eos_token_id}
    return model, tok, eos, tok.pad_token_id if tok.pad_token_id is not None else min(eos)


def _pad(seqs, pad):
    """Left-padded (ids, attention mask, positions)."""
    import torch
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad)
    am = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.as_tensor(s)
        am[i, T - len(s):] = 1
    return ids, am, (am.cumsum(-1) - 1).clamp(min=0)


def generate(model, prompts, max_new, eos, pad):
    """Greedy answers (the stop token included), left-padded batch."""
    import torch
    ids, am, _ = _pad(prompts, pad)
    with torch.no_grad():
        out = model.generate(ids.to(model.device), attention_mask=am.to(model.device), max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None, eos_token_id=list(eos), pad_token_id=pad)
    res = []
    for row in out[:, ids.shape[1]:].tolist():
        stop = next((i for i, t in enumerate(row) if t in eos), len(row) - 1)
        res.append(row[:stop + 1])
    return res


def answer_logits(model, prompts, answers, pad):
    """Per sequence the logits that chose each answer token, (len(answer), vocab)."""
    import torch
    ids, am, pos = _pad([p + a for p, a in zip(prompts, answers)], pad)
    keep = max(map(len, answers)) + 1
    d = model.device
    with torch.no_grad():
        lg = model(ids.to(d), attention_mask=am.to(d), position_ids=pos.to(d), use_cache=False, logits_to_keep=keep).logits
    return [lg[i, keep - 1 - len(a):keep - 1] for i, a in enumerate(answers)]


def follow(model, cfgs, prompts, answers, max_new, eos, pad, dtype="float64", stats=None, area=16e6):
    """The mirror on stage A's answers, per sequence: the KL(original || mirror) at every answer token, whether the mirror
    picks the same token, and `b`, A's answer up to and with the first token the mirror picks differently (`open`: it is
    not the end of the mirror's answer, see `go_on`). Sequences go through in groups of at most `area` = sequences x
    tokens^2 (the attention scores)."""
    import torch

    from .ref import kl_rows, mirrored
    out, groups = [None] * len(prompts), []
    size = [len(p) + len(x) for p, x in zip(prompts, answers)]
    for i in sorted(range(len(prompts)), key=size.__getitem__):
        if groups and (len(groups[-1]) + 1) * size[i] ** 2 <= area:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups:
        P, X = [prompts[i] for i in g], [answers[i] for i in g]
        exact = answer_logits(model, P, X, pad)
        with mirrored(model, cfgs, stats=stats, dtype=dtype):
            approx = answer_logits(model, P, X, pad)
        for i, e, m in zip(g, exact, approx):
            x = torch.as_tensor(answers[i], device=e.device)
            pick, ok = m.argmax(-1), torch.isfinite(m).all(-1)
            same = (pick == x) & ok
            rec = out[i] = {"kl": [round(float(v), 9) for v in kl_rows(e, m).tolist()],
                            "same": [int(v) for v in same.tolist()],
                            "self": [int(v) for v in (e.argmax(-1) == x).tolist()],          # A's own rounding
                            "finite": bool(ok.all()), "b": list(answers[i]), "open": False}
            if not bool(same.all()):
                j = int((~same).int().argmax())
                rec["b"] = answers[i][:j] + [int(pick[j])]
                rec["open"] = rec["b"][-1] not in eos and len(rec["b"]) < max_new
    return out


def go_on(model, cfgs, prompts, recs, max_new, eos, pad, dtype="float64", stats=None, size=64, tokens=60000):
    """The mirror's answers that left A's (`follow`'s records, `open`) generated to their end, many in a batch."""
    from .ref import mirrored
    rows = [{"prompt": p + r["b"], "rec": r} for p, r in zip(prompts, recs) if r.pop("open")]
    for g in batches(rows, size, tokens, max_new):
        n = max_new - min(len(r["rec"]["b"]) for r in g)
        with mirrored(model, cfgs, stats=stats, dtype=dtype):
            more = generate(model, [r["prompt"] for r in g], n, eos, pad)
        for r, x in zip(g, more):
            r["rec"]["b"] = (r["rec"]["b"] + x)[:max_new]


def batches(rows, size, tokens, room=0):
    """Rows by prompt length, at most `size` of them and `tokens` padded prompt tokens (+ `room` each) in a batch."""
    out = []
    for r in sorted(rows, key=lambda r: len(r["prompt"])):
        if out and len(out[-1]) < size and (len(out[-1]) + 1) * (len(r["prompt"]) + room) <= tokens:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def run(a):
    from .config import load_configs
    rows = [json.loads(x) for x in open(a.tasks)]
    k, n = map(int, a.shard.split("/"))
    done = {json.loads(x)["id"] for x in open(a.out)} if os.path.exists(a.out) else set()
    rows = [r for i, r in enumerate(rows) if i % n == k and r["id"] not in done]
    cfgs = load_configs(a.configs) if a.configs else None
    known = {r["id"]: r["a"] for fn in a.answers for r in map(json.loads, open(fn))}      # stage A of an earlier run
    model, tok, eos, pad = checkpoint(a.model, a.dtype)
    t0 = time.time()
    with open(a.out, "a") as f:
        for nb, batch in enumerate(bs := batches(rows, a.batch, a.batch_tokens)):
            prompts = [r["prompt"] for r in batch]
            t = time.time()
            A = ([known[r["id"]] for r in batch] if all(r["id"] in known for r in batch)
                 else generate(model, prompts, a.max_new, eos, pad))
            ta = time.time() - t
            recs = [{"id": r["id"], "model": hf.NAME, "prompt_tokens": len(r["prompt"]), "a": x, "a_text": tok.decode(x)}
                    for r, x in zip(batch, A)]
            if cfgs is not None:
                stats = {}
                B = follow(model, cfgs, prompts, A, a.max_new, eos, pad, a.mirror_dtype, stats)
                go_on(model, cfgs, prompts, B, a.max_new, eos, pad, a.mirror_dtype, stats)
                for rec, b in zip(recs, B):
                    rec.update(b)
                for rec in recs:
                    rec["b_text"] = tok.decode(rec["b"])
                recs[0]["stats"] = stats                    # the batch's counts of values outside the fits
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
            f.flush()
            dev = sum(len(r.get("same", [])) - sum(r.get("same", [])) for r in recs)
            print(f"[bench] batch {nb + 1}/{len(bs)}: {len(batch)} tasks x {len(prompts[-1])} tokens, answers "
                  f"{[len(x) for x in A]}, A {ta:.0f}s, all {time.time() - t:.0f}s, deviating tokens {dev}, "
                  f"{time.time() - t0:.0f}s so far", flush=True)


# ── scoring ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _value(text):
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
    raise ValueError("no value")


def _json_stream(text):
    """The JSON values of `text` one after the other, separated by blanks, `;` or `,`."""
    dec, i, out = json.JSONDecoder(), 0, []
    while i < len(text):
        if text[i] in " \n\t\r;,":
            i += 1
            continue
        v, i = dec.raw_decode(text, i)
        out.append(v)
    return out


def _py_value(v):
    """An argument of a call written in Python, as BFCL reads it (model_handler.utils.resolve_ast_by_type)."""
    if isinstance(v, ast.Constant):
        return "..." if v.value is Ellipsis else v.value
    if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.USub) and isinstance(v.operand, ast.Constant):
        return -v.operand.value
    if isinstance(v, ast.List):
        return [_py_value(x) for x in v.elts]
    if isinstance(v, ast.Tuple):
        return tuple(_py_value(x) for x in v.elts)
    if isinstance(v, ast.Dict) and None not in v.keys:
        return {_py_value(k): _py_value(x) for k, x in zip(v.keys, v.values)}
    if isinstance(v, ast.Name):
        return v.id
    if isinstance(v, ast.Call) and v.keywords:
        return _py_call(v)
    return ast.unparse(v)


def _py_call(c):
    """{name: arguments} of a call node (positional arguments are not part of the format: dropped, as BFCL does)."""
    if not isinstance(c, ast.Call) or any(k.arg is None for k in c.keywords):
        raise ValueError("not a call")
    return {ast.unparse(c.func): {k.arg: _py_value(k.value) for k in c.keywords}}


def _py_calls(text: str):
    """[name(arg=value, ...), ...] -> [{name: arguments}]; the brackets may be missing (BFCL adds them)."""
    text = text.strip("`\n ")
    text = ("" if text.startswith("[") else "[") + text + ("" if text.endswith("]") else "]")
    try:
        body = ast.parse(text, mode="eval").body
    except (SyntaxError, MemoryError, RecursionError) as e:
        raise ValueError("no call") from e
    if not isinstance(body, ast.List) or not body.elts:
        raise ValueError("no call")
    return [_py_call(c) for c in body.elts]


def parse_calls(text: str):
    """[{name: arguments}] of an answer in either checkpoint's native tool format; ValueError when it is not one.
    Ministral 3: [TOOL_CALLS]name[ARGS]{...} repeated; Llama 3: {"name": ..., "parameters": {...}} objects, or
    [name(arg=value), ...] under BFCL's system prompt."""
    for stop in ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>"):
        text = text.split(stop)[0]
    text = text.strip()
    if "[TOOL_CALLS]" in text:
        out = []
        for part in text.split("[TOOL_CALLS]")[1:]:
            name, sep, args = part.partition("[ARGS]")
            if not sep:
                raise ValueError("a call without [ARGS]")
            out.append({name.strip(): _value(args.strip())})
        vals = out
    else:
        text = text.replace("<|python_tag|>", "").strip()
        if not text or text[0] not in "{[" or text[:1] == "[" and text[1:].lstrip()[:1] not in ("{", "["):
            return _py_calls(text)
        try:
            vals = _json_stream(text)
        except ValueError:
            vals = [_value(text)]
        if len(vals) == 1 and isinstance(vals[0], list):
            vals = vals[0]
        if not all(isinstance(v, dict) and isinstance(v.get("name"), str) for v in vals):
            raise ValueError("not a call")
        vals = [{v["name"]: v.get("parameters", v.get("arguments"))} for v in vals]
    if not vals or not all(isinstance(v, dict) for c in vals for v in c.values()):
        raise ValueError("arguments are not an object")
    return vals


_PY = {"integer": int, "number": (int, float), "string": str, "boolean": bool, "array": list, "object": dict}


def _fits(v, s) -> bool:
    """`v` against the subset of JSON schema BFCL uses: type, enum, properties, required, items."""
    t = s.get("type")
    if t in _PY and (not isinstance(v, _PY[t]) or (isinstance(v, bool) and t in ("integer", "number"))):
        return False
    if s.get("enum") and v not in s["enum"]:
        return False
    if t == "object" and s.get("properties"):
        return all(k in v for k in s.get("required", [])) and all(
            k in s["properties"] and _fits(x, s["properties"][k]) for k, x in v.items())
    if t == "array" and isinstance(s.get("items"), dict):
        return all(_fits(x, s["items"]) for x in v)
    return True


def call_valid(calls, functions) -> bool:
    """Every call names an offered function with arguments its schema takes."""
    by = {f["name"]: {**_schema(f["parameters"]), "type": "object"} for f in functions}
    return all(n in by and _fits(v, by[n]) for c in calls for n, v in c.items())


def ast_checker(site: str | None = None):
    """BFCL's own checker."""
    if site and site not in sys.path:
        sys.path.append(site)
    _no_vendors()
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker as check
    return lambda task, calls: bool(check(task["functions"], calls, task["answer"], Language.PYTHON, task["category"],
                                          "m")["valid"])


def score(task, text, check):
    """(correct, a call was made, its calls are valid) of one answer. `irrelevance`: correct is no call."""
    try:
        calls = parse_calls(text)
    except ValueError:
        return task["category"] == "irrelevance", False, False
    if task["category"] == "irrelevance":
        return False, True, call_valid(calls, task["functions"])
    return check(task, calls), True, call_valid(calls, task["functions"])


def report(a):
    check = ast_checker(a.bfcl)
    tasks = {r["id"]: r for r in map(json.loads, open(a.tasks))}
    recs = {}
    for fn in a.runs:
        recs.update({r["id"]: r for r in map(json.loads, open(fn))})
    recs = [r for i, r in recs.items() if i in tasks]
    b = [r for r in recs if "b" in r]
    out = {"model": recs[0]["model"], "tasks": len(recs), "of": len(tasks), "per_category": {}}
    tot = {}
    for r in recs:
        t = tasks[r["id"]]
        c = tot.setdefault(t["category"], {"n": 0, "a": 0, "b": 0, "flips": 0, "call": [0, 0], "valid": [0, 0]})
        c["n"] += 1
        sa = score(t, r["a_text"], check)
        sb = score(t, r["b_text"], check) if "b" in r else (False,) * 3
        r["ok"] = (sa[0], sb[0])
        c["a"] += sa[0]
        c["b"] += sb[0]
        c["flips"] += sa[0] != sb[0]
        for i, s in enumerate((sa, sb)):
            c["call"][i] += s[1]
            c["valid"][i] += s[2]
    out["per_category"] = tot
    n = len(recs)
    out["accuracy_a"] = sum(c["a"] for c in tot.values()) / n
    called = [c for k, c in tot.items() if k != "irrelevance"]
    out["valid_calls_a"] = sum(c["valid"][0] for c in called) / max(1, sum(c["n"] for c in called))
    if b:
        kl = np.concatenate([r["kl"] for r in b])
        same = np.concatenate([r["same"] for r in b])
        self_ = np.concatenate([r["self"] for r in b])
        stats = {}
        for r in b:
            for k, v in r.get("stats", {}).items():
                stats[k] = stats.get(k, 0) + v
        collapsed = [not r["finite"] or float(np.mean(r["kl"])) > 1.0 for r in b]
        out.update(accuracy_b=sum(c["b"] for c in tot.values()) / n,
                   valid_calls_b=sum(c["valid"][1] for c in called) / max(1, sum(c["n"] for c in called)),
                   answer_flips=sum(c["flips"] for c in tot.values()), answers_changed=sum(r["a"] != r["b"] for r in b),
                   answer_tokens=int(len(kl)), deviating_tokens_pct=100.0 * float(1 - same.mean()),
                   own_rounding_pct=100.0 * float(1 - self_.mean()), kl_median=float(np.median(kl)),
                   kl_p99=float(np.quantile(kl, 0.99)), kl_max=float(kl.max()),
                   collapsed_pct=100.0 * float(np.mean(collapsed)), out_of_range=stats)
    ctx = np.array([r["prompt_tokens"] + len(r["a"]) for r in recs])
    out["context"] = {"median": int(np.median(ctx)), "max": int(ctx.max()), "within_512_pct": 100.0 * float((ctx <= 512).mean())}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="fix the prompts")
    t.add_argument("--data", required=True, help="bfcl_eval/data")
    t.add_argument("--categories", default=",".join(CATEGORIES))
    t.add_argument("--per-category", type=int, default=0, help="a seeded sample of each category (0: all of it)")
    t.add_argument("--prompt", default="template", choices=("template", "bfcl"), help="the chat template's tool format, or "
                   "BFCL's own system prompt (Llama 3.2)")
    t.add_argument("--bfcl", default=None, help="--prompt bfcl: site-packages with bfcl-eval, when not importable")
    t.add_argument("--max-prompt", type=int, default=0, help="leave longer prompts out (counted)")
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="stages A and B")
    r.add_argument("--tasks", required=True)
    r.add_argument("--configs", default=None, help="the approximation configs of stage B (none: stage A alone)")
    r.add_argument("--answers", nargs="*", default=[], help="runs whose stage A answers are taken over")
    r.add_argument("--shard", default="0/1", metavar="K/N", help="every N-th task from the K-th")
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--batch-tokens", type=int, default=6144)
    r.add_argument("--max-new", type=int, default=256)
    r.add_argument("--dtype", default="float32", help="the model's weights")
    r.add_argument("--mirror-dtype", default="float64", choices=("float64", "float32"))
    for p in (t, r):
        p.add_argument("--model", default=None)
        p.add_argument("--out", required=True)
    s = sub.add_parser("report", help="score the runs")
    s.add_argument("runs", nargs="+")
    s.add_argument("--tasks", required=True)
    s.add_argument("--bfcl", default=None, help="site-packages directory bfcl_eval is installed in")
    s.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    {"tasks": make_tasks, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
