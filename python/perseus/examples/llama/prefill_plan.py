"""The 128-token prefill plan of a decoder (arch.MODELS) from a reference model's shipped one, window_plans' counterpart:
the reference's recipe and runtime with the switches that name blocks restated for this model's depth, this model's
config, the output ranges of its linears and attention products over a pool of texts, then the recordings and the plan
(CPU only; run it again for other weights of the same model).

    python -m perseus.examples.llama.prefill_plan --model llama32_3b --texts web.npy calls.npy --pool POOL.npy
    python -m perseus.examples.llama.prefill_plan --model llama32_3b --stage plan,drops      # from the recordings

Stages (--stage takes a list; default all): `ranges` records every linear's largest |y| on the first text (the twin,
PF_PCMM_CALIB) and over the pool (the plaintext model): a recorded value times pool / text maximum is the plan's
pcmm_calib.json; the attention products' maxima raise PF_CCMM_SHIFT_QK / _PV where their bound 2^shift has less than
RESERVE to spare. `capture` records the prefill of each text under that calibration (graphs/<alias>_prefill128_t<i>, ~20 GB
each) and the linears' stamps, the plan's pcmm_stamps.json; `merge` takes every value's largest magnitude over the texts;
`plan` runs make_plan.sh's prefill stage; `drops` the raise-drop pass (scripts/utils/rd_drops.sh), which ends the plan's
rd= line. The texts: --tokens + 1 token ids each, longer ones are cut.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import sys

import numpy as np

from . import window_plans as wp

STAGES = ("ranges", "capture", "merge", "plan", "drops")
LINEARS = {"qkv": ("q", "k", "v"), "out": ("o",), "gate_up": ("gate", "up"), "down": ("down",)}    # a PCMM -> its projections
PARTS = ("q", "k", "v", "o", "gate", "up", "down", "qk", "pv")
SHIFTS = {"PF_CCMM_SHIFT_QK": ("qk", 5), "PF_CCMM_SHIFT_PV": ("pv", 3)}      # -> its product, prefill.py's default
RESERVE = 1.25
APPENDED = ("KV_ENTRY_LEVEL", "KV_ENTRY_DEG", "PLAN_KEEP_PLACEMENTS", "PLAN_ENVELOPE_STRICT", "PLAN_EXIT_RAISE")


def adapt(ref: dict, layers: int, name: str) -> tuple[str, str]:
    """(recipe, runtime) of the plan `ref` (read_cmd) for `layers` blocks: what the reference sets block by block set for
    all of them (the drops of single blocks come from `drops`), the stamps this plan's."""
    over = {"PF_PCMM_RAISE": "qkv:4,gate_up:0,out:5,down:5", "PF_PCMM_RAISE_HI": "gate_up:1",
            "PLAN_MAG_SAFETY_STEPS": ",".join([f"blk{layers - 1}.attn:8"] + [f"blk{b}.attn.softmax:4" for b in range(layers - 1)]),
            "PLAN_PCMM_STAMPS": f"bootstrap_placements/{name}/pcmm_stamps.json"}

    def line(s, drop):
        return " ".join(f"{k}={over.get(k, v)}" for k, v in (kv.split("=", 1) for kv in s.split()) if k != drop)
    return line(ref["recipe"], "PLAN_SPARSE_SLOTS"), line(ref["runtime"], "PF_PCMM_RAISE_OUT")      # make_plan.sh adds the slots


def pool_ranges(model, head_dim: int, windows, centred, log=None):
    """[window, block, PARTS]: the largest |y| past the BOS of every projection and of the attention products as the CCMMs
    compute them: q k^T / (2 sqrt(head_dim)) over all pairs (k - k_BOS where `centred`), and P V."""
    import torch
    layers = model.model.layers
    cur, st = np.zeros((len(layers), len(PARTS))), {}

    def rot(x):
        return torch.cat((-x[..., head_dim // 2:], x[..., :head_dim // 2]), -1)

    def out(b, part):
        def hook(_m, _a, o):
            cur[b, PARTS.index(part)] = float(o[0, 1:].abs().amax())
            if part in "qk":
                st[b, part] = o[0].float()
        return hook

    def attn(b):
        def hook(_m, _a, kw, _o):
            cos, sin = (z[0].float() for z in kw["position_embeddings"])
            q, k = (st.pop((b, n)) for n in "qk")
            q, k = (x.view(x.shape[0], -1, head_dim).transpose(0, 1) for x in (q, k))
            q, k = (x * cos + rot(x) * sin for x in (q, k))
            k = (k - k[:, :1] if centred[b] else k).repeat_interleave(q.shape[0] // k.shape[0], 0)
            cur[b, PARTS.index("qk")] = float((q[:, 1:] @ k.transpose(1, 2)).abs().amax()) * 0.5 / head_dim ** 0.5
        return hook

    def pv(b):
        def hook(_m, a):
            cur[b, PARTS.index("pv")] = float(a[0][0, 1:].abs().amax())
        return hook
    hooks, res = [], []
    for b, layer in enumerate(layers):
        a, h = layer.self_attn, layer.mlp
        for mod, part in ((a.q_proj, "q"), (a.k_proj, "k"), (a.v_proj, "v"), (a.o_proj, "o"), (h.gate_proj, "gate"),
                          (h.up_proj, "up"), (h.down_proj, "down")):
            hooks.append(mod.register_forward_hook(out(b, part)))
        hooks += [a.o_proj.register_forward_pre_hook(pv(b)), a.register_forward_hook(attn(b), with_kwargs=True)]
    try:
        for i, w in enumerate(windows):
            with torch.no_grad():
                model.model(torch.as_tensor(np.asarray(w, dtype=np.int64))[None].to(model.device), use_cache=False)
            res.append(cur.copy())
            if log and (i % 16 == 0 or i == len(windows) - 1):
                log(f"[prefill plan] ranges: text {i + 1} of {len(windows)}")
    finally:
        for h in hooks:
            h.remove()
    return np.stack(res)


def scale_calib(text: dict, mx) -> dict:
    """`text` {b<i>.<linear>: largest |y| recorded on window 0 of `mx`} scaled to the largest over all windows."""
    out = {}
    for n, v in text.items():
        b, k = n[1:].split(".")
        g = mx[:, int(b)][:, [PARTS.index(p) for p in LINEARS[k]]]
        out[n] = v * float(g.max() / g[0].max())
    return out


def shift_switches(mx) -> dict:
    """The CCMM output scalings 2^s that need more than their default for `mx` times RESERVE."""
    need = {k: math.ceil(math.log2(float(mx[..., PARTS.index(p)].max()) * RESERVE)) for k, (p, _d) in SHIFTS.items()}
    return {k: str(s) for k, s in need.items() if s > SHIFTS[k][1]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="arch.MODELS alias")
    ap.add_argument("--stage", default=",".join(STAGES), help="a comma list of " + ", ".join(STAGES))
    ap.add_argument("--ref", default="llama31_8b_prefill128", help="the reference plan")
    ap.add_argument("--configs", default=None, help="default configs/model/approximation/<alias>_n32_prefill/configs.json")
    ap.add_argument("--name", default=None, help="the plan's name (default <alias>_prefill128)")
    ap.add_argument("--texts", nargs="+", default=None, metavar="TOKENS.npy", help="ranges, capture: the recorded texts")
    ap.add_argument("--pool", default=None, metavar="POOL.npy", help="ranges: token windows (pool.py's output)")
    ap.add_argument("--tokens", type=int, default=127, help="prompt positions after the BOS")
    ap.add_argument("--jobs", type=int, default=2, help="captures at a time")
    ap.add_argument("--threads", type=int, default=12, help="OMP threads per capture")
    a = ap.parse_args(argv)
    stages = a.stage.split(",")
    if set(stages) - set(STAGES):
        ap.error(f"--stage {a.stage}: a comma list of {', '.join(STAGES)}")
    if {"ranges", "capture"} & set(stages) and not a.texts or "ranges" in stages and not a.pool:
        ap.error("ranges needs --texts and --pool, capture needs --texts")

    from perseus._paths import resolve
    from . import hf
    from . import weights as W
    hf.select(a.model)
    dims = W.llama_dims(hf.config())
    layers = int(hf.config()["num_hidden_layers"])
    name = a.name or f"{a.model}_prefill128"
    configs = a.configs or f"configs/model/approximation/{a.model}_n32_prefill/configs.json"
    ref = wp.read_cmd(wp.REPO / "bootstrap_placements" / a.ref / "PLAN_CMD.txt")
    if wp.route_of(ref["runtime"]) != dims.tH:
        sys.exit(f"[prefill plan] {a.ref} is cut for heads of {wp.route_of(ref['runtime'])} slots, {a.model} has {dims.tH}")
    recipe, runtime = adapt(ref, layers, name)
    graphs, plan = wp.REPO / "graphs", wp.REPO / "bootstrap_placements" / name
    logs = wp.REPO / "logs" / "plans"
    for d in (graphs, plan, logs):
        d.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("PYTHON", sys.executable)
    ranges = graphs / f"{name}_ranges.npz"

    def switches():
        return dict(kv.split("=", 1) for kv in runtime.split()) | shift_switches(np.load(ranges)["mx"])

    def twin(text, log, env, *args):
        sw = switches() if ranges.exists() else dict(kv.split("=", 1) for kv in runtime.split())
        wp.run([py, "-m", "perseus.examples.llama.run_prefill", "--model", a.model, "--fake", "--configs", configs, "--tokens",
                str(a.tokens), "--window", os.path.abspath(text), *args, *(x for k, v in sw.items() for x in ("--set", f"{k}={v}"))],
               logs / log, {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(a.threads), **sw, **env})

    if "ranges" in stages:
        cal = graphs / f"{name}_calib_t0.json"
        for f in (cal, ranges):
            f.unlink(missing_ok=True)
        twin(a.texts[0], f"{name}_calib.log", {"PF_PCMM_CALIB": str(cal)})
        with open(resolve(configs)) as f:
            sm = json.load(f)["softmax"]
        texts = [np.load(a.texts[0])[:a.tokens + 1], *np.load(a.pool, allow_pickle=True)]
        mx = pool_ranges(hf.load_model("float32"), dims.d_head, texts,
                         [bool(sm[f"layers.{b}.attn"].get("ref_keys")) for b in range(layers)], lambda s: print(s, flush=True))
        np.savez(ranges, mx=mx, parts=PARTS)
        with open(cal) as f:
            new = scale_calib(json.load(f), mx)
        with open(plan / "pcmm_calib.json", "w") as f:
            json.dump(new, f, indent=1, sort_keys=True)
        print(f"[prefill plan] {len(new)} linears; attention products up to " + ", ".join(
            f"{p} {mx[..., PARTS.index(p)].max():.2f}" for p in ("qk", "pv")) + f" -> {shift_switches(mx) or 'default bounds'}", flush=True)

    if "capture" in stages:
        def capture(i):
            shutil.rmtree(graphs / f"{name}_t{i}", ignore_errors=True)         # a capture keeps the blocks it finds
            twin(a.texts[i], f"{name}_t{i}.log", {"PF_PCMM_CALIB_IN": str(plan / "pcmm_calib.json"),
                                                  "PF_PCMM_STAMPS_OUT": str(graphs / f"{name}_t{i}_stamps.json")},
                 "--fake-kl", "--capture", str(graphs / f"{name}_t{i}"))
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(capture, range(len(a.texts))))
        stamps = {(graphs / f"{name}_t{i}_stamps.json").read_text() for i in range(len(a.texts))}
        if len(stamps) != 1:
            sys.exit("[prefill plan] the texts' recordings differ in their linears' stamps")
        (plan / "pcmm_stamps.json").write_text(stamps.pop())

    if "merge" in stages:
        n = len(a.texts) if a.texts else sum(1 for i in range(99) if (graphs / f"{name}_t{i}" / "block_0").exists())
        shutil.rmtree(graphs / name, ignore_errors=True)
        wp.run([py, str(wp.REPO / "scripts" / "utils" / "merge_mags.py"), str(graphs / f"{name}_t0"), str(graphs / name),
                *(str(graphs / f"{name}_t{i}") for i in range(1, n))], logs / f"{name}_merge.log")

    env = {"PYTHON": py, "PERSEUS_DECODER": a.model}
    if "plan" in stages:
        r = dict(kv.split("=", 1) for kv in recipe.split())
        own = {k: r.pop(k) for k in APPENDED if k in r}              # make_plan.sh adds these to its line from the environment
        wp.run(["bash", str(wp.REPO / "python" / "perseus" / "examples" / "llama" / "make_plan.sh"), f"graphs/{name}", name, "prefill"],
               logs / f"{name}.log", {**env, **own, "PREFILL_RECIPE": " ".join(f"{k}={v}" for k, v in r.items()), "PREFILL_CONFIGS": configs,
                                      "PREFILL_RUNTIME": " ".join(f"{k}={v}" for k, v in switches().items())})
    if "drops" in stages:
        wp.run(["bash", str(wp.REPO / "scripts" / "utils" / "rd_drops.sh"), name], logs / f"{name}_drops.log", env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
