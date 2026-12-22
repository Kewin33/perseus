"""The plaintext mirror: the HF decoder (Llama, Ministral 3) with the port's approximations patched in (the RMSNorm
Chebyshev seed + Newton, the SiLU's THOR composite or Chebyshev series, the THOR softmax with its Goldschmidt or
SM_CHEB_GS reciprocals, centred on key 0 or not), evaluated on the same polynomials and schedules as the ciphertext
path. Position 0 (the BOS prefix, computed in plaintext by the port) and padding stay exact, so ``mirror - exact`` is
the approximation error the encrypted decode starts from. `mirrored` also covers batches with padding and the KV cache,
so `model.generate` and the benchmark harnesses run on the mirror as on the model.

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m perseus.examples.llama.ref \
        --configs configs/model/approximation/llama31_8b_n32/configs.json --tokens pool.npy
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import os

import numpy as np

from perseus.impl import smcheb
from perseus.impl.config import REF_SINK
from perseus.impl.ops import NumpyOps
from perseus.impl.poly import _cheb_trim, eval_polynomial_ps, goldschmidt_inv_ndf, inv_sqrt_newton_d2

from .arch import arch_of
from .config import LlamaConfigs, load_configs

_ops = NumpyOps()       # its arithmetic is plain operators: it runs on torch tensors as well
FAMILIES = ("llama", "ministral3")      # one block shape: two RMSNorms, SiLU, no soft-cap


def eval_chebyshev(x, coeffs, a, b, eps=None):
    """poly.eval_chebyshev on a torch tensor (its coefficient trim) by Clenshaw's recurrence: three tensors whatever the
    degree, where the runtime's schedule keeps every T_k (249 of them on a wide SiLU site)."""
    import torch
    c = _cheb_trim(coeffs, eps)
    y2 = (x * (4.0 / (b - a))).sub_(2.0 * (a + b) / (b - a))              # twice the argument on [-1, 1]
    p, q = torch.full_like(y2, c[-1] if len(c) > 1 else 0.0), torch.zeros_like(y2)
    for ck in c[-2:0:-1]:
        p, q = q.neg_().add_(ck).addcmul_(y2, p), p                       # b_k = c_k + 2y b_{k+1} - b_{k+2}
    return q.neg_().add_(c[0]).addcmul_(y2, p, value=0.5)


def rms_norm_ref(x, cfg, gamma):
    """rms_norm (perseus/impl/norm.py) on the rows of x: c x * inv(c^2 (mean x^2 + eps)), times
    the descaled gamma the next linear carries."""
    c = cfg.center_scale
    xs = c * x
    z = (xs * xs).mean(-1, keepdim=True) + cfg.epsilon * c * c
    init = eval_chebyshev(z, cfg.cheb_coeffs, cfg.cheb_lo, cfg.cheb_hi)
    inv = inv_sqrt_newton_d2(_ops, z, init, cfg.cheb_nr_iters, 1.0 / cfg.inv_out_scale ** 2)
    return xs * inv * (gamma * cfg.descale)


def silu_ref(x, cfg):
    """activation.gelu's THOR composite with the SiLU coefficients: x (p2(p1(x/xmax)) + 1/2); or its one Chebyshev
    series (method chebyshev, the gate's 1/xmax folded): xmax q(x/xmax)."""
    t = x / cfg.xmax
    if cfg.method == "chebyshev":
        return cfg.xmax * eval_chebyshev(t, cfg.cheb_coeffs, cfg.cheb_a, cfg.cheb_b, cfg.cheb_eps)
    if cfg.thor_p1_cheb:            # the Chebyshev basis the kernel evaluates when present
        p1 = eval_chebyshev(t, cfg.thor_p1_cheb, cfg.thor_p1_a, cfg.thor_p1_b)
        g = eval_chebyshev(p1, cfg.thor_p2_cheb, cfg.thor_p2_a, cfg.thor_p2_b)
    else:
        g = eval_polynomial_ps(_ops, eval_polynomial_ps(_ops, t, cfg.thor_p1), cfg.thor_p2)
    return x * (g + 0.5)


def cheb_gs(cfg) -> bool:
    """Whether the softmax's reciprocal rounds are SM_CHEB_GS's: $SM_CHEB_GS as in the runtime, by default whenever the
    config carries their counts (the shipped decode and prefill plans of such configs set it)."""
    env = os.environ.get("SM_CHEB_GS")
    return bool(cfg.recip_iters_cheb) if env is None else env not in ("", "0")


class RecipTable:
    """smcheb.rounds(cfg, kc) for kc = 1, 2, ... as one row per key count, read by each softmax row's own count."""

    def __init__(self, cfg):
        self.cfg, self.rows, self.tables = cfg, np.zeros((0, 0)), {}
        self.iters = [int(k) for k in cfg.recip_iters_cheb]

    def __call__(self, kc):
        """Per round (alpha, beta, scale, [kappa_0, ...], mu), each shaped like kc (a long tensor)."""
        import torch
        top = int(kc.max())
        if top > len(self.rows):
            new = []
            for k in range(len(self.rows) + 1, max(top, 2 * len(self.rows), 64) + 1):
                new.append([v for a, b, _i, s, (kap, mu) in smcheb.rounds(self.cfg, k) for v in (a, b, s, *kap, mu)])
            self.rows = np.concatenate([self.rows.reshape(len(self.rows), len(new[0])), np.asarray(new)])
            self.tables.clear()
        key = (kc.device, len(self.rows))
        if key not in self.tables:
            self.tables[key] = torch.as_tensor(self.rows, device=kc.device)
        cols = iter(self.tables[key][kc.squeeze(-1) - 1].unsqueeze(-2).unbind(-1))
        out = []
        for n in self.iters:
            a, b, s = (next(cols) for _ in range(3))
            out.append((a, b, s, [next(cols) for _ in range(n - 1)], next(cols)))
        return out


def _cheb_recip(tot, a, b, scale, kap, mu):
    """poly.goldschmidt_recip's Chebyshev-scaled recursion (its real-payload form) with per-row constants."""
    a, b = a * scale, b * scale * scale
    bd = b * tot
    r = mu * (a - bd)
    dn = tot * (bd - a)
    for j, k in enumerate(kap):
        f = dn + 2.0 * k
        r = r * f
        if j + 1 < len(kap):
            dn = dn * f
    return r


def softmax_ref(s, valid, cfg, table: RecipTable | None = None):
    """softmax_thor (perseus/impl/attention.py) over the last axis: s (..., T) scores, valid the keys each row attends
    to (the causal mask, less padding); kc (the cache count) is the row's number of valid entries. A config centred on
    key 0 (ref_keys) takes the row's first valid key's score off first."""
    import torch
    n = valid.sum(-1, keepdim=True)
    kc = n.clamp(min=1).to(s.dtype)
    if cfg.ref_keys:
        if any(r != REF_SINK for r in cfg.ref_keys):
            raise NotImplementedError("the decoder mirror centres on key 0 only")
        first = valid.to(torch.uint8).argmax(-1, keepdim=True)
        s = s - s.gather(-1, first.expand(s.shape[:-1] + (1,)))
    mean = (cfg.clip_hi + cfg.clip_lo) / 2.0
    sf = 2.0 ** (-cfg.log2delta1 - cfg.log2delta2)
    z = eval_chebyshev(s - mean, cfg.cheb_coeffs, cfg.cheb_a / sf, cfg.cheb_b / sf)
    for _ in range(cfg.log2delta1):
        z = z * z
    z = torch.where(valid, z / kc, torch.zeros_like(z))
    if cheb_gs(cfg):
        y = None
        for k, (a, b, scale, kap, mu) in enumerate((table or RecipTable(cfg))(n.clamp(min=1))):
            if k:
                z = (2.0 * y) ** 2
            consts = [c.to(s.dtype) for c in (a, b, scale, *kap, mu)]
            y = z * _cheb_recip(z.sum(-1, keepdim=True), *consts[:3], consts[3:-1], consts[-1])
        return y
    tot = z.sum(-1, keepdim=True)
    y = goldschmidt_inv_ndf(_ops, z, tot, cfg.init_alpha - cfg.init_beta * tot,
                            cfg.gs_iters_first or cfg.gs_iters_scaled)
    for i in range(cfg.log2delta2):
        y = 2.0 * y
        z = (y * y) * (0.5 * torch.sqrt(kc) * 0.25)
        kcl = kc.long().flatten().tolist()
        r = torch.tensor([cfg.kc_r(i, k) for k in kcl], dtype=s.dtype, device=s.device).view(kc.shape)
        tot = z.sum(-1, keepdim=True)
        F = cfg.refine_alpha[i] * torch.sqrt(r) - cfg.refine_beta[i] * r * tot
        y = goldschmidt_inv_ndf(_ops, z, tot, F, int(cfg.per_step_refine_iters[i]))
    return torch.where(valid, y, torch.zeros_like(y))


class PlainRows:
    """The rows of the running forward the port computes in plaintext, (batch, tokens) bool: the first real token of
    each sequence (the BOS) and padding. A pre-hook of the decoder stack reads them off its attention mask and cache."""

    def __init__(self):
        self.mask = None

    def hook(self, _module, args, kw):
        import torch
        x = kw.get("input_ids", args[0] if args else None)
        x = kw["inputs_embeds"] if x is None else x
        B, T = x.shape[:2]
        am = kw.get("attention_mask")
        if am is not None and am.dim() == 2:
            self.mask = am.long().cumsum(-1)[:, -T:].to(x.device) <= 1
            return
        cache = kw.get("cache", kw.get("past_key_values"))
        past = cache.get_seq_length() if cache is not None else 0
        self.mask = (torch.arange(past, past + T, device=x.device) == 0).expand(B, T)


def _count(stats, key, bad, live):
    """stats[key] += entries of `bad` in live rows, stats[key + "_n"] += entries looked at."""
    bad = bad & live
    stats[key] = stats.get(key, 0) + int(bad.sum())
    stats[key + "_n"] = stats.get(key + "_n", 0) + int(live.expand(bad.shape).sum())


@contextlib.contextmanager
def mirrored(model, cfgs: LlamaConfigs, norm=True, silu=True, softmax=True, stats=None, dtype="float64"):
    """Patch the approximations into `model` (the BOS and padding rows exact). `stats`: a dict counting the values
    outside each fit's range (norm_oob, silu_oob, softmax_oob, each with its _n; softmax_window: rows past a centred
    softmax's ref_window). `dtype`: the approximations' arithmetic (float32 is the fast one for benchmark runs)."""
    import torch
    from .hf import norm_module, norm_sites
    ar = arch_of(model.config.to_dict())
    if ar.family not in FAMILIES:
        raise NotImplementedError(f"the mirror covers {', '.join(FAMILIES)}, not {ar.family}")
    M = importlib.import_module(ar.hf_module)
    dt = getattr(torch, dtype)
    undo = []
    L = model.config.num_hidden_layers
    rows = PlainRows()
    h = model.model.register_forward_pre_hook(rows.hook, with_kwargs=True)
    undo.append(h.remove)

    def keep_plain(exact, approx):
        return torch.where(rows.mask[..., None], exact.to(approx.dtype), approx)

    if norm:
        for site in norm_sites(L, ar):
            mod, cfg = norm_module(model, site, ar), cfgs.norm[site]
            f0 = mod.forward

            def fwd(x, mod=mod, cfg=cfg, f0=f0):
                xd = x.to(dt)
                y = rms_norm_ref(xd, cfg, mod.weight.to(dt))
                if stats is not None:
                    z = cfg.center_scale ** 2 * ((xd ** 2).mean(-1) + cfg.epsilon)
                    _count(stats, "norm_oob", (z < cfg.cheb_lo) | (z > cfg.cheb_hi), ~rows.mask)
                return keep_plain(f0(x), y).to(x.dtype)
            mod.forward = fwd
            undo.append(lambda mod=mod: mod.__dict__.pop("forward"))
    if silu:
        for b, layer in enumerate(model.model.layers):
            mlp, cfg = layer.mlp, cfgs.act[b]

            def fwd(x, mlp=mlp, cfg=cfg):
                g = mlp.gate_proj(x).to(dt)
                if stats is not None:
                    _count(stats, "silu_oob", g.abs() > cfg.xmax, ~rows.mask[..., None])
                a = keep_plain(torch.nn.functional.silu(g), silu_ref(g, cfg)).to(x.dtype)
                return mlp.down_proj(a * mlp.up_proj(x))
            mlp.forward = fwd
            undo.append(lambda mlp=mlp: mlp.__dict__.pop("forward"))
    if softmax:
        orig = M.eager_attention_forward
        if model.config._attn_implementation != "eager":
            raise ValueError("the mirror patches the eager attention: load the model with attn_implementation='eager'")
        tables = [RecipTable(c) if cheb_gs(c) else None for c in cfgs.softmax]

        def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
            cfg = cfgs.softmax[module.layer_idx]
            k = M.repeat_kv(key, module.num_key_value_groups)
            v = M.repeat_kv(value, module.num_key_value_groups)
            s = torch.matmul(query.to(dt), k.to(dt).transpose(2, 3)) * scaling
            Q, K = s.shape[-2:]
            if attention_mask is None:
                valid = torch.ones(Q, K, dtype=torch.bool, device=s.device).tril(K - Q)[None, None]
            elif attention_mask.dtype == torch.bool:
                valid = attention_mask[..., :K]
            else:
                valid = attention_mask[..., :K] == 0
            live = ~rows.mask[:, None, :, None]
            if stats is not None:
                u = s
                if cfg.ref_keys:
                    first = valid.to(torch.uint8).argmax(-1, keepdim=True)
                    u = s - s.gather(-1, first.expand(s.shape[:-1] + (1,)))
                    _count(stats, "softmax_window", valid.sum(-1, keepdim=True) > cfg.ref_window, live)
                _count(stats, "softmax_oob", (u < cfg.clip_lo) | (u > cfg.clip_hi), live & valid)
            p = softmax_ref(s, valid, cfg, tables[module.layer_idx])
            exact = torch.softmax(s.masked_fill(~valid, torch.finfo(dt).min), -1)
            p = torch.where(live, p, exact)
            out = torch.matmul(p, v.to(dt)).to(query.dtype)
            return out.transpose(1, 2).contiguous(), p.to(query.dtype)
        M.eager_attention_forward = eager
        undo.append(lambda: setattr(M, "eager_attention_forward", orig))
    try:
        yield model
    finally:
        for u in reversed(undo):
            u()


def kl_rows(p_logits, q_logits):
    """KL(p || q) per row of two (T, V) logit arrays."""
    import torch
    lp = torch.log_softmax(p_logits.double(), -1)
    lq = torch.log_softmax(q_logits.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def nll_rows(logits, targets):
    """-log p(target) per row of a (T, V) logit array."""
    import torch
    return -torch.log_softmax(logits.double(), -1).gather(-1, targets[:, None])[:, 0]


def evaluate(model, cfgs, toks, dtype="float64", **which):
    """Per position >= 1 of every window: KL(exact || mirror) and top-1 agreement; the perplexity of both on the
    windows' next tokens."""
    import torch
    kls, hits, nll, stats = [], [], ([], []), {}
    with torch.no_grad():
        for s in toks:
            ids = torch.as_tensor(np.asarray(s, dtype=np.int64)[None]).to(model.device)
            ex = model(ids).logits[0, 1:]
            with mirrored(model, cfgs, stats=stats, dtype=dtype, **which):
                ap = model(ids).logits[0, 1:]
            kls.append(kl_rows(ex, ap).cpu().numpy())
            hits.append((ex.argmax(-1) == ap.argmax(-1)).cpu().numpy())
            for out, lg in zip(nll, (ex, ap)):
                out.append(nll_rows(lg[:-1], ids[0, 2:]).cpu().numpy())
    kls, hits = np.concatenate(kls), np.concatenate(hits)
    ppl = [float(np.exp(np.concatenate(x).mean())) for x in nll]
    return {"median_kl": float(np.median(kls)), "mean_kl": float(kls.mean()), "p99_kl": float(np.quantile(kls, 0.99)),
            "max_kl": float(kls.max()), "top1": float(hits.mean()), "ppl_exact": ppl[0], "ppl_mirror": ppl[1],
            "n": int(len(kls)), **stats}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="arch.MODELS alias, HF name or directory (default: hf.NAME)")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--first", type=int, default=40, help="evaluate windows [first, first+n)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"), help="the approximations' arithmetic")
    ap.add_argument("--ablate", action="store_true", help="also each approximation alone")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    from . import hf
    hf.select(a.model)
    cfgs = load_configs(a.configs)
    toks = np.load(a.tokens, allow_pickle=True)[a.first:a.first + a.n]
    model = hf.load_model()
    runs = {"all": {}}
    if a.ablate:
        runs.update(norm_only=dict(silu=False, softmax=False), silu_only=dict(norm=False, softmax=False),
                    softmax_only=dict(norm=False, silu=False))
    for k, w in runs.items():
        print(f"[mirror] {k:13s} {evaluate(model, cfgs, toks, dtype=a.dtype, **w)}", flush=True)


if __name__ == "__main__":
    main()
