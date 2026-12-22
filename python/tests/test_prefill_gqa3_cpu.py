"""The blocked prefill attention under GQA 3 (Llama-3.2-3B: 24 query heads of 128 in 32 head slots, 8 KV heads, so 6
query blocks) on the plaintext mirror: the last position alone (blocked.attention_last, whose 6 head-group classes are
padded to 8) and the CCMM path (ccmm_attn.attention_ccmm, ccmm_paged.attention_paged: Q blocks 0..5 of the SinC layout)
against the per-block attention (a centred softmax: against each other), next to the shipped GQA 4."""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perseus._paths import PKG  # noqa: E402
from perseus.impl import blocked as BL  # noqa: E402
from perseus.impl import ccmm as cm  # noqa: E402
from perseus.impl import config, layout, prefill  # noqa: E402
from perseus.impl import sinc as sc  # noqa: E402
from perseus.impl.attention import Rope  # noqa: E402
from perseus.impl.ops import NumpyOps  # noqa: E402
from perseus.impl.rt import Rt  # noqa: E402

T = 127
SM = {"plain": ("gpt2_base_n32_pf", 4), "centred": ("llama31_8b_n32_cheb1e-5_kc256s", 5)}


class _Inf:
    def step(self, label):
        return contextlib.nullcontext()


class _Ops(NumpyOps):
    sm_gs_first = True
    sm_cheb_gs = True
    cheb_bsgs = True
    inf = _Inf()

    def tag_reduce(self, a, stride):
        return a


class _Engine:
    """The CCMM engine on plain slot vectors: its exact products, no levels."""
    w = cm.w_theory()

    def prepare(self, dim):
        pass

    def prep_b(self, xb, **kw):
        return list(xb)

    def apply(self, xa, xb, b_transposed=False, out_scale=1.0, merge=False, **kw):
        y = out_scale * cm.exact(xa, xb, b_transposed)
        return list(cm._group(y, self.w, cm._mn(merge)) if cm._mn(merge) > 1 else y)


def _geometry(heads):
    d = layout.Dims(1 << 15, 4096, 128 * heads, 32, heads, 8192, 8192)
    return d, BL.Blocks(d, 512, G=heads // 8)


def _inputs(d, B, ch, seed, qs=1.2):
    rng = np.random.default_rng(seed)
    gd = B.group_dims(0)

    def enc(scale, width):
        r = np.zeros((ch.T, d.hid))
        r[:, :width] = scale * rng.standard_normal((ch.T, width))
        return [[0.5 * x for x in row[:width // B.nch]] for row in BL.blocked_slots(r, ch, B)]
    Q, K, V = enc(qs, B.Ka * B.nch), enc(1.2, B.Kkv * B.nch), enc(1.0, B.Kkv * B.nch)

    def pre_vec(scale):
        v = scale * rng.standard_normal((gd.d_head, gd.H))
        return np.repeat(v.reshape(-1), gd.t).astype(complex)
    return Q, K, V, [(pre_vec(1.2), pre_vec(1.0)) for _ in range(B.Kkv)]


def _softmax(kind):
    name, layer = SM[kind]
    if name.startswith("llama"):
        from perseus.examples.llama.config import load_configs
    else:
        load_configs = config.load_configs
    return load_configs(str(PKG / f"configs/model/approximation/{name}/configs.json")).block(layer)[2]


def _rope(d_head):
    return Rope(1.0 / 500000.0 ** (np.arange(0, d_head, 2) / d_head))


def _run(monkeypatch, path, heads, kind):
    """One attention path on `heads` query heads: its Ka output blocks (Re / Im = chunk 0 / 1)."""
    from perseus.impl import ccmm_attn, ccmm_paged
    d, B = _geometry(heads)
    assert (B.Ka, B.Kkv) == (heads // 4, 2)
    ch = prefill.Chunks(T, B.t, base=1)
    Q, K, V, pre = _inputs(d, B, ch, 100 + heads)
    sm, rope, rt = _softmax(kind), _rope(B.group_dims(0).d_head), Rt(_Ops(), d)
    kw = dict(rope=rope, prefixes=pre)
    if path == "blocked":
        return BL.attention_blocked(rt, Q, K, V, sm, ch, B, **kw)[0]
    if path == "last":
        return BL.attention_last(rt, Q, K, V, sm, ch, B, T - 1, **kw)[0]
    monkeypatch.setattr(cm, "engine", lambda rt: _Engine())
    monkeypatch.setattr(cm, "MERGE", True)
    monkeypatch.setattr(cm, "MERGE_N", 2)
    for m in (ccmm_attn, ccmm_paged):
        monkeypatch.setattr(m, "UNPACK_FOLD", True)
    monkeypatch.setattr(sc, "A2", True)
    monkeypatch.setattr(sc, "BI_HOIST", True)
    if path == "paged":
        return ccmm_paged.attention_paged(rt, Q, K, V, sm, ch, B, 0, [], kv=[{} for _ in range(B.Kkv)], **kw)[0]
    return ccmm_attn.attention_ccmm(rt, Q, K, V, sm, ch, B, **kw)[0]


LANE = np.arange(1 << 15) % 64


@pytest.mark.parametrize("path", ["last", "ccmm", "paged"])
@pytest.mark.parametrize("heads", [24, 32])
def test_matches_blocked(monkeypatch, heads, path):
    ref, got = (_run(monkeypatch, p, heads, "plain") for p in ("blocked", path))
    assert len(ref) == len(got) == heads // 4
    for r, g in zip(ref, got):
        if path == "last":                                               # position 126: chunk 1, lane 62
            assert np.abs(np.real(g) - np.imag(r))[LANE == T - 65].max() < 1e-10
        else:
            assert np.abs(np.real(g) - np.real(r)).max() < 1e-9          # positions 0..63
            assert np.abs(np.imag(g) - np.imag(r))[LANE < T - 64].max() < 1e-9


@pytest.mark.parametrize("path", ["ccmm", "paged"])
@pytest.mark.parametrize("heads", [24, 32])
def test_centred_softmax(monkeypatch, heads, path):
    """The softmax centred on the public BOS key runs on the CCMM and the last-position paths alone: against each
    other at the last position."""
    last, got = (_run(monkeypatch, p, heads, "centred") for p in ("last", path))
    assert max(np.abs(g).max() for g in got) > 0.1
    for a, g in zip(last, got):
        assert np.abs(np.imag(g) - np.real(a))[LANE == T - 65].max() < 1e-9


def test_guards():
    from perseus.impl import ccmm_attn
    d, B = _geometry(24)
    ch = prefill.Chunks(T, B.t, base=1)
    Q, K, V, pre = _inputs(d, B, ch, 0)
    with pytest.raises(ValueError, match="attention_ccmm"):
        ccmm_attn.attention_ccmm(Rt(_Ops(), d), [Q[0][:4]], K, V, _softmax("plain"), ch, B, prefixes=pre)
