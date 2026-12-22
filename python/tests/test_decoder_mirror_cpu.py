"""The decoder port's plaintext mirror (perseus/examples/llama/ref.py) on the CPU:

- its softmax is GPT-2's mirror (which the kernel tests pin to attention.softmax_thor) row by row, on the shipped Llama
  configs: centred on key 0 with SM_CHEB_GS counts, uncentred, and the plain Goldschmidt rounds;
- a tiny Llama with three query heads per KV head and a tiny Ministral-3 inside a multimodal checkpoint, calibrated by
  calibrate.main: the mirror follows the exact model, its BOS row is exact, and padding, batching and the KV cache leave
  every row what a plain forward gives.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from perseus.examples.gpt2 import ref as gref                         # noqa: E402
from perseus.impl import poly                                          # noqa: E402
from perseus.impl.ops import NumpyOps                                  # noqa: E402
from perseus.examples.llama import hf, ref                            # noqa: E402
from perseus.examples.llama.config import load_configs                # noqa: E402

CONFIGS = "configs/model/approximation/"
LLAMA32 = {"model_type": "llama", "hidden_size": 48, "intermediate_size": 128, "num_attention_heads": 6,
           "num_key_value_heads": 2, "head_dim": 8, "num_hidden_layers": 2, "vocab_size": 96, "rms_norm_eps": 1e-5,
           "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": True, "max_position_embeddings": 131072,
           "rope_parameters": {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0,
                               "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}
MINISTRAL3 = {"model_type": "ministral3", "hidden_size": 48, "intermediate_size": 144, "num_attention_heads": 8,
              "num_key_value_heads": 2, "head_dim": 8, "num_hidden_layers": 2, "vocab_size": 96, "rms_norm_eps": 1e-5,
              "tie_word_embeddings": True, "max_position_embeddings": 262144, "sliding_window": None,
              "rope_parameters": {"rope_type": "yarn", "type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
                                  "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                                  "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384}}


@pytest.mark.parametrize("deg", [0, 1, 2, 28, 249])
def test_chebyshev_series(deg):
    """The mirror's Clenshaw sum is the runtime's series, coefficient trim included."""
    rng = np.random.default_rng(deg)
    c = rng.normal(size=deg + 1) * 0.97 ** np.arange(deg + 1)
    if deg > 2:
        c[3::7] = 1e-12
    x = rng.uniform(-3.0, 5.0, 400)
    want = poly.eval_chebyshev(NumpyOps(), x, c, -3.0, 5.0, 1e-9)
    x64 = torch.as_tensor(x)
    assert np.allclose(ref.eval_chebyshev(x64, c, -3.0, 5.0, 1e-9).numpy(), want, rtol=0, atol=1e-11)
    assert np.array_equal(x64.numpy(), x)                                 # the argument is left alone
    assert np.allclose(ref.eval_chebyshev(x64.float(), c, -3.0, 5.0, 1e-9).numpy(), want, rtol=0, atol=1e-3)


@pytest.mark.parametrize("configs,layer,gs", [("llama31_8b_n32_ctx512_silus", 3, "1"), ("llama31_8b_n32_ctx512_silus", 17, "1"),
                                              ("llama31_8b_n32", 5, "0")])
def test_softmax_matches_gpt2_mirror(monkeypatch, configs, layer, gs):
    monkeypatch.setenv("SM_CHEB_GS", gs)
    cfg = load_configs(f"{CONFIGS}{configs}/configs.json").softmax[layer]
    rng = np.random.default_rng(layer)
    T = 70
    lo, hi = (cfg.clip_lo, cfg.clip_hi)
    s = rng.uniform(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), (2, T, T))
    if cfg.ref_keys:                     # the clip range is in u = s - s_0
        s[..., 0] = 0.0
    valid = np.tril(np.ones((T, T), bool))
    p = ref.softmax_ref(torch.as_tensor(s), torch.as_tensor(valid)[None], cfg).numpy()
    assert not p[:, ~valid].any()
    for q in (0, 1, 6, 63, 64, T - 1):
        want = gref.softmax_ref(s[:, q, :q + 1], cfg, q + 1, head=0)
        np.testing.assert_allclose(p[:, q, :q + 1], want, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(p[:, 1:], np.where(valid, gref.softmax_exact(np.where(valid, s, -1e9)), 0)[:, 1:], atol=4e-3)


def _model(c):
    cfg = transformers.AutoConfig.for_model(**c)
    cfg._attn_implementation = "eager"
    torch.manual_seed(3)
    m = transformers.AutoModelForCausalLM.from_config(cfg).float().eval()
    with torch.no_grad():                # weights large enough for scores and gates to leave the linear regime
        for n, p in m.named_parameters():
            p.mul_(1.0 if "norm" in n else 6.0)
    return m


def checkpoint(path, c):
    """The tiny model saved as the hub has it: Llama flat, Ministral-3 as the text model of a multimodal checkpoint."""
    from safetensors.torch import save_file
    m = _model(c)
    t = {k: v.contiguous().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    outer = c
    if c["model_type"] == "ministral3":
        t = {"language_model." + k: v for k, v in t.items()}
        t["vision_tower.ln_pre.weight"] = torch.zeros(4)
        outer = {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"], "text_config": c,
                 "vision_config": {"model_type": "pixtral"}}
        (path / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 11}))
    save_file(t, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(outer))
    return m


@pytest.fixture(scope="module", params=[LLAMA32, MINISTRAL3], ids=["llama32", "ministral3"])
def tiny(request, tmp_path_factory):
    """(checkpoint directory, HF model, calibrated configs) of a tiny model, calibrated through calibrate.main."""
    from perseus.examples.llama import calibrate
    path = tmp_path_factory.mktemp("tiny")
    m = checkpoint(path, request.param)
    rng = np.random.default_rng(0)
    toks = rng.integers(12, 96, (12, 40))            # past the special ids (the padding token embeds to 0)
    toks[:, 0] = 1
    np.save(path / "toks.npy", toks)
    name = hf.NAME
    try:
        calibrate.main(["--model", str(path), "--tokens", str(path / "toks.npy"), "--nseq", "12", "--T", "40", "--device",
                        "cpu", "--sm-kc-max", "64", "--out", str(path / "configs.json")])
    finally:
        hf.select(name)
    return path, m, load_configs(str(path / "configs.json")), toks


def _logits(m, ids, **kw):
    with torch.no_grad():
        return m(torch.as_tensor(ids), **kw).logits


def test_text_model_loads_whole(tiny, monkeypatch):
    """hf.load_model reads every weight of the checkpoint, a multimodal one's text model included."""
    path, m, _, toks = tiny
    monkeypatch.setenv("PERSEUS_DEVICE", "cpu")
    monkeypatch.setattr(hf, "NAME", str(path))
    got = hf.load_model()
    a, b = got.state_dict(), m.state_dict()
    assert a.keys() == b.keys()
    for k in b:
        assert torch.equal(a[k], b[k]), k
    assert got.lm_head.weight is got.model.embed_tokens.weight
    assert hf.config()["bos_token_id"] == 1 and hf.arch().tied


def test_mirror_follows_the_model(tiny):
    path, m, cfgs, toks = tiny
    ids = toks[:4]
    stats = {}
    ex = _logits(m, ids)
    with ref.mirrored(m, cfgs, stats=stats):
        ap = _logits(m, ids)
    np.testing.assert_allclose(ap[:, 0], ex[:, 0], atol=1e-5)               # the BOS row: exact but for float32 rounding
    assert not torch.equal(ex[:, 1:], ap[:, 1:])
    assert stats["norm_oob"] == stats["silu_oob"] == stats["softmax_oob"] == 0 < stats["softmax_oob_n"]
    kl = torch.stack([ref.kl_rows(ex[i, 1:], ap[i, 1:]) for i in range(len(ids))])
    assert float(kl.max()) < 1e-5
    assert torch.equal(ex, _logits(m, ids))                                 # nothing left patched
    r = ref.evaluate(m, cfgs, toks[4:6])
    assert r["max_kl"] < 1e-5 and abs(r["ppl_mirror"] / r["ppl_exact"] - 1) < 1e-3 and r["n"] == 78


def test_mirror_float32(tiny):
    path, m, cfgs, toks = tiny
    with ref.mirrored(m, cfgs):
        a = _logits(m, toks[:4])
    with ref.mirrored(m, cfgs, dtype="float32"):
        b = _logits(m, toks[:4])
    np.testing.assert_allclose(a, b, atol=2e-3 * float(a.abs().max()))


def test_mirror_padding_and_cache(tiny):
    """Left padding and the KV cache: every real row is the plain forward's."""
    path, m, cfgs, toks = tiny
    long, short = toks[0, :23], toks[1, :14]
    pad = len(long) - len(short)
    ids = np.stack([long, np.concatenate([np.full(pad, 11), short])])
    am = np.ones_like(ids)
    am[1, :pad] = 0
    pos = torch.as_tensor(np.maximum(am.cumsum(-1) - 1, 0))
    am = torch.as_tensor(am)
    with ref.mirrored(m, cfgs):
        want = [_logits(m, s[None])[0] for s in (long, short)]
        got = _logits(m, ids, attention_mask=am, position_ids=pos)
        np.testing.assert_allclose(got[0], want[0], atol=1e-4)
        np.testing.assert_allclose(got[1, pad:], want[1], atol=1e-4)
        # the same batch in two forwards on a cache: the prompt, then a token at a time
        cut = 17
        with torch.no_grad():
            out = m(torch.as_tensor(ids[:, :cut]), attention_mask=am[:, :cut], position_ids=pos[:, :cut], use_cache=True)
            step = [out.logits]
            for i in range(cut, ids.shape[1]):
                out = m(torch.as_tensor(ids[:, i:i + 1]), attention_mask=am[:, :i + 1], position_ids=pos[:, i:i + 1],
                        **{("cache" if "cache" in out else "past_key_values"): out[1]}, use_cache=True)
                step.append(out.logits)
        step = torch.cat(step, 1)
        np.testing.assert_allclose(step[0], want[0], atol=1e-4)
        np.testing.assert_allclose(step[1, pad:], want[1], atol=1e-4)


def test_mirror_generates(tiny):
    path, m, cfgs, toks = tiny
    ids = torch.as_tensor(toks[:1, :9])
    kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=11, eos_token_id=None)
    ex = m.generate(ids, attention_mask=torch.ones_like(ids), **kw)
    with ref.mirrored(m, cfgs):
        ap = m.generate(ids, attention_mask=torch.ones_like(ids), **kw)
    assert ex.shape == ap.shape == (1, 17)
    assert torch.equal(ex, ap)
