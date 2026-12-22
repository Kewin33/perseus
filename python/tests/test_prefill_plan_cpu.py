"""prefill_plan (perseus/examples/llama/prefill_plan.py): the switches it restates for another depth, the ranges over a pool of
texts on a tiny checkpoint, and the commands its stages issue (none is run)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perseus.examples.llama import hf, prefill_plan as pp, window_plans as wp         # noqa: E402

REF = wp.read_cmd(wp.REPO / "bootstrap_placements" / "llama31_8b_prefill128" / "PLAN_CMD.txt")
CONFIG = {"model_type": "llama", "hidden_size": 3072, "intermediate_size": 8192, "num_attention_heads": 24, "num_key_value_heads": 8,
          "head_dim": 128, "num_hidden_layers": 28, "vocab_size": 128256}


def test_adapt_names_this_models_blocks():
    recipe, runtime = pp.adapt(REF, 28, "m_prefill128")
    r, t = (dict(kv.split("=", 1) for kv in x.split()) for x in (recipe, runtime))
    ref_r, ref_t = (dict(kv.split("=", 1) for kv in REF[k].split()) for k in ("recipe", "runtime"))
    assert set(ref_r) - set(r) == {"PLAN_SPARSE_SLOTS"} and set(ref_t) - set(t) <= {"PF_PCMM_RAISE_OUT"}
    assert {k for k in r if r[k] != ref_r[k]} == {"PLAN_MAG_SAFETY_STEPS", "PLAN_PCMM_STAMPS"}
    assert {k for k in t if t[k] != ref_t[k]} <= {"PF_PCMM_RAISE", "PF_PCMM_RAISE_HI"}
    steps = r["PLAN_MAG_SAFETY_STEPS"].split(",")
    assert steps[0] == "blk27.attn:8" and steps[1:] == [f"blk{b}.attn.softmax:4" for b in range(27)]
    assert not any(c in t[k] for k in ("PF_PCMM_RAISE", "PF_PCMM_RAISE_HI") for c in "-")      # no block ranges left


def test_calibration_takes_the_pools_largest():
    mx = np.ones((3, 2, len(pp.PARTS)))
    mx[1, 0, pp.PARTS.index("k")] = 4.0                         # a K wider than the recorded text's Q / K / V
    mx[2, 1, pp.PARTS.index("down")] = 0.5                      # a narrower one changes nothing
    new = pp.scale_calib({"b0.qkv": 2.0, "b0.out": 2.0, "b1.gate_up": 3.0, "b1.down": 5.0}, mx)
    assert new == {"b0.qkv": 8.0, "b0.out": 2.0, "b1.gate_up": 3.0, "b1.down": 5.0}


@pytest.mark.parametrize("qk,pv,want", [(22.7, 5.5, {}), (21.9, 6.7, {"PF_CCMM_SHIFT_PV": "4"}), (30.0, 1.0, {"PF_CCMM_SHIFT_QK": "6"})])
def test_product_bounds_keep_a_reserve(qk, pv, want):
    mx = np.zeros((1, 1, len(pp.PARTS)))
    mx[0, 0, pp.PARTS.index("qk")], mx[0, 0, pp.PARTS.index("pv")] = qk, pv
    assert pp.shift_switches(mx) == want
    from perseus.impl import ccmm_attn
    assert (ccmm_attn.SHIFT_QK, ccmm_attn.SHIFT_PV) == tuple(d for _p, d in pp.SHIFTS.values())


def test_ranges_match_the_model():
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, attn_implementation="eager")).eval()
    w = [np.r_[1, np.arange(2, 12)], np.r_[1, np.arange(30, 40)]]
    mx = pp.pool_ranges(m, 8, w, [False, True])
    assert mx.shape == (2, 2, len(pp.PARTS))
    with torch.no_grad():
        out = m(torch.as_tensor(np.stack(w)), output_hidden_states=True, output_attentions=True)
        for b, layer in enumerate(m.model.layers):
            x = layer.input_layernorm(out.hidden_states[b])
            for part, proj in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
                y = getattr(layer.self_attn, proj)(x)[:, 1:].abs().amax((1, 2)).numpy()
                np.testing.assert_allclose(mx[:, b, pp.PARTS.index(part)], y, rtol=1e-5)
            v = layer.self_attn.v_proj(x).view(2, 11, 2, 8).transpose(1, 2).repeat_interleave(2, 1)
            pv = (out.attentions[b] @ v)[:, :, 1:].abs().amax((1, 2, 3)).numpy()
            np.testing.assert_allclose(mx[:, b, pp.PARTS.index("pv")], pv, rtol=1e-4)
            # the scores: softmax((2 qk)) over the causal pairs is the model's attention, centred or not
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
            q = layer.self_attn.q_proj(x).view(2, 11, 4, 8).transpose(1, 2)
            k = layer.self_attn.k_proj(x).view(2, 11, 2, 8).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *m.model.rotary_emb(x, torch.arange(11)[None]))
            k = k.repeat_interleave(2, 1)
            s = q @ (k - k[:, :, :1] if b == 1 else k).transpose(2, 3) / (2 * 8 ** 0.5)
            np.testing.assert_allclose(mx[:, b, pp.PARTS.index("qk")], s[:, :, 1:].abs().amax((1, 2, 3)).numpy(), rtol=1e-4)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with the reference plan; `run` records its command and leaves what the later stages read."""
    d = tmp_path / "bootstrap_placements" / "llama31_8b_prefill128"
    d.mkdir(parents=True)
    (d / "PLAN_CMD.txt").write_text((wp.REPO / "bootstrap_placements" / d.name / "PLAN_CMD.txt").read_text())
    monkeypatch.setattr(wp, "REPO", tmp_path)
    monkeypatch.setattr(hf, "NAME", hf.NAME)
    monkeypatch.setattr(hf, "config", lambda: CONFIG)
    cmds = []

    def run(cmd, log, env=None):
        cmds.append((cmd, Path(log).name, env or {}))
        if "PF_PCMM_STAMPS_OUT" in (env or {}):
            Path(env["PF_PCMM_STAMPS_OUT"]).write_text(json.dumps({"b0.qkv": 3}))
    monkeypatch.setattr(wp, "run", run)
    for n in "ab":
        np.save(tmp_path / f"{n}.npy", np.arange(512))
    mx = np.ones((1, 28, len(pp.PARTS)))
    mx[0, 3, pp.PARTS.index("pv")] = 6.7
    (tmp_path / "graphs").mkdir()
    np.savez(tmp_path / "graphs" / "gemma2_2b_prefill128_ranges.npz", mx=mx, parts=pp.PARTS)
    return tmp_path, cmds


def test_stages_record_merge_and_plan(repo):
    d, cmds = repo
    n = "gemma2_2b_prefill128"
    pp.main(["--model", "gemma2_2b", "--stage", "capture,merge,plan,drops", "--jobs", "1", "--texts", str(d / "a.npy"), str(d / "b.npy")])
    assert [log for _, log, _ in cmds] == [f"{n}_t0.log", f"{n}_t1.log", f"{n}_merge.log", f"{n}.log", f"{n}_drops.log"]
    for i, (cmd, _log, env) in enumerate(cmds[:2]):
        assert cmd[cmd.index("--window") + 1] == str(d / f"{'ab'[i]}.npy") and cmd[cmd.index("--tokens") + 1] == "127"
        assert cmd[cmd.index("--capture") + 1] == str(d / "graphs" / f"{n}_t{i}") and "PF_CCMM_SHIFT_PV=4" in cmd
        assert env["PF_CCMM_SHIFT_PV"] == "4" and env["PF_PCMM_CALIB_IN"] == str(d / "bootstrap_placements" / n / "pcmm_calib.json")
    assert cmds[2][0][2:] == [str(d / "graphs" / f"{n}_t0"), str(d / "graphs" / n), str(d / "graphs" / f"{n}_t1")]
    env = cmds[3][2]
    assert cmds[3][0][2:] == [f"graphs/{n}", n, "prefill"] and env["PERSEUS_DECODER"] == "gemma2_2b"
    assert env["PREFILL_RUNTIME"].endswith(" PF_CCMM_SHIFT_PV=4") and env["PLAN_ENVELOPE_STRICT"] == "1"
    assert set(env["PREFILL_RECIPE"].split()) == set(pp.adapt(REF, 28, n)[0].split()) - {"PLAN_ENVELOPE_STRICT=1"}
    assert json.loads((d / "bootstrap_placements" / n / "pcmm_stamps.json").read_text()) == {"b0.qkv": 3}


def test_what_a_stage_needs_is_asked_for(repo):
    for args in (["--stage", "ranges"], ["--stage", "capture"], ["--stage", "all"]):
        with pytest.raises(SystemExit):
            pp.main(["--model", "gemma2_2b", *args])
    assert not repo[1]
