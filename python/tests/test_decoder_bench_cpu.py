"""The tool-calling benchmark of the instruct checkpoints (perseus/examples/llama/bench.py) and the final norm's wider
band (tune.py, step lnf) on the CPU:

- both checkpoints' native call formats parse to the calls BFCL's checker takes, anything else does not;
- `run` on a tiny model: stage A is the model's own greedy answer, stage B the mirror's, whether the answers agree or
  the mirror leaves A's answer half way; an interrupted run resumes;
- `report` counts what `run` wrote;
- the standard benchmarks through lm-eval (lmeval.py): each request once through both models.
"""
import contextlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from perseus.examples.llama import bench, hf, lmeval, ref             # noqa: E402
from test_decoder_mirror_cpu import tiny                              # noqa: E402,F401

FN = [{"name": "geo.area", "description": "d", "parameters": {"type": "dict", "required": ["base"], "properties": {
    "base": {"type": "integer"}, "unit": {"type": "string", "enum": ["m", "cm"]}, "tags": {"type": "array", "items": {"type": "string"}},
    "opt": {"type": "dict", "properties": {"x": {"type": "float"}}}}}}]


@pytest.mark.parametrize("text,calls", [
    ('{"name": "geo.area", "parameters": {"base": 3}}<|eot_id|>', [{"geo.area": {"base": 3}}]),
    ('<|python_tag|>{"name": "f", "parameters": {"a": 1}}; {"name": "g", "parameters": {}}<|eom_id|>', [{"f": {"a": 1}}, {"g": {}}]),
    ('[{"name": "f", "parameters": {"a": 1}}, {"name": "f", "parameters": {"a": 2}}]', [{"f": {"a": 1}}, {"f": {"a": 2}}]),
    ("{'name': 'f', 'parameters': {'a': None}}", [{"f": {"a": None}}]),
    ('[TOOL_CALLS]geo.area[ARGS]{"base": 3}[TOOL_CALLS]f[ARGS]{"s": "a; b"}</s>', [{"geo.area": {"base": 3}}, {"f": {"s": "a; b"}}])])
def test_calls_parse(text, calls):
    assert bench.parse_calls(text) == calls


@pytest.mark.parametrize("text", ["", "The area is 15.<|eot_id|>", '{"name": "f", "parameters": "x"}', '{"name": "f", "parameters": {"a": 1}',
                                  '{"area": 3}', "[TOOL_CALLS]f{}</s>", '[TOOL_CALLS]f[ARGS]{"a": </s>', "[]"])
def test_other_text_is_no_call(text):
    with pytest.raises(ValueError):
        bench.parse_calls(text)


@pytest.mark.parametrize("args,ok", [
    ({"base": 3}, True), ({"base": 3, "unit": "cm", "tags": ["a"], "opt": {"x": 1}}, True), ({"base": "3"}, False), ({"base": True}, False),
    ({}, False), ({"base": 3, "unit": "km"}, False), ({"base": 3, "tags": [1]}, False), ({"base": 3, "more": 1}, False),
    ({"base": 3, "opt": {"x": "1"}}, False)])
def test_calls_against_the_schema(args, ok):
    assert bench.call_valid([{"geo.area": args}], FN) is ok
    assert not bench.call_valid([{"geo.length": args}], FN)


def test_tasks_of_a_category(tmp_path):
    (tmp_path / "possible_answer").mkdir()
    q = {"id": "parallel_0", "question": [[{"role": "user", "content": "q"}]], "function": FN}
    (tmp_path / "BFCL_v4_parallel.json").write_text(json.dumps(q) + "\n")
    (tmp_path / "possible_answer" / "BFCL_v4_parallel.json").write_text(json.dumps({"id": "parallel_0", "ground_truth": [1]}) + "\n")
    (tmp_path / "BFCL_v4_irrelevance.json").write_text(json.dumps({**q, "id": "irrelevance_0"}) + "\n")
    r = bench.bfcl_tasks(str(tmp_path), "parallel")[0]
    assert r["answer"] == [1] and bench.bfcl_tasks(str(tmp_path), "irrelevance")[0]["answer"] is None
    p = bench.tool(r["functions"][0])["function"]["parameters"]
    assert p["type"] == "object" and p["properties"]["opt"] == {"type": "object", "properties": {"x": {"type": "number"}}}
    assert r["functions"][0]["parameters"]["type"] == "dict"          # BFCL's checker reads its own types


class _Tok:
    eos_token_id, pad_token_id = 2, 11

    @staticmethod
    def decode(ids):
        return " ".join(map(str, ids))


def _greedy(m, prompt, n):
    ids = torch.as_tensor([prompt])
    out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, pad_token_id=11, eos_token_id=2)
    out = out[0, len(prompt):].tolist()
    return out[:out.index(2) + 1] if 2 in out else out


def test_run_and_report(tiny, tmp_path, monkeypatch, capsys):          # noqa: F811
    path, m, cfgs, toks = tiny
    monkeypatch.setenv("PERSEUS_DEVICE", "cpu")
    monkeypatch.setattr(hf, "NAME", str(path))
    monkeypatch.setattr(hf, "tokenizer", _Tok)
    cats = ("parallel", "irrelevance")
    tasks = [{"id": f"t{i}", "category": cats[i % 2], "functions": FN, "answer": i, "prompt": toks[i, :n].tolist()}
             for i, n in enumerate((9, 14, 6, 11, 14))]
    f_tasks, f_a, f_ab, f_c = (str(tmp_path / n) for n in ("tasks.jsonl", "a.jsonl", "ab.jsonl", "c.jsonl"))
    Path(f_tasks).write_text("".join(json.dumps(t) + "\n" for t in tasks))
    base = ["run", "--tasks", f_tasks, "--batch", "3", "--max-new", "7"]

    bench.main([*base, "--out", f_a, "--shard", "0/2"])
    bench.main([*base, "--out", f_a])                                  # the rest: the first shard's answers stand
    A = {r["id"]: r for r in map(json.loads, open(f_a))}
    assert len(open(f_a).readlines()) == 5 and "b" not in A["t0"]
    want = {t["id"]: _greedy(m, t["prompt"], 7) for t in tasks}
    assert {i: r["a"] for i, r in A.items()} == want

    # t1's given answer leaves the model's own at token 3: the mirror leaves it there too and goes on by itself
    A["t1"]["a"][3] = 12 if want["t1"][3] != 12 else 13
    Path(f_c).write_text("".join(json.dumps(r) + "\n" for r in A.values()))
    bench.main([*base, "--out", f_ab, "--configs", str(path / "configs.json"), "--answers", f_c])
    B = {r["id"]: r for r in map(json.loads, open(f_ab))}
    with ref.mirrored(m, cfgs):
        own = {t["id"]: _greedy(m, t["prompt"], 7) for t in tasks}
    assert {i: r["b"] for i, r in B.items()} == own
    for i, r in B.items():
        assert len(r["kl"]) == len(r["same"]) == len(r["self"]) == len(r["a"]) and r["finite"]
        if i != "t1":
            assert all(r["self"]) and max(r["kl"]) < 1e-3 and all(r["same"]) == (r["a"] == r["b"])
    assert B["t1"]["same"][:4] == [1, 1, 1, 0] == B["t1"]["self"][:4]

    monkeypatch.setattr(bench, "ast_checker", lambda site=None: lambda task, calls: calls == [{"f": {}}])
    text = {"t0": ('{"name": "f", "parameters": {}}', "no call"), "t1": ("no call", "no call"), "t2": ("x", '[TOOL_CALLS]f[ARGS]{}</s>'),
            "t3": ('{"name": "geo.area", "parameters": {"base": 1}}', "no call"), "t4": ("x", "x")}
    with open(f_ab, "w") as f:
        for i, r in B.items():
            r["a_text"], r["b_text"] = text[i]
            f.write(json.dumps(r) + "\n")
    out = bench.report(types.SimpleNamespace(bfcl=None, tasks=f_tasks, runs=[f_ab], out=None))
    capsys.readouterr()
    assert (out["accuracy_a"], out["accuracy_b"], out["answer_flips"]) == (2 / 5, 3 / 5, 3)
    assert out["per_category"]["irrelevance"] == {"n": 2, "a": 1, "b": 2, "flips": 1, "call": [1, 0], "valid": [1, 0]}
    n = sum(len(r["a"]) for r in B.values())
    assert out["answer_tokens"] == n and out["collapsed_pct"] in (0.0, 20.0)          # t1's forced token may weigh > 1 nat
    assert out["deviating_tokens_pct"] == pytest.approx(100 * sum(1 - s for r in B.values() for s in r["same"]) / n)


def test_final_norm_band():
    from perseus.examples.llama import tune
    from perseus.impl.ops import NumpyOps
    from perseus.impl.poly import eval_chebyshev, inv_sqrt_newton_d2
    cfg = json.load(open(ROOT / "perseus/configs/model/approximation/llama31_8b_n32_ctx512_silus/configs.json"))
    old = json.loads(json.dumps(cfg["norm"]))
    tune.tune_final_norm(cfg, 8.0, log=lambda *_: None)
    for name, j in cfg["norm"].items():
        if name.startswith("layers."):
            assert j == old[name]
            continue
        assert j["cheb_lo"] == old[name]["cheb_lo"] and j["cheb_hi"] == pytest.approx(8 * j["data_hi"])
        z = np.geomspace(j["cheb_lo"], j["cheb_hi"], 999)
        s, ops = j["inv_out_scale"], NumpyOps()
        y = inv_sqrt_newton_d2(ops, z, eval_chebyshev(ops, z, j["cheb_coeffs"], j["cheb_lo"], j["cheb_hi"]), j["cheb_nr_iters"], 1 / s ** 2)
        np.testing.assert_allclose(y * np.sqrt(z) / s, 1, atol=2e-5)


@pytest.mark.parametrize("text, want", [
    ("[f(a=1, b='x')]<|eot_id|>", [{"f": {"a": 1, "b": "x"}}]),
    ("[math.gcd(num1=40, num2=-50), g(x=[1.5, True, None])]<|eot_id|>", [{"math.gcd": {"num1": 40, "num2": -50}}, {"g": {"x": [1.5, True, None]}}]),
    ("f(a={'k': (1, 2)}, b=name)", [{"f": {"a": {"k": (1, 2)}, "b": "name"}}]),                # BFCL adds the brackets
    ("```\n[f(a=g(b=2), c=2 + 3)]\n```", [{"f": {"a": {"g": {"b": 2}}, "c": "2 + 3"}}]),
    ("[f()]", [{"f": {}}]),
])
def test_calls_written_in_python(text, want):
    assert bench.parse_calls(text) == want


@pytest.mark.parametrize("text", ["[]<|eot_id|>", "None of the functions can be used.", "[f(a=1), 3]", "[f(**x)]", "f(a=1) and g(b=2)", "None", ""])
def test_no_call_in_python_format(text):
    with pytest.raises(ValueError):
        bench.parse_calls(text)


def _lm_requests(toks):
    ctx = [toks[i, :n].tolist() for i, n in enumerate((9, 14, 6, 11))]
    return ctx, [(ctx[0], [c]) for c in (20, 21, 22, 23)] + [(ctx[1], [30, 31, 32]), (ctx[1], [30, 33]), (ctx[1], [30, 34])]


def test_lm_requests(tiny):                                             # noqa: F811
    """lm-eval's two request types: both stages' log-likelihoods and greedy answers are the two models' own."""
    _, m, cfgs, toks = tiny
    st = lmeval.Stages(m, cfgs, {2}, 0, batch=3, area=900, log=lambda *a, **k: None)
    ctx, reqs = _lm_requests(toks)
    got = st.choices(reqs)
    ans = st.answers([(c, 7) for c in ctx] + [(ctx[0], 3)])
    for stage in (0, 1):
        with ref.mirrored(m, cfgs, dtype="float32") if stage else contextlib.nullcontext():
            for (c, x), r in zip(reqs, got):
                with torch.no_grad():
                    lp = m(torch.as_tensor([c + x])).logits[0, len(c) - 1:-1].float().log_softmax(-1)
                assert abs(r[stage][0] - float(lp.gather(-1, torch.as_tensor(x)[:, None]).sum())) < 1e-3
                assert r[stage][1] == (lp.argmax(-1).tolist() == x)
            assert [r[stage] for r in ans] == [_greedy(m, c, 7) for c in ctx] + [_greedy(m, ctx[0], 3)]
    s = st.summary()
    assert s["requests"] == 3 + 5 and s["tokens"] == 1 + 3 + 2 + sum(len(a) for a, _ in ans)      # rows shared up to the last token
    assert s["context"]["within_512_pct"] == 100.0 and s["collapsed"] == 0 and s["kl_max"] < 1e-2
    n = len(st.kl)
    assert st.choices(reqs) == got and st.answers([(ctx[0], 3)]) == ans[-1:] and len(st.kl) == n          # each once


def test_lm_harness(tiny):                                              # noqa: F811
    """The lm-eval model over the stages: one BOS, the answers' text cut at the task's stop strings, .stage picks the model."""
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    _, m, _cfgs, toks = tiny
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, **{f"w{i}": i for i in range(3, 96)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="w3"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", pad_token="<pad>")
    st = types.SimpleNamespace(model=m, choices=lambda r: [((-1.0, True), (-2.0, False)) for _ in r],
                               answers=lambda r: [([20, 21, 22, 2], [20, 23, 2]) for _ in r])
    lm = lmeval.harness(st, tok)
    text = "<s> " + " ".join(f"w{i}" for i in toks[0, 1:6])
    assert lm.ids(text) == toks[0, :6].tolist()
    with pytest.raises(ValueError, match="one BOS"):
        lm.ids("<s> " + text)
    req = [types.SimpleNamespace(args=(text, {"until": ["w22", "zz"], "max_gen_toks": 7}))]
    pair = [(("", ""), [1, 20], [21])]
    assert lm.generate_until(req)[0].split() == ["w20", "w21"] and lm._loglikelihood_tokens(pair) == [(-1.0, True)]
    lm.stage = 1
    assert lm.generate_until(req)[0].split() == ["w20", "w23"] and lm._loglikelihood_tokens(pair) == [(-2.0, False)]


def test_lm_compare():
    """Scores of both stages side by side, with the documents only one of them gets right (per filter)."""
    def res(acc, strict):
        rows = [{"doc_id": i, "filter": "none", "metrics": ["acc"], "acc": v} for i, v in enumerate(acc)]
        gsm = [{"doc_id": i, "filter": "strict", "metrics": ["exact_match"], "exact_match": v} for i, v in enumerate(strict)]
        return {"samples": {"q": rows, "g": gsm}, "results": {"q": {"alias": "q", "acc,none": sum(acc) / len(acc), "acc_stderr,none": "N/A"},
                                                              "g": {"exact_match,strict": sum(strict) / len(strict)}}}
    out = lmeval.compare(res([1, 0, 1, 1], [0, 1]), res([1, 1, 0, 1], [0, 1]))
    assert out["q"] == {"a": {"acc,none": 0.75}, "b": {"acc,none": 0.75}, "documents": {"acc": {"n": 4, "only_a": [2], "only_b": [1]}}}
    assert out["g"]["documents"] == {"exact_match,strict": {"n": 2, "only_a": [], "only_b": []}}
