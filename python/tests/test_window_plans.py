"""window_plans (perseus/examples/llama/window_plans.py): the recordings of a decoder's window plans over several texts and
split over machines, without running any (the commands it would issue)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perseus.examples.llama import hf, window_plans as wp             # noqa: E402

CONFIG = {"model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216, "num_attention_heads": 8, "num_key_value_heads": 4,
          "head_dim": 256, "num_hidden_layers": 26, "vocab_size": 256000}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with the reference windows' PLAN_CMD.txt; `run` records its command instead of running it."""
    ref = wp.REPO / "bootstrap_placements" / "llama31_8b_decode_ctx512_w16" / "PLAN_CMD.txt"
    d = tmp_path / "bootstrap_placements" / ref.parent.name
    d.mkdir(parents=True)
    (d / "PLAN_CMD.txt").write_text(ref.read_text())
    monkeypatch.setattr(wp, "REPO", tmp_path)
    monkeypatch.setattr(hf, "NAME", hf.NAME)
    monkeypatch.setattr(hf, "config", lambda: CONFIG)
    cmds = []

    def run(cmd, log, env=None):
        cmds.append((cmd, Path(log).name))
        if "--capture" in cmd:
            Path(_arg(cmd, "--capture")).mkdir()

    monkeypatch.setattr(wp, "run", run)
    for n, name in ((512, "a"), (512, "b"), (300, "short")):
        np.save(tmp_path / f"{name}.npy", np.arange(n))
    return tmp_path, cmds


def _arg(cmd, key):
    return cmd[cmd.index(key) + 1]


def test_one_machine_share_of_two_texts(repo):
    d, cmds = repo
    wp.main(["--model", "gemma2_2b", "--stage", "capture", "--positions", "1,127", "--jobs", "1", "--texts", str(d / "a.npy"), str(d / "b.npy")])
    logs = [log for _, log in cmds]
    n = "gemma2_2b_decode_ctx512"
    assert logs == [f"{n}_p1.log", f"{n}_p1_mags.log", f"{n}_p127.log", f"{n}_p1_t1.log", f"{n}_p1_t1_mags.log", f"{n}_p127_t1.log"]
    for (cmd, log), text in zip(cmds, "000111"):
        assert _arg(cmd, "--window") == str(d / "graphs" / f"{n}_w{text}.npy")
        if not log.endswith("mags.log"):
            assert Path(_arg(cmd, "--capture")).name + ".log" == log and _arg(cmd, "--tokens") == ("127" if "p127" in log else "1")
            assert ("--structure-only" in cmd) == ("p127" not in log)
    assert np.array_equal(np.load(d / "graphs" / f"{n}_w1.npy"), np.load(d / "b.npy"))


def test_positions_and_texts_are_checked(repo):
    d, cmds = repo
    with pytest.raises(SystemExit, match="not window positions"):
        wp.main(["--model", "gemma2_2b", "--stage", "capture", "--positions", "2", "--texts", str(d / "a.npy")])
    with pytest.raises(SystemExit, match="300 tokens do not reach"):
        wp.main(["--model", "gemma2_2b", "--stage", "capture", "--texts", str(d / "a.npy"), str(d / "short.npy")])
    wp.main(["--model", "gemma2_2b", "--stage", "capture", "--windows", "16", "--positions", "15", "--texts", str(d / "short.npy")])
    assert [log for _, log in cmds] == ["gemma2_2b_decode_ctx512_p15.log"]


def test_missing_records_the_rest(repo):
    d, cmds = repo
    args = ["--model", "gemma2_2b", "--stage", "capture", "--jobs", "1", "--texts", str(d / "a.npy"), str(d / "b.npy")]
    n = "gemma2_2b_decode_ctx512"
    wp.main([*args, "--positions", "8"])
    (d / "graphs" / f"{n}_p15").mkdir()                        # a recording that stopped half way: no .done
    del cmds[:]
    wp.main([*args, "--positions", "8,15", "--missing"])
    assert [log for _, log in cmds] == [f"{n}_p15.log", f"{n}_p15_t1.log"]
    del cmds[:]
    wp.main([*args, "--positions", "8"])                       # without --missing a recording is made again
    assert [log for _, log in cmds] == [f"{n}_p8.log", f"{n}_p8_t1.log"]


def _graph(d, name, ops):
    (d / "graphs" / name / "block_0").mkdir(parents=True)
    (d / "graphs" / name / "block_0" / "graph.json").write_text(json.dumps({"nodes": [
        {"op_type": o, "step": "blk0.ln_1", "output": f"o{i}"} for i, o in enumerate(ops)]}))


def test_merge_takes_every_text(repo):
    d, cmds = repo
    n = "gemma2_2b_decode_ctx512"
    for p in (1, 8, 15):
        for t in ("", "_t1"):
            _graph(d, f"{n}_p{p}{t}", ["mult", "add"])
    args = ["--model", "gemma2_2b", "--stage", "merge", "--windows", "16", "--texts", str(d / "a.npy"), str(d / "b.npy")]
    wp.main(args)
    cmd = cmds[-1][0]
    want = [str(d / "graphs" / f"{n}_p{p}{t}") for t in ("", "_t1") for p in (1, 8, 15)]
    assert cmd[cmd.index("--win") + 1:cmd.index("--all")] == want == cmd[cmd.index("--periods") + 1:]
    (d / "graphs" / f"{n}_p8_t1" / "block_0" / "graph.json").unlink()
    (d / "graphs" / f"{n}_p8_t1" / "block_0").rmdir()
    (d / "graphs" / f"{n}_p8_t1").rmdir()
    _graph(d, f"{n}_p8_t1", ["mult"])
    with pytest.raises(SystemExit, match="p1 2 ops, p8_t1 1"):
        wp.main(args)
