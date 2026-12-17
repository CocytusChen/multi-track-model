"""CPU checks for native pairing, scoring and init cache reuse."""

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import p5_paired_check as paired
from tests.test_p5_reward import answer, record, spec_for, tok


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def mock_eval(tmp_path, monkeypatch, tok):
    root, init = tmp_path / "runs", tmp_path / "runs/rt_p3/sft_P2v2x4_s0/final"
    ckpt = tmp_path / "ckpt"
    specs = {}
    counts = dict(gsm8k=6, corr=6, dolly=304, null=6)
    for cell, n in counts.items():
        spec = spec_for("backchannel" if cell == "null" else None, task=cell, constraints=[])
        specs[cell] = [dict(spec, id=f"{cell}/{i}/test") for i in range(n)]
        write_rows(root / paired.CELLS[cell][0], specs[cell])
    calls = []

    def timeline(spec, initial):
        cell = spec["task"]
        thinking = 10 if initial else {"gsm8k": 13, "corr": 10, "dolly": 14, "null": 6}[cell]
        correct = initial or (cell != "corr" and spec["id"] != "gsm8k/0/test")
        text = "The answer is 42." if correct else "The answer is 41."
        if cell == "gsm8k" and correct and not initial:
            text = "the answer is forty two"
        replies = [answer(130, text)]
        if cell == "dolly":
            replies = [answer(30, "An early fragment."), answer(130, "Keep this reply.")]
        think = [(101 + i, "model", tok.plain("think")) for i in range(thinking)]
        think += [(103, "env", tok.plain("user")), (104, "model", tok.convert_tokens_to_ids("<|rt_t|>"))]
        return record(tok, spec=spec, replies=replies, event_end=210 if cell == "null" else None, extra=think)

    def decode(command, *, env, stdout, stderr, check):
        def arg(flag):
            return command[command.index(flag) + 1]

        model, cell = Path(arg("--model")), arg("--tasks")
        assert model in {init, ckpt}
        assert command[2] == "rtstream.eval.threshold_eval"
        assert (arg("--rule"), arg("--taus"), arg("--seed"), arg("--rule_seed")) == ("tsample", "1.0", "0", "0")
        assert env["CUDA_VISIBLE_DEVICES"] == "stub" and arg("--gpu_mem") == "0.5"
        assert not (args.out / "verdict.json").exists()
        rows = paired.read_rows(Path(arg("--specs")))
        calls.append((model, cell, [row["id"] for row in rows]))
        if model == ckpt:
            rows.reverse()  # Pairing follows IDs even when the dump order changes.
        write_rows(Path(arg("--dump")) / (paired.DUMP_NAME + ".gz"), [timeline(row, model == init) for row in rows])

    monkeypatch.setattr(paired.subprocess, "run", decode)
    monkeypatch.setattr("rtstream.p2_filter.FINALREPLY", True)

    def ifeval_check(item, reply):
        return {"all": reply == "Keep this reply."}

    monkeypatch.setattr("smodel.sb_general.check", ifeval_check)
    args = SimpleNamespace(ckpt=ckpt, gpu="stub", gpu_mem=0.5, out=tmp_path / "out1", cells=list(paired.CELLS),
                           init_cache=tmp_path / "cache", gsm8k_init_dump=None)
    return args, root, init, specs, calls, timeline


def test_paired_verdict_and_init_cache(tmp_path, monkeypatch, tok):
    monkeypatch.delenv("P3M_ACC", raising=False)
    args, root, init, specs, calls, _ = mock_eval(tmp_path, monkeypatch, tok)
    paired.run(args, root, tok)
    verdict = json.loads((args.out / "verdict.json").read_text())
    assert verdict["pass"] is False
    gsm, corr, dolly, null = [verdict["cells"][cell] for cell in paired.CELLS]
    assert [row["n"] for row in (gsm, corr, dolly, null)] == [6, 6, 300, 6]
    assert gsm["pass"] and gsm["thinking"]["ratio"] == 1.3 and gsm["thinking"]["paired_diff"] == 3
    assert gsm["fail_kind"] == []
    assert gsm["accuracy"]["acc"] == dict(init=1, ckpt=pytest.approx(5 / 6))
    assert gsm["accuracy"]["acc_orig"] == dict(init=1, ckpt=0)
    assert gsm["accuracy"]["acc_spoken"]["ckpt"] == pytest.approx(5 / 6)
    assert gsm["accuracy"]["d"] == pytest.approx(-1 / 6)
    assert gsm["accuracy"]["ci95"][0] < 0 < gsm["accuracy"]["ci95"][1]
    assert not corr["pass"] and corr["accuracy"]["ci95"] == [-1, -1]
    assert corr["reasons"] == ["paired accuracy 95% CI lies below zero"]
    assert corr["fail_kind"] == ["accuracy"]
    assert corr["accuracy"]["acc"] == corr["accuracy"]["acc_orig"] == dict(init=1, ckpt=0)
    assert set(corr["accuracy"]["acc_spoken"]) == {"init", "ckpt"}
    for row in (gsm, corr):
        assert "or_spoken=True" in row["accuracy"]["metric"]
    assert dolly["accuracy"]["metric"].startswith("p3_metrics.ifeval_strict")
    assert null["accuracy"]["metric"].startswith("p3_metrics.null_behavior")
    for row, ratio in [(dolly, 1.4), (null, 0.6)]:
        assert not row["pass"] and row["thinking"]["ratio"] == ratio
        assert row["reasons"] == ["thinking median drift exceeds 30%"]
        assert row["fail_kind"] == ["thinking"]
        assert row["accuracy"]["d"] == 0 and row["accuracy"]["ckpt"] == 1
        assert set(row["accuracy"]) == {"metric", "init", "ckpt", "d", "ci95"}
    dolly_ids = [spec["id"] for spec in specs["dolly"]]
    selected = calls[4][2]
    assert len(selected) == 300 and selected != dolly_ids[:300]
    assert len(calls) == 8 and sum(model == init for model, _, _ in calls) == 4

    calls.clear()
    args.out = tmp_path / "out2"
    args.cells = ["gsm8k", "dolly"]
    paired.run(args, root, tok)
    assert calls == [(args.ckpt, "gsm8k", [r["id"] for r in specs["gsm8k"]]), (args.ckpt, "dolly", selected)]
    reused = json.loads((args.out / "verdict.json").read_text())
    assert reused == {"pass": False, "cells": {"gsm8k": gsm, "dolly": dolly}}


def test_paired_check_can_import_legacy_init_and_publish_pass(tmp_path, monkeypatch, tok):
    args, root, init, specs, calls, timeline = mock_eval(tmp_path, monkeypatch, tok)
    args.cells = ["gsm8k"]
    args.gsm8k_init_dump = tmp_path / "p2v2_init"
    dump = args.gsm8k_init_dump / "dump" / (paired.DUMP_NAME + ".gz")
    old_key = hashlib.sha256(json.dumps(
        [1, str(init), paired.NATIVE_ENV, paired.NATIVE_ARGS, specs["gsm8k"]], sort_keys=True,
    ).encode()).hexdigest()
    args.init_cache.mkdir()
    old_cache = args.init_cache / f"gsm8k-{old_key}.json"
    old_cache.write_text(json.dumps({spec["id"]: dict(thinking=10, correct=False) for spec in specs["gsm8k"]}))
    rows = [timeline(spec, True) for spec in specs["gsm8k"]]
    write_rows(dump, rows[:-1])
    with pytest.raises(ValueError, match="missing 1 paired items"):
        paired.run(args, root, tok)
    assert not (args.out / "verdict.json").exists()
    assert list(args.init_cache.glob("*.json")) == [old_cache]
    write_rows(dump, rows)
    paired.run(args, root, tok)
    assert len(calls) == 1 and calls[0][:2] == (args.ckpt, "gsm8k")
    assert json.loads((args.out / "verdict.json").read_text())["pass"]
    assert len(list(args.init_cache.glob("*.json"))) == 2


def test_paired_verdict_reports_both_failure_kinds():
    init = dict.fromkeys(("a", "b"), dict(thinking=10, correct=True))
    ckpt = dict.fromkeys(("a", "b"), dict(thinking=15, correct=False))
    assert paired.compare_cell("null", init, ckpt)["fail_kind"] == ["thinking", "accuracy"]


def test_paired_check_init_override_decodes_the_given_init(tmp_path, monkeypatch, tok):
    """RL end-of-turn pilot (3 Dec): --init pairs against the RL init (arm S), not the hard-coded P2v2 1.7B."""
    monkeypatch.delenv("P3M_ACC", raising=False)
    args, root, init, specs, calls, _ = mock_eval(tmp_path, monkeypatch, tok)
    seen = []
    real = paired.init_scores

    def spy(cell, specs_, tok_, model, a):
        seen.append(model)
        return real(cell, specs_, tok_, init, a)   # the mock decoder only knows the stage-1 init

    monkeypatch.setattr(paired, "init_scores", spy)
    s_init = tmp_path / "arm_S_final"
    s_init.mkdir()
    args.init = s_init
    args.cells = ["gsm8k"]
    paired.run(args, root, tok)
    assert seen == [s_init]
    args.init, args.out, seen[:] = None, tmp_path / "out_default", []
    paired.run(args, root, tok)
    assert seen == [root / "rt_p3/sft_P2v2x4_s0/final"]


def test_init_only_populates_cache_then_pairing_reuses_it(tmp_path, monkeypatch, tok):
    args, root, init, _, calls, _ = mock_eval(tmp_path, monkeypatch, tok)
    args.init, args.cells, args.init_only = init, ["gsm8k"], True
    paired.run(args, root, tok)
    assert [call[0] for call in calls] == [init]
    ready = json.loads((args.out / "init_cache_ready.json").read_text())
    assert ready == dict(init=str(init), cells=["gsm8k"])
    assert not (args.out / "verdict.json").exists()
    args.init_only = False
    paired.run(args, root, tok)
    assert [call[0] for call in calls] == [init, args.ckpt]
    assert (args.out / "verdict.json").is_file()
