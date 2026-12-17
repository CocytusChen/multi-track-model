"""CPU checks for opt-in optimizer-step checkpoints."""

import errno
import hashlib
import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Qwen3ForCausalLM

from rtstream.checkpoint import load_hf
from analysis.exp02 import decision_head_layer_extract as lx
from analysis.exp02.mix_export import code_commit
from rtstream.decision_head_h1 import DecisionMLP, load_head
from smodel import joint_head_native as native, train_joint_head as trainer
from tests.test_joint_head import CPU, examples, tiny_model


@pytest.fixture(autouse=True)
def deterministic(monkeypatch):
    monkeypatch.setattr(native, "R_ID", 13)
    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=lambda: 10.))
    monkeypatch.setenv("SAVE_AT_STEP_MIN_GIB", "0")


def run(out, *, joint=False, **kwargs):
    out.mkdir()
    model = tiny_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = .2
    params = list(model.parameters())
    head = DecisionMLP(16) if joint else None
    tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda p: (p / "tokenizer.json").write_text("{}"))
    trainer.h0.save_json(out / "run_info.json", dict(data_sha256="data", positions_sha256="positions"))
    random.seed(51)
    np.random.seed(73)
    trainer.train_epoch(model, head, tokenizer, [list(examples())] * 10, [examples()[1]], out, CPU, "last", .125,
                        micro_batch=2, global_batch=4, grad_cap=True, no_save=True, **kwargs)
    assert model.training and not model.config.use_cache and model.is_gradient_checkpointing
    assert model.lm_head.weight is model.get_input_embeddings().weight
    assert all(p is q and p.dtype == torch.float32 and p.device == CPU
               for p, q in zip(model.parameters(), params, strict=True))
    digest = hashlib.sha256()
    for module in (model, head) if joint else (model,):
        for p in module.parameters():
            digest.update(p.detach().numpy().tobytes())
    return model, digest.hexdigest(), (torch.rand(1).item(), random.random(), np.random.rand())


@pytest.mark.parametrize("joint", [False, True])
def test_exact_step_and_continuation(tmp_path, joint):
    default, saved = tmp_path / "default", tmp_path / "saved"
    _, expected, rng = run(default, joint=joint)
    model, actual, after = run(saved, joint=joint, save_at_step=[4, 2])
    assert (expected, rng) == (actual, after)
    assert (default / "train_log.jsonl").read_bytes() == (saved / "train_log.jsonl").read_bytes()
    log = [json.loads(line) for line in (saved / "train_log.jsonl").read_text().splitlines()]
    info = trainer.h0.read_json(saved / "run_info.json")
    assert info["save_at_step"] == info["saved_steps"] == [2, 4]
    assert sorted(p.name for p in saved.glob("ckpt*")) == ["ckpt_step2", "ckpt_step4"]
    for step in (2, 4):
        dest = saved / f"ckpt_step{step}"
        assert (dest / "tokenizer.json").is_file()
        assert trainer.h0.read_json(dest / "DONE") == dict(
            step=step, ce=log[step]["ce"], s=log[step]["s"], lambda_value=.125,
            data_sha256="data", positions_sha256="positions", git_commit=code_commit(),
            model_sha256=hashlib.sha256((dest / "model.safetensors").read_bytes()).hexdigest())
        if joint:
            assert load_head(dest / "head.pt")[1]["steps"] == step
        else:
            assert not (dest / "head.pt").exists()
        loaded = load_hf(Qwen3ForCausalLM, dest, dtype="auto")
        assert loaded.config.use_cache and loaded.lm_head.weight is loaded.get_input_embeddings().weight
        truncated, _, _ = run(tmp_path / f"until{step}", joint=joint, max_steps=step)
        for p, q in zip(loaded.parameters(), truncated.parameters(), strict=True):
            assert p.dtype == torch.bfloat16 and torch.equal(p, q.bfloat16())
        assert any(not torch.equal(p, q.bfloat16()) for p, q in zip(loaded.parameters(), model.parameters(), strict=True))


def test_default_bytes(tmp_path):
    a, b = tmp_path / "default", tmp_path / "off"
    assert run(a)[1:] == run(b, save_at_step=None)[1:]
    files = {p.name: p.read_bytes() for p in a.iterdir()}
    assert files.keys() == {"train_log.jsonl", "DONE_PARTIAL.json", "run_info.json"}
    assert files == {p.name: p.read_bytes() for p in b.iterdir()}
    assert b"save_at_step" not in files["run_info.json"]


def test_disk_skip_and_retry(tmp_path, monkeypatch):
    calls = []

    def guard(path, *, min_gib):
        calls.append(min_gib)
        if len(calls) == 1:
            raise RuntimeError("low space")

    monkeypatch.delenv("SAVE_AT_STEP_MIN_GIB")
    monkeypatch.setattr(lx, "disk_guard", guard)
    out = tmp_path / "run"
    assert run(out, save_at_step=[1, 3])[1:] == run(tmp_path / "default")[1:]
    assert calls == [30, 30]
    assert not (out / "ckpt_step1").exists()
    assert trainer.h0.read_json(out / "ckpt_step1.SKIPPED.json")["free_bytes"] >= 0
    assert trainer.h0.read_json(out / "run_info.json")["saved_steps"] == [3]


def test_full_disk_during_write(tmp_path, monkeypatch):
    def full(staging, model, tokenizer):
        assert model.config.use_cache is False
        staging.mkdir()
        (staging / "partial").touch()
        random.random(), np.random.rand(), torch.rand(1)
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(trainer, "save_hf", full)
    out = tmp_path / "run"
    assert run(out, save_at_step=[2])[1:] == run(tmp_path / "default")[1:]
    assert not any(p.is_dir() for p in out.iterdir())
    assert trainer.h0.read_json(out / "ckpt_step2.SKIPPED.json")["min_gib"] == 0


def test_ce_stop(tmp_path, monkeypatch):
    values = iter([1., 1., 1.1])
    monkeypatch.setattr(trainer, "heldout_ce", lambda *args: next(values))
    out = tmp_path / "run"
    run(out, guard_interval=1, save_at_step=[1, 2, 4])
    info = trainer.h0.read_json(out / "run_info.json")
    assert info["saved_steps"] == [1, 2] and info["not_reached_ce_stop"] == [4]
    assert trainer.h0.read_json(out / "STOPPED_CE.json")["step"] == 2
    assert not list(out.glob("ckpt_step4*"))


@pytest.mark.parametrize("args", ["", "0", "-1", "3 3", "two", "1.5", "2 --save-at-step 2",
                                  "4 --max-steps 4", "5 --max-steps 4", "1 --prepare", "1 --calibrate"])
def test_bad_arguments(monkeypatch, args, capsys):
    monkeypatch.setattr(sys, "argv", ["joint", "--arm", "A", "--save-at-step", *args.split()])
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2 and "--save-at-step" in capsys.readouterr().err


def test_epoch_limit(tmp_path):
    with pytest.raises(ValueError, match="last step"):
        run(tmp_path / "bad", save_at_step=[5])
