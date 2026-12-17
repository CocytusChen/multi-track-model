"""CPU checks for cross-version RoPE and precision of full-read decisions."""
import json
from types import SimpleNamespace

import pytest

from rtstream.checkpoint import check_rope_theta, load_hf, load_vllm
from scripts import timing_rl_gate as gate


def test_v5_config(tmp_path):
    from transformers import AutoConfig
    from rtstream.p4_grpo import checkpoint_options

    saved = dict(model_type="qwen3", rope_parameters=dict(rope_type="default", rope_theta=1000000))
    (tmp_path / "config.json").write_text(json.dumps(saved))
    cfg = load_hf(AutoConfig, tmp_path, **checkpoint_options(tmp_path))
    check_rope_theta(tmp_path, cfg)
    wrong = SimpleNamespace(rope_theta=10000, rope_parameters=dict(rope_theta=10000))
    with pytest.raises(ValueError, match="checkpoint rope_theta=1000000, effective rope_theta=10000"):
        check_rope_theta(tmp_path, wrong)
    engine = SimpleNamespace(model_config=SimpleNamespace(hf_config=wrong))
    with pytest.raises(ValueError, match="effective rope_theta"):
        load_vllm(lambda path: SimpleNamespace(llm_engine=engine), tmp_path)


def test_wrong_v4_default_even_with_saved_metadata(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "__version__", "4.57")
    (tmp_path / "config.json").write_text('{"rope_scaling": {"rope_theta": 500000}}')
    with pytest.raises(ValueError, match="500000"):
        check_rope_theta(tmp_path, SimpleNamespace(rope_theta=10000, rope_parameters=dict(rope_theta=500000)))


def test_keep_precision(monkeypatch):
    monkeypatch.delenv("KEEP_RULE_ROUNDED", raising=False)
    vals = {k: v for k, (_, v) in gate.FULL_RULES.items()}
    assert not gate.failures(vals)
    vals.update(mid_sentence=5.347, dolly=59.66)
    assert gate.failures(vals) == ["mid_sentence", "dolly"]
    assert 'rule_comparison: "unrounded"' in gate.render(vals, 1)
    monkeypatch.setenv("KEEP_RULE_ROUNDED", "1")
    assert not gate.failures(vals)
    assert "59.660000" in gate.render(vals, 1)


def test_exact_s23(monkeypatch):
    values = dict(zip(gate.FULL_RULES, [100 * (h / n) for h, n in [
        (34, 2824), (328, 6134), (452, 6134), (194, 3026), (2318, 3200),
        (0, 3026), (579, 800), (172, 300), (82, 157)]], strict=True))
    monkeypatch.delenv("KEEP_RULE_ROUNDED", raising=False)
    assert gate.failures(values) == ["mid_sentence", "dolly"]
    monkeypatch.setenv("KEEP_RULE_ROUNDED", "1")
    assert gate.failures(values) == ["dolly"]
    assert 'rule_comparison: "rounded_1dp"' in gate.render(values, 3026)
