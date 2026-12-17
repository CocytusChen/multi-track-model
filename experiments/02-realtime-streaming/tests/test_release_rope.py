"""CPU coverage of RoPE validation on the shipped synchronous vLLM paths."""

from functools import partial
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rtstream.checkpoint import load_vllm


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "__version__", "5.19.0")
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000},
    }))
    return path


@pytest.fixture
def llm_factory(monkeypatch):
    engine = SimpleNamespace(renderer=Mock(), engine_core=Mock())
    llm = SimpleNamespace(llm_engine=engine, generate=Mock(return_value=[]))
    factory = Mock(return_value=llm)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=factory, SamplingParams=SimpleNamespace))
    return factory


@pytest.fixture(params=["replay", "r1-chat", "r1-judge", "stream-ifeval"])
def load(request, monkeypatch, checkpoint, tmp_path):
    from transformers import AutoTokenizer

    tok = SimpleNamespace(get_added_vocab=dict, convert_tokens_to_ids=lambda _: 0)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tok)

    if request.param == "replay":
        from rtstream.drivers import event
        from rtstream.drivers.steprule import StepRuleDriver

        monkeypatch.delenv("RT_DECISION_HEAD", raising=False)
        monkeypatch.delenv("RT_HEAD_TURN_ONLY", raising=False)
        monkeypatch.setattr(event, "banned_ids", lambda _: [])
        return partial(StepRuleDriver, str(checkpoint), tok, None, max_logprobs=20)

    if request.param == "r1-chat":
        from analysis.exp02 import p3_retention

        monkeypatch.setattr(p3_retention, "items", lambda _: [])
        return partial(p3_retention.run, str(checkpoint), "B3_final", tmp_path / "chat")

    if request.param == "r1-judge":
        from analysis.exp02 import retention_r1_judge

        monkeypatch.setattr(retention_r1_judge, "T8", str(checkpoint))
        return partial(retention_r1_judge.generate, [])

    from smodel.eval import stream_ifeval
    from smodel.rl import episodes

    monkeypatch.setattr(stream_ifeval, "load_docs", list)
    monkeypatch.setattr(episodes, "run_episodes", Mock(return_value=[]))
    args = SimpleNamespace(model=str(checkpoint), out=tmp_path / "ifeval", gpu_mem=0.5,
                           limit=0, max_round=1, max_final=1)
    return partial(stream_ifeval.cmd_run, args)


@pytest.mark.parametrize("theta", [1_000_000, 10_000], ids=["correct-base", "wrong-base"])
def test_effective_rope_on_shipped_paths(load, llm_factory, theta):
    llm = llm_factory.return_value
    engine = llm.llm_engine
    config = SimpleNamespace(rope_parameters={"rope_type": "default", "rope_theta": theta})
    engine.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))

    if theta == 1_000_000:
        load()
        engine.renderer.shutdown.assert_not_called()
        engine.engine_core.shutdown.assert_not_called()
    else:
        with pytest.raises(ValueError, match="checkpoint rope_theta=1000000, effective rope_theta=10000"):
            load()
        engine.renderer.shutdown.assert_called_once_with()
        engine.engine_core.shutdown.assert_called_once_with()
        llm.generate.assert_not_called()
    llm_factory.assert_called_once()


def test_missing_engine_config_preserves_validation_error_during_shutdown(checkpoint, llm_factory):
    engine = llm_factory.return_value.llm_engine
    engine.renderer.shutdown.side_effect = OSError("renderer cleanup failed")

    with pytest.raises(ValueError, match="effective rope_theta=None") as exc:
        load_vllm(llm_factory, checkpoint)
    engine.renderer.shutdown.assert_called_once_with()
    engine.engine_core.shutdown.assert_called_once_with()
    assert any("renderer cleanup failed" in note for note in exc.value.__notes__)
