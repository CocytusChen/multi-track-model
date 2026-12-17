"""Scripted driver and completion fixtures for CPU tests."""
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def fake_vllm(monkeypatch):
    fake = ModuleType("vllm")
    fake.SamplingParams = SimpleNamespace
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)


def completion(tokens, values):
    return SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens, logprobs=[
        {tid: SimpleNamespace(logprob=p) for tid, p in log.items()} for log in values])])


def toy_driver(cls, ids, generate):
    driver = cls.__new__(cls)
    driver.I, driver.ban = ids, {}
    driver.llm = SimpleNamespace(generate=generate)
    driver.stats = dict(rounds=0, requests=0, model_tokens=0, wall=0.0)
    return driver
