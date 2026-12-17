"""27 Nov (fr_lmath crash): the teacher's context guard and per-request isolation.
Run: PYTHONPATH=. python -m pytest -q tests/test_teacher_ctx_guard.py
"""
from types import SimpleNamespace

import pytest

import rtstream.feature_stats as FS
import rtstream.teacher as T

LIMIT = 100


class FakeLLM:
    """vLLM-like: validates every prompt first and raises before generating anything (vLLM aborts the requests it
    had added); otherwise one output per prompt, carrying the prompt so alignment can be checked."""
    def __init__(self, fail_other=False):
        self.calls, self.fail_other = 0, fail_other

    def generate(self, prompts, params, use_tqdm=False):
        self.calls += 1
        if self.fail_other:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        for p in prompts:
            if len(p) >= LIMIT:
                raise ValueError(f"The decoder prompt (length {len(p)}) plus the number of requested output tokens "
                                 f"(at least 1) is longer than the maximum model length of {LIMIT}.")
        return [SimpleNamespace(prompt=p, param=q) for p, q in zip(prompts, params)]


def ep(i):
    return SimpleNamespace(spec={"id": f"x/{i}"}, m=SimpleNamespace(done=False, tl=SimpleNamespace(ids=[])),
                           overlong=False)


def teacher(llm):
    t = object.__new__(T.Teacher)
    t.llm, t.max_model_len = llm, LIMIT
    t.tok = lambda text, add_special_tokens=False: {"input_ids": list(range(len(text)))}   # 1 token per char
    return t


@pytest.fixture(autouse=True)
def reset():
    FS.reset()
    yield
    FS.reset()


def test_one_over_length_request_is_isolated():
    t = teacher(FakeLLM())
    act = [ep(i) for i in range(7)]
    prompts = ["p" * 10] * 7
    prompts[4] = "p" * 150                                    # the injected over-length request
    params = [f"seed{i}" for i in range(7)]
    a, outs = t._generate_isolated(act, prompts, params)
    assert [e.spec["id"] for e in a] == [f"x/{i}" for i in (0, 1, 2, 3, 5, 6)]
    assert [o.param for o in outs] == [f"seed{i}" for i in (0, 1, 2, 3, 5, 6)]      # outputs stay aligned
    bad = act[4]
    assert bad.overlong and bad.m.done and "maximum model length" in bad.gen_error
    assert FS.snapshot("build", 7)["counts"]["request_isolated"]["applied"] == 1


def test_no_error_single_call():
    llm = FakeLLM()
    t = teacher(llm)
    a, outs = t._generate_isolated([ep(0), ep(1)], ["a", "b"], ["s0", "s1"])
    assert len(a) == 2 and len(outs) == 2 and llm.calls == 1


def test_engine_errors_propagate():
    t = teacher(FakeLLM(fail_other=True))
    with pytest.raises(RuntimeError):
        t._generate_isolated([ep(0), ep(1)], ["a", "b"], ["s0", "s1"])


def test_ctx_room(monkeypatch):
    monkeypatch.setattr(T, "CTX_MARGIN", 10)
    monkeypatch.setattr(T, "CTX_MIN_OUT", 5)
    monkeypatch.setattr(T, "CTX_OVERHEAD", 20)
    t = teacher(FakeLLM())
    e = ep(0)
    assert t._ctx_room(e, "short") is None                    # clearly short: no tokenization
    e.m.tl.ids = list(range(70))                              # 70 + overhead 20 >= 100 - 10 - 5: check exactly
    assert t._ctx_room(e, "p" * 60) == 100 - 10 - 60
    assert t._ctx_room(e, "p" * 88) == 2                      # under CTX_MIN_OUT: the caller ends the episode
