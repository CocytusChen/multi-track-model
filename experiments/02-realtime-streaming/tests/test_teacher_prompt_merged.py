"""RT_TEACHER_PROMPT=merged : for a fixed episode, the prompt at each request contains exactly the
delivered user text and the teacher's own earlier thinking, and no assistant turn ends right after </think> with an
empty reply. Run: PYTHONPATH=. python -m pytest -q tests/test_teacher_prompt_merged.py   (needs runs/rt_base_markers)
"""
import importlib
import os
import re
import types

import pytest

S = os.environ.get("RTSTREAM_ROOT", "")
TOK = f"{S}/runs/rt_base_markers"
pytestmark = pytest.mark.skipif(not os.path.isdir(TOK), reason="marker tokenizer not available")


@pytest.fixture(scope="module")
def setup():
    os.environ.update(RT_TEACHER_PROMPT="merged", RT_ARM="A", RT_V3="1", RT_V4="1", RT_V46="1", RT_LIVE_LABEL="1",
                      RT_SYS4="short")
    import rtstream.teacher as T
    T = importlib.reload(T)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    t = object.__new__(T.Teacher)
    t.tok = tok
    return T, t, tok


def episode(T, tok, parts, cur_i):
    enc = lambda x: tok.encode(x, add_special_tokens=False)   # noqa: E731
    ps = [T.Part(user=u, think=enc(th) if th else [], reply=enc(rp) if rp else []) for u, th, rp in parts]
    e = types.SimpleNamespace(spec=dict(task="dolly", id="x"), parts=ps[:cur_i + 1], cur=ps[cur_i], resume=False,
                              event_turn=False, bstage=None, bsay=None, overrides=(), resume_early=False)
    return e


def test_merged_prompt_causal(setup):
    T, t, tok = setup
    parts = [("Can you list", "They want a list.", ""),
             ("the seven wonders", "Of the ancient world, likely.", ""),
             ("of the ancient world?", "Seven items: the Great Pyramid first.", "")]
    for cur in range(3):
        e = episode(T, tok, parts, cur)
        for mode in ("think", "reply"):
            p = t.prompt(e, mode)
            delivered = " ".join(u for u, _, _ in parts[:cur + 1])
            assert delivered in p                                   # the whole delivered text, in one user turn
            for u, _, _ in parts[cur + 1:]:
                assert u not in p                                   # nothing that has not arrived
            for _, th, _ in parts[:cur + 1]:
                assert th in p                                      # the teacher's own earlier thinking
            for _, th, _ in parts[cur + 1:]:
                assert th not in p
            assert p.count("<|im_start|>assistant") == 1            # no assistant turn per listening part
            assert not re.search(r"</think>\s*<\|im_end\|>", p)     # no empty reply turn


def test_merged_keeps_answered_turns(setup):
    T, t, tok = setup
    parts = [("What is 2 + 3?", "Two plus three.", "Five."), ("And times 4?", "Five times four.", "")]
    p = t.prompt(episode(T, tok, parts, 1), "reply")
    assert p.count("<|im_start|>assistant") == 2                    # the answered turn stays a turn of its own
    assert "Five.<|im_end|>" in p and "And times 4?" in p
