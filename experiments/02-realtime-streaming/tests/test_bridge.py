"""Text bridge (rtstream.bridge): CPU tests with a mock engine in the Qwen3.8 vocabulary (tokenizer files only,
$RTSTREAM_ROOT/models/tokenizers/Qwen3.8-27B) and the student tokenizer (runs/rt_base_markers).
Run: PYTHONPATH=. python -m pytest -q tests/test_bridge.py
"""
import math
import os
import types

import pytest

S = os.environ.get("RTSTREAM_ROOT", "")
STOK = f"{S}/runs/rt_base_markers"
TTOK = f"{S}/models/tokenizers/Qwen3.8-27B"
try:
    import vllm  # noqa: F401
    HAVE_VLLM = True
except ImportError:
    HAVE_VLLM = False
pytestmark = pytest.mark.skipif(not (os.path.isdir(STOK) and os.path.isdir(TTOK) and HAVE_VLLM),
                                reason="tokenizers or vllm not available")
THINK_CLOSE, IM_END = 151668, 151645


@pytest.fixture(scope="module")
def toks():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(STOK), AutoTokenizer.from_pretrained(TTOK)


class Mock:
    """An engine in the teacher vocabulary: each prompt maps to a scripted text; it stops on a stop id at the end of
    the text, or at max_tokens; with logprobs it returns scripted top tokens for the first position."""

    def __init__(self, ttok, script, lp=None):
        self.ttok, self.script, self.lp, self.seen = ttok, script, lp or {}, []

    def get_tokenizer(self):
        return self.ttok

    def generate(self, prompts, params, use_tqdm=False):
        outs = []
        for p, sp in zip(prompts, params):
            self.seen.append(sp)
            ids = self.ttok.encode(self.script[p], add_special_tokens=False)
            fin = "stop"
            if sp.stop_token_ids:
                ids = ids + [sp.stop_token_ids[0]]
            if len(ids) > sp.max_tokens:
                ids, fin = ids[:sp.max_tokens], "length"
            lps = None
            if sp.logprobs:
                lps = [{self.ttok.encode(w, add_special_tokens=False)[0]: types.SimpleNamespace(logprob=math.log(q))
                        for w, q in self.lp.items()}]
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=ids, finish_reason=fin,
                                                                             logprobs=lps)]))
        return outs


def sp(**kw):
    from vllm import SamplingParams
    return SamplingParams(**kw)


def test_stop_map(toks):
    from rtstream.bridge import BridgedLLM
    s, t = toks
    b = BridgedLLM(Mock(t, {}), s, t)
    assert b.s2t(THINK_CLOSE) == t.convert_tokens_to_ids("</think>") == 248069
    assert b.s2t(IM_END) == t.convert_tokens_to_ids("<|im_end|>") == 248046


def test_reply_with_stop(toks):
    from rtstream.bridge import BridgedLLM
    s, t = toks
    txt = " Sure, the answer is 42 because 6 times 7 is 42."
    m = Mock(t, {"p": txt})
    b = BridgedLLM(m, s, t)
    o = b.generate(["p"], [sp(max_tokens=200, stop_token_ids=[IM_END], seed=1, temperature=0.7)])[0].outputs[0]
    assert o.finish_reason == "stop" and o.token_ids[-1] == IM_END
    assert s.decode(o.token_ids[:-1]) == txt and o.token_ids[:-1] == s.encode(txt, add_special_tokens=False)
    assert m.seen[0].stop_token_ids == [248046] and m.seen[0].seed == 1 and m.seen[0].temperature == 0.7


def test_budget_cut(toks):
    from rtstream.bridge import BridgedLLM
    s, t = toks
    m = Mock(t, {"p": " one two three four five six seven eight nine ten eleven twelve"})
    o = BridgedLLM(m, s, t).generate(["p"], [sp(max_tokens=5, stop_token_ids=[THINK_CLOSE])])[0].outputs[0]
    assert len(o.token_ids) <= 5 and o.finish_reason == "length" and THINK_CLOSE not in o.token_ids


def test_utf8_tail(toks):
    from rtstream.bridge import BridgedLLM
    s, t = toks
    txt = " ok 😀😀😀 fine"
    full = s.encode(txt, add_special_tokens=False)
    for k in range(1, len(full)):
        o = BridgedLLM(Mock(t, {"p": txt}), s, t).generate(["p"], [sp(max_tokens=k)])[0].outputs[0]
        assert "�" not in s.decode(o.token_ids), (k, s.decode(o.token_ids))
        assert len(o.token_ids) <= k


def test_logprobs_map(toks):
    from rtstream.bridge import BridgedLLM
    s, t = toks
    m = Mock(t, {"p": "Yes"}, lp={"Yes": 0.7, "No": 0.2, " Yes": 0.05})
    o = BridgedLLM(m, s, t).generate(["p"], sp(max_tokens=1, temperature=0.0, logprobs=20))[0].outputs[0]
    yes = {s.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")}
    no = {s.encode("No", add_special_tokens=False)[0]}
    py = sum(math.exp(v.logprob) for i, v in o.logprobs[0].items() if i in yes)
    pn = sum(math.exp(v.logprob) for i, v in o.logprobs[0].items() if i in no)
    assert abs(py - 0.75) < 1e-6 and abs(pn - 0.2) < 1e-6


def test_identity_round_trip(toks):
    """Teacher tokenizer = student tokenizer (the parity setting): canonical outputs come back unchanged."""
    from rtstream.bridge import BridgedLLM
    s, _ = toks
    txt = " Okay, so the user wants three tips. First, keep it short; second, use numbers like 3.5 and 1,200."
    o = BridgedLLM(Mock(s, {"p": txt}), s, s).generate(["p"], [sp(max_tokens=300, stop_token_ids=[THINK_CLOSE])])
    c = o[0].outputs[0]
    assert c.token_ids == s.encode(txt, add_special_tokens=False) + [THINK_CLOSE]
