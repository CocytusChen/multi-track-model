"""Teacher feature counters : RT_SAY_RESAMPLE / RT_SAY_NOSKIP / RT_SAY_BRACKETS record where they act."""
import importlib
import os
import types

import pytest

S = os.environ.get("RTSTREAM_ROOT", "")
TOK = f"{S}/runs/rt_base_markers"
pytestmark = pytest.mark.skipif(not os.path.isdir(TOK), reason="marker tokenizer not available")


@pytest.fixture(scope="module")
def T():
    os.environ.update(RT_SAY_RESAMPLE="1", RT_SAY_NOSKIP="1", RT_SAY_BRACKETS="1", RT_ARM="A", RT_V3="1", RT_V4="1",
                      RT_V46="1")
    import rtstream.teacher as T
    T = importlib.reload(T)
    from transformers import AutoTokenizer
    t = object.__new__(T.Teacher)
    t.tok = AutoTokenizer.from_pretrained(TOK)
    return T, t


def ep():
    return types.SimpleNamespace(spec=dict(id="lmath/x", lmath_v2=True), say_tries=0, say_resamples=[], last_seed=1,
                                 m=types.SimpleNamespace(tl=types.SimpleNamespace(clock=100)))


def test_say_resample_and_noskip_counters(T):
    T_, t = T
    from rtstream import feature_stats as FS
    FS.reset()
    e = ep()
    bad = t.tok.encode("So far $x^2 = 4$, and the answer is 2.", add_special_tokens=False)
    verdicts = [t._say_check(e, "progress", bad) for _ in range(T_.SAY_RESAMPLE_MAX + 1)]
    assert verdicts[:-1] == ["retry"] * T_.SAY_RESAMPLE_MAX and verdicts[-1] == "ok"     # no-skip: kept, not skipped
    c = FS.snapshot("build")["counts"]
    assert c["say_resample"]["applied"] == T_.SAY_RESAMPLE_MAX + 1 and c["say_noskip"]["applied"] == 1
    assert t._say_check(ep(), "progress", t.tok.encode("Still working on it.", add_special_tokens=False)) == "ok"
    FS.reset()


def test_say_brackets_counter(T):
    T_, t = T
    from rtstream import feature_stats as FS
    FS.reset()
    ids = t.tok.encode("The vectors (one of them is 3. The other) differ. Next", add_special_tokens=False)
    n = T_.Teacher._sentence_len(t.tok, ids)
    assert n is not None and "differ." in t.tok.decode(ids[:n])
    assert FS.snapshot("build")["counts"]["say_brackets"]["applied"] >= 1
    FS.reset()
