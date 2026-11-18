"""Reward v3 (final spec; docs/method.md): the silence clock and the reward, on the spec's unit
tests, through b3.score on synthetic episodes.
Run (from the experiment folder): python -m pytest tests/test_reward_v3.py -q"""

from turnstream.train import pause_env as b3

E = 3  # last input round (= completing round) of the synthetic episodes


def episode(reply_tick: int, thinks: dict, answer: str = "The answer is 42.\nFinal answer: \\boxed{42}",
            a_tgt: str = "42", kind: str = "math") -> dict:
    """User rounds 0..E, then pause ticks; the graded reply at tick index reply_tick after the last input.
    thinks: {tick index: think tokens}."""
    n = E + reply_tick + 1 + b3.STOP_AFTER
    turns = []
    for i in range(n):
        j = i - E
        out = answer if j == reply_tick else ""
        nt = thinks.get(j, 0) if j >= 0 else 0
        turns.append(dict(think="x" if nt else "", out=out, n_tok=nt + len(out), n_think=nt, truncated=False))
    meta = dict(kind=kind, complete=E, last_input=E)
    return dict(meta=meta, turns=turns, a_tgt=a_tgt, task="gsm8k", L_ref=256)


def t_of(reply_tick, thinks):
    s = b3.score(episode(reply_tick, thinks), version="v3")
    return s["t_silence"], s


def test_clock_1_reply_tick16_empty_thinks():
    assert b3.silence_ticks([0] * 17) == 16
    t, _ = t_of(16, {})
    assert t == 16


def test_clock_2_think_at_last_input_overlaps():
    assert b3.silence_ticks([100] + [0] * 16) == 16
    t, _ = t_of(16, {0: 100})
    assert t == 16


def test_clock_3_think_in_reply_round():
    assert b3.silence_ticks([0, 300]) == 31
    t, _ = t_of(1, {1: 300})
    assert t == 31


def test_clock_4_long_think_at_last_input():
    assert b3.silence_ticks([400, 0, 0]) == 40
    t, _ = t_of(2, {0: 400})
    assert t == 40


def test_reward_values_and_ordering():
    t, s = t_of(16, {})
    assert abs(s["r"] - (1 - 0.2 * 16 / 41)) < 1e-12
    w = b3.score(episode(16, {}, a_tgt="7"), version="v3")
    assert w["acc"] == 0 and -0.2 <= w["r"] <= 0
    assert 0.8 <= s["r"] <= 1 and s["r"] > w["r"]


def test_no_reply_and_prec_fail():
    ep = episode(16, {})
    for t in ep["turns"]:
        t["out"] = ""
    assert b3.score(ep, version="v3")["r"] == b3.FAIL_R
    ep = episode(16, {})
    ep["turns"][1]["out"] = "early"
    assert b3.score(ep, version="v3")["r"] == b3.FAIL_R


def test_filler_does_not_stop_the_clock():
    ep = episode(4, {})
    ep["turns"][E + 1]["out"] = "Let me think about this."
    s = b3.score(ep, version="v3")
    assert s["graded"] == E + 4 and s["t_silence"] == 4


def test_no_final_answer_counts_as_no_graded_reply():
    """Choice (i): a content-free reply after the end must not beat silence."""
    ep = episode(3, {}, answer="Hmm, I am not sure.")
    s = b3.score(ep, version="v3")
    assert s["graded"] is None and s["no_graded"] and s["r"] == b3.FAIL_R
