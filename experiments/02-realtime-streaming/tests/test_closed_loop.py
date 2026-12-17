"""P2v2 closed-loop driver (rtstream.machine closed_loop, rtstream.closed_loop): CPU tests with a scripted model and a
scripted user.
Run: PYTHONPATH=. python -m pytest -q tests/test_closed_loop.py   (needs the marker tokenizer runs/rt_base_markers)
"""
import os
import random

import pytest

S = os.environ.get("RTSTREAM_ROOT", "")
TOK = f"{S}/runs/rt_base_markers"
pytestmark = pytest.mark.skipif(not os.path.isdir(TOK), reason="marker tokenizer not available")


@pytest.fixture(scope="module")
def env():
    from transformers import AutoTokenizer
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    return tok, Ids.of(tok), StableTokenizer(tok)


def machine(env, text="What is two plus three?", t_max_s=60, **kw):
    from rtstream import arrival
    from rtstream.machine import EpisodeMachine, schedule
    tok, I, stok = env
    units = arrival.speech(text, random.Random(0), arrival.Params(), fillers=False)
    arr = schedule(units, stok, 50.0)
    m = EpisodeMachine(I, arr, t_max=int((units[-1].t + t_max_s) * 50), events=[], r=50.0, closed_loop=True, **kw)
    m.tl.add_prompt(tok.encode("<|im_start|>assistant\n", add_special_tokens=False))
    return m


class Model:
    """Scripted assistant: sleeps (1 tick) until the latest user turn is complete, then replies with the next scripted
    text, one token per step; stops a reply when user words arrive during it ([/])."""

    def __init__(self, env, replies):
        self.tok, self.I = env[0], env[1]
        self.replies, self.queue, self.answered_at = list(replies), [], -1

    def next(self, m, delivered):
        I = self.I
        if self.queue:
            if delivered and m.seg == I.r:            # user speech during the reply: stop at once
                self.queue = []
                return I.end
            return self.queue.pop(0)
        if m.input_complete and m.last_input > self.answered_at and self.replies:
            self.answered_at = m.last_input
            self.queue = self.tok.encode(" " + self.replies.pop(0), add_special_tokens=False) + [I.end]
            return I.r
        return I.sleep_k[1]


def drive(m, env, model, user, spec, turns, max_steps=20000):
    from rtstream import closed_loop as cl
    tok, I, stok = env
    rng = random.Random(1)
    for _ in range(max_steps):
        if m.done:
            return
        if m.awaiting_user is not None:
            trig = cl.classify(m, tok, spec)
            act = user(trig, cl.heard(m, tok))
            cl.apply(m, act, trig, stok, spec, rng, turns, hist=cl.heard(m, tok))
            continue
        env_ids = m.pending_env()
        if m.done or m.awaiting_user is not None:
            continue
        if m.sleeping:
            continue
        m.on_model(model.next(m, bool(env_ids) and any(t < I.t for t in env_ids)))
    raise AssertionError("episode did not end")


def test_reply_closed_triggers_and_inject(env):
    from rtstream.closed_loop import ScriptedUser
    m = machine(env)
    card = dict(goal="add numbers", follow_ups=["And what about four plus four?"], answers={})
    model = Model(env, ["Two plus three is five.", "Four plus four is eight."])
    turns = []
    drive(m, env, model, ScriptedUser(card), dict(task="dolly", kind="speech"), turns)
    acts = [t["action"] for t in turns]
    assert acts == ["follow_up", "end"], turns
    assert m.user_turns == 1 and m.done
    # the follow-up arrived after the first reply closed, at the trigger clock + the reaction delay
    t0 = turns[0]
    assert t0["start"] >= t0["clock"] + 1
    fu = [a for a in m.arrivals if a.utt == t0["utt"]]
    assert fu and min(a.step for a in fu) >= t0["clock"]


def test_clock_frozen_while_awaiting(env):
    m = machine(env)
    m.awaiting_user = ("reply_closed", m.tl.clock, [])
    c = m.tl.clock
    assert m.pending_env() == [] and m.tl.clock == c
    with pytest.raises(RuntimeError):
        m.on_model(m.ids.sleep_k[1])


def test_inject_causality(env):
    from rtstream import arrival
    tok, I, stok = env
    m = machine(env)
    m.tl.advance(100)
    m.awaiting_user = ("reply_closed", m.tl.clock, [])
    units = arrival.speech("hello there", random.Random(0), arrival.Params(), fillers=False)
    with pytest.raises(AssertionError):
        m.inject(units, stok, m.tl.clock - 5)


def test_question_answer_and_wrong_answer(env):
    from rtstream.closed_loop import ScriptedUser
    m = machine(env, text="Book me a table please.")
    card = dict(goal="book a table", answers=dict(city="Munich"), follow_ups=[])
    model = Model(env, ["Sure, which city?", "Done, a table in Munich."])
    turns = []
    drive(m, env, model, ScriptedUser(card), dict(task="dolly", kind="speech"), turns)
    assert turns[0]["trigger"] == "question" and turns[0]["action"] == "answer" and "Munich" in turns[0]["say"]
    m2 = machine(env, text="What is two plus three?")
    turns2 = []
    drive(m2, env, Model(env, ["It is \\boxed{6}.", "Sorry, it is \\boxed{5}."]),
          ScriptedUser(dict(goal="x", follow_ups=[])), dict(task="gsm8k", gold="5", kind="speech"), turns2)
    assert turns2[0]["trigger"] == "wrong_answer" and turns2[0]["action"] == "problem"
    assert turns2[-1]["action"] == "end"


def test_barge_in_drops_only_future(env):
    from rtstream import arrival
    tok, I, stok = env
    m = machine(env)
    x = tok.encode(" x", add_special_tokens=False)[0]
    while not m.input_complete:                       # let the main input arrive first (thinking meanwhile)
        m.pending_env()
        m.on_model(I.t if m.seg is None else x)
    m.awaiting_user = ("reply_closed", m.tl.clock, [])
    units = arrival.speech("one two three four five six seven eight nine ten", random.Random(0), arrival.Params(),
                           fillers=False)
    utt = m.inject(units, stok, m.tl.clock + 1)
    # deliver the first few words, then a reply token over the user's speech
    target = min(a.step for a in m.arrivals if a.utt == utt) + 30
    while m.tl.clock < target:
        m.pending_env()
        m.on_model(I.t if m.seg is None else tok.encode(" x", add_special_tokens=False)[0])
    m.pending_env()
    m.on_model(I.r)
    m.on_model(tok.encode(" hm", add_special_tokens=False)[0])
    assert m.awaiting_user is not None and m.awaiting_user[0] == "barge_in" and m.awaiting_user[2] == utt
    delivered = sum(1 for a in m.arrivals[:m.nxt] if a.utt == utt)
    n = m.drop_future(utt)
    assert n > 0 and sum(1 for a in m.arrivals if a.utt == utt) == delivered
    m.resume()
    assert m.awaiting_user is None


def test_t_max_extension(env):
    from rtstream import arrival
    tok, I, stok = env
    m = machine(env, t_max_s=10, t_cap=None)
    t0 = m.t_max
    m.awaiting_user = ("reply_closed", m.tl.clock, [])
    units = arrival.speech("and another thing", random.Random(0), arrival.Params(), fillers=False)
    m.inject(units, stok, t0 - 10)
    assert m.t_max > t0


def test_replay_reproduces_arrivals(env):
    from rtstream import closed_loop as cl
    from rtstream.closed_loop import ScriptedUser
    tok, I, stok = env
    card = dict(goal="add numbers", follow_ups=["And four plus four?"], answers={})
    spec = dict(task="dolly", kind="speech")
    m = machine(env)
    turns = []
    drive(m, env, Model(env, ["Five.", "Eight."]), ScriptedUser(card), spec, turns)
    m2 = machine(env)
    model2, it = Model(env, ["Five.", "Eight."]), iter(turns)
    for _ in range(20000):
        if m2.done:
            break
        if m2.awaiting_user is not None:
            cl.replay(m2, next(it), stok, spec)
            continue
        e = m2.pending_env()
        if m2.done or m2.awaiting_user is not None or m2.sleeping:
            continue
        m2.on_model(model2.next(m2, bool(e) and any(t < I.t for t in e)))
    a1 = [(a.step, tuple(a.ids), a.utt) for a in m.arrivals]
    a2 = [(a.step, tuple(a.ids), a.utt) for a in m2.arrivals]
    assert a1 == a2 and m2.done


def test_card_leak_and_meta():
    from rtstream.closed_loop import card_leak, parse_action, user_model_meta
    card = dict(answers=dict(city="Munich"))
    assert card_leak(card, [(1.0, "User", "book a table"), (3.0, "Assistant", "In Munich then.")])
    assert not card_leak(card, [(1.0, "User", "in Munich"), (3.0, "Assistant", "In Munich then.")])
    assert user_model_meta("as my intent card says")
    assert parse_action('{"action": "follow_up", "say": "and tomorrow?"}') == dict(action="follow_up", say="and tomorrow?")
    assert parse_action("garbage")["action"] == "end"


def test_heard_never_contains_thinking(env):
    """(hard requirement): the user model hears the user's words and the assistant's spoken reply only."""
    from rtstream import closed_loop as cl
    tok, I, stok = env
    m = machine(env)
    while not m.input_complete:
        m.pending_env()
        m.on_model(I.sleep_k[1])
    m.pending_env()
    m.on_model(I.t)
    for t in tok.encode(" zebrasecret plan", add_special_tokens=False):
        m.on_model(t)
    m.on_model(I.end)
    m.pending_env()
    m.on_model(I.r)
    for t in tok.encode(" The answer is five.", add_special_tokens=False):
        m.on_model(t)
    h = cl.heard(m, tok)
    text = " ".join(x for _, _, x in h)
    assert "zebrasecret" not in text and "The answer is five." in text
    assert {who for _, who, _ in h} <= {"User", "Assistant"}
    msgs = cl.user_prompt(dict(goal="g"), "reply_end", h, ["um, yes"], asked=["Can you shorten it?"])
    assert "zebrasecret" not in msgs[1]["content"] and "You already asked: Can you shorten it?" in msgs[1]["content"]


class _E:
    def __init__(self, sid, fus, turns=None):
        self.spec = dict(id=sid, card=dict(follow_ups=fus))
        self.turns = turns or []


def test_policy_budget_repeat_and_end_kinds():
    """fixes 1 and 2: follow-up slots from the card, answers free, near-duplicates resampled then ended,
    ends split into a spoken closing (then a silent end) or a silent stop."""
    from rtstream import closed_loop as cl
    e = _E("a", ["clarify the setting"])
    a = cl.policy([(e, "reply_end", [])], [dict(action="follow_up", say="Where is the story set?")], None)[0]
    assert a["action"] == "follow_up" and a["form"] == "question" and e._cl_policy["used"] == 1
    e.turns.append(dict(action="follow_up", say="Where is the story set?"))
    a = cl.policy([(e, "question", [])], [dict(action="answer", say="Um, in Paris.")], None)[0]
    assert a["action"] == "answer" and a["form"] == "answer" and e._cl_policy["used"] == 1
    a = cl.policy([(e, "reply_end", [])], [dict(action="follow_up", say="I think the hero is too calm, honestly.")], None)[0]
    assert a["forced"] == "budget" and a["action"] in ("closing", "end") and a["model_action"] == "follow_up"
    # repeat: resampled once, still a repeat -> end
    e2 = _E("b", ["x", "y", "z"], [dict(action="follow_up", say="Can you explain the overfitting part again?")])
    calls = []

    def again(items, attempt=0):
        calls.append(attempt)
        return [dict(action="follow_up", say="Can you explain the overfitting part again please?")]
    a = cl.policy([(e2, "reply_end", [])], [dict(action="follow_up", say="Can you explain the overfitting part again?")],
                  again)[0]
    assert calls == [1] and a["forced"] == "repeat" and a["resampled"]
    # after a spoken closing the next trigger ends silently
    e3 = _E("c", [])
    kinds = set()
    for k in range(40):
        e3 = _E(f"c{k}", [])
        a = cl.policy([(e3, "reply_end", [])], [dict(action="end", say="")], None)[0]
        kinds.add(a["end_kind"])
        if a["end_kind"] == "closing":
            assert a["action"] == "closing" and a["say"] and a["form"] == "closing"
            b = cl.policy([(e3, "reply_end", [])], [dict(action="follow_up", say="One more thing?")], None)[0]
            assert b["action"] == "end" and b["forced"] == "after_closing"
        else:
            assert a["action"] == "end" and a["say"] == ""
    assert kinds == {"closing", "stop"}


def test_turn_forms():
    from rtstream import closed_loop as cl
    assert cl.turn_form("reply_end", "follow_up", "Can you make it shorter?") == "question"
    assert cl.turn_form("reply_end", "follow_up", "Please add a moral at the end.") == "request"
    assert cl.turn_form("reply_end", "follow_up", "I think the Great Pyramid is the most impressive.") == "opinion"
    assert cl.turn_form("reply_end", "follow_up", "Okay, great, thanks!") == "closing"
    assert cl.turn_form("question", "answer", "Let's go with personal loss.") == "answer"
