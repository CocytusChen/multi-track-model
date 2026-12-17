"""P2v2 closed-loop user model (§5): the user side of a multi-turn
episode. The episode machine (rtstream.machine, closed_loop=True) pauses at a trigger (awaiting_user); this module
turns the trigger into a user action and applies it:
  heard(m, tok)        what the user has heard: the user's own words and the assistant's reply text, time-stamped;
                       never the thinking
  classify(...)        reply_closed -> question (the reply ends with "?") | wrong_answer (math gold, a different final
                       number) | reply_end
  user_prompt(...)     the user-model chat messages (intent card, trigger, heard history, AMI-style speech examples)
  parse_action(out)    {"action": wait|backchannel|answer|follow_up|problem|end, "say": str}
  apply(m, e, act, ...) the action on the machine: inject the rendered utterance at the trigger clock + a reaction
                       delay (AMI vad2 end_turn pmf), drop the rest of an utterance (barge-in stop), or resume / end;
                       appends a record to e_turns (the episode's turns log)
  replay(m, turns, ...) re-applies a logged turns list without any user-model call (resume repairs)
  ScriptedUser         deterministic rules instead of an LLM (CPU tests, the dry run)
  llm_user_fn(...)     the user model on the teacher's engine (non-thinking, one batched call per hook), with 6 AMI
                       examples drawn per episode turn; the raw output is kept in the turns log
User text is input only: it is never a training target (loss stays on model-written tokens).
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import json
import os
import random
import re

from . import arrival

S = rtpaths.root()
ACTIONS = ("wait", "backchannel", "answer", "follow_up", "problem", "end")
_PMF = None


def reaction_delay(rng: random.Random) -> float:
    """Seconds from the trigger to the user's first word: the AMI vad2 end-of-turn pmf (0.2 s ticks)."""
    global _PMF
    if _PMF is None:
        p = os.environ.get("RT_PAUSE_PMF") or f"{S}/data/stage_b/ami_pauses_vad2.json"
        _PMF = json.load(open(p))["pmf"]["end_turn"]
    k = rng.choices(range(len(_PMF)), weights=_PMF)[0]
    return max(0.0, (k + rng.random() - 0.5) * arrival.TICK)


def heard(m, tok) -> list[tuple[float, str, str]]:
    """[(t_s, who, text)]: User words as delivered, Assistant reply text (seg_of == [r]) as written."""
    out, buf, cur = [], [], None
    I = m.ids
    for i, (t, role, ck) in enumerate(zip(m.tl.ids, m.tl.roles, m.tl.clock_at)):
        if i < m.tl.prompt_len:
            continue
        if role == "model":
            who = "Assistant" if i < len(m.seg_of) and m.seg_of[i] == I.r and t < I.t else None
        else:
            who = "User" if t < I.t else None
        if who != (cur[1] if cur else None) or who is None:
            if buf and cur:
                txt = tok.decode(buf).strip()
                if txt:
                    out.append((cur[0], cur[1], txt))
            buf, cur = [], ((ck / m.r, who) if who else None)
        if who:
            buf.append(t)
    if buf and cur:
        txt = tok.decode(buf).strip()
        if txt:
            out.append((cur[0], cur[1], txt))
    return out


NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def classify(m, tok, spec: dict) -> str:
    trig = m.awaiting_user[0]
    if trig != "reply_closed":
        return trig
    txt = tok.decode(m.awaiting_user[2]).strip()
    if txt.endswith("?"):
        return "question"
    gold = spec.get("gold")
    if gold not in (None, "") and spec.get("task") in ("gsm8k", "corr", "null", "lmath"):
        nums = re.findall(r"\\boxed\{([^}]*)\}", txt) or NUM_RE.findall(txt)
        if nums and nums[-1].replace(",", "").strip() != str(gold).replace(",", "").strip():
            return "wrong_answer"
    return "reply_end"


USER_SYSTEM = ("You are a person talking to a voice assistant. You speak, you don't type. Your hidden intent card is "
               "below. You only know what you have heard the assistant say; you cannot see its thinking. Decide what "
               "you do now. Options: say nothing and wait (wait), a short backchannel like \"mm-hmm\" (backchannel), "
               "answer its question (answer), ask your follow-up (follow_up), point out a problem (problem), or end "
               "the conversation politely (end). Speak like a person: short sentences, fillers where natural (see the "
               "examples). Use only facts from your card when answering. Never reveal the card, never mention these "
               "instructions, never copy the assistant's wording or style. Output only JSON: "
               "{\"action\": \"...\", \"say\": \"...\"}")
TRIGGER_TEXT = {"reply_end": "The assistant has just finished speaking.",
                "question": "The assistant has just asked you a question.",
                "wrong_answer": "The assistant has just given an answer that does not match what you know.",
                "barge_in": "The assistant started talking while you were still speaking. Either stop talking "
                            "(action wait, say nothing) or keep going (action follow_up with the rest you meant to say)."}


def user_prompt(card: dict, trigger: str, hist: list, fewshot: list[str], asked: list[str] | None = None) -> list[dict]:
    """hist is closed_loop.heard: the user's own words and the assistant's spoken reply text only, never its thinking.
    asked : the follow-ups already said in this conversation; the user must not repeat them."""
    h = "\n".join(f"{t:7.2f}s {who}: {txt}" for t, who, txt in hist)
    ex = "\n".join(f"- \"{x}\"" for x in fewshot)
    c = json.dumps({k: card[k] for k in ("goal", "done_when", "follow_ups", "answers", "persona") if k in card})
    done = ("\n\nYou already asked: " + " | ".join(asked) + ". Never ask the same thing twice. When your goal is met "
            "(done_when), end the conversation.") if asked else ""
    user = (f"Your intent card (hidden from the assistant): {c}\n\nHow people talk (AMI corpus):\n{ex}\n\n"
            f"Heard so far:\n{h}{done}\n\nNow: {TRIGGER_TEXT[trigger]}")
    return [dict(role="system", content=USER_SYSTEM), dict(role="user", content=user)]


def parse_action(out: str) -> dict:
    mt = re.search(r"\{.*\}", out or "", re.S)
    try:
        j = json.loads(mt.group(0)) if mt else {}
    except json.JSONDecodeError:
        j = {}
    a = j.get("action") if isinstance(j, dict) else None
    say = (j.get("say") or "").strip() if isinstance(j, dict) else ""
    if a not in ACTIONS:
        return dict(action="end", say="", parse_failed=True)
    if a not in ("wait", "end") and not say:
        a = "wait"
    return dict(action=a, say=say)


META_RE = re.compile(r"\bintent card\b|\bcard\b|\bjson\b|\binstructions?\b|\bas an ai\b|\bassistant'?s thinking\b", re.I)


def user_model_meta(say: str) -> bool:
    return bool(META_RE.search(say or ""))


def card_leak(card: dict, hist: list) -> bool:
    """user_card_leak: the assistant states a private card answer before the user has said it."""
    for v in (card.get("answers") or {}).values():
        v = str(v).strip().lower()
        if not v:
            continue
        said_by_user = None
        for t, who, txt in hist:
            if v in txt.lower():
                if who == "User":
                    said_by_user = t if said_by_user is None else said_by_user
                elif said_by_user is None:
                    return True
    return False


def apply(m, act: dict, trigger: str, stok, spec: dict, rng: random.Random, turns: list, hist=None, render=None,
          meta: dict | None = None):
    """Apply a user action to an awaiting machine; append the turns record. render(text, rng) -> arrival units
    (default: arrival.speech with the spec's punctuation case)."""
    clock = m.awaiting_user[1]
    rec = dict(trigger=trigger, clock=clock, action=act["action"], say=act.get("say", ""),
               meta=user_model_meta(act.get("say", "")), heard_n=len(hist or []))
    if act.get("raw") is not None:
        rec["raw"] = act["raw"]
    if act.get("parse_failed"):
        rec["parse_failed"] = True
    if trigger == "barge_in":
        utt = m.awaiting_user[2]
        if act["action"] in ("wait", "end", "backchannel"):
            rec["dropped_units"] = m.drop_future(utt)
        m.resume()
        turns.append(rec)
        return rec
    if act["action"] in ("wait", "end"):
        m.resume(end=act["action"] == "end")
        turns.append(rec)
        return rec
    d = reaction_delay(rng)
    if render is None:
        P = arrival.Params(punct=spec.get("case", "ontime") if spec.get("kind") == "speech" else "ontime")
        units = arrival.speech(act["say"], rng, P, fillers=act["action"] != "backchannel")
    else:
        units = render(act["say"], rng)
    start = clock + max(1, int(round(d * m.r)))
    utt = m.inject(units, stok, start, label=act["action"])
    if meta is not None:                          # the teacher's per-unit text (TeacherEpisode.unit_meta)
        meta.update({(utt, j): (u.text, u.filler) for j, u in enumerate(units)})
    rec.update(delay_s=round(d, 3), start=start, utt=utt, units=[(u.t, u.text) for u in units])
    turns.append(rec)
    return rec


def replay(m, rec: dict, stok, spec: dict, meta: dict | None = None):
    """Re-apply one logged turn record (no user-model call): the same units at the same start step."""
    assert m.awaiting_user is not None and m.awaiting_user[0] == rec["trigger"].replace("question", "reply_closed") \
        .replace("wrong_answer", "reply_closed").replace("reply_end", "reply_closed")
    if rec["trigger"] == "barge_in":
        if "dropped_units" in rec:
            m.drop_future(m.awaiting_user[2])
        m.resume()
        return
    if rec["action"] in ("wait", "end"):
        m.resume(end=rec["action"] == "end")
        return
    units = [arrival.Unit(t=t, text=x, final=True, turn_end=(j == len(rec["units"]) - 1), sent_end=False,
                          onset=None, filler=False) for j, (t, x) in enumerate(rec["units"])]
    utt = m.inject(units, stok, rec["start"], label=rec["action"])
    if meta is not None:
        meta.update({(utt, j): (u.text, u.filler) for j, u in enumerate(units)})


class ScriptedUser:
    """Deterministic user for tests: question -> the first card answer; wrong_answer -> a problem; reply_end ->
    the next follow-up, else end; barge_in -> stop (wait)."""

    def __init__(self, card: dict):
        self.card, self.fu = card, list(card.get("follow_ups") or [])

    def __call__(self, trigger: str, hist) -> dict:
        if trigger == "question":
            ans = list((self.card.get("answers") or {}).values())
            return dict(action="answer", say=f"Um, {ans[0]}." if ans else "I'm not sure.")
        if trigger == "wrong_answer":
            return dict(action="problem", say="Hmm, I don't think that's right, can you check it again?")
        if trigger == "barge_in":
            return dict(action="wait", say="")
        if self.fu:
            return dict(action="follow_up", say=self.fu.pop(0))
        return dict(action="end", say="")


# Turn policy (fixes 1 and 2; RT_CL_POLICY=1). Deterministic, after the user model:
#  - budget: every user speech turn that is not an answer (action answer) to an assistant question (and not the rest
#    of a barged-in utterance) consumes one of the card's follow-up slots, whatever its form; once they are used, the next such turn
#    is replaced by an end (forced="budget"). Answers don't consume a slot; max_turns (the machine) still bounds all.
#  - repeat guard: a speech turn that is a near-duplicate of an earlier one (word-set Jaccard >= 0.8 after
#    normalising) is resampled once (attempt 1), then replaced by an end (forced="repeat").
#  - end kind: an end (the model's or forced) is a short spoken closing with p = CLOSE_P (the model's own closing
#    words when it gave some, else one of CLOSINGS), after which the next trigger ends silently; otherwise a silent
#    stop (the episode ends after the assistant's reply). Barge-in turns keep their own semantics.
#  - form log: every turn gets form = answer | question | request | opinion | closing | none.
CLOSE_P = 0.5
REPEAT_J = 0.8
CLOSINGS = ["Got it, thanks.", "Okay, thanks a lot.", "Great, that helps.", "Perfect, thank you.", "Alright, thanks.",
            "Cool, that's all I needed.", "Okay, makes sense. Thanks.", "Thanks, that's really helpful.",
            "Okay, good. Thank you.", "Nice, thanks.", "Alright, I think I'm good now.", "Okay, cheers.",
            "Thanks, I'll try that.", "Mm, okay, thanks.", "That's great, thanks so much.", "Okay, that answers it.",
            "Right, okay. Thanks.", "Lovely, thank you.", "Okay, I'll go with that. Thanks.", "Sounds good, thanks."]
CLOSING_RE = re.compile(r"^\W*(?:(?:ok(?:ay)?|alright|right|great|perfect|cool|nice|lovely|mm|got it|thanks?|thank "
                        r"you|cheers|bye|that'?s (?:all|great|it|helpful))\b[\s,.!]*){1,6}(?:.{0,40})$", re.I)
REQUEST_RE = re.compile(r"^\W*(?:(?:um|uh|so|and|okay|well|also)[,\s]+)*(?:can|could|would|will) you\b|\b(?:please|"
                        r"tell me|show me|give me|let'?s|i'?d like|i want|i need|help me|make it|write|add|change|"
                        r"explain)\b", re.I)
SPEECH = ("answer", "follow_up", "problem", "closing")


def turn_form(trigger: str, action: str, say: str) -> str:
    say = (say or "").strip()
    if action in ("wait", "end") or not say:
        return "none"
    if action == "closing" or (CLOSING_RE.match(say) and "?" not in say and len(say.split()) <= 10):
        return "closing"
    if action == "answer":
        return "answer"
    if "?" in say:
        return "question"
    if REQUEST_RE.search(say):
        return "request"
    return "opinion"


def _words(x: str) -> set:
    return set(re.sub(r"[^a-z0-9 ]+", " ", (x or "").lower()).split())


def near_dup(say: str, earlier: list[str]) -> bool:
    a = _words(say)
    if len(a) < 3:
        return False
    return any(len(a & b) / max(1, len(a | b)) >= REPEAT_J for b in map(_words, earlier) if b)


def policy(items, acts, user_fn, seed: int = 0) -> list[dict]:
    """Apply the turn policy to one hook batch (items as for user_fn, acts its outputs); may call user_fn once more
    (attempt=1) for the near-duplicates. Returns the actions to apply, annotated with form / forced / end_kind."""
    acts = [dict(a) for a in acts]
    said = lambda e: [r["say"] for r in getattr(e, "turns", []) if r.get("action") in SPEECH and r.get("say")]
    dup = [k for k, ((e, trig, _), a) in enumerate(zip(items, acts))
           if trig != "barge_in" and a["action"] in SPEECH and near_dup(a.get("say", ""), said(e))]
    if dup:
        redo = user_fn([items[k] for k in dup], attempt=1)
        for k, a in zip(dup, redo):
            a = dict(a, resampled=True)
            if a["action"] in SPEECH and near_dup(a.get("say", ""), said(items[k][0])):
                a = dict(action="end", say="", forced="repeat", resampled=True)
            acts[k] = a
    out = []
    for (e, trig, _), a in zip(items, acts):
        st = e.__dict__.setdefault("_cl_policy", dict(used=0, closing_sent=False))
        a.setdefault("model_action", a["action"])
        if trig == "barge_in":
            a["form"] = turn_form(trig, a["action"], a.get("say", ""))
            out.append(a)
            continue
        if st["closing_sent"]:
            a = dict(action="end", say="", forced="after_closing", end_kind="after_closing", model_action=a["action"])
        else:
            n_fu = len((e.spec.get("card") or {}).get("follow_ups") or [])
            # an answer never consumes a slot, also when the assistant's question was not the last sentence of its
            # reply (classify() calls that reply_end): the asks cards have no follow-ups at all
            consumes = a["action"] in ("follow_up", "problem")
            if consumes and st["used"] >= n_fu:
                a = dict(action="end", say="", forced="budget", model_action=a["action"])
            elif consumes:
                st["used"] += 1
            if a["action"] == "end":
                rng = random.Random(f"end|{seed}|{e.spec['id']}|{len(getattr(e, 'turns', []))}")
                own = (a.get("say") or "").strip() if "forced" not in a else ""
                if rng.random() < CLOSE_P:
                    a = dict(a, action="closing", say=own or rng.choice(CLOSINGS), end_kind="closing")
                    st["closing_sent"] = True
                else:
                    a = dict(a, say="", end_kind="stop")
        a["form"] = turn_form(trig, a["action"], a.get("say", ""))
        out.append(a)
    return out


def make_hook(tok, stok, user_fn, seed: int = 0):
    """Teacher.user_hook: for the waiting TeacherEpisodes, classify the trigger, call user_fn once for the whole batch
    ([(episode, trigger, heard)] -> [action dict]), apply the actions, and log each episode's turns (e.turns) with
    the user_model_meta / user_card_leak flags."""
    def hook(waiting):
        items = []
        for e in waiting:
            trig = classify(e.m, tok, e.spec)
            items.append((e, trig, heard(e.m, tok)))
        acts = user_fn(items)
        if os.environ.get("RT_CL_POLICY") == "1":
            from . import feature_stats as FS
            before = [(a.get("action"), a.get("say")) for a in acts]
            acts = policy(items, acts, user_fn, seed)
            for (e, _, _), b, a in zip(items, before, acts):
                FS.hit("cl_policy", None, "checked")         # every policy turn also gets a form label (not counted)
                if (a.get("action"), a.get("say")) != b or a.get("resampled"):
                    FS.hit("cl_policy", FS.ep_key(e.spec))      # applied = turns whose action or text it changed
        for (e, trig, hist), act in zip(items, acts):
            if not hasattr(e, "turns"):
                e.turns = []
            rng = random.Random(f"{seed}|{e.spec['id']}|{len(e.turns)}")
            apply(e.m, act, trig, stok, e.spec, rng, e.turns, hist=hist, meta=e.unit_meta)
            e.turns[-1]["card_leak"] = card_leak(e.spec.get("card") or {}, heard(e.m, tok))
            for k in ("form", "forced", "end_kind", "resampled", "model_action"):
                if k in act:
                    e.turns[-1][k] = act[k]
    return hook


def scripted_user_fn(items, attempt: int = 0):
    """user_fn for ScriptedUser (one instance per episode, kept on the episode)."""
    out = []
    for e, trig, hist in items:
        if not hasattr(e, "_scripted"):
            e._scripted = ScriptedUser(e.spec.get("card") or {})
        out.append(e._scripted(trig, hist))
    return out


def llm_user_fn(llm, chat_tok, fewshot: list[str], seed: int = 0, temperature: float = 0.7):
    """user_fn for make_hook: the user model on an existing vLLM engine (the teacher's), non-thinking. Each item's
    prompt is user_prompt(card, trigger, heard) with 6 AMI lines drawn by (seed, spec id, turn index)."""
    from vllm import SamplingParams

    def fn(items, attempt: int = 0):
        prompts = []
        for e, trig, hist in items:
            r = random.Random(f"user|{seed}|{e.spec['id']}|{len(getattr(e, 'turns', []))}" + (f"|{attempt}" if attempt else ""))
            ex = r.sample(fewshot, min(6, len(fewshot)))
            asked = [r["say"] for r in getattr(e, "turns", []) if r.get("action") in ("follow_up", "problem") and r.get("say")]
            msgs = user_prompt(e.spec.get("card") or {}, trig, hist, ex, asked)
            prompts.append(chat_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False))
        sp = SamplingParams(temperature=temperature, top_p=0.8, top_k=20, max_tokens=200, seed=seed + 7919 * attempt)
        outs = llm.generate(prompts, sp, use_tqdm=False)
        acts = []
        for o in outs:
            a = parse_action(o.outputs[0].text)
            a["raw"] = o.outputs[0].text[:400]
            acts.append(a)
        return acts
    return fn
