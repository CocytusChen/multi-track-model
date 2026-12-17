"""Exp 02 P2 rejection filter (decision 4). Content only; timing and behaviour are never filter criteria.
  gsm8k  the final answer is correct (gold)
  corr   the final answer adopts the correction (= the corrected gold)
  null   the final answer is unchanged (= gold)
  RT_ANSWER_REF=offline2 (the P2v2 full run): gsm8k / null / corr compare the final answer
         with the teacher's own offline answers to the full final question (spec["offline_ref"], 2 samples; for corr
         the changed question) instead of the gold: kept if it equals either, even if both are wrong; no offline answer
         -> rejected. A spec with answer_ref="offline2" uses the rule without the flag (later reads of the data).
         lmath keeps lmath_ok against the MATH gold.
  dolly  every constraint is met; the constraint-type distribution is reported before and after filtering
Also dropped: overlong or unfinished episodes. Writes accepted.jsonl (episode ids) and filter.json (stats) to the
first DIR. Usage (vLLM venv): PYTHONPATH=. python -m rtstream.p2_filter DIR [DIR ...]
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys
from functools import lru_cache

from .teacher_rules import (CANT_TELL_CUE, EARLY_STUB_CUE, cant_tell_enabled, clarification, early_stub_enabled,
                            garble1)



_CHK = {}



def _word_split(left: str, right: str) -> bool:
    """(RT_JOIN_LETTER=1): an arrival inside a word ("mar" + "bles"): the letters on both sides form a known
    word and at least one side is not a word on its own; "15 min" + "The user" (two words) stays apart."""
    import re
    a, b = re.search(r"[A-Za-z]+$", left), re.match(r"[A-Za-z]+", right)
    if not a or not b:
        return False
    lw, rw = a.group(0).lower(), b.group(0).lower()
    return _known(lw + rw) and not (_known(lw) and _known(rw))


def stream_text(d, tok, kinds) -> str:
    """Text of the model tokens of the given kinds. With RT_CLEAN5 (the 50% review: "(15 min" | "The user corrected"
    decoded as "minThe user", so no \\b before "the user" and meta_reply missed it), separate segments are joined with a
    space where neither side has whitespace; otherwise the old plain decode."""
    import os
    kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    pos = [i for i, k in enumerate(d["kinds"]) if k in kinds]
    if os.environ.get("RT_CLEAN5", "0") != "1":
        return tok.decode([d["ids"][i] for i in pos])
    out, run, last = [], [], None
    for i in pos:
        if last is not None and i != last + 1 and run:
            out.append(tok.decode(run))
            run = []
        run.append(d["ids"][i])
        last = i
    if run:
        out.append(tok.decode(run))
    text = ""
    join_digit = os.environ.get("RT_JOIN_DIGIT", "0") == "1"
    join_letter = os.environ.get("RT_JOIN_LETTER", "0") == "1"
    for x in out:
        if text and not text[-1:].isspace() and not x[:1].isspace():
            # (RT_JOIN_DIGIT=1): an arrival inside a number ("199" + "9") or before its punctuation ("24" +
            # ",") is not a word gap; the ids have no space there
            if not (join_digit and text[-1:].isdigit() and (x[:1].isdigit() or x[:1] in ",.;:")) \
                    and not (join_letter and _word_split(text, x)):
                text += " "
        text += x
    return text

def _num(x: str):
    """A numeric value from an answer string ('28 3/16', '28\\frac{3}{16}', '$1,200', '12.50'); None if not numeric."""
    import re
    from fractions import Fraction
    t = x.replace(",", "").replace("$", "").replace("\\!", "").strip()
    t = re.sub(r"\\(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}", r" \1/\2", t)
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)?\s*(?:(-?\d+)/(\d+))?\s*[a-zA-Z%]*\.?\s*", t)
    if not m or (m.group(1) is None and m.group(2) is None):
        return None
    v = Fraction(m.group(1)) if m.group(1) else Fraction(0)
    if m.group(2):
        v += Fraction(int(m.group(2)), int(m.group(3)))
    return v


def same_num(a: str, b: str) -> bool:
    from smodel.rl.episodes import same_answer
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return na == nb
    return bool(same_answer(a, b, "gsm8k"))


def explicit_answer(text: str):
    """The last explicit answer statement: \\boxed{X}, or 'final answer is X' / 'the answer is X' (a number)."""
    import re
    hits = []
    for m in re.finditer(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text):
        hits.append((m.end(), m.group(1)))
    for m in re.finditer(r"(?:final answer|the answer)\s*(?:is|should be|would be|:)\s*\**\$?\s*(-?[\d,]+(?:\.\d+)?(?:\s+\d+/\d+)?)", text, re.I):
        hits.append((m.end(), m.group(1)))
    return max(hits)[1] if hits else None


INFLATION_MAX = 2.0
NUM_RE = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?"


def _nums(text: str) -> set:
    import re
    out = set()
    for x in re.findall(NUM_RE, text):
        v = _num(x.rstrip(",."))
        if v is not None:
            out.add(v)
    return out


def unfounded_says(d, tok, strict: bool = False) -> list:
    """Arm B acknowledgement / progress sentences (no unfounded answer in a progress sentence).
    Default: the sentence states the episode's final answer while neither the user text delivered before it, the
    thinking before it, nor earlier reply text contains that number. strict=True (a statistic): any number the
    sentence introduces (also a step it computes itself, e.g. "3 x 16 = 48")."""
    bad = []
    final = None
    if not strict and d["spec"]["task"] != "dolly":
        from smodel.rl.episodes import stream_answer
        fa = stream_answer([stream_text(d, tok, "reply")], "gsm8k")
        final = _num(fa) if fa else None
        if final is None:
            return bad
    for kind, i0, i1 in d.get("says") or []:
        if i1 is None:
            continue
        said = _nums(tok.decode(d["ids"][i0:i1]))
        if not strict:
            said = {x for x in said if x == final}
        if not said:
            continue
        user = tok.decode([t for t, r in zip(d["ids"][d["prompt_len"]:i0], d["roles"][d["prompt_len"]:i0])
                           if r != "model" and t < 151669])
        think = tok.decode([t for t, k in zip(d["ids"][:i0], d["kinds"][:i0]) if k == "think"])
        earlier = tok.decode([t for t, k in zip(d["ids"][:i0], d["kinds"][:i0]) if k == "reply"])
        if said - _nums(user) - _nums(think) - _nums(earlier):
            bad.append((kind, i0))
    return bad


# v3 item b (from the quick check v2 reading)
DETAIL_MIN_WORDS = 20
VACUOUS_RE = (r"\bI(?:'ll| will| am going to) (?:now )?(?:finish|continue|complete|proceed with|resume) (?:the|my) "
              r"(?:answer|response|reply)\b|\blet'?s (?:proceed|continue)\b|\bI(?:'ll| will) (?:count|check) .{0,30}\bin my "
              r"(?:answer|response|reply)\b|\bI will finish\b")
META_REPLY_RE = (r"self-check|not a response to|\bwait for the (?:next|rest|full)\b|\b(?:the|my) (?:instructions?|system "
                 r"prompt)\b|\bas an ai\b|\bthe assistant\b|" + r"\bthe user(?:'s)?\b(?! (?:interface|experience|manual|base|name|account|agent)s?\b)")
# (the user's calibration): a reply that calls the user "the user" (third person) is meta talk; counted
# separately as third_person_user


# (B7, review 26 Nov: renamed; the name THIRD_PERSON_RE is rebound below to the reply_third_person regex, so
# third_person_count raised "cannot process flags argument with a compiled pattern")
THIRD_PERSON_COUNT_RE = r"\bthe user(?:'s)?\b(?! (?:interface|experience|manual|base|name|account|agent)s?\b)"


def third_person_count(d, tok) -> int:
    import re
    reply = stream_text(d, tok, "reply")
    return len(re.findall(THIRD_PERSON_COUNT_RE, reply, re.I))


# v4 : spoken replies in plain sentences, the result said in words (a final \boxed{} is allowed for
# extraction); planning to ask the user / talk about the instructions in the thinking is filtered
LIST_RE = r"(?m)^\s*(?:\d+[.)]|[-*\u2022])\s+\S"
LATEX_RE = r"\\(?:frac|dfrac|times|cdot|div|left|right|text|sqrt|quad|begin)\b|\$\$|\\\[|\\\(|\*\*"
META_THINK_RE = (r"\b(?:ask|prompt)\b[^.?!\n]{0,40}\b(?:clarif\w*|more (?:details|info\w*)|the (?:full|rest|complete)|"
                 r"(?:if|whether) (?:they|the user) need)|\bfurther assistance\b|\b(?:the|my) (?:instructions?|system "
                 r"prompt|guidelines)\b|\bthe assistant\b|\bI should ask\b")


_SPANS = None


@lru_cache(maxsize=4)
def _cue_spans(early, cant_tell):
    cues = ([EARLY_STUB_CUE] if early else []) + ([CANT_TELL_CUE] if cant_tell else [])
    return {span for cue in cues for span in _sixgrams(cue)}


def _sixgrams(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return (" ".join(words[i:i + 6]) for i in range(len(words) - 5))


def prompt_spans() -> set:
    """6-word spans of every instruction text the teacher may see (system prompts, cues, budget wording)."""
    global _SPANS
    if _SPANS is None:
        from . import teacher as T
        texts = [T.SYS, T.SYS2, T.SYS3, T.BUDGET_SYS, T.REPLY_GENERAL, T.REPLY_STYLE3, T.RESUME, T.RESUME3, T.REVISE,
                 T.REVISE3, T.REMARK_CUE4, T.REPLY4_MATH_V4, T.REPLY4_MATH_V46, T.RESUME4_MATH, T.RESUME4_CORR, T.FPLAN_CUE, T.FPLAN_CUE_V5, T.FPLAN_CUE_V7, *T.FSEG_CUE.values(),
                 T.REPLY4_GENERAL, T.META4 or "", *T.REPLY_MATH.values(),
                 *T.SYS4_TEXT.values(), *T.B_CUE3.values(), "(Answer aloud in plain sentences, the way you would say it; "
                 "say the result in words.)", "(The user just added:"]
        if T.COLLIDE:
            texts.extend([T.REPLY4_COLLISION_MATH, T.REPLY4_COLLISION_GENERAL])
        _SPANS = {span for text in texts for span in _sixgrams(text)}
    cues = _cue_spans(early_stub_enabled(), cant_tell_enabled())
    return _SPANS | cues if cues else _SPANS


def recites_prompt(text: str) -> bool:
    sp = prompt_spans()
    return any(span in sp for span in _sixgrams(text))


FORMAT_CONSTRAINTS = ("detectable_format:", "length_constraints:number_paragraphs", "length_constraints:nth_paragraph",
                      "combination:", "detectable_content:postscript")


def format_requested(spec) -> bool:
    """Dolly items whose constraints ask for a written layout (bullets, sections, JSON, paragraphs, ...): the
    spoken-style rules (no lists / markdown) do not apply to them."""
    return spec.get("task") == "dolly" and any(c["id"].startswith(FORMAT_CONSTRAINTS) for c in spec.get("constraints", []))


# (RT_UNIMATH_GATE=1, future math cells): the adopted unicode-math rule (a3) as a filter reject
UNIMATH_GATE = __import__("os").environ.get("RT_UNIMATH_GATE", "0") == "1"


def spoken_defect(d, tok) -> str | None:
    import re
    sp = d["spec"]
    model_text = stream_text(d, tok, ("think", "reply"))
    if recites_prompt(model_text):
        return "prompt_recital"          # v4: any 6-word span of an instruction text in the model's own tokens
    reply = stream_text(d, tok, "reply")
    body = re.sub(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}", " ", reply)
    if (re.search(LIST_RE, body) or re.search(LATEX_RE, body) or (clean5() and re.search(DMATH_RE, body))) \
            and not format_requested(sp):
        return "markdown_latex"
    if sp.get("lmath_v2"):
        from . import feature_stats as FS
        FS.hit("latex_gate_lmath_v2", FS.ep_key(sp))      # applied = lmath v2 episodes checked
        if latex_ext_hits(reply):
            FS.hit("latex_gate_lmath_v2", FS.ep_key(sp), "fired")
            return "markdown_latex"      # (b): lmath keeps no math LaTeX at all (the extended detector)
    if UNIMATH_GATE and sp["task"] in ("gsm8k", "null", "corr", "lmath"):
        from . import feature_stats as FS
        from .reject_rules import unimath_hits
        FS.hit("unimath_gate", FS.ep_key(sp))                 # applied = math episodes checked
        if unimath_hits(reply):
            FS.hit("unimath_gate", FS.ep_key(sp), "fired")
            return "unicode_math"            # a3; rejected here, so p2_build's round 1 resamples the spec
    if clean5() and sp["task"] != "dolly" and re.search(HEDGE_RE, reply, re.I):
        return "reply_hedges"
    ev = (sp.get("event_text") or "").strip().rstrip(".!").lower()
    if clean5() and sp.get("event_sem") == "irrelevant" and len(ev) >= 12 and ev in reply.lower():
        return "reply_parrots_remark"           # 50% review: the reply repeats the user's remark as its own words
    if sp["task"] != "dolly" and d.get("box_unspeakable"):
        return "result_only_in_box"         # the boxed answer was not plain, so it was not spoken
    if sp["task"] != "dolly" and d.get("box_answer") is not None and not answer_spoken(reply, d["box_answer"]):
        return "result_only_in_box"         # the stripped reply no longer says the answer
    if sp["task"] in ("gsm8k", "null", "corr", "lmath"):
        from . import feature_stats as FS
        FS.hit("slot_rule", FS.ep_key(sp), "checked")
        if answer_slot_empty(final_reply(d, tok) or reply):
            FS.hit("slot_rule", FS.ep_key(sp))           # applied = episodes rejected
            return "answer_slot_empty"      # "He earns dollars every week." / "The final answer is."
    if sp["task"] != "dolly":
        boxes = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", reply)
        if boxes:
            v = _num(boxes[-1])
            said = _nums(body)
            if v is not None and v not in said:
                return "result_only_in_box"
    think = stream_text(d, tok, "think")
    if d.get("fmt_mode"):
        # v4.7: planning thoughts check the reply against the request's instructions by design ("Check: the reply so
        # far meets the instructions: 1 bullet point ..."); meta talk is judged on the other thinking only
        for p in plan_texts(d, tok):
            think = think.replace(p, " ")
    if re.search(META_THINK_RE, think, re.I):
        return "meta_think"
    return None


def reply_words(text: str) -> list:
    import re
    text = re.sub(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
    return re.findall(r"[A-Za-z0-9]+", text)


def reply_defect(d, tok, *, ask_only=False) -> str | None:
    """box_only: a math reply that is (almost) only the boxed answer; detail_ignored: the user asked for detailed
    steps and the reply has fewer than DETAIL_MIN_WORDS words besides the box; vacuous_reply: a reply that announces
    instead of answering ("I will finish the answer now"); meta_reply: talk about the situation, the instructions or
    the user in the third person inside the reply."""
    import re
    sp = d["spec"]
    reply = stream_text(d, tok, "reply")
    if sp["task"] != "dolly" and not ask_only:
        w = reply_words(reply)
        if len(w) < 6:
            return "box_only"
        if sp.get("detail") and len(w) < DETAIL_MIN_WORDS:
            return "detail_ignored"
    if re.search(VACUOUS_RE, reply, re.I):
        return "vacuous_reply"
    if re.search(META_REPLY_RE, reply, re.I):
        return "meta_reply"
    return None


# hallucinated instruction text that matches no prompt the teacher saw ("Then write the response",
# "continue as normal", "the rest of your thinking", ...); same class as meta-talk
TEMPLATE_RE = (r"\bcontinue as (?:before|normal)\b|\b(?:as|like) normal\b|"
               r"\b(?:the )?rest of (?:your|the) (?:response|thinking|answer|thought)\b|"
               r"\bwrite (?:your|the) (?:response|rest|answer|reply)\b|"
               r"\bif you have not (?:yet )?(?:written|answered|replied|finished)\b|\bdo so now\b|"
               r"\bin the same way as (?:a|before|above)\b|\brepeat the number once\b")


def template_spans(text: str) -> list:
    """One key per template line: the first 8 words from the template phrase on (these lines are often glued onto
    other text, so the sentence as a whole is not a stable key)."""
    import re
    out = []
    for m in re.finditer(TEMPLATE_RE, text, re.I):
        out.append(" ".join(re.findall(r"[a-z0-9']+", text[m.start():].lower())[:8]))
    return out


def template_loop(think_text: str) -> bool:
    """The same template line occurs twice or more in the thinking (a loop)."""
    c = collections.Counter(template_spans(think_text))
    return bool(c) and max(c.values()) >= 2


# v4.7 format replies: the reply must not contain reasoning about the request or its format (that belongs in the
# planning thoughts between the segments)
REPLY_THINK_RE = (r"\b(?:let me (?:check|make sure|count|think|see|verify)|I (?:need|have|should|must) to (?:make sure|check|"
                  r"count|avoid|include|use|keep|write)|the (?:user|instructions?|constraints?|request) (?:wants?|asks?|says?|"
                  r"requires?)|(?:word|sentence|paragraph) count|all (?:capital|caps|lowercase)|no commas|(?:formatting|"
                  r"format) (?:rule|instruction|requirement)s?|as (?:instructed|required|requested))\b")


def reply_thinks(d, tok) -> bool:
    import re
    if not d.get("fmt_mode"):
        return False
    reply = stream_text(d, tok, "reply")
    return bool(re.search(REPLY_THINK_RE, reply, re.I))


# v4.7 planner v6 (the user, 20 Nov): a plan should check the format / constraints or name concrete content. "Empty":
# neither a check (a number, a quoted string, or a constraint term) nor a content word from the request (counted and
# reported, not yet rejected)
PLAN_CHECK_RE = (r"\d|[\"\u201c']\w|\b(?:count|times|so far|caps|capital|upper|lower|commas?|bullets?|sections?|"
                 r"paragraphs?|sentences?|words?|letters?|title|placeholders?|quot\w*|json|postscript|p\.p?\.?s|language|"
                 r"forbidden|avoid|include|mention|end(?:s|ing)? with|start(?:s|ing)? with|dividers?|markers?|"
                 r"highlight\w*|separat\w*|limit|under|at least|exactly|remaining|still need|missing)\b")
GENERIC = {"next", "will", "write", "writing", "continue", "continuing", "provide", "add", "adding", "part", "reply",
           "response", "answer", "point", "points", "item", "items", "line", "another", "final", "last", "first",
           "second", "third", "then", "also", "more", "detail", "details", "explain", "describe", "list", "user", "this",
           "that", "with", "about", "their", "they", "what", "some", "other", "should", "would", "make", "sure"}


def plan_texts(d, tok) -> list:
    """Planning thoughts of a format reply: the thoughts written after its first reply token."""
    plans, cur = [], []
    started = False
    for t, k, c in zip(d["ids"], d["kinds"], d["clock_at"]):
        if d["input_end"] is not None and c < d["input_end"]:
            continue
        started = started or k == "reply"
        if not started:
            continue
        if k == "think":
            cur.append(t)
        elif cur:
            plans.append(tok.decode(cur).strip())
            cur = []
    if cur:
        plans.append(tok.decode(cur).strip())
    return [p for p in plans if p]


def plan_is_empty(plan: str, request: str) -> bool:
    import re
    if re.search(PLAN_CHECK_RE, plan, re.I):
        return False
    req = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", request)} - GENERIC
    return not any(w.lower() in req for w in re.findall(r"[A-Za-z]{4,}", plan))


def plan_copies_reply(d, tok) -> bool:
    """v4.7 format replies: a planning thought after the input end that is reply text (formatted like the reply:
    a list marker, << or a quote at its start, or a line that also appears verbatim in the reply)."""
    import re
    if not d.get("fmt_mode"):
        return False
    reply = stream_text(d, tok, "reply")
    norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()  # noqa: E731
    rep = norm(reply)
    from .teacher import TEMPLATE_ECHO_RE
    for p in plan_texts(d, tok):
        x = norm(p)
        if re.match(r"^(?:[*\-\u2022]\s|\d+[.)]\s|<<|[\"\u201c{\[])", x) or (len(x) >= 12 and x in rep) \
                or re.search(TEMPLATE_ECHO_RE, p, re.I):
            return True
    return False


# clean v5 (25% checkpoint review): math dollars left in a spoken reply ("$ 2 times 12 = 24 $", "$\\frac{1}{2}$";
# a currency amount "$50" is not one), and a reply that hedges on what was asked ("if the question is ...", "we'd need
# more info")
DMATH_RE = (r"\$\s+[^$\n]*?[=+\-*/][^$\n]*?\s+\$|\$\\[A-Za-z]+[^$\n]*?\$|"
            r"\$\s+\d[\d.,]*\s*(?:%|times\b|divided by\b|=)")
HEDGE_RE = (r"\bif the question is\b|\bwe(?:'d|’d| would) need more (?:info|information|details)\b|"
            r"\bdepending on what (?:you|they) (?:mean|meant|want)\b")


def clean5() -> bool:
    import os
    return os.environ.get("RT_CLEAN5", "0") == "1"


def announcement_left(d, tok) -> bool:
    """Math episodes: a thought written before the main question's last word that still announces an answer value
    unconditionally after cleaning. The 25% checkpoint of the full scale (null/67, round 1) found one:
    "Assuming the question is about | total cost, the answer would be $120." was split across two thought segments
    by an arrival, and p2_clean's derive-only rule deleted the first part with its condition."""
    if d["spec"].get("task") not in ("gsm8k", "corr", "null", "lmath") or not d.get("v4"):
        return False
    from .p2_clean import announcements, conditional, sentences, thought_segments
    last_main = max((a[0] for a in d["arrivals"] if a[1] == 0), default=None)
    if last_main is None:
        return False
    from .p2_clean import box_intents
    for seg in thought_segments(d):
        prev = ""
        for pos, text in sentences(tok, seg, d["ids"]):
            if max(d["clock_at"][q] for q in pos) >= last_main:
                prev = text
                continue
            ms = announcements(text) + box_intents(text, prev)
            if ms and not any(conditional(text, m) for m in ms):
                return True
            prev = text
    return False


def max_gram_in_window(w: list, win: int, n: int = 8) -> int:
    """The highest count of one n-gram inside any window of win words (windows step by win / 4)."""
    best = 0
    for a in range(0, max(1, len(w) - win + 1), max(1, win // 4)):
        ww = w[a:a + win]
        g = collections.Counter(" ".join(ww[i:i + n]) for i in range(max(0, len(ww) - n + 1)))
        if g:
            best = max(best, max(g.values()))
    return best


SILENT_MAX_STEPS = 50                       # 1.0 s at 50 steps / s


def silent_gap(d, tok) -> bool:
    """the listener hears nothing for more than 1.0 s while no input arrives, either between an opening
    (d["opens"], non-early) and the first reply token after it, or between two consecutive model tokens (thinking or
    reply) inside a reply turn (from a reply token to the reply's closing [/])."""
    ids, roles, kinds, clock = d["ids"], d["roles"], d["kinds"], d["clock_at"]
    end_id = tok.convert_tokens_to_ids("<|rt_end|>")
    text_in = [i for i, (t, r) in enumerate(zip(ids, roles)) if r != "model" and t < 151643]
    in_steps = [clock[i] for i in text_in]

    def input_between(a, b):
        return any(a < x <= b for x in in_steps)

    for c, end, where, early in d.get("opens", []):
        if early or end is None:
            continue
        nxt = next((ck for r, k, ck in zip(roles, kinds, clock) if r == "model" and k == "reply" and ck >= c), None)
        if nxt is not None and nxt - c > SILENT_MAX_STEPS and not input_between(c, nxt):
            return True
    in_reply, last = False, None
    for t, r, k, ck in zip(ids, roles, kinds, clock):
        if r != "model":
            continue
        if k == "reply":
            if in_reply and last is not None and ck - last > SILENT_MAX_STEPS and not input_between(last, ck):
                return True
            in_reply, last = True, ck
        elif k == "think" and in_reply:
            if last is not None and ck - last > SILENT_MAX_STEPS and not input_between(last, ck):
                return True
            last = ck
        elif t == end_id and in_reply:
            in_reply, last = False, None
    return False


# (Dolly 100% reading, checks (ii), (iii), (i); analysis/exp02/dolly_checks.py): Dolly only.
#   self_talk     spoken self-talk in the reply: >= 2 phrases ("okay, so", "alright,", "let's see", "let me check /
#                 make sure / think ...", "hmm", "wait,", "that should do it") at the reply start or a sentence start;
#                 one phrase alone is often a natural opener and is kept
#   reply_repeat  a reply segment (<|rt_r|> ... <|rt_end|>, >= 6 tokens) that repeats the previous one (token multiset
#                 overlap over the longer segment >= 0.8): the listener hears the answer twice
#   entity_split  a filler arrived inside a name of the source text ("Whale uh shark"; the parts are adjacent there,
#                 with no punctuation between) and the reply lists the first part on its own ("Whale,") and never the
#                 whole name
# RT_DOLLYCHK=0 restores the earlier filter.
DOLLYCHK = os.environ.get("RT_DOLLYCHK", "1") == "1"
SELF_TALK_RE = re.compile(r"(?:^|(?<=[.!?])\s+|\n)\s*(?:(?:okay|ok|alright|so),?\s+)?(okay,? so\b|ok,? so\b|alright,|all right,|let'?s see\b|let me (?:check|"
                          r"see|make sure|verify|double-check|think|confirm)\b|hmm+\b|wait,)|\bthat should do it\b", re.I)


def reply_segments(d, tok):
    r_id, end_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    segs, cur = [], None
    for t, r, k in zip(d["ids"], d["roles"], d["kinds"]):
        if r != "model":
            continue
        if t == r_id:
            cur = []
        elif t == end_id and cur is not None:
            segs.append(cur)
            cur = None
        elif cur is not None and k == "reply":
            cur.append(t)
    if cur:
        segs.append(cur)
    return segs


def _entity_split(d, reply):
    sp = d["spec"]
    if sp.get("kind") != "speech" or not sp.get("units"):
        return False
    text = sp.get("text", "")
    units, prev, prev2 = sp["units"], None, None
    for j, (_, u, fil) in enumerate(units):
        if not fil or prev is None:
            if not fil and any(ch.isalnum() for ch in u):
                prev2, prev = prev, u.strip()
            continue
        nxt = next((x[1].strip() for x in units[j + 1:] if not x[2] and any(ch.isalnum() for ch in x[1])), None)
        if not nxt or not prev[:1].isupper():
            continue
        w1, w2 = re.sub(r"[^\w'-]", "", prev), re.sub(r"[^\w'-]", "", nxt)
        if not w1 or not w2 or not re.search(rf"\b{re.escape(w1)} {re.escape(w2)}\b", text):
            continue                                    # not one name in the source text (a list, a clause)
        if re.search(rf"\b{re.escape(w1)}\s+{re.escape(w2)}\b", reply, re.I):
            continue
        if re.search(rf"\b{re.escape(w1)}\b\s*(?:[,;:]|\s[-\u2013\u2014]\s|\n|$)", reply):
            return True
    return False


def dolly_defect(d, tok) -> str | None:
    segs = reply_segments(d, tok)
    txts = [tok.decode(s) for s in segs]
    if sum(len(SELF_TALK_RE.findall(t)) for t in txts) >= 2:
        return "self_talk"
    for a, b in zip(segs, segs[1:]):
        if len(a) >= 6 and len(b) >= 6:
            ca, cb = collections.Counter(a), collections.Counter(b)
            if sum((ca & cb).values()) / max(len(a), len(b)) >= 0.8:
                return "reply_repeat"
    if _entity_split(d, " ".join(txts)):
        return "entity_split"
    return None


def last_spoken_reply(d, tok) -> str:
    """Last nonempty reply after main input, including continuations across a backchannel."""
    end = tok.convert_tokens_to_ids("<|rt_end|>")
    input_end = d.get("input_end")
    text, current = [], []
    for t, kind, clock in zip(d["ids"], d["kinds"], d["clock_at"]):
        if input_end is not None and clock < input_end:
            continue
        if kind == "reply":
            current.append(t)
        elif current and (kind == "think" or (kind == "marker" and t == end)):
            text, current = current, []
    return tok.decode(current or text)


def teacher_rule_reject(d, tok):
    stub, cant_tell = early_stub_enabled(), cant_tell_enabled()
    if not (stub or cant_tell):
        return None
    model = stream_text(d, tok, ("think", "reply"))
    if any(span in _cue_spans(stub, cant_tell) for span in _sixgrams(model)):
        return "prompt_recital"
    if stub:
        from .stub_check import check, fragments

        if any(check(f["fragment"], f["heard"], f["task"])["verdict"] == "content" for f in fragments(d, tok)):
            return "early_content"
    if cant_tell:
        sp = d["spec"]
        reply = last_spoken_reply(d, tok)
        has_box_answer = d.get("box_answer") is not None
        if garble1(sp):
            if has_box_answer or not clarification(reply, sp):
                return "cant_tell"
        elif not has_box_answer and clarification(reply):
            return "over_ask"
    return None


def reject_reason(d, tok) -> str | None:
    """(iii), (iv): budget-wording echo, degenerate repetition, a reply left open at the end."""
    import re

    from .teacher import BUDGET_ECHO
    if reason := teacher_rule_reject(d, tok):
        return reason
    ask_only = garble1(d["spec"])
    model = stream_text(d, tok, ("think", "reply"))
    if not ask_only and status_late(d):
        return "status_late"                  # P2v2 lmath: no status sentence within 1.5 s of the input end
    if os.environ.get("RT_P2V2_RULES", "1") == "1":
        _reply = stream_text(d, tok, "reply")
        if cue_leak(_reply):
            return "cue_leak"                 # P2v2: a teacher prompt cue spoken in the reply
        if reply_third_person(_reply):
            return "reply_third_person"       # P2v2: "The user corrected ..." in the reply
        if d["spec"].get("lmath_v2"):
            # lmath v2: the episode fits 12,288 tokens; the spoken final answer (after the last thinking
            # token) is at most 200 tokens
            if len(d["ids"]) > 12288:
                return "episode_too_long"
            last_t = max((i for i, k in enumerate(d["kinds"]) if k == "think"), default=-1)
            if sum(1 for k in d["kinds"][last_t + 1:] if k == "reply") > 200:
                return "final_too_long"
        if d["spec"].get("cell") and placeholder_not_slot(d, tok, _reply):
            return "placeholder_not_slot"     # P2v2 formats: fewer blank-slot brackets than required
    if re.search(BUDGET_ECHO, model, re.I):
        return "budget_echo"
    # 100% checkpoint reading: Qwen's own <think> / </think> special tokens inside the model streams (25 of 3,352
    # accepted in 8B shards 12-15); they must not become student targets
    tags = {tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")}
    if any(t in tags for t, r in zip(d["ids"], d["roles"]) if r == "model"):
        return "think_tag"
    if silent_gap(d, tok):
        return "silent_gap"
    if d.get("fmt_mode"):
        # a format reply that ended with an open code fence or bracket (after 2 blocked end intents the
        # end is forced, fend_forced) is not a complete reply
        from .teacher import _count_state, _open_structure
        final = tok.decode([t for t, k in zip(d["ids"], d["kinds"]) if k == "reply"])
        if _open_structure(final):
            return "reply_structure_open"
        if _count_state(final, d["spec"].get("constraints", []))[0]:
            return "count_unmet"                            # an additive requirement (paragraphs, sections, ...) unmet
    for kind in ("reply", "think"):
        txt = tok.decode([t for t, k in zip(d["ids"], d["kinds"]) if k == kind])
        w = txt.split()
        if kind == "think" and d["spec"].get("lmath_v2"):
            # (P1, lmath only): long derivations restate equations; an 8-gram counts as a loop only at
            # 5 repeats within a 300-word window (the sentence rule below stays absolute)
            if max_gram_in_window(w, 300) >= 5:
                return f"repetition_{kind}"
        else:
            grams = collections.Counter(" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7)))
            if grams and max(grams.values()) >= 5:
                return f"repetition_{kind}"
        sents = collections.Counter(x.strip().lower() for x in re.split(r"(?<=[.!?])\s+|\n+", txt) if len(x.strip()) >= 20)
        if sents and max(sents.values()) >= 4:
            return f"repetition_{kind}"
        if kind == "think" and template_loop(txt):
            return "repetition_think"         # a template line repeated (loop)
    if d.get("v4"):
        import re as _re
        th = stream_text(d, tok, "think")
        if _re.search(TEMPLATE_RE, th, _re.I):
            return "template_think"           # hallucinated instruction text in the thinking
    last = [k for k in d["kinds"] if k is not None]
    if last and last[-1] == "reply":
        return "unclosed_reply"
    sp = d["spec"]
    if sp.get("ref_think") is not None and d["think_total"] > INFLATION_MAX * max(1, sp["ref_think"]):
        return "inflation"                    # v2 item 3: streaming thinking > 2x the teacher's on the full problem
    if unfounded_says(d, tok):
        return "unfounded_say"                # v2 item 1 (arm B): a number not yet in the input or the thinking
    if d.get("v3"):
        r3 = reply_defect(d, tok, ask_only=ask_only)
        if r3:
            return r3
    if d.get("v4"):
        r4 = spoken_defect(d, tok)
        if r4:
            return r4
    if announcement_left(d, tok):
        return "announcement_left"              # full scale 25% checkpoint: a condition cut off by cleaning
    if d.get("runaway"):
        return "runaway"                        # v4.7 / v8: the format reply exceeded 1.5 x a constraint's limit
    if reply_thinks(d, tok):
        return "reply_thinks"                   # v4.7: reasoning inside a format reply
    if plan_copies_reply(d, tok):
        return "plan_copies_reply"              # v4.7: a planning thought that is reply text
    if sp["task"] == "dolly" and DOLLYCHK:
        r5 = dolly_defect(d, tok)
        if r5:
            return r5
    if sp["task"] != "dolly":
        from smodel.rl.episodes import same_answer, stream_answer
        reply = stream_text(d, tok, "reply")
        # the thinking's last answer (if any) must agree with the reply's final answer.
        # Checked (after a 10-episode read found 10 / 10 false positives in the first version) only on an explicit
        # answer statement (\boxed{} or "final answer is / the answer is X") in thinking written after the user's
        # last input; answers before a correction are superseded by it, and intermediate numbers are not answers.
        last_in = max((dd for (_, dd, _) in d["events"]), default=0)
        think_after = tok.decode([t for t, k, c in zip(d["ids"], d["kinds"], d["clock_at"]) if k == "think" and c >= last_in])
        ta = explicit_answer(think_after)
        ra = stream_answer([reply], "gsm8k")
        if ta is not None and ra is not None and not same_num(ta, ra):
            return "think_reply_mismatch"
    if sp["task"] == "corr" and not ask_only:
        # (10-26 diagnosis): a correction adopted without an explicit acknowledgement is dropped
        from analysis.interaction.ack import EXPLICIT_RE
        ev = [st for st, utt, *_ in d["arrivals"] if utt == 1]
        if sp.get("event_pos") == "inside":
            after_text = stream_text(d, tok, ("think", "reply"))
        else:
            first = min(ev) if ev else None
            after_text = tok.decode([t for t, k, c in zip(d["ids"], d["kinds"], d["clock_at"])
                                     if k in ("think", "reply") and first is not None and c >= first])
        if not EXPLICIT_RE.search(after_text):
            return "correction_not_acknowledged"
    return None


def accept(d, tok) -> bool:
    """The content filter for one episode dump (see the module docstring)."""
    from smodel.rl.episodes import same_answer, stream_answer
    from smodel.sb_general import check
    if not d["done"] or d["overlong"]:
        return False
    sp = d["spec"]
    reply = stream_text(d, tok, "reply")
    if reject_reason(d, tok):
        return False
    if garble1(sp):
        return True
    if sp["task"] == "dolly":
        if FINALREPLY:
            reply = final_reply(d, tok) or reply
        return bool(reply.strip()) and check(dict(constraints=sp["constraints"]), reply)["all"]
    if d.get("box_answer") is not None:           # the box was stripped by p2_clean (RT_STRIP_BOX)
        if not answer_spoken(reply, d["box_answer"]):
            return False
        if sp["task"] == "lmath":
            return lmath_ok("\\boxed{" + d["box_answer"] + "}", sp["gold"])
        return answer_ok(d["box_answer"], sp)
    if sp["task"] == "lmath":
        return lmath_ok(reply, sp["gold"])
    return answer_ok(stream_answer([reply], "gsm8k"), sp)


def lmath_ok(reply: str, gold) -> bool:
    """P2v2 long-thought math: the final boxed answer (else the last number) against the gold, by the MATH
    equivalence check used for MATH500 retention (analysis.interaction.rescore_last.math_ok)."""
    import re as _re
    from analysis.interaction.rescore_last import math_ok
    i = reply.rfind("\\boxed{")
    payload = None
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(reply) and depth:
            depth += {"{": 1, "}": -1}.get(reply[j], 0)
            j += 1
        payload = reply[i + 7:j - 1] if depth == 0 else None
    if payload is None and SPOKEN_ANS:
        # no box -> the spoken answer phrase of the last sentences ("three quarters", "the square root
        # of two"; rtstream.spoken_math), the first candidate only, before the last-number fallback
        from .spoken_math import equal, spoken_answers
        cands = spoken_answers(reply)
        if cands:
            return equal(cands[0], str(gold), math_ok)       # B3: percent-insensitive
    if payload is None:
        nums = _re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", reply)
        payload = nums[-1] if nums else None
    v = vector_equal(payload, str(gold), math_ok)
    if v is not None:
        return v
    return bool(math_ok(payload, str(gold)))


# the extended spoken-reply LaTeX detector (not a gate until swept: analysis/exp02/latex_sweep.py)
_EXT_BOX = __import__("re").compile(r"\$?\s*\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\s*\$?")   # with its $ $
_EXT_CODE = __import__("re").compile(r"```.*?```|`[^`\n]*`", __import__("re").S)
_EXT_PATTERNS = (
    ("cmd", r"\\[a-zA-Z]+"),
    ("dollar", r"\$[^$\d\n][^$\n]{0,120}\$|\$(?![\d\s,.])"),
    ("caret", r"[A-Za-z0-9)\]}]\^\s*[\w({\-]"),
    ("sub", r"(?<![A-Za-z0-9_])[A-Za-z]_(?:\d+|[A-Za-z](?![A-Za-z0-9_])|\{)"),
)


def latex_ext_hits(reply: str) -> list:
    """[(kind, text)] of LaTeX / math notation a listener would hear as symbols, outside the final \\boxed{}, code
    blocks and inline code: backslash commands, non-currency $ and $...$ spans, carets and one-letter subscripts."""
    import re as _re
    t = _EXT_CODE.sub(" ", _EXT_BOX.sub(" ", reply or ""))
    out = []
    for kind, rx in _EXT_PATTERNS:
        out += [(kind, m.group(0)) for m in _re.finditer(rx, t)]
    return out


_VEC_MARK = __import__("re").compile(r"\\begin\{[pbv]?matrix\}|\\langle|\u27e8")


def _vec_rows(s):
    """A vector / matrix answer as rows of component strings: pmatrix / bmatrix (rows by \\\\, columns by &),
    \\langle a, b \\rangle, the Unicode angle brackets, or a parenthesised / bracketed tuple; None otherwise."""
    import re as _re
    if s is None:
        return None
    t = s.strip().rstrip(".")
    t = _re.sub(r"\\left|\\right|\\!|\\,|\\;", "", t)
    m = _re.fullmatch(r"\s*\\begin\{([pbv]?matrix)\}(.*)\\end\{\1\}\s*", t, _re.S)
    if m:
        rows = [r for r in _re.split(r"\\\\", m.group(2)) if r.strip()]
        return [[c.strip() for c in r.split("&")] for r in rows]
    m = _re.fullmatch(r"\s*(?:\\langle|\u27e8|\(|\[)(.*)(?:\\rangle|\u27e9|\)|\])\s*", t, _re.S)
    if m and "," in m.group(1):
        return [[c.strip() for c in m.group(1).split(",")]]
    return None


def vector_equal(payload, gold: str, math_ok):
    """vector / tuple / pmatrix equivalence for lmath, applied only when one side is written as a matrix
    or with angle brackets (so ordered pairs and intervals keep math_ok's own rules). Component-wise math_ok; a row and
    a column vector are the same vector; a matrix must match in shape. None when it does not apply."""
    if payload is None or not (_VEC_MARK.search(str(payload)) or _VEC_MARK.search(gold)):
        return None
    a, b = _vec_rows(str(payload)), _vec_rows(gold)
    if a is None or b is None:
        return None
    flat = lambda r: [c for row in r for c in row] if (len(r) == 1 or all(len(row) == 1 for row in r)) else None
    fa, fb = flat(a), flat(b)
    if fa is not None and fb is not None:
        return len(fa) == len(fb) and all(bool(math_ok(x, y)) for x, y in zip(fa, fb))
    if [len(r) for r in a] != [len(r) for r in b]:
        return False
    return all(bool(math_ok(x, y)) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


SPOKEN_ANS = os.environ.get("RT_SPOKEN_ANS", "1") == "1"   # RT_SPOKEN_ANS=0: the old last-number fallback only


SPOKEN_TAIL = os.environ.get("RT_SPOKEN_TAIL", "0") == "1"   # experimental filter, off by default


SLOT_UNITS = (r"dollars?|cents|years? old|pounds|kilograms|grams|ounces|minutes|hours|seconds|days|weeks|months|years|"
              r"miles|kilometers|feet|inches|meters|centimeters|liters|milliliters|gallons|people|pieces|percent")
SLOT_RE = None
NUMBER_WORD_RE = (r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
                  r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
                  r"thousand|million|billion|half|halves|third|thirds|quarter|quarters|dozen|once|twice)\b")


def answer_slot_empty(reply: str) -> bool:
    """(narrow slot rule): the final reply sentence has an answer slot and no number in digits or words:
    an answer phrase ending the sentence ("The final answer is."), or a verb / determiner directly followed by a unit
    word ("He earns dollars every week.", "is currently years old"). Courtesy closers have no slot and never fire."""
    import re as _re
    global SLOT_RE
    if SLOT_RE is None:
        verbs = (r"has|have|had|is|are|was|were|be|been|kept|collected|earns?|earned|made|makes?|pays?|paid|spent|"
                 r"spends?|saves?|saved|needs?|needed|took|takes?|walks?|walked|ran|runs?|receives?|received|gets?|got|"
                 r"produces?|produced|costs?|weighs?|weighed|sold|sells?|bought|buys?|left with|currently|altogether|"
                 r"won|wins?|owes?|owed|lost|loses?|uses?|used|reads?|travels?|traveled|drove|drives?|total of|sum of|amount of|about|"
                 r"approximately|exactly|only|still|now|another|additional|extra|more")
        SLOT_RE = _re.compile(r"\b(?:" + verbs + r")\s+(?:" + SLOT_UNITS + r")\b|"
                              r"\b(?:answer|result|total|sum|difference|product|value|amount|cost|price|number|age|"
                              r"time|distance|speed|area|volume|perimeter|average|mean)\s+(?:is|was|equals|will be|would be|"
                              r"comes to|came to)\s*[.!]?\s*$|"
                              r"\b(?:kept|earned|paid|spent|saved|collected|made|received|needs|needed)\s*[.!]\s*$", _re.I)
    sents = [x for x in _re.split(r"(?<=[.!?])\s+|\n{2,}", (reply or "").strip()) if x.strip()]
    if not sents:
        return False
    last = sents[-1]
    if len(sents) >= 2 and _re.fullmatch(r"\s*[.!?]+\s*", last):
        last = sents[-2] + last                              # "The final answer is" + " ."
    if _re.search(r"\d", last) or _re.search(NUMBER_WORD_RE, last, _re.I) or "\\boxed" in last:
        return False
    return bool(SLOT_RE.search(last))


def answer_spoken(reply: str, box: str, tail_only: bool | None = None) -> bool:
    """after the box is stripped, the reply must still say the answer: the box value as a number, or a
    spoken answer phrase (rtstream.spoken_math) equal to it, in the LAST TWO SENTENCES of the reply (review B4
    26 Nov: anywhere in the reply let "So, Gina kept." pass because 170 occurred in the working) when tail_only (default
    RT_SPOKEN_TAIL=1, off until reviewed); else the whole reply."""
    import re as _re
    from analysis.interaction.rescore_last import math_ok
    from .spoken_math import equal, spoken_answers
    text = reply
    if tail_only is None:
        tail_only = SPOKEN_TAIL
    if tail_only:
        from . import feature_stats as FS
        FS.hit("spoken_tail")                             # applied = answer checks on the last two sentences
        sents = [x for x in _re.split(r"(?<=[.!?])\s+|\n{2,}", (reply or "").strip()) if x.strip()]
        text = " ".join(sents[-2:])
    v = _num(box)
    if v is not None and any(abs(x - v) < 1e-9 for x in _nums(text)):
        return True
    return any(equal(c, box, math_ok) for c in spoken_answers(text))


def spoken_boxed_agree(reply: str):
    """does the spoken answer (rtstream.spoken_math) agree with the boxed value? None if either is missing."""
    from analysis.interaction.rescore_last import math_ok
    from .spoken_math import spoken_answers
    i = reply.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(reply) and depth:
        depth += {"{": 1, "}": -1}.get(reply[j], 0)
        j += 1
    box = reply[i + 7:j - 1] if depth == 0 else None
    body = reply[:i]
    cands = spoken_answers(body)
    if box is None or not cands:
        return None
    from .spoken_math import equal
    return equal(cands[0], box, math_ok)


STATUS_MAX_S = float(os.environ.get("RT_STATUS_MAX_S", "1.5"))

# P2v2 (RM stage 1 reader findings): the reply narrates the user in the third person, or repeats one of
# the teacher's own prompt cues (parenthesised instructions added to the prompt, never meant to be spoken)
THIRD_PERSON_RE = re.compile(r"\b[Tt]he user(?:'s)? (?:has |had |just |is |was )?(?:corrected|revised|changed|updated|"
                             r"said|says|asked|asks|wants|wanted|mentioned|meant|clarified|requested|specified|"
                             r"provided|gave|added|is asking|is looking)\b")


def _cue_heads():
    """The first 6 words of every parenthesised prompt cue in rtstream/teacher.py, read from the source (some cues
    exist only under an env flag, e.g. REPLY_CUE4 with RT_REPLY_CUE=1)."""
    import ast
    src = open(os.path.join(os.path.dirname(__file__), "teacher.py")).read()
    heads = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            x = node.value.strip()
            if x.startswith("(") and len(x.split()) >= 6:
                w = re.sub(r"\{[^}]*\}", " ", x[1:]).split()
                h = " ".join(w[:6]).lower()
                if re.search(r"\b(?:you|your|user|reply|answer|say)\b", h):   # an instruction to the speaker, not a
                    heads.add(h)                                              # fragment ("it must start and end with")
    return sorted(heads)


_CUES = None


def reply_third_person(reply: str) -> bool:
    return bool(THIRD_PERSON_RE.search(reply or ""))


# prompt wording outside parenthesised cues (the RT_LISTEN2 label)
EXTRA_CUE_HEADS = ("will say the rest themselves", "think about what they have said so far",
                   "and if so they will say",
                   # RT_CORR_DIRECT : the cue's own wording and its example's numbers
                   "speak to the user directly", "describe the user in the third person", "in the third person",
                   "with \"you\" and \"your\"",   # (the v1 example "66 instead of 33" removed: v1 unused)
                   "acknowledge the corrected value in your own words", "in your own words",
                   # the d2 repair cues : phrases inside the cues, not only their first 6 words
                   "value it confirms", "the value confirmed", "if it confirms a number", "without repeating their words",
                   "the answer comes after", "the remark has been acknowledged", "continues from the point where it",
                   "respond to the remark itself", "acknowledge the remark briefly", "don't answer yet",
                   "from exactly where i stopped", "without starting over")


def cue_leak(reply: str) -> bool:
    global _CUES
    if _CUES is None:
        _CUES = _cue_heads() + list(EXTRA_CUE_HEADS)
    low = re.sub(r"\s+", " ", (reply or "").lower())
    return any(h in low for h in _CUES)


# P2v2 formats (rubric v1.2.1 rule (o)): the IFEval number_placeholders checker passes any [...]; a
# placeholder must be a blank slot, a generic noun phrase ([name], [city], [your company], [blank1], [PRODUCT]), not
# a specific entity, value or answer ([Montreal], [0.05], [frozen]) and not a question. placeholder_not_slot: the
# (final) reply has fewer slot-like spans than the constraint requires. Heuristic, checked against a reader pass on
# the agg_v9 Dolly placeholder items (analysis/exp02/placeholder_check.py)
PH_ID = "detectable_content:number_placeholders"
SLOT_WORDS = set("""name date time address location city country state number phone email company product person title
item amount price place destination event day month year age job role position school team brand website link url topic
subject activity food dish type organization occupation quantity value blank field detail details info information
recipient sender signature contact street zip code postal ingredient size color colour hobby sport movie book song
author artist band style genre language animal plant word phrase keyword example reason option choice category step
percentage percent duration distance weight height unit currency salary budget cost fee rate account username
password id reference project department manager client customer user friend family member partner spouse child
children kid pet game platform device model version feature service tool app application industry degree university
college course major class grade level skill skills goal goals interest interests experience years period season
holiday occasion venue hotel restaurant shop store market neighborhood region area district province town village
island river mountain lake beach park building room floor your their his her my our the a an of for to and or insert
enter add here specific relevant appropriate preferred favorite favourite chosen desired first last full middle start
end due current new old other main primary secondary local nearby x y z n""".split())


_LEX = None


def _known(w: str) -> bool:
    """A common English word: in the lowercase entries of a system word list (copied to
    data/p2v2/english_lower_words.txt from the American English word list; capitalised entries, i.e. proper nouns,
    are left out), with plural / possessive endings stripped."""
    global _LEX
    if _LEX is None:
        p = os.environ.get("RT_PH_LEX") or rtpaths.data("p2v2", "english_lower_words.txt")
        _LEX = set(open(p).read().split())
    if w in _LEX:
        return True
    return any(w.endswith(x) and w[:-len(x)] + y in _LEX for x, y in (("ies", "y"), ("es", ""), ("s", ""), ("'s", "")))


def placeholder_class(span: str, request: str = "") -> str:
    """slot | content | question for one bracketed span. Tuned for precision against a reader pass on the 461 agg_v9
    Dolly placeholder items (item level: precision 0.91, recall 0.48 for "fewer slots than required"). A context-free
    rule cannot see that a common word is the answer ("[frozen]", "[water]"); that needs a judge.
      question  a "?" in the span
      content   a number (other than a short index: "protein 5", "Species1"), a short acronym not in the word list
                (KFC, BMW), a word not in the word list (a proper noun: Montreal, Miletus), a multi-word Title Case name
                with no slot word (Salt March, Spirit Airlines), more than 7 words, or the span is a phrase of the
                request itself (an option it lists, its topic)
      slot      otherwise: common words only ([city], [your company], [musical style]); for "X, e.g., Y" only the
                head X counts; a non-Latin span of up to 40 characters without digits"""
    t = span.strip()
    if "?" in t:
        return "question"
    if not t or re.fullmatch(r"[_.\u2026\s-]+", t):
        return "slot"
    if not re.search(r"[A-Za-z]", t):
        return "slot" if len(t) <= 40 and not re.search(r"\d", t) else "content"
    head = re.split(r",?\s+(?:e\.g\.|eg\.|such as|like)(?=\W|$)", t, maxsplit=1)[0]
    hl = head.lower()
    if request and len(head) >= 3 and hl not in SLOT_WORDS and \
            re.search(r"(?<!\w)" + re.escape(hl) + r"(?!\w)", request.lower()):
        return "content"
    ws = re.findall(r"[A-Za-z']+|\d+", head.replace("_", " ").replace("-", " ").replace("/", " "))
    if not ws or len(ws) > 7:
        return "content"
    titled = len(ws) >= 2 and all(w[0].isupper() for w in ws if w.lower() not in ("of", "the", "and", "or", "de"))
    if titled and not t.isupper() and not any(w.lower() in SLOT_WORDS or w.lower().rstrip("s") in SLOT_WORDS
                                              for w in ws):
        return "content"
    for i, w in enumerate(ws):
        if w.isdigit():
            if i == len(ws) - 1 and i > 0 and len(w) <= 2:
                continue
            return "content"
        m = re.fullmatch(r"([A-Za-z]+?)(\d{1,2})", w)
        if m:
            w = m.group(1)
        if w.isupper() and len(w) <= 4 and len(ws) == 1 and not _known(w.lower()):
            return "content"
        if not _known(w.lower()):
            return "content"
    return "slot"


def placeholder_not_slot(d, tok, reply: str | None = None) -> bool:
    cons = [c for c in d["spec"].get("constraints") or [] if c["id"] == PH_ID]
    if not cons:
        return False
    need = int((cons[0].get("kwargs") or {}).get("num_placeholders") or 1)
    if reply is None:
        reply = stream_text(d, tok, "reply")
    if FINALREPLY and d["spec"].get("task") == "dolly":
        reply = final_reply(d, tok) or reply
    spans = re.findall(r"\[([^\[\]]{0,200})\]", reply or "")
    req = d["spec"].get("written_text") or d["spec"].get("text") or ""
    return sum(placeholder_class(x, req) == "slot" for x in spans) < need


def status_late(d) -> bool:
    """P2v2 status-first episodes (lmath): the first reply token after the input end comes more than STATUS_MAX_S
    after it (post-end silence before any reply token <= 1.5 s)."""
    if not d["spec"].get("status_first") or d.get("input_end") is None:
        return False
    ie = d["input_end"]
    first = next((c for k, c in zip(d.get("kinds") or [], d["clock_at"]) if k == "reply" and c >= ie), None)
    return first is None or first - ie > STATUS_MAX_S * 50


# (scoring rule, confirmed for the full data): an early-opened Dolly episode whose
# fragment was stopped before the request ended is scored on its final reply, the reply after the first opening at or
# after the input end; the fragment stays in the episode but is not held to constraints the user had not stated yet.
# Every other episode is scored on the whole reply. RT_FINALREPLY=0 restores the old rule
FINALREPLY = os.environ.get("RT_FINALREPLY", "1") == "1"
ANSWER_REF = os.environ.get("RT_ANSWER_REF", "")
OFFLINE_TASKS = ("gsm8k", "null", "corr")


def _same_answer_any(a, b) -> bool:
    """The equivalence the offline-reference rule uses (as analysis/exp02/offline_ref_rule.py simulated it): the
    short-math same_answer, or math_verify equivalence in either direction (offline answers are \\boxed{} payloads)."""
    from smodel.rl.episodes import same_answer
    from analysis.interaction.rescore_last import math_ok
    if a is None or b is None:
        return False
    try:
        if same_answer(str(a), str(b), "gsm8k"):
            return True
    except Exception:
        pass
    try:
        return bool(math_ok(str(a), str(b)) or math_ok(str(b), str(a)))
    except Exception:
        return False


_TEXT_WORDS = re.compile(r"[A-Za-z]{3,}")


def text_payload(ref) -> bool:
    """An offline answer written as prose (>= 2 words outside LaTeX commands), e.g. "Each heir receives 2 full
    barrels, 4 half barrels ...": same_answer's number extraction would match almost any number in it (smoke 26 Nov,
    gsm8k/fr_24), and so does math_verify (it parses a number out of the sentence): such a reference counts as no
    offline answer."""
    return len(_TEXT_WORDS.findall(re.sub(r"\\[A-Za-z]+", " ", str(ref)))) >= 2


def ref_match(ans, ref) -> bool:
    if ans is None or ref is None:
        return False
    if text_payload(ref):
        return False
    return _same_answer_any(ans, ref)


def uses_offline_ref(sp) -> bool:
    return sp.get("task") in OFFLINE_TASKS and (ANSWER_REF == "offline2" or sp.get("answer_ref") == "offline2")


def answer_ok(ans, sp) -> bool:
    """gsm8k / null / corr final answer check: the gold, or (offline2) either of the spec's offline answers."""
    from smodel.rl.episodes import same_answer
    if not uses_offline_ref(sp):
        return bool(same_answer(ans, sp["gold"], "gsm8k"))
    from . import feature_stats as FS
    ep = FS.ep_key(sp)
    FS.hit("answer_ref_offline2", ep)
    refs = [r for r in (sp.get("offline_ref") or []) if r is not None and not text_payload(r)]
    if not refs:
        FS.hit("answer_ref_offline2", ep, key="no_ref")
        return False
    ok = any(ref_match(ans, r) for r in refs)
    FS.hit("answer_ref_offline2", ep, key="matched" if ok else "mismatched")
    return ok


def final_reply(d, tok) -> str | None:
    ie = d.get("input_end")
    if ie is None:
        return None
    first = next((i for i, (k, c) in enumerate(zip(d["kinds"], d["clock_at"])) if k == "reply" and c < ie), None)
    if first is None:
        return None                                        # no early fragment: the whole reply counts
    end_id = tok.convert_tokens_to_ids("<|rt_end|>")
    stop = next((i for i in range(first, len(d["ids"])) if d["roles"][i] == "model" and d["ids"][i] == end_id), None)
    if stop is None or d["clock_at"][stop] >= ie:
        return None                                        # the fragment was not stopped before the request ended
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    start = next((i for i, (t, r, c) in enumerate(zip(d["ids"], d["roles"], d["clock_at"])) if r == "model" and t == r_id
                  and c >= ie), None)
    if start is None:
        return None
    return tok.decode([t for i, (t, k) in enumerate(zip(d["ids"], d["kinds"])) if k == "reply" and i > start])


def main():
    from transformers import AutoTokenizer

    from smodel.rl.episodes import same_answer, stream_answer
    from smodel.sb_general import check
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        pass
    tok = AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL") or rtpaths.runs("rt_base_markers"))
    rows = []
    for d0 in sys.argv[1:]:
        rows += [json.loads(l) for l in open(os.path.join(d0, "episodes.jsonl"))]
    keep, n = collections.Counter(), collections.Counter()
    reasons = collections.Counter()
    ctype_before, ctype_after = collections.Counter(), collections.Counter()
    accepted = []
    for d in rows:
        sp = d["spec"]
        task = sp["task"]
        n[task] += 1
        reply = stream_text(d, tok, "reply")
        if task == "dolly":
            for c in sp["constraints"]:
                ctype_before[c["id"].split(":")[0]] += 1
        ok = d["done"] and not d["overlong"]
        rr = reject_reason(d, tok) if ok else None
        if rr:
            reasons[rr] += 1
            ok = False
        if ok:
            if garble1(sp):
                pass  # The clarification already passed reject_reason.
            elif task == "dolly":
                ok = bool(reply.strip()) and check(dict(constraints=sp["constraints"]), reply)["all"]
            else:
                ok = answer_ok(stream_answer([reply], "gsm8k"), sp)
        if ok:
            keep[task] += 1
            accepted.append(sp["id"])
            if task == "dolly":
                for c in sp["constraints"]:
                    ctype_after[c["id"].split(":")[0]] += 1
    tb, ta = sum(ctype_before.values()), sum(ctype_after.values())
    out = dict(
        rejected_by_rule=dict(reasons),
        kept={t: f"{keep[t]} / {n[t]} ({100 * keep[t] / max(1, n[t]):.1f}%)" for t in n},
        dolly_constraint_types={k: dict(before_pct=round(100 * v / tb, 1), after_pct=round(100 * ctype_after[k] / max(1, ta), 1),
                                        kept_pct=round(100 * ctype_after[k] / v, 1))
                                for k, v in sorted(ctype_before.items(), key=lambda x: -x[1])})
    with open(os.path.join(sys.argv[1], "accepted.jsonl"), "w") as f:
        for i in accepted:
            f.write(json.dumps(i) + "\n")
    json.dump(out, open(os.path.join(sys.argv[1], "filter.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
