"""Reject rules from the rm_target band reads. adopted holds the active rules (a3, b, c1, d1); the
rest is kept for measurement (analysis/exp02/reject_rules_measure.py). reject_reason uses a3 only under RT_UNIMATH_GATE.
  (a) unicode_math   spoken reply with math notation the extended LaTeX detector misses: superscript / subscript
                     characters, the symbols √ ± ≈ → ⇒ ≤ ≥ ≠ ∑ ∏ ∫ ∞ ∈ ∪ ∩, ×/÷ chains (two operators), '*' between
                     numbers / one-letter variables, function notation (f(x) =, floor(/ sqrt(/ log(...).
                     Exempt as markdown_latex: code blocks / inline code, the final \\boxed{}, Dolly items whose
                     constraints ask for a written layout; plain "x" as a word is never matched
  (b) self_talk      spoken self-talk / re-derivation: >= 2 self-check phrases in the reply ("wait", "let me check /
                     recalculate", "that doesn't seem right", ...), or one equation (an operator on its left side)
                     restated >= 3 times
  (c) plan_only      dolly / general / WildChat: c1 the reply ends on an announcement of content it never gives
                     ("Let me write the story now."), c2 the reply only asks for clarification (questions or asking
                     phrases, short); whether the request was complete is left to the judge
  (d) null_remark    null with a remark: d1 (irrelevant remarks) the reply repeats the remark with the pronouns swapped ("My
                     sister asked me this" -> "your sister asked you this"; the verbatim case is already
                     reply_parrots_remark), d2 a reply segment that starts after the remark ended and re-answers
                     (says the answer again or repeats an 6-word span of the earlier reply)
"""
import re

from . import p2_filter as pf

A_PATTERNS = (
    ("supsub", r"[⁰¹²³⁴-ⁿ₀-ₜᵢ-ᵪ]"),
    ("symbol", r"[√±≈→⇒⇔≤≥≠∑∏∫∞∈∉∪∩]"),
    ("muldiv_chain", r"[\w).]\s*[×÷]\s*[\w(]+\s*[×÷]\s*[\w(]"),
    ("star", r"(?<![A-Za-z*])(?:\d+(?:\.\d+)?|[A-Za-z]|\))\s*\*\s*(?:\d|[A-Za-z](?![A-Za-z])|\()"),
    ("func", r"\b(?:floor|ceil|ceiling|sqrt|log|ln|sin|cos|tan|gcd|lcm)\s*\(|(?<![A-Za-z])[A-Za-z]\s*\(\s*[A-Za-z0-9+\-*/ ]{1,15}\)\s*="),
)
SELF_RE = re.compile(r"\bwait\b|\blet me (?:double[- ]?)?check\b|\blet me re-?(?:calculate|compute|do|verify|check|examine|"
                     r"think|evaluate)\b|\bthat (?:doesn't|does not|can't|cannot|didn't) (?:seem )?(?:to be |be )?right\b|"
                     r"\b(?:maybe |i think )?i made a mistake\b|\blet me try again\b|\bhmm+\b|\bdid i (?:set up|make|do|get)\b",
                     re.I)
EQ_RE = re.compile(r"((?:[A-Za-z0-9().]+\s*[-+*/×÷^]\s*)+[A-Za-z0-9().]+)\s*=\s*(-?[\d.,/]+)")
ANNOUNCE_RE = re.compile(
    r"\b(?:let me|let's|i'll|i will|i'm going to|i am going to|now i'll|i'd)\s+(?:now\s+)?(?:write|draft|put|create|"
    r"compose|outline|give|list|share|start|begin|go through|present|provide|craft|come up|make|build|sketch|lay out|"
    r"walk you through|break (?:it|this) down)\b|\bhere(?:'s| is| are| goes| it is)\b[^.?!]{0,80}[:.]?\s*$", re.I)
ASK_RE = re.compile(r"\?|\b(?:could you|can you|would you|please (?:provide|share|clarify|specify|tell|let me know)|"
                    r"let me know|let me ask|i need (?:a bit )?more (?:information|details|context)|"
                    r"what (?:do you mean|kind|type|exactly)|which (?:one|version|kind))\b", re.I)


A3 = ("supsub", "symbol", "func")                # adopted; star / muldiv_chain dropped (precision 7 / 5 of 15)


def _reply(d, tok):
    return pf.stream_text(d, tok, "reply") or ""


def unimath_hits(text, kinds=A3):
    """[(kind, text)] of the adopted unicode-math patterns in a spoken text, outside code and the final \\boxed{}
    (the live check for lmath segments and short-math replies uses this as well: teacher._say_check, p2_filter)."""
    t = pf._EXT_CODE.sub(" ", pf._EXT_BOX.sub(" ", text or ""))
    return [(k, m.group(0)) for k, rx in A_PATTERNS if k in kinds for m in re.finditer(rx, t)]


def unicode_math(d, tok):
    if pf.format_requested(d["spec"]):
        return []
    return unimath_hits(_reply(d, tok), kinds=tuple(k for k, _ in A_PATTERNS))


def self_talk(d, tok):
    r = _reply(d, tok)
    phr = [m.group(0) for m in SELF_RE.finditer(r)]
    eqs = {}
    for m in EQ_RE.finditer(r):
        e = re.sub(r"\s+", "", m.group(0)).lower().rstrip(".,")
        eqs[e] = eqs.get(e, 0) + 1
    rep = [(e, n) for e, n in eqs.items() if n >= 3]
    out = []
    if len(phr) >= 2:
        out.append(("phrases", phr[:6]))
    if rep:
        out.append(("equation_x3", rep[:3]))
    return out


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def plan_only(d, tok):
    if d["spec"].get("task") != "dolly":
        return []
    r = (pf.final_reply(d, tok) or _reply(d, tok)).strip()
    ss = _sentences(r)
    if not ss:
        return []
    out = []
    for i, s in enumerate(ss[-2:]):
        if ANNOUNCE_RE.search(s):
            after = " ".join(ss[len(ss) - 2 + i + 1:] if len(ss) >= 2 else [])
            if len(re.findall(r"\w+", after)) < 12:
                out.append(("c1_announce_without_content", s[-160:]))
                break
    words = len(re.findall(r"\w+", r))
    asks = sum(bool(ASK_RE.search(s)) for s in ss)
    if words < 80 and asks >= 1 and asks >= len(ss) / 2:
        out.append(("c2_clarification_only", r[-200:]))
    return out


SWAP = (("i'm", "you're"), ("i am", "you are"), ("i've", "you've"), ("i was", "you were"), ("my", "your"),
        ("me", "you"), ("mine", "yours"), ("myself", "yourself"), ("i", "you"), ("we", "you"), ("our", "your"))
STOP = set("the a an and or but to of in on at for with is are was were be been it this that you your yours you're "
           "you've so just do does did have has had im".split())


def _swap(text):
    w = re.findall(r"[a-z']+", text.lower())
    m = dict(SWAP)
    out, i = [], 0
    while i < len(w):
        two = " ".join(w[i:i + 2])
        if two in m:
            out.append(m[two]); i += 2
        else:
            out.append(m.get(w[i], w[i])); i += 1
    return out


def _remark_end(d):
    """Clock tick at which the remark's last unit arrived: the latest arrival of a part other than the main request
    (interjections anchored at reply start / input end), or, for a remark inside the request text, the arrival tick
    of the unit that holds its last character. None when the episode has no remark."""
    other = [a[0] for a in d.get("arrivals") or [] if a[1] != 0]
    if other:
        return max(other)
    sp = d["spec"]
    ev, ec = sp.get("event_text") or "", sp.get("event_char")
    if ec is None or not ev:
        return None
    end_c, pos = ec + len(ev), 0
    for a in d.get("arrivals") or []:
        if a[1] == 0 and a[4] + 1 >= end_c:          # a[4]: the unit's character offset in the request text
            return a[0]
    return None


def _reply_segs_timed(d, tok):
    r_id, end_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    segs, cur = [], None
    for i, (t, r, k) in enumerate(zip(d["ids"], d["roles"], d["kinds"])):
        if r != "model":
            continue
        if t == r_id:
            cur = [d["clock_at"][i], []]
        elif t == end_id and cur is not None:
            segs.append((cur[0], tok.decode(cur[1])))
            cur = None
        elif cur is not None and k == "reply":
            cur[1].append(t)
    if cur:
        segs.append((cur[0], tok.decode(cur[1])))
    return segs


CLOSER_RE = re.compile(r"\b(?:you're all set|all set|i hope|hope (?:that|this) helps|let me know|you're welcome|glad|"
                       r"happy to help|anything else|have a (?:good|great|nice))\b", re.I)


def short_closer(s):
    """(d1 exemption): a short natural closing sentence ("You're all set!", "I hope the weather stays nice
    for you too!"): at most 10 words and a closing phrase, or at most 4 words."""
    n = len(re.findall(r"[\w']+", s))
    return n <= 4 or (n <= 10 and bool(CLOSER_RE.search(s)))


def null_remark(d, tok):
    sp = d["spec"]
    if sp.get("task") != "null" or not sp.get("event_sem"):
        return []                                    # d2 for every remark kind; d1 for irrelevant remarks only
    ev = (sp.get("event_text") or "").strip()
    reply = _reply(d, tok)
    out = []
    ev_c = [w for w in _swap(ev) if w not in STOP and len(w) >= 3]
    if sp.get("event_sem") == "irrelevant" and len(ev_c) >= 2 and ev.rstrip(".!").lower() not in reply.lower():
        for s in _sentences(reply):
            sw = set(re.findall(r"[a-z']+", s.lower()))
            hit = sum(w in sw for w in ev_c)
            if hit >= max(2, round(0.7 * len(ev_c))) and any(p in sw for p in ("your", "you", "you're", "yours")) \
                    and not short_closer(s):
                out.append(("d1_swapped_parrot", s[:160]))
                break
    t_end = _remark_end(d)
    if t_end is not None:
        segs = _reply_segs_timed(d, tok)
        before = " ".join(txt for t0, txt in segs if t0 < t_end)
        after = [(t0, txt) for t0, txt in segs if t0 >= t_end]
        bw = re.findall(r"[a-z0-9']+", before.lower())
        if len(bw) >= 8 and after:
            grams = {" ".join(bw[i:i + 6]) for i in range(len(bw) - 5)}
            box = d.get("box_answer") or sp.get("gold")
            given = set(re.findall(r"\d+(?:\.\d+)?", sp.get("text") or ""))
            nb = set(re.findall(r"\d+(?:\.\d+)?", before))
            # a one-sentence confirmation after a like_correction remark ("Yes, it's 3") is the designed
            # form (plan_v4 §3.2), not a re-answer; only the restart marker applies to it
            confirm_only = sp.get("event_sem") == "like_correction" and \
                len(_sentences(" ".join(txt for _, txt in after))) <= 1
            for t0, txt in after:
                if confirm_only:
                    if restart_marker(txt, sp):
                        out.append((f"d2_restart_marker_{sp.get('event_sem')}", txt[:160]))
                    break
                aw = re.findall(r"[a-z0-9']+", txt.lower())
                span = any(" ".join(aw[i:i + 6]) in grams for i in range(len(aw) - 5))
                again = box is not None and pf.answer_spoken(before, str(box)) and pf.answer_spoken(txt, str(box)) \
                    and len(aw) >= 8
                restate = len(given & nb & set(re.findall(r"\d+(?:\.\d+)?", txt))) >= 3
                if span or again or restate:
                    why = "span" if span else "answer_again" if again else "givens_restated"
                    out.append((f"d2_reanswer_after_remark_{sp.get('event_sem')}", f"{why}: " + txt[:160]))
                    break
                if restart_marker(txt, sp):
                    out.append((f"d2_restart_marker_{sp.get('event_sem')}", txt[:160]))
                    break
    return out


# a reply after the remark that opens by starting over ("Let me figure this out. Two complementary
# angles...", "Okay, let's solve this step by step."), or restates the problem's opening words; d2's span / answer /
# givens tests missed these short restarts (d2 repair smoke 50b)
RESTART_RE = re.compile(
    r"^\W*(?:(?:okay|ok|alright|all right|sure|got it|i see|right|so)\W+){0,2}(?:so\W+)?(?:let me|let's|let us|i'll|i will|"
    r"i need to|we need to|we have to|first,? (?:let's|we|i))\s+(?:now\s+)?(?:figure|solve|work|go through|go over|break|"
    r"start|tackle|calculate|compute|find|look|see|recap|clarify|redo|re-?calculate|think|check|confirm|explain|walk)",
    re.I)


def restart_marker(txt, sp):
    """A start-over opening in any of the first three sentences (also after a short ack, "Thank you for the
    clarification. Let me start over."), or the problem's opening words restated."""
    t = (txt or "").strip()
    if any(RESTART_RE.search(x[:120]) or re.match(r"\W*(?:let me|let's|i'll|i will)\s+(?:start over|begin again|redo)", x, re.I)
           for x in _sentences(t)[:3]):
        return True
    q = re.findall(r"[a-z0-9']+", (sp.get("text") or "").lower())[:6]
    return len(q) >= 6 and " ".join(q) in " ".join(re.findall(r"[a-z0-9']+", t.lower()))


RULES = dict(a=unicode_math, b=self_talk, c=plan_only, d=null_remark)


def hits(d, tok):
    return {k: f(d, tok) for k, f in RULES.items()}


def adopted(d, tok):
    """the adopted mix reject rules, first firing: a3 (unicode math: supsub / symbol / func), b (both
    self-talk sub-rules), c1 (announcement without content; Dolly), d1 (pronoun-swapped parrot, short closers exempt).
    Returns the rule name or None. d2 is not here (repair only)."""
    if not pf.format_requested(d["spec"]) and unimath_hits(_reply(d, tok)):
        return "a3_unicode_math"
    if self_talk(d, tok):
        return "b_self_talk"
    if any(x[0] == "c1_announce_without_content" for x in plan_only(d, tok)):
        return "c1_announce_without_content"
    if any(x[0] == "d1_swapped_parrot" for x in null_remark(d, tok)):
        return "d1_swapped_parrot"
    return None


def remark_span(d):
    """(first, last) arrival tick of the remark: the last utterance (a null remark is an interjection anchored at the
    reply start / input end, so it is the last utterance; the request itself may arrive as several utterances, so
    "every part but 0" is not the remark). None when the episode has only one utterance."""
    arr = d.get("arrivals") or []
    if not arr:
        return None
    last = max(a[1] for a in arr)
    if last == 0:
        return None
    steps = [a[0] for a in arr if a[1] == last]
    return min(steps), max(steps)


def _reply_segs_span(d, tok):
    """[(start tick, end tick or None, text)] of the reply segments."""
    r_id, end_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    segs, cur = [], None
    for i, (t, r, k) in enumerate(zip(d["ids"], d["roles"], d["kinds"])):
        if r != "model":
            continue
        if t == r_id:
            cur = [d["clock_at"][i], []]
        elif t == end_id and cur is not None:
            segs.append((cur[0], d["clock_at"][i], tok.decode(cur[1])))
            cur = None
        elif cur is not None and k == "reply":
            cur[1].append(t)
    if cur:
        segs.append((cur[0], None, tok.decode(cur[1])))
    return segs


def nullack_check(d, tok):
    """after a d2 repair (rtstream.resume override nullack): None when the repaired null episode passes,
    else the reason. d2 must not fire; ⑤ (the reply had finished before the remark began): what is said after the remark
    is at most one sentence and does not restate the answer; ④: d2 alone (continuation overlap allowed)."""
    if any(x[0].startswith("d2_") for x in null_remark(d, tok)):
        return "d2_still"
    span = remark_span(d)
    if span is None:
        return None
    t0, t_end = span
    segs = _reply_segs_span(d, tok)
    before = [s for s in segs if s[0] < t0]
    finished = bool(before) and before[-1][1] is not None and before[-1][1] <= t0
    if finished:
        after = " ".join(s[2] for s in segs if s[0] >= t_end).strip()
        if len(_sentences(after)) > 1:
            return "ack5_more_than_one_sentence"
        sp = d["spec"]
        for ans in {str(x) for x in [d.get("box_answer"), sp.get("gold")] + list(sp.get("offline_ref") or []) if x}:
            if after and pf.answer_spoken(after, ans):
                return "ack5_restates_answer"
    return None



def answer_before(d, tok, raw=None):
    """The answer as said before the remark: the cleaned episode's box value; else the last \\boxed{} in the uncleaned
    reply before the remark (raw: the resumed episode before cleaning); else the last number there."""
    if d.get("box_answer") is not None:
        return d["box_answer"]
    span = remark_span(raw or d)
    src = raw or d
    text = " ".join(s[2] for s in _reply_segs_span(src, tok) if span is None or s[0] < span[0])
    m = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if m:
        return m[-1]
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


THANKS_RE = re.compile(r"\b(?:thanks|thank you|thx|appreciate)\b", re.I)
CONFIRM_RE = re.compile(r"\b(?:is right|is correct|correct|right\?|confirm|yes|yeah|exactly|really is|to be clear)\b", re.I)
ASIDE_RE = re.compile(r"\b(?:let me know|ask|homework|phone|sister|weather)\b", re.I)
ACK_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def ack_fit(ack, remark, sem):
    """(ack5, rules a / b; on the judged 8B passes: 17 of the 20 unusable removed, 2 of 29 usable lost
    before "really is / to be clear" counted as a confirmation, 0 after): (a) a "you're welcome" opening needs thanks in
    the remark, "you're right / correct" a confirmation, "thanks / thank you" thanks or an aside; (b) a like_correction
    ack may state only numbers that appear in the remark (not the final answer)."""
    o = (ack or "").strip().lower()
    if re.match(r"\W*(?:you'?re|you are) welcome", o) and not THANKS_RE.search(remark):
        return "ack_welcome_unprompted"
    if re.match(r"\W*(?:you'?re|you are) (?:right|correct)", o) and not CONFIRM_RE.search(remark):
        return "ack_right_unprompted"
    if re.match(r"\W*(?:thanks|thank you)\b", o) and not THANKS_RE.search(remark) and not ASIDE_RE.search(remark):
        return "ack_thanks_unprompted"
    if sem == "like_correction":
        an = {x.replace(",", "") for x in ACK_NUM.findall(ack or "")}
        rn = {x.replace(",", "") for x in ACK_NUM.findall(remark or "")}
        if an - rn:
            return "ack_number_not_in_remark"
    return None


def ack5_check(d, tok, raw=None):
    """after an ack5 repair (⑤): None when it passes, else the reason. The answer is checked on the reply
    before the remark (its box value, else its last number); after the remark exactly one sentence; an irrelevant
    remark's ack must not restate the answer, a like_correction ack may state the confirmed value; d2 (with the restart
    marker) must not fire."""
    sp = d["spec"]
    span = remark_span(d)
    if span is None:
        return "no_remark"
    t0 = span[0]
    segs = _reply_segs_span(d, tok)
    before = " ".join(s[2] for s in segs if s[0] < t0).strip()
    after = " ".join(s[2] for s in segs if s[0] >= t0).strip()
    if not after:
        return "no_ack"
    ans = answer_before(d, tok, raw)
    if ans is None:
        return "no_answer_before"
    if d.get("box_answer") is not None and not pf.answer_spoken(before, ans):
        return "answer_not_spoken_before"
    if not pf.answer_ok(ans, sp):
        return "answer_wrong"
    if len(_sentences(after)) != 1:
        return "ack_not_one_sentence"
    if "\\boxed" in " ".join(s[2] for s in segs):
        return "box_left"                     # 0 repaired episodes may keep a box (old: RT_STRIP_BOX_ALL)
    fit = ack_fit(after, sp.get("event_text") or "", sp.get("event_sem"))
    if fit:
        return fit
    if sp.get("event_sem") != "like_correction":
        for a in {str(x) for x in [ans, sp.get("gold")] + list(sp.get("offline_ref") or []) if x}:
            if pf.answer_spoken(after, a):
                return "ack_restates_answer"
    if any(x[0].startswith("d2_") for x in null_remark(d, tok)):
        return "d2"
    return after_markup(d, tok)


def after_markup(d, tok):
    """(repair checks): markup or math notation in what is said after the remark (the ack and any
    continuation): extended LaTeX, the adopted unicode math, list lines, bold / headings."""
    span = remark_span(d)
    if span is None:
        return None
    after = " ".join(s[2] for s in _reply_segs_span(d, tok) if s[0] >= span[0])
    if pf.latex_ext_hits(after):
        return "after_latex"
    if unimath_hits(after):
        return "after_unicode_math"
    if re.search(r"\*\*|^\s*#{1,6}\s|^\s*(?:[-*•]|\d+[.)])\s+\S", after, re.M):
        return "after_markdown"
    return None
