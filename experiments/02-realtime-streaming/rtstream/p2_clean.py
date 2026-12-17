"""Local cleaning of P2 teacher episodes (v4.2 - v4.5; no API, the teacher's own text only). Replaces
p2_prune (whole-segment deletion). "Pre-end" means written before the main input's true end (input_end); "before
the question ends" means before the main question's last word arrives (last utt-0 arrival; the same step here).
  1. deletions in the thinking
     meta (v4.2)      pre-end sentences that are meta talk (p2_filter.META_THINK_RE, EXTRA_META_RE), recite an
                      instruction (recites_prompt), or frame the user / the message as defective (DEFECT_RE with a
                      target). In corr episodes a sentence that mentions or acknowledges the correction is kept.
     derive (v4.3)    math tasks only (gsm8k / corr / null; RT_CLEAN_DERIVE=0 turns it off): a pre-end thought whose
                      remaining text neither derives something (a new number other than ordinals <= 3, or a
                      computation) nor mentions the correction is deleted whole.
     announce (v4.4)  math tasks, before the question ends: every unconditional announcement of an answer value
                      (\\boxed{N}, "the answer is N", "final answer", "So it's N") is deleted, whatever the value; a
                      following computation is kept; conditional preparation ("if they ask for the total, the answer
                      is 16") is kept (conditional). Answers after the question and before a correction are outside
                      the window.
     echoes (v4.4)    revise-cue echoes (REVISE_ECHO_RE) anywhere in the thinking.
     templates (v4.5) hallucinated instruction lines (p2_filter.TEMPLATE_RE) before the input end, by sentence time.
  2. replies (v4.2)   markdown and LaTeX in replies are rewritten deterministically (md_rewrite: list items become
                      sentences, ** and LaTeX outside the final \\boxed{} removed or spelled out, paragraphs kept);
                      not for Dolly items with layout constraints, and never when it would break a met constraint.
  3. re-layout        a fresh episode machine (same arrivals and events) replays the episode. Kept tokens stay at
                      their original steps and never come before the user input they saw originally; deleted spans
                      become sleep (timers <= 5 ticks) and [t] is re-asserted after any environment insertion; <now s>
                      check points are re-inserted every 1 s of user silence inside thoughts; environment tokens due
                      at a step are delivered before each write; a rewritten reply must end before the next arrival.
  meta later (v5u)    RT_CLEAN_UTT=1: the meta deletion also in each later user utterance's window (its first arrival
                      to the first reply token after its last arrival); drop back_reference_later
  drops               meta_mixed / echo_mixed (a deleted sentence derives something), back_reference (kept pre-end
                      thinking refers back), back_reference_answer (remaining thinking refers to a deleted answer),
                      template_loop (a template line twice or more), template_post (a template line after the input
                      end), rewrite_overflow, replay / causality (re-layout failed the Timeline checks).
Writes DIR_clean/episodes.jsonl (cleaned and unchanged episodes; dropped ones left out), clean_report.json (outcomes,
pre-end think tokens before / after, deletions per class) and md_examples.json (5 replies before / after the rewrite).
Check afterwards with rtstream.p2_audit DIR_clean and analysis/exp02/clean_eval.py.
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_ARM=A PYTHONPATH=. python -m rtstream.p2_clean DIR
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys

from . import feature_stats as FS
from .format import MODEL, STEPS_PER_TICK, Ids, bucket, extend_tokenizer
from .p2_filter import (LATEX_RE, LIST_RE, META_THINK_RE, TEMPLATE_RE, _nums, format_requested, recites_prompt,
                        template_loop)

T_ID, R_ID, END_ID = 151669, 151670, 151681
DEFECT_RE = (r"\b(?:typo|typos|confus\w*|cut off|cuts off|incomplete|unclear|unfinished|garbled|a mistake|mistakes?|"
             r"doesn't make sense|does not make sense|not complete|not clear)\b")
DEFECT_TARGET_RE = r"\b(?:user|they|their|message|sentence|question|input|transcript|request|text|it)\b"
# echoes of the v2/v3 revise cue (REVISE / REVISE3; on in qc5_A, off since v4.2), deleted anywhere in the thinking
REVISE_ECHO_RE = (r"\b(?:new words|these words|(?:the )?user's (?:new )?words)\b[^.]{0,40}\bchange\b|\bassumed above\b|"
                  r"\bcontinue the thought\b|\bone short correction\b|\bat most 15 words\b|\bitems, not components\b")
# v4.4 : before the main question's last word arrives, an unconditional announcement of the answer is
# deleted whatever its value (the computation is kept); a conditional preparation ("if they ask for the total, 16") stays
ANNOUNCE_RE = re.compile(
    r"(?:,?\s*\b(?:so|thus|then|therefore|giving|which gives)\s+)?\\boxed\{[^{}]*\d[^{}]*\}"
    r"|(?:,\s*|\b)(?:(?:and|so|then|thus|therefore|which means)\s+)?(?:the\s+|my\s+|our\s+)?(?:(?:final|correct|right|actual|main|real|exact|likely|expected)\s+)?answer"
    r"\s*(?:is|would be|will be|should be|must be|=|:)(?:\s+that\b)?"
    r"|\bfinal answer\b:?"
    r"|^\s*(?:so|then)\s+(?:it's|it is|that's|that is)(?=\s+\$?\d)", re.I)
# a conditional preparation: a condition word in the announcement's own clause ("if they ask for the total, the answer is
# 16", "the answer is 16 if ..."); whether-type "if" (confirm / know / check if ...) and "unless told otherwise" do not count
COND_RE = r"\b(?:if|assuming|assume|suppose|supposing|in case|depending on|provided)\b"
COND_NOT_RE = (r"\b(?:confirm|check|know|ask|asking|see|wonder|clarify|determine|figure out|unsure|sure|whether|or)\s+if\b"
               r"|\b(?:unless|if not) (?:instructed|told|asked|specified)\b")


def conditional(text: str, m) -> bool:
    """The announcement matched by m is conditioned within its own clause (same sentence, no sentence break)."""
    before = re.split(r"[.;:!?]\s", text[:m.start()])[-1][-80:]
    after = re.split(r"[.;:!?]\s", text[m.end():])[0][:80]
    for part in (before, after):
        for c in re.finditer(COND_RE, part, re.I):
            ctx = part[max(0, c.start() - 20):c.end() + 25]
            if not re.search(COND_NOT_RE, ctx, re.I) and not re.search(r"[\"\u201c]", part[:c.start()][-3:]):
                return True
    return False


ANSWER_BACKREF_RE = (r"\b(?:my|the) (?:earlier|previous|initial|first|guessed) (?:answer|guess)\b|"
                     r"\banswer (?:I|we) (?:gave|got|said|guessed)\b|\bthat(?:'s| is) (?:still )?(?:the|my) answer\b|"
                     r"\b(?:matches|same as) (?:what I (?:had|said|got)|before|earlier)\b")
BACKREF_RE = r"\b(?:as I (?:said|noted|mentioned|thought|wrote)|I (?:already|previously) (?:noted|said|asked|wrote)|earlier I)\b"
# D2 (review 26 Nov): also - (hyphen or U+2212), / and ÷ between numbers ("10 - 4", "12/4" were not recognised); used
# for new generation from now on; the old data gets one consolidated rebuild with every rule change at mix assembly
ARITH_RE = r"\d\s*(?:[x\u00d7*+/\u00f7\u2212-]|times|divided by|plus|minus)\s*\$?\d|=\s*\$?\d"


# variants the readers found after the first cleaning (20 Nov): planning to ask / prompt / invite the user, "I can't
# proceed without ...", invented history, offers of further help, "friendly and open-ended" reply planning
EXTRA_META_RE = [
    r"\b(?:ask|prompt|request|invite|encourag)\w*\b[^.?!]{0,50}\b(?:clarif\w*|complete|finish|full|rest|details|specif\w*|more|"
    r"context|question|if they|whether they|what they)\b",
    r"\b(?:I can't|I cannot|I can not|can't) (?:proceed|provide|answer|give|help|determine|be sure)\b|\bwithout (?:more|knowing|"
    r"further|additional) (?:info\w*|details|context|the specific\w*|what)",
    r"\b(?:previous|earlier|initial|original|prior) (?:message|conversation|response|query|instruction|example|context|turn|"
    r"answer)s?\b|\bconversation history\b|\bcheck the history\b",
    r"\banything else\b|\bfurther (?:help|questions|assistance)\b|\bopen-ended\b|\boffer(?:ing)? (?:help|assistance)\b|"
    r"\bfriendly\b",
    r"\b(?:confirm|clarify|check) (?:if|whether|what|which) (?:they|the user)\b|\btesting (?:me|the assistant|if|whether)\b",
]


CORR_MENTION_RE = r"\bcorrect(?:ed|ion|ions|ing)\b|\binstead of\b|\bmeant\b|\bnot \$?\d|\bshould (?:be|read)\b|\bchanged? (?:it |that )?to\b"
MATH_TASKS = ("gsm8k", "corr", "null", "lmath")
# v4.3 : in math tasks, a thought written before the input ended is kept only if what remains of it
# derives something (a new number other than an ordinal <= 3, or a computation) or mentions a correction


def mentions_correction(s: str, task: str) -> bool:
    """Correction episodes only: the sentence acknowledges or talks about the correction (Exp 01's explicit
    acknowledgement detector, or corrected / correction / instead of / meant / should be ...)."""
    if task != "corr":
        return False
    from analysis.interaction.ack import EXPLICIT_RE
    return bool(EXPLICIT_RE.search(s) or re.search(CORR_MENTION_RE, s, re.I))


def derives(text: str, seen: str) -> bool:
    new = {v for v in _nums(text) - _nums(seen) if not (v == int(v) and 0 <= v <= 3)}
    return bool(new or re.search(ARITH_RE, text))


# clean v5 (review of the 25% checkpoint): "I should prompt them." without an object, and defect framing about
# "the problem" ("Maybe the original problem was cut off.")
EXTRA_META_V5 = [r"\bI (?:should|will|need to|could|might|can) (?:prompt|ask|nudge) (?:them|the user)\b",
                 r"\b(?:the|this|that) (?:original )?(?:problem|query|prompt)\b[^.?!]{0,20}\b(?:cut off|incomplete|"
                 r"unfinished|truncated|missing)\b"]


def bad_sentence(s: str) -> bool:
    if os.environ.get("RT_CLEAN5", "0") == "1" and any(re.search(x, s, re.I) for x in EXTRA_META_V5):
        return True
    if re.search(META_THINK_RE, s, re.I) or recites_prompt(s) or re.search(REVISE_ECHO_RE, s, re.I):
        return True
    if any(re.search(x, s, re.I) for x in EXTRA_META_RE) or re.search(TEMPLATE_RE, s, re.I):
        return True
    return bool(re.search(DEFECT_RE, s, re.I) and re.search(DEFECT_TARGET_RE, s, re.I))


def thought_segments(d, *, across_reply=False):
    segs, cur, open_ = [], None, False
    for i in range(d["prompt_len"], len(d["ids"])):
        if d["roles"][i] != MODEL:
            continue
        t, k = d["ids"][i], d["kinds"][i]
        if t == T_ID:
            if not open_:
                cur = []
                segs.append(cur)
                open_ = True
        elif k == "think" and open_:
            cur.append(i)
        elif across_reply and (t == R_ID or k == "reply"):
            # Long math can briefly switch to a spoken status while the same thought is open.
            continue
        elif t == END_ID and open_:
            open_ = False
        else:
            open_ = False
    return [s for s in segs if s]


def sentences(tok, ids_pos, ids):
    """Split a run of think tokens (positions) into sentences: [(positions, text)]."""
    out, cur = [], []
    for j, p in enumerate(ids_pos):
        cur.append(p)
        piece = tok.decode([ids[p]])
        nxt = tok.decode([ids[ids_pos[j + 1]]]) if j + 1 < len(ids_pos) else " "
        if "\n" in piece or (piece.rstrip("\"')]* ").endswith((".", "!", "?")) and nxt[:1].isspace()):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    from . import sentsplit
    if sentsplit.ON and len(out) > 1:              # RT_SENT=punkt: keep a chunk boundary only where Punkt breaks
        texts = [tok.decode([ids[p] for p in s]) for s in out]
        ok = sentsplit.breaks("".join(texts))
        merged, pos = [out[0]], len(texts[0])
        for k in range(1, len(out)):
            start = pos + (len(texts[k]) - len(texts[k].lstrip()))
            if start in ok or texts[k - 1].endswith("\n"):
                merged.append(out[k])
            else:
                merged[-1] = merged[-1] + out[k]
            pos += len(texts[k])
        out = merged
    return [(s, tok.decode([ids[p] for p in s])) for s in out]


FUNC_END_RE = r"\b(?:so|and|then|thus|the|is|be|with|in|of|boxed|answer|that|to|a|an|which|would|should|will)\W*$"


CLEAN5 = os.environ.get("RT_CLEAN5", "0") == "1"
# re-layout without timer overshoot, and reply text after a shortened (rewritten) reply segment pulled
# earlier when nothing but that segment's own removed text lies in between (no input, no thinking)
RELAYOUT2 = os.environ.get("RT_RELAYOUT2", "0") == "1"
# (the corr rerun, A0 + deletion): the user's rule "no hard cuts in thinking". At every join where words
# of the correction arrive inside a running thought (the trigger re-prompt, the value re-prompt, also corrections
# inside the question), if the text before the join does not end a sentence or clause and the thought after the
# arriving words starts a new sentence (an opener), the half-sentence back to the last sentence / clause end is deleted.
# Pure deletion, decided by program at the join (no future information). If no sentence end precedes it in the thought,
# nothing is deleted and the episode is flagged (halfsent_whole)
HALFSENT = os.environ.get("RT_HALFSENT", "0") == "1"
# (closed loop, (b)): with RT_CLEAN_UTT=1 the pre-end meta deletion also covers every later user utterance:
# a sentence written from that utterance's first arrival up to the first reply token at or after its last arrival
# (the same window CLEAN5 uses for the main input) is deleted when bad_sentence(); the kept thinking is then checked
# for back references (BACKREF_RE) as a whole (drop: back_reference_later)
CLEAN_UTT = os.environ.get("RT_CLEAN_UTT", "0") == "1"
CLEAN_UTT_WINDOW = os.environ.get("RT_CLEAN_UTT_WINDOW", "reply")   # reply (to the first reply after the end) | during
HALFSENT_JOINS = os.environ.get("RT_HALFSENT_JOINS", "all")          # "all", or e.g. "trigger,value"
HS_END_RE = re.compile(r"[.!?;:][\"')\]]*\s*$")
HS_OPENER_RE = re.compile(r"^\s*(?:So|Okay|OK|Wait|Hmm|Oh|Alright|Now|Let me|Let's|The user|They|User|Hold on|Actually|Ah)\b")
HS_TRIGGER_RE = re.compile(r"\b(?:wait|sorry|actually|i mean|i meant|hold on|i made a mistake|let me correct|make that|"
                           r"correction|instead of|should (?:be|read)|replace|typo|oops)\b|\bno,", re.I)


def halfsent_joins(d, tok):
    """[(join_type, delete_positions or None)] for the correction joins of a corr episode (None: the half-sentence is
    the whole thought; flagged, not deleted). join_type: "value" if the words arriving at the join complete the new
    value, "trigger" if they hold a correction trigger word, else "other" (after the correction began)."""
    sp = d["spec"]
    if sp.get("task") != "corr":
        return []
    ids, roles, kinds = d["ids"], d["roles"], d["kinds"]
    n2 = str(sp.get("N2", ""))
    n2 = n2[:-2] if n2.endswith(".0") else n2
    ctext = sp["events"][0]["text"] if sp.get("events") else sp.get("event_text", "")
    # where the correction begins: the first event arrival, or (inside the question) the env token where its text starts
    env = [i for i in range(d["prompt_len"], len(ids)) if roles[i] != MODEL and ids[i] < T_ID]
    start = None
    if sp.get("events"):
        ev0 = min((a[0] for a in d["arrivals"] if a[1] != 0), default=None)
        start = next((i for i in env if d["clock_at"][i] >= ev0), None) if ev0 is not None else None
    elif ctext:
        txt, pos = "", []
        for i in env:
            pos.append((len(txt), i))
            txt += tok.decode([ids[i]])
        k = txt.find(ctext[:12])
        start = next((i for p, i in pos if p >= k), None) if k >= 0 else None
    if start is None:
        return []
    out, i, L = [], d["prompt_len"], len(ids)
    while i < L:
        if not (roles[i] == MODEL and kinds[i] == "think"):
            i += 1
            continue
        j = i                                                  # a run of thinking tokens [i, j)
        while j < L and roles[j] == MODEL and kinds[j] == "think":
            j += 1
        k = j                                                  # the next model content token after the join
        while k < L and not (roles[k] == MODEL and kinds[k] in ("think", "reply")):
            k += 1
        arriving = [x for x in range(j, k) if roles[x] != MODEL and ids[x] < T_ID]
        if k < L and kinds[k] == "think" and arriving and arriving[-1] >= start:
            words = tok.decode([ids[x] for x in arriving])
            # the thought's text before the join (back to the thought's start: the last [/] or reply token)
            b = j - 1
            while b >= d["prompt_len"] and not ((roles[b] == MODEL and ids[b] == END_ID) or kinds[b] == "reply"):
                b -= 1
            th = [x for x in range(b + 1, j) if roles[x] == MODEL and kinds[x] == "think"]
            before = tok.decode([ids[x] for x in th[-12:]])
            after = tok.decode(ids[k:k + 8])
            if th and not HS_END_RE.search(before) and HS_OPENER_RE.search(after):
                jt = "value" if n2 and re.search(r"(?<![\d.,])" + re.escape(n2) + r"(?![\d])", words) else \
                    ("trigger" if HS_TRIGGER_RE.search(words) else "other")
                # back to the last sentence / clause end inside this thought
                cut = None
                for m in range(len(th) - 1, -1, -1):
                    if HS_END_RE.search(tok.decode([ids[x] for x in th[max(0, m - 3):m + 1]])):
                        cut = m + 1
                        break
                out.append((jt, th[cut:] if cut is not None and cut < len(th) else None))
        i = j
    return out
# clean v5 (25% checkpoint review): "present ... in a box" / "box the answer" / "put ... in a box" after a
# value has been worked out (in the sentence or the one before) is an unconditional announcement too
BOX_INTENT_RE = re.compile(r"(?:,?\s*\b(?:and|so|then)\s+)?\b(?:I(?:'ll| will| should| need to| can| must)?\s+)?(?:present|put|"
                           r"place|write|give|show|enclose|wrap)\b[^.!?\n]{0,40}?\b(?:in|inside|within) (?:a |the )?"
                           r"(?:\\?boxed?|box)\b|\bbox (?:the|that|this|it|my|our)\b(?: (?:final )?(?:answer|result|number|value))?",
                           re.I)


def box_intents(text, prev=""):
    if not CLEAN5 or not re.search(r"\d", text + " " + prev):
        return []
    return list(BOX_INTENT_RE.finditer(text))


def announcements(text):
    """Matches that commit to a value: a \\boxed{} with a number, or an answer phrase followed by a number."""
    out = []
    for m in ANNOUNCE_RE.finditer(text):
        if "\\boxed" in m.group(0) or re.match(r"[^.;!?\d]{0,30}?\$?\d", text[m.end():]):
            out.append(m)
    return out


def announce_cut(tok, ids, pos, text, prev=""):
    """Token positions of the unconditional answer announcements in one sentence ([] if none or conditional).
    A sentence-final \\boxed{} goes alone (with a connective before it); an answer phrase ("so the answer is") goes with
    the rest of the sentence, unless a computation follows it ("the answer is 35 / 5 = 7"), in which case only the phrase
    goes. The whole sentence goes when a box sits mid-sentence, or when what is left holds no computation and the phrase
    took the sentence's end, or the leftover is fewer than 3 words or ends in a function word."""
    ms = announcements(text) + box_intents(text, prev)
    if not ms or any(conditional(text, m) for m in ms):
        return [], ()
    forms = tuple(sorted({"boxed" if "\\boxed" in m.group(0) else "answer_is" if "answer" in m.group(0).lower()
                          else "box_intent" if BOX_INTENT_RE.fullmatch(m.group(0)) else "so_its" for m in ms}))
    off = [len(tok.decode([ids[q] for q in pos[:k]])) for k in range(len(pos) + 1)]
    cut, whole, to_end = [], False, False
    for m in ms:
        a, b = m.start(), m.end()
        if "\\boxed" in m.group(0):
            whole |= bool(re.search(r"[A-Za-z0-9]", text[b:]))
        elif not re.search(ARITH_RE, text[b:]):
            b = len(text.rstrip("\n"))
            to_end = True
        cut.append((a, b))
    gone = [p for k, p in enumerate(pos) if any(off[k + 1] > a and off[k] < b for a, b in cut)]
    left = tok.decode([ids[p] for p in pos if p not in gone]).strip()
    if whole or (not re.search(ARITH_RE, left) and (to_end or len(re.findall(r"[A-Za-z0-9]+", left)) < 3
                                                   or re.search(FUNC_END_RE, left, re.I))):
        return list(pos), forms
    return gone, forms


BOX_DOLLAR_RE = (r"\$\s*\\boxed|\\boxed\{(?:[^{}]|\{[^{}]*\})*\}\s*\$|\$(?!\s?\d)|"
                 r"\$\s+\d[\d.,]*\s*(?:%|times\b|divided by\b|=)")


def strip_box_dollars(text: str) -> str:
    """clean v5: "$\\boxed{38}$" -> "\\boxed{38}"; a lone "$" that is not a currency amount ("is $. \\boxed{38}") goes."""
    text = re.sub(r"\s*\$\s*\.\s*(\$?\s*\\boxed)", r" \1", text)          # "is $. $\\boxed" -> "is \\boxed"
    text = re.sub(r"\$\s*(\\boxed\{(?:[^{}]|\{[^{}]*\})*\})\s*\$?", r"\1", text)
    # 75% review: "$ 60% times 900" is a LaTeX dollar before a number in a calculation, not money ("$" + space, a
    # number, then % / times / divided by / = within a short span)
    text = re.sub(r"\$\s+(?=\d[\d.,]*\s*(?:%|times\b|divided by\b|=))", "", text)
    # 27 Nov fix: a "$" takes one following space only when it opens math (start or after whitespace: "is $ x" ->
    # "is x"); a closing "$" keeps the word gap ("$a$ and $b$ are" was "aand bare")
    return re.sub(r"(?:(?<=\s)|^)\$(?!\s?\d)\s?|\$(?!\s?\d)", "", text)


def md_rewrite(text: str, math: bool = True) -> str:
    """Markdown / LaTeX in a spoken reply -> plain sentences; the final \\boxed{...} is kept. math=False (lmath: the math path garbled spoken math, judge 1 major / 2 minor of 4) rewrites the markdown only (lists, **,
    headings) and leaves LaTeX as it is, so the filter rejects it."""
    if CLEAN5:
        text = strip_box_dollars(text)
    m = list(re.finditer(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}", text))
    tail = text[m[-1].start():] if m else ""
    body = text[:m[-1].start()] if m else text
    rep = [(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2"), (r"\\times|\\cdot", " times "), (r"\\div", " divided by "),
           (r"\\sqrt\{([^{}]*)\}", r"the square root of \1"), (r"\\text\{([^{}]*)\}", r"\1"), (r"\\left|\\right", ""),
           (r"\\quad|\\qquad|\\,|\\;", " "), (r"\\%", "%"), (r"\\\$", "$"), (r"\$\$|\\\[|\\\]|\\\(|\\\)", ""),
           (r"\*\*", ""), (r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1")]
    if CLEAN5:
        # clean v5: inline math delimiters left after the LaTeX commands are spelled out ("$ 2 times 12 = 24 $")
        rep = rep + [(r"\$\s+([^$\n]*?[=+\-*/][^$\n]*?)\s+\$", r"\1"), (r"\$(\\[A-Za-z]+[^$\n]*?)\$", r"\1")]
    if not math:
        rep = [(r"\*\*", "")]
    for a, b in rep:
        body = re.sub(a, b, body)
    paras = []
    blocks = re.split(r"\n\s*\n", body)
    for bi, para in enumerate(blocks):                 # paragraph breaks are kept; lines inside one are joined
        out = []
        lines_ = [ln for ln in para.split("\n") if re.sub(r"^\s*(?:\d+[.)]|[-*\u2022])\s+|^#+\s*", "", ln).strip()]
        for li, ln in enumerate(lines_):
            s = re.sub(r"^\s*(?:\d+[.)]|[-*\u2022])\s+", "", ln).strip()
            s = re.sub(r"^#+\s*", "", s)
            if not s:
                continue
            runs_into_box = CLEAN5 and tail and bi == len(blocks) - 1 and li == len(lines_) - 1 and "\n" not in body[-2:]
            if not s.endswith((".", "!", "?", ":")) and not runs_into_box:
                s += "."
            out.append(s)
        if out:
            paras.append(re.sub(r"[ \t]{2,}", " ", " ".join(out)).replace(" .", ".").replace(" ,", ","))
    body = "\n\n".join(paras)
    return (body + ("\n\n" + tail if tail and "\n\n" in body else (" " + tail if tail else ""))).strip()


# in P2v2 math episodes (spec "cell", task gsm8k / null / corr / lmath) the \\boxed{} is the teacher's
# verification channel only: it is stripped from the spoken reply before the episode is built, and its last value is
# kept as d["box_answer"] (p2_filter checks the answer against it and requires the answer to be spoken).
STRIP_BOX = os.environ.get("RT_STRIP_BOX", "0") == "1"
BOX_TASKS = ("gsm8k", "null", "corr", "lmath")
STRIP_ALL = os.environ.get("RT_STRIP_BOX_ALL", "0") == "1"   # old P2 math too (rebuilt from the raw shards)


def strip_applies(spec: dict, task: str, text: str) -> bool:
    """Whether the box is stripped from this reply segment: RT_STRIP_BOX, a math task, a box present, and a P2v2 spec
    (p2v2_specs / aqua_source set base_pool; old P2 specs have none) or RT_STRIP_BOX_ALL (the old P2 math rebuild).
    The gate until 26 Nov tested spec["cell"], which no spec has, so no P2v2 pilot cell was ever stripped."""
    return (STRIP_BOX and task in BOX_TASKS and "\\boxed{" in text
            and bool(spec.get("cell") or spec.get("base_pool") or STRIP_ALL))


BOX_FULL_RE = r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}"


LEAD_RE = (r"(?:\b(?:is|are|was|equals|equal to|comes to|gives|makes|of|be|answer|result|total)\s*|[:=]\s*)$")


def _plain(v: str) -> str:
    """A box payload as plain text: \\frac{a}{b} -> a/b, \\sqrt{x} -> the square root of x, other commands dropped."""
    for a, b in ((r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2"), (r"\\sqrt\{([^{}]*)\}", r"the square root of \1"),
                 (r"\\(?:left|right|,|!|;)", ""), (r"\\pi", "pi"), (r"\\text\{([^{}]*)\}", r"\1"), (r"\\%", "%"),
                 (r"\\[A-Za-z]+", ""), (r"[{}$]", "")):
        v = re.sub(a, b, v)
    return re.sub(r"\s+", " ", v).strip()


_THINK_BOX = re.compile(r"\\boxed\b(?:[ \t]*\{)?")
_TEX_PAYLOAD = re.compile(r"\\(?:[A-Za-z]+|[^\w\s])|[_^]\{|\$[^$\n]+\$")
_BOX_BRACES = re.compile(r"\\[{}]|[{}]")
_BOX_WRAPPER = (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"))


def _think_box_edits(text):
    """Find balanced boxes and remove a surrounding math wrapper when it encloses only the box."""
    cursor = 0
    while match := _THINK_BOX.search(text, cursor):
        start, end, payload = match.start(), match.end(), ""
        balanced = False
        if match[0].endswith("{"):
            depth = 1
            for brace in _BOX_BRACES.finditer(text, match.end()):
                depth += {"{": 1, "}": -1}.get(brace[0], 0)
                if depth == 0:
                    balanced = True
                    end = brace.end()
                    payload = strip_think_box(text[match.end():brace.start()])
                    if _TEX_PAYLOAD.search(payload):
                        payload = _plain(payload)
                    break
        left = len(text[:start].rstrip(" \t"))
        right = end + len(text[end:]) - len(text[end:].lstrip(" \t"))
        for op, close in _BOX_WRAPPER:
            if left - len(op) >= cursor and text[:left].endswith(op) and (not balanced or text.startswith(close, right)):
                start = left - len(op)
                if balanced:
                    end = right + len(close)
                break
        # An interrupted box retains whatever text followed its opener.
        yield start, end, payload
        cursor = end


def strip_think_box(text: str) -> str:
    for start, end, value in reversed(list(_think_box_edits(text))):
        text = text[:start] + value + text[end:]
    return text


def think_box_rewrites(ids, segments, tok):
    """Retokenize changed thinking runs and retain the input or marker boundaries between them."""
    for positions in segments:
        chunks = []
        for p in positions:
            if not chunks or p != chunks[-1][-1] + 1:
                chunks.append([])
            chunks[-1].append(p)
        parts = [tok.decode([ids[p] for p in run]) for run in chunks]
        text = "".join(parts)
        edits = list(_think_box_edits(text))
        offset = 0
        for run, part in zip(chunks, parts):
            limit = offset + len(part)
            new = part
            for start, end, value in reversed(edits):
                if start < limit and end > offset:
                    new = new[:max(start - offset, 0)] + (value if end <= limit else "") + new[end - offset:]
            if new != part:
                yield run, tok.encode(new, add_special_tokens=False), part, new
            offset = limit


BACKREF_VALUE_RE = re.compile(r"\b(?:above|as (?:I|we) (?:said|found|got|wrote)|that (?:number|value|answer|result)|"
                              r"the boxed|in the box)\b", re.I)


def box_fragments(d, tok):
    """a \\boxed left in a stripped reply. Reads the reply characters in token order with the points where
    user tokens or model markers came in between. Returns (positions to delete, reject reason or None, stats):
      cut off by input  an unclosed box (or a bare "\\boxed" without its brace) followed by arriving user tokens:
                        its tokens (from the one holding the backslash, with a lone "$" token before it, up to the last
                        reply token before the input) are deleted, so the reply breaks off where the user cut in
      split by input    a box closed only after user tokens: the episode is rejected (box_split_by_input)
      split by a pause  a box closed after a model marker (sleep) but no input: rejected too (box_split_by_pause)
      unclosed at end   an unclosed box with nothing after it: its tokens are deleted"""
    ids, roles, kinds = d["ids"], d["roles"], d["kinds"]
    chars, pos_of = [], []
    env_at, mark_at = set(), set()
    for p in range(d["prompt_len"], len(ids)):
        if roles[p] == MODEL and kinds[p] == "reply":
            for ch in tok.decode([ids[p]]):
                chars.append(ch)
                pos_of.append(p)
        elif chars:
            (mark_at if roles[p] == MODEL else env_at).add(len(chars))
    text = "".join(chars)
    frag, why, stt = set(), None, collections.Counter()
    for m in re.finditer(r"\\boxed", text):
        k = m.end()
        while k < len(text) and text[k] == " ":
            k += 1
        close = None
        if k < len(text) and text[k] == "{":
            depth = 0
            for q in range(k, len(text)):
                depth += text[q] == "{"
                depth -= text[q] == "}"
                if depth == 0:
                    close = q
                    break
        end = close if close is not None else len(text)
        env_in = sorted(e for e in env_at if m.start() < e <= end)
        if close is not None:
            if env_in:
                stt["box_split_by_input"] += 1
                why = why or "box_split_by_input"
            elif any(m.start() < e <= close for e in mark_at):
                stt["box_split_by_pause"] += 1
                why = why or "box_split_by_pause"
            continue
        cut = env_in[0] if env_in else len(text)
        stt["box_cut_off_by_input" if env_in else "box_unclosed_at_end"] += 1
        ps = sorted({pos_of[q] for q in range(m.start(), cut)})
        first = ps[0]
        prev = [q for q in range(len(chars)) if pos_of[q] < first]
        if prev and tok.decode([ids[pos_of[prev[-1]]]]).strip() == "$":
            ps.insert(0, pos_of[prev[-1]])
        frag |= set(ps)
        val = re.sub(r"[^0-9.]", "", text[m.end():cut])
        rest = text[cut:]
        if val and BACKREF_VALUE_RE.search(rest):
            stt["box_fragment_value_backref"] += 1
        elif val:
            stt["box_fragment_with_value"] += 1
    return frag, why, stt


def strip_box(text: str, info: dict | None = None) -> str:
    """A reply segment without its \\boxed{...}. A box that is the object of an answer phrase ("the
    final answer is \\boxed{8}") becomes its value only if the value is plain: an integer or a decimal as written, a
    simple fraction or a percent in words (spoken_math.plain_value: "three quarters", "36 percent"); LaTeX, an
    expression, an interval or a set is not inserted and info["unspeakable"] is set (the episode then fails
    result_only_in_box). A box on its own (after the spoken answer) goes, with a connective before it. A box inside a
    sentence without an answer phrase becomes its plain value too (B4; type suffix _inline). info["insert"] collects
    the inserted value types."""
    from .spoken_math import plain_value
    info = info if info is not None else {}

    def repl(m):
        before = text[:m.start()]
        after = text[m.end():]
        connective = bool(re.match(r"\s*,?\s*(?:so|thus|that is|which is|i\.e\.|giving|or)\b", m.group(0), re.I))
        lead = re.search(LEAD_RE, before.rstrip(" $"), re.I)
        # B4 (review 26 Nov): a box on its own (after a sentence end, nothing but punctuation after it) or after a
        # connective duplicates the spoken answer and goes; any other box is inside a sentence ("is currently
        # \boxed{39} years old") and becomes its plain value, as after an answer phrase. It is never just deleted
        at_end = bool(re.match(r"\s*\$?\s*[.!?]?\s*(?:\n|$)", after))
        standalone = not lead and at_end and (connective or re.search(r"(?:^|[.!?:]|\n)\s*$", before.rstrip(" $")))
        if standalone:
            return ""
        mb = re.search(BOX_FULL_RE, m.group(0))
        pv = plain_value(mb.group(0)[7:-1]) if mb else None
        if pv is None:
            info["unspeakable"] = True
            return ""
        info.setdefault("insert", []).append(pv[0] if lead else pv[0] + "_inline")
        keep = m.group(0)[:mb.start()].rstrip(" $") if (connective and not lead) else ""   # "Thus \boxed{5} apples"
        return (keep + " " if keep else " ") + pv[1]
    t = re.sub(r"(?:,?\s*(?:so|thus|that is|which is|i\.e\.|giving|or)\s*(?=\s*\$?\\boxed))?\s*\$?" + BOX_FULL_RE + r"\$?",
               repl, text, flags=re.I)
    t = re.sub(r"\s+([.,;!?])", r"\1", t)
    t = re.sub(r"[,;:]+([.!?])", r"\1", t)                   # "forty-two,." -> "forty-two."
    t = re.sub(r"[ \t]{2,}", " ", t).rstrip()
    if t.strip() and not t.rstrip().endswith((".", "!", "?")):
        t = t.rstrip(" ,;:") + "."
    return t


def _box_fields(info):
    return dict(box_unspeakable=bool(info.get("unspeakable")), box_insert=info.get("insert", []))


def last_box(text: str):
    m = list(re.finditer(BOX_FULL_RE, text))
    return m[-1].group(0)[7:-1] if m else None


def feature_hits(d, d2):
    """applied counters of the clean features for one episode (rtstream.feature_stats)."""
    st, ep = d.get("_stats") or {}, FS.ep_key(d["spec"])
    if STRIP_BOX and d2 is not None and d2.get("box_answer") is not None:
        FS.hit("strip_box", ep)
    if STRIP_BOX and d2 is not None and d2.get("box_unspeakable"):
        FS.hit("strip_box", None, "unspeakable")
    for k in ("box_cut_off_by_input", "box_unclosed_at_end", "box_split_by_input", "box_split_by_pause",
              "box_fragment_with_value", "box_fragment_value_backref"):
        if st.get(k):
            FS.hit("strip_box", None, k, st[k])
    if CLEAN5 and st.get("_f_clean5_late_window"):
        FS.hit("clean5", ep)
    if RELAYOUT2 and (st.get("_f_relayout2_sleeps") or st.get("relayout_need_waits") or st.get("relayout_pulled_tokens")
                      or st.get("relayout_rewrite_shorter")):
        FS.hit("relayout2", ep)
    if CLEAN_UTT and st.get("_f_clean_utt_windows"):
        FS.hit("clean_utt", None, "episodes_with_windows")
        if any(k.startswith("meta_later_utt_") for k in st):
            FS.hit("clean_utt", ep)              # applied = episodes with a deletion in a later utterance window
    if HALFSENT and any(k.startswith("halfsent_") for k in st):
        FS.hit("halfsent", ep)


def clean_one(d, tok, I, stok, md_examples, *, replay_input=None, pin_reply=False):
    from .p2_build import episode
    ids, kinds, clock = d["ids"], d["kinds"], d["clock_at"]
    ie = d["input_end"]
    # 1. sentences to delete: meta (pre-end), answer announcements (before the main question's last word), revise-cue
    #    echoes (anywhere); then, in math tasks, pre-end thoughts that derive nothing
    task = d["spec"]["task"]
    strip_thinking = os.environ.get("RT_STRIP_BOX_THINK") == "1"
    last_main = max((a[0] for a in d["arrivals"] if a[1] == 0), default=None)
    reply_after = next((c for k_, c in zip(kinds, clock) if k_ == "reply" and ie is not None and c >= ie), float("inf"))
    first_event = min((a[0] for a in d["arrivals"] if a[1] != 0), default=None)
    st_ = collections.Counter()
    d["_stats"] = st_
    utt_windows = []                                   # (start, end, reply_after) per later user utterance
    if CLEAN_UTT:
        span = collections.defaultdict(list)
        for a in d["arrivals"]:
            if a[1] != 0:
                span[a[1]].append(a[0])
        for u, steps in sorted(span.items()):
            e_ = max(steps)
            ra = next((c for k_, c in zip(kinds, clock) if k_ == "reply" and c >= e_), float("inf"))
            utt_windows.append((min(steps), e_, ra))
        st_["_f_clean_utt_windows"] += len(utt_windows)
    # template lines : a loop anywhere, or one after the input end, drops the episode; before the end
    # they are deleted as meta sentences
    think_all = tok.decode([t for t, k in zip(ids, kinds) if k == "think"])
    if template_loop(think_all):
        return None, "template_loop", 0, 0
    if ie is not None and re.search(TEMPLATE_RE, tok.decode([t for t, k, c in zip(ids, kinds, clock)
                                                             if k == "think" and c >= ie]), re.I):
        return None, "template_post", 0, 0
    if re.search(TEMPLATE_RE, think_all, re.I):
        st_["template_pre_episodes"] += 1
    gone, n_sent = set(), 0
    math_task = task in MATH_TASKS and os.environ.get("RT_CLEAN_DERIVE", "1") == "1"
    pre_tokens, pre_pos = 0, set()
    for seg in thought_segments(d):
        pre = ie is not None and max(clock[p] for p in seg) < ie
        if pre:
            pre_tokens += len(seg)
            pre_pos |= set(seg)
        seen_seg = tok.decode([t for t, r in zip(ids[d["prompt_len"]:seg[-1] + 1], d["roles"][d["prompt_len"]:seg[-1] + 1])
                               if r != MODEL and t < T_ID])
        kept_text, seg_gone = [], set()
        keep_final_line = False
        prev_text = ""
        for pos, text in sentences(tok, seg, ids):
            s_time = max(clock[q] for q in pos)
            # clean v5: meta / defect sentences go by their own time, up to the first reply token after the input end
            # (the segment-level rule missed them in thoughts that run past the input end: 498 of 2,730 accepted)
            s_meta = (ie is not None and s_time < reply_after) if CLEAN5 else pre
            if CLEAN5 and s_meta and not pre:
                st_["_f_clean5_late_window"] += 1       # feature counter: a sentence the v5 window covers, pre does not
            s_utt = None
            if not s_meta and utt_windows:
                s_utt = next((("during" if s_time < e_ else "gap") for a_, e_, ra in utt_windows
                              if a_ <= s_time < (e_ if CLEAN_UTT_WINDOW == "during" else ra)), None)
            seen = tok.decode([t for t, r in zip(ids[d["prompt_len"]:pos[-1] + 1], d["roles"][d["prompt_len"]:pos[-1] + 1])
                               if r != MODEL and t < T_ID])
            if re.search(REVISE_ECHO_RE, text, re.I):
                if derives(text, seen):
                    return None, "echo_mixed", 0, 0
                seg_gone |= set(pos)
                st_["echo_pre" if pre else "echo_post"] += 1
                n_sent += 1
                continue
            s_pre = last_main is not None and max(clock[q] for q in pos) < last_main
            boxed_final_line = (strip_thinking and task == "lmath" and "\\boxed" in text
                                and re.search(r"(?im)^\s*Final Answer\s*:", text))
            keep_final_line |= bool(boxed_final_line)
            cut, forms = (announce_cut(tok, ids, pos, text, prev_text)
                          if s_pre and task != "dolly" and not boxed_final_line else ([], ()))
            if s_pre and task != "dolly" and announcements(text) and not cut:
                st_["announce_conditional_kept"] += 1
            if not s_pre and task == "corr" and announcements(text) and first_event is not None \
                    and max(clock[q] for q in pos) < first_event:
                st_["announce_corr_before_correction_kept"] += 1
            if ie is not None and max(clock[q] for q in pos) < ie and re.search(TEMPLATE_RE, text, re.I):
                if derives(text, seen):                # template lines go by the sentence's own time, in any thought
                    return None, "meta_mixed", 0, 0
                seg_gone |= set(pos)
                st_["template_sentences"] += 1
                n_sent += 1
                continue
            if (s_meta or s_utt) and bad_sentence(text) and not mentions_correction(text, task):
                rest_txt = tok.decode([ids[q] for q in pos if q not in set(cut)])
                if derives(rest_txt, seen):
                    return None, "meta_mixed", 0, 0
                seg_gone |= set(pos)
                st_["meta" if s_meta else f"meta_later_utt_{s_utt}"] += 1
                n_sent += 1
                continue
            if cut:
                seg_gone |= set(cut)
                st_["announce_whole" if len(cut) == len(pos) else "announce_clause"] += 1
                for f_ in forms:
                    st_["announce_form_" + f_] += 1
                n_sent += 1
                text = tok.decode([ids[q] for q in pos if q not in set(cut)])
            kept_text.append(text)
            prev_text = text
        rest = " ".join(kept_text)
        if pre and math_task and not keep_final_line and not derives(rest, seen_seg) and not mentions_correction(rest, task):
            if set(seg) - seg_gone:
                st_["nonderiving_thought"] += 1
            seg_gone = set(seg)                        # nothing derived and no correction: the whole thought goes
        gone |= seg_gone
    if HALFSENT:
        hs = [(jt, pos) for jt, pos in halfsent_joins(d, tok) if HALFSENT_JOINS == "all" or jt in HALFSENT_JOINS.split(",")]
        for jt, pos in hs:
            if pos is None:
                st_["halfsent_whole_" + jt] += 1
                d["_halfsent_whole"] = d.get("_halfsent_whole", 0) + 1
                continue
            gone |= set(pos)
            st_["halfsent_" + jt] += 1
            n_sent += 1
        d["_halfsent"] = [jt for jt, pos in hs if pos is not None]
        d["_halfsent_tok"] = [len(pos) for jt, pos in hs if pos is not None]   # tokens per deletion
    d["_pre_tokens"] = (pre_tokens, pre_tokens - len(gone & pre_pos))
    kept_pre = tok.decode([ids[p] for s in thought_segments(d) if ie is not None and max(clock[q] for q in s) < ie
                           for p in s if p not in gone])
    if st_["announce_whole"] + st_["announce_clause"]:
        kept_all = tok.decode([ids[p] for s in thought_segments(d) for p in s if p not in gone])
        if re.search(ANSWER_BACKREF_RE, kept_all, re.I) or re.search(BACKREF_RE, kept_all, re.I):
            return None, "back_reference_answer", n_sent, 0
    if re.search(BACKREF_RE, kept_pre, re.I):
        return None, "back_reference", n_sent, 0
    if st_["meta_later_utt_during"] + st_["meta_later_utt_gap"]:
        kept_all = tok.decode([ids[p] for s in thought_segments(d) for p in s if p not in gone])
        if re.search(BACKREF_RE, kept_all, re.I):
            return None, "back_reference_later", n_sent, 0
    # 2a. box fragments in stripped replies (cut off by input: deleted; split by input / a pause: rejected)
    frag = set()
    if strip_applies(d["spec"], task, "\\boxed{"):
        frag, why_b, stt_b = box_fragments(d, tok)
        st_.update(stt_b)
        if why_b:
            return None, why_b, n_sent, 0
        gone |= frag
    # 2. reply segments to rewrite
    rewrite, n_md = {}, 0
    box_answer, box_info = None, {}
    i = d["prompt_len"]
    while i < len(ids):
        if d["roles"][i] == MODEL and ids[i] == R_ID:
            j = i + 1
            seg = []
            while j < len(ids) and not (d["roles"][j] == MODEL and ids[j] >= T_ID):
                if d["roles"][j] == MODEL and kinds[j] == "reply" and j not in frag:
                    seg.append(j)
                j += 1
            if seg:
                text = tok.decode([ids[p] for p in seg])
                body = re.sub(r"\\boxed\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
                envs_inside = any(d["roles"][p] != MODEL for p in range(seg[0], seg[-1]))
                strip_here = strip_applies(d["spec"], task, text)
                if strip_here and last_box(text) is not None:
                    box_answer = last_box(text)
                if ((re.search(LIST_RE, body) or re.search(LATEX_RE, body)
                        or (CLEAN5 and task != "dolly" and re.search(BOX_DOLLAR_RE, text))) or strip_here) and not envs_inside \
                        and not format_requested(d["spec"]):
                    new = md_rewrite(text, math=not (task == "lmath" and d["spec"].get("lmath_v2"))) if (re.search(LIST_RE, body) or re.search(LATEX_RE, body)
                                               or (CLEAN5 and task != "dolly" and re.search(BOX_DOLLAR_RE, text))) else text
                    if strip_here:
                        new = strip_box(new, box_info)
                    if d["spec"]["task"] == "dolly":
                        from smodel.sb_general import check
                        full = tok.decode([t for t, kk in zip(ids, kinds) if kk == "reply"])
                        if check(dict(constraints=d["spec"]["constraints"]), full)["all"] and not \
                                check(dict(constraints=d["spec"]["constraints"]), full.replace(text, new))["all"]:
                            i = j
                            continue                   # the rewrite would break a constraint the reply meets
                    rewrite[seg[0]] = (seg, tok.encode((" " if text[:1] == " " else "") + new, add_special_tokens=False))
                    n_md += 1
                    if len(md_examples) < 5:
                        md_examples.append(dict(id=d["spec"]["id"], before=text, after=new))
            i = j
        else:
            i += 1
    think_rewrite = {}
    if strip_thinking:
        kept = ([p for p in seg if p not in gone] for seg in thought_segments(d, across_reply=task == "lmath"))
        think_rewrite = {run[0]: (run, new) for run, new, _, _ in think_box_rewrites(ids, kept, tok)}
    if not gone and not rewrite and not think_rewrite and replay_input is None:
        return (dict(d, box_answer=box_answer, **_box_fields(box_info)) if box_answer is not None else d), None, 0, 0
    skip = set(gone)
    for seg, _ in rewrite.values():
        skip |= set(seg)
    # 3. re-layout
    need, n_user = {}, 0
    for p in range(d["prompt_len"], len(ids)):
        if d["roles"][p] != MODEL:
            n_user += ids[p] < T_ID
        else:
            need[p] = n_user
    by_utterance = None
    if replay_input is None:
        e = episode(d["spec"], tok, I, stok)
    else:
        if not RELAYOUT2:
            raise ValueError("Aligned replay requires RT_RELAYOUT2=1")
        e, by_utterance = replay_input(need)
        need = {p: sum(requirements.values()) for p, requirements in by_utterance.items()}
    m = e.m
    nk = [None] * len(m.tl.ids)
    st = dict(user=0, last_model=len(m.tl.ids), now_marks=0, now_ref=None, seen=[])
    resume = d.get("resume") or {}
    # Collision events are anchored to the first reply. Use the same exact
    # opening guard as a forced resume, even after pruning earlier thoughts.
    open_cut = d.get("reply_start") if pin_reply or "open_at_cut" in resume.get("overrides", ()) else None
    wait = d.get("wait") or {}
    if (open_cut is None and d["spec"].get("timing_checkin_delay") is not None
            and wait.get("checkin_step") is not None and d.get("reply_start") == wait.get("checkin_at")):
        open_cut = d["reply_start"]
    delivered = collections.Counter()
    seen_utterances = []

    turns, tptr = list(d.get("turns") or []), [0]

    def user_turns_due():
        # P2v2 closed loop (26 Nov): the re-layout machine pauses where the raw episode called the user model; the
        # logged turn is replayed (closed_loop.replay, no model call). Kept tokens never move earlier, so a turn whose
        # raw start is already past starts one step after the current clock (counted)
        from . import closed_loop as cl
        while m.awaiting_user is not None and not m.done:
            if tptr[0] >= len(turns):
                raise RuntimeError("closed_loop: no logged turn left")
            rec = dict(turns[tptr[0]])
            if rec.get("start") is not None and rec["start"] <= m.tl.clock:
                rec["start"] = m.tl.clock + 1
                st_["closed_loop_turn_shifted"] += 1
            cl.replay(m, rec, stok, d["spec"])
            tptr[0] += 1

    def env_step():
        user_turns_due()
        start = m.nxt
        until = open_cut if open_cut is not None and m.reply_start is None and m.tl.clock <= open_cut else None
        env = m.pending_env(until=until)
        nk.extend([None] * len(env))
        st["user"] += sum(1 for t in env if t < T_ID)
        if by_utterance is not None:
            for a in m.arrivals[start:m.nxt]:
                delivered[a.utt] += len(a.ids)
        return env

    def needs_met(p):
        if by_utterance is None:
            return st["user"] >= need.get(p, 0)
        return all(delivered[utt] >= n for utt, n in by_utterance[p].items())

    def record_seen(p):
        index = len(m.tl.ids) - 1
        st["seen"].append((index, need[p]))
        if by_utterance is not None:
            seen_utterances.append((index, sorted(by_utterance[p].items())))

    def write(tid, kind, *, retained=True):
        env_step()                                     # deliver whatever is due at this step first (causality)
        if m.done:
            raise RuntimeError("done")
        m.on_model(tid)
        nk.append(kind)
        st["last_model"] = len(m.tl.ids)
        p = st.get("raw_pos")
        if retained and p is not None and (kind in ("think", "reply") or by_utterance is not None):
            record_seen(p)

    def wait_until(step):
        while not m.done and m.tl.clock < step:
            env_step()
            if m.done or m.tl.clock >= step:
                break
            if m.sleeping:
                continue
            if RELAYOUT2:
                st_["_f_relayout2_sleeps"] += 1
                # never sleep past the step. The old rule rounded a wait up to whole ticks, so a token due
                # 1 step ahead got a 10-step [sleep 1]; since kept tokens are never moved earlier, every overshoot
                # pushed the rest of the episode later (median 0.2 s, p90 0.8 s between the opening and the reply in
                # kept episodes). A token due less than a tick ahead is written now, at most 9 steps earlier than in
                # the raw stream; it still waits for exactly the input it saw (think_token's need check), so the
                # causality is unchanged
                rem = (step - m.tl.clock) // STEPS_PER_TICK
                if rem < 1:
                    # a token that followed an arrival in the raw stream must still follow it; if an
                    # arrival lies between now and the raw step, sleep (the arrival cuts the sleep) instead of writing
                    if any(m.tl.clock < a.step <= step for a in m.arrivals):
                        st_["relayout_guard_waits"] += 1
                        rem = 1
                    else:
                        break
            else:
                rem = -(-(step - m.tl.clock) // STEPS_PER_TICK)
            write(I.sleep_k[max(t for t in (1, 2, 3, 5) if t <= min(rem, 5))], "marker", retained=False)

    def think_token(tid, p, oc):
        wait_until(oc)                                 # kept tokens keep their original step (gaps only where deleted)
        while True:
            if m.done:
                raise RuntimeError("done")
            env_step()
            if not needs_met(p):                       # wait for the input this token saw originally
                if open_cut is not None and m.reply_start is None and m.tl.clock >= open_cut:
                    raise ValueError("the retained thought needs input beyond the forced opening")
                if by_utterance is not None:
                    st_["relayout_need_waits"] += 1
                if not m.sleeping:
                    m.on_model(I.sleep_k[5])
                    nk.append("marker")
                    st["last_model"] = len(m.tl.ids)
                continue
            # <now s> every 1 s of user silence inside a thought (the teacher's rule)
            if m.last_word is not None and m.seg == I.t:
                if st["now_ref"] != m.last_word:
                    st["now_ref"], st["now_marks"] = m.last_word, 0
                if m.tl.clock - m.last_word >= 50 * (st["now_marks"] + 1):
                    st["now_marks"] += 1
                    m.tl.add_env([I.now_s[bucket((m.tl.clock - m.last_word) / STEPS_PER_TICK)]])
                    m._pad()
                    nk.append(None)
            if m.seg != I.t or len(m.tl.ids) != st["last_model"]:
                m.on_model(I.t)                        # (re-)assert the thought after any insertion
                nk.append("marker")
                st["last_model"] = len(m.tl.ids)
                continue                               # deliver what is due at the new step before writing
            m.on_model(tid)
            nk.append("think")
            st["last_model"] = len(m.tl.ids)
            record_seen(p)
            return

    pull = dict(on=False)                              # RELAYOUT2: after a rewritten reply segment

    def no_arrival_before(step):
        return not any(m.tl.clock < a[0] <= step for a in d["arrivals"])

    try:
        p = d["prompt_len"]
        while p < len(ids):
            if d["roles"][p] != MODEL:
                p += 1
                continue
            t, k = ids[p], kinds[p]
            st["raw_pos"] = p
            if p in think_rewrite:
                run, new_ids = think_rewrite[p]
                pull["on"] = False
                for tid in new_ids:
                    think_token(tid, p, clock[p])
                p = run[-1] + 1
                continue
            if p in rewrite:
                seg, new_ids = rewrite[p]
                while RELAYOUT2 and not m.done:            # the rewritten segment waits for the input its original saw
                    env_step()
                    if needs_met(p):
                        break
                    st_["relayout_need_waits"] += 1
                    if not m.sleeping:
                        m.on_model(I.sleep_k[5])
                        nk.append("marker")
                        st["last_model"] = len(m.tl.ids)
                limit = next((a[0] for a in d["arrivals"] if a[0] > clock[seg[-1]]), None)
                if limit is not None and by_utterance is not None:
                    limit = m.arrivals[m.nxt].step if m.nxt < len(m.arrivals) else None
                for tid in new_ids:
                    env_step()
                    if limit is not None and m.tl.clock >= limit:
                        return None, "rewrite_overflow", n_sent, n_md
                    write(tid, "reply")
                p = seg[-1] + 1
                if RELAYOUT2 and len(new_ids) < len(seg):
                    pull["on"] = True
                    st_["relayout_rewrite_shorter"] += 1
                continue
            if p in skip:
                p += 1
                continue
            if t == T_ID:
                p += 1                                 # [t] markers are regenerated
                continue
            if k == "think":
                pull["on"] = False                     # thinking in the gap: nothing is moved
                think_token(t, p, clock[p])
            elif t == END_ID and m.seg == I.t:
                env_step()
                if by_utterance is None or needs_met(p):
                    write(t, "marker")                 # the thought's closing [/] follows its last token
                else:
                    # A wait closes the current thought, so the original closing marker is redundant.
                    while not m.done and not needs_met(p):
                        if not m.sleeping:
                            m.on_model(I.sleep_k[5])
                            nk.append("marker")
                            st["last_model"] = len(m.tl.ids)
                        st_["relayout_need_waits"] += 1
                        env_step()
            elif t == END_ID and m.seg is None:
                pass                                   # the thought was already closed by a waiting sleep
            else:
                forced_open = t == I.r and open_cut is not None and m.reply_start is None
                if forced_open:
                    wait_until(open_cut)
                    m.tl.advance(max(0, open_cut - m.tl.clock))
                    env_step()
                    if m.tl.clock != open_cut or not needs_met(p):
                        return None, "relayout_open_cut", n_sent, n_md
                    nk.extend([None] * len(m.wake_now()))
                elif pull["on"] and m.tl.clock < clock[p] and no_arrival_before(clock[p]):
                    st_["relayout_pulled_tokens"] += 1     # the shortened segment's own gap: no input, no thinking
                else:
                    pull["on"] = pull["on"] and m.tl.clock >= clock[p]
                    wait_until(clock[p])
                if RELAYOUT2:
                    # every model token (reply, markers) waits for the input it had seen in the raw stream,
                    # as thinking tokens already do. Events anchored to the reply (a filler or correction n s into the
                    # reply) move with the reply start, so a guard on the raw arrival steps is not enough
                    while not m.done:
                        env_step()
                        if needs_met(p):
                            break
                        if open_cut is not None and m.reply_start is None and m.tl.clock >= open_cut:
                            return None, "relayout_open_cut", n_sent, n_md
                        st_["relayout_need_waits"] += 1
                        if not m.sleeping:
                            m.on_model(I.sleep_k[5])
                            nk.append("marker")
                            st["last_model"] = len(m.tl.ids)
                env_step()
                if m.done:
                    break
                write(t, k)
            p += 1
        for _ in range(60):
            if m.done:
                break
            env_step()
    except Exception as ex:  # noqa: BLE001
        if os.environ.get("RT_CLEAN_RAISE") == "1":     # debugging: show the replay failure
            raise
        return None, f"replay:{type(ex).__name__}", n_sent, n_md
    tl = m.tl
    try:
        tl.check_timing()
        tl.check_causality()
    except AssertionError:
        return None, "causality", n_sent, n_md
    nk += [None] * (len(tl.ids) - len(nk))
    d2 = dict(d, ids=tl.ids, roles=tl.roles, clock_at=tl.clock_at, events=tl.events, clock=tl.clock, kinds=nk,
              think_total=sum(1 for x in nk if x == "think"), reply_start=m.reply_start, input_end=m.input_end,
              arrivals=[(a.step, a.utt, a.idx, len(a.ids), a.onset) for a in m.arrivals], fired=m.fired,
              barge_in=m.barge_in_tokens(), barge_in_onset=m.barge_in_tokens(onset=True),
              pruned=dict(sentences=n_sent, tokens=len(gone), md_segments=n_md),
              **(dict(deleted_halfsent=len(d.get("_halfsent", [])), halfsent_joins=d.get("_halfsent", []),
                      halfsent_whole=d.get("_halfsent_whole", 0), halfsent_tokens=d.get("_halfsent_tok", []))
                 if HALFSENT else {}),
              **(dict(raw_need=st["seen"]) if RELAYOUT2 else {}),
              **(dict(spec=e.spec, raw_need_utterances=seen_utterances,
                      relayout_need_waits=st_["relayout_need_waits"]) if by_utterance is not None else {}),
              **(dict(box_answer=box_answer, **_box_fields(box_info)) if box_answer is not None else {}))
    return d2, None, n_sent, n_md


def main():
    from transformers import AutoTokenizer

    from .stable_tok import StableTokenizer
    d0 = sys.argv[1]
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL") or rtpaths.runs("rt_base_markers")))
    I = Ids.of(tok)
    stok = StableTokenizer(tok)
    out_dir = d0.rstrip("/") + "_clean" + os.environ.get("RT_CLEAN_SUFFIX", "")   # e.g. _nobox: a second cleaning
    os.makedirs(out_dir, exist_ok=True)
    rep, first, md_ex = collections.Counter(), collections.Counter(), []
    pre_before = pre_after = 0
    cls, cls_ep = collections.Counter(), collections.Counter()
    sents, mds = [], []
    from .jsonl_io import open_jsonl
    with open(os.path.join(out_dir, "episodes.jsonl"), "w") as f:
        for l in open_jsonl(os.path.join(d0, "episodes.jsonl")):     # the raw shards are gzipped (episodes.jsonl.gz)
            d = json.loads(l)
            d2, why, ns, nm = clean_one(d, tok, I, stok, md_ex)
            feature_hits(d, d2)
            if d["spec"].get("round", 0) == 0 and "_stats" in d:
                for k, v in d["_stats"].items():
                    if k.startswith("_f_"):
                        continue
                    cls[k] += v
                    cls_ep[k] += 1
            if d["spec"].get("round", 0) == 0 and "_pre_tokens" in d:
                pre_before += d["_pre_tokens"][0]
                pre_after += d["_pre_tokens"][1]
            if d2 is not None:
                d2.pop("_pre_tokens", None)
                d2.pop("_stats", None)
            key = why or ("cleaned" if d2 is not d else "unchanged")
            rep[key] += 1
            if d["spec"].get("round", 0) == 0:
                first[key] += 1
            if d2 is not None:
                if d2 is not d:
                    sents.append(ns)
                    mds.append(nm)
                f.write(json.dumps(d2) + "\n")
    out = dict(all_episodes=dict(rep), first_candidate=dict(first),
               sentences_deleted_per_cleaned=round(sum(sents) / max(1, len(sents)), 2),
               md_rewritten_episodes=sum(1 for x in mds if x),
               pre_end_think_tokens_first_candidates=dict(before=pre_before, after=pre_after),
               deletions_first_candidates={k: dict(sentences_or_thoughts=cls[k], episodes=cls_ep[k]) for k in sorted(cls)},
               features=FS.snapshot("clean", n_episodes=sum(rep.values())))
    json.dump(out, open(os.path.join(out_dir, "clean_report.json"), "w"), indent=1)
    json.dump(md_ex, open(os.path.join(out_dir, "md_examples.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
