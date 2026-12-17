"""Exp 02 P2 cold-start teacher (plan 3.1): the base model, run inside the simulated clock, writes every segment from a
clean prompt; mode markers come from a deterministic rule on observable state. The episode machine (rtstream.machine)
owns time, delivery and closed-loop events, so the output Timeline is already in the training format.

Clean prompt (Exp 01 L2s style, LiveMind instruction; history rendered by hand so earlier thoughts stay visible):
  system  SYS
  per part k   user: the text of part k / assistant: <think> its thought </think> its reply (if any)
  current      think: ... <think> the current thought (continued); reply: ... </think> the reply so far
A part is the user text delivered since the previous part. Delivered text first collects as pending; it becomes a
new part when the teacher starts a new thought on it (and before every reply). An utterance that starts after the
assistant has replied in the current part also opens a new part.
Mode rule (a function of observable state; the punctuation case is observable):
  no input yet                                     -> [sleep]
  labeled RT_COLLIDE event                         -> delivered-cue policy in rtstream.collision
  other non-backchannel input while replying       -> [/] (stop at once), then the rule below after <now s>
  a thought cut by an arrival (not closed)         -> [t], continue it
  pending text ready (ends with .,?!;: or >= 8 words or the main input ended) -> probe a new thought on it:
       the request runs first; content -> [t] + content (+ [/] if closed); closed at once -> no [t], fall through
  backchannel-like input while replying            -> [r] (keep talking)
  answered since the last non-backchannel input    -> [sleep]
  silence s >= k_c(class, case)                    -> (pending text -> probe a thought on it first) else [r]
  k_c = never                                      -> [sleep]
  else                                             -> [sleep k], k = the smallest timer >= k_c - s
  class = last delivered unit: q (?), s (. !), f (filler), m (else); k_c from data/kc_table.json (theta 0.8).
Backchannel-like (observable): an event utterance whose text so far is <= 2 words of the backchannel / filler lexicon;
its words stay out of the prompt until it stops looking like one.
Whether a probed thought has content is the teacher's content decision; every other choice is the rule above.
A total thought longer than THINK_CAP marks the episode overlong (dropped and reported).
"""

from __future__ import annotations

from rtstream.checkpoint import load_vllm

import collections
import json
import math
import os
import random
import re
import time
import zlib
from dataclasses import dataclass, field

from . import collision
from . import feature_stats as FS

from .format import STEPS_PER_TICK, TIMERS, Ids, bucket
from .machine import BACKCHANNEL, EpisodeMachine

HERE = os.path.dirname(os.path.abspath(__file__))
THINK_CLOSE, IM_END = 151668, 151645
COLLIDE = os.environ.get("RT_COLLIDE") == "1"
THINK_CAP = 6144
# context guard (27 Nov): a request needs CTX_MIN_OUT tokens of room under max_model_len - CTX_MARGIN; exact prompt
# tokenization only once the timeline plus CTX_OVERHEAD (system prompt, cues) could come near the limit
CTX_MARGIN, CTX_MIN_OUT, CTX_OVERHEAD = 256, 16, 4096


def _is_request_error(ex) -> bool:
    """A per-request validation error of vLLM (e.g. the prompt is longer than max_model_len), as opposed to an engine
    failure (CUDA, OOM), which must still end the run."""
    name = type(ex).__name__
    msg = str(ex)
    return name in ("VLLMValidationError", "ValueError") and ("model length" in msg or "max_model_len" in msg
                                                               or "too long" in msg or "decoder prompt" in msg)
PART_WORDS = 8
BOXED = " Put the final answer in \\boxed{}."   # teacher prompt only (math tasks): reliable answer extraction
PROMPT_STYLE = os.environ.get("RT_TEACHER_PROMPT", "cumul")   # cumul | parts | single
BUDGET = os.environ.get("RT_BUDGET", "0") == "1"
# (2): label each user turn as a live transcript (observable-honest: "may still be speaking", never "not
# finished", which would be false at the true end)
LIVE_LABEL = ("[Live transcript of what the user is saying; they may still be speaking]\n"
              if os.environ.get("RT_LIVE_LABEL", "0") == "1" else "")   # a thinking budget from observable quantities
# (listening A/B, RT_LISTEN2=1): one constant label for the whole episode, never switched (a label that
# changed at the true end would give the teacher, and so its thoughts, a signal the student never sees: future leakage
# at the boundary the student must learn). Honest at the true end too; positive wording only (a "do not ..." sentence
# was quoted back by the thinking in v2). Prompt-only; its phrases are in p2_filter.EXTRA_CUE_HEADS (cue_leak)
LISTEN2 = os.environ.get("RT_LISTEN2", "0") == "1"
if LISTEN2 and LIVE_LABEL:
    LIVE_LABEL = ("[Live transcript of what the user is saying; they may still be speaking, and if so they will say the "
                  "rest themselves. Think about what they have said so far.]\n")
R_TOK = 50.0
WORDS_PER_TOKEN = 0.75
DEFAULT_RATE = 2.5      # words/s before two words have arrived
SYS = ("You are a helpful assistant. The user's message arrives in parts while they are still speaking, and more may "
       "follow; you are not told when it is complete. After each part, think about what you can already prepare: work "
       "out intermediate results, and when something depends on text you have not received yet, prepare it "
       "conditionally (\"if it asks for X, then ...\"). Never assume the rest of the message. When you reply, give the "
       "complete solution and the final answer.")   # (c): only the LiveMind preparation instruction
RESUME = "(You were interrupted while answering. Respond to this briefly, then finish your answer.)"
BUDGET_SYS = (" Time is short: while the user is still speaking, the next part arrives within seconds, so keep each "
              "thought to a sentence or two.")   # (iii): fixed wording, no numbers
BUDGET_ECHO = (r"keep (?:each|this|my|the) thoughts? (?:short|to a sentence)|sentence or two|words of thinking|"
               r"time is short|within seconds")   # the budget wording only ("next part arrives" is natural streaming talk)

# ---- quick check v2 (after the user's calibration) ------------------------------------------------
ARM = os.environ.get("RT_ARM", "")              # "" (v1) | "A" (reason while replying) | "B" (acknowledge, then interleave)
V2 = ARM in ("A", "B")
SLEEP_CAP = 5                                   # v2 item 2: [sleep k] with k <= 5 ticks (1 s); re-decide on waking
# P3 wait behaviour (the user, 23 Nov; RT_WAIT=1, specs with long_wait / wait_window / wait_cat):
#   (A) explicit wait (wait_cat ask_wait / will_continue): no reply at all in the wait window
#   (B) implicit pause (wait_cat implicit): one check-in reply (spec checkin_text, written by the 8B from the heard
#       prefix only) at the silence start + WAIT_CHECKIN_S + delta, once; none if the user resumes before
#   (C) at most WAIT_THINK_CAP thinking tokens in one wait window, then [sleep 5] until input arrives
WAIT = os.environ.get("RT_WAIT", "0") == "1"
WAIT_THINK_CAP = int(os.environ.get("RT_WAIT_THINK_CAP", "150"))
WAIT_CHECKIN_S = float(os.environ.get("RT_WAIT_CHECKIN_S", "10"))
NOW_EVERY = 5 * STEPS_PER_TICK                  # v2 item 1: a <now s> check point per 1 s of user silence while thinking
A_THINK_AFTER_RULE = 25                         # arm A: at most 0.5 s of thinking after the opening rule fires
B_CHUNK = 100                                   # arm B: background thinking per segment, about 2 s
B_SAY = 64                                      # arm B: one acknowledgement / progress sentence (cut at its end)
# (lmath v2, RT_SAY_RESAMPLE): a status / progress / final-answer segment whose text has math notation
# (p2_filter.latex_ext_hits), or a progress sentence that announces the boxed answer, is sampled again (a new seed) up to
# SAY_RESAMPLE_MAX times before it is written; a progress sentence that still has hits is skipped (nothing said there),
# a status or final segment is then kept (the filter rejects the episode). Rejection sampling of the teacher's own
# segments, inside generation: nothing is rewritten. Each rejected sample is logged in e.say_resamples
SAY_RESAMPLE = os.environ.get("RT_SAY_RESAMPLE", "0") == "1"
SAY_RESAMPLE_MAX = 2
# (RT_SAY_UNIMATH=1, future lmath cells): the say check also counts the adopted unicode-math patterns
# (rtstream.reject_rules.unimath_hits: superscripts / subscripts, √ ± ≈ → ..., function notation), so such a segment is
# resampled instead of lost at the mix (40% of lmath had them)
SAY_UNIMATH = os.environ.get("RT_SAY_UNIMATH", "0") == "1"
# no skip (a skipped progress sentence left silences of up to 64 s after the end); a progress sentence
# that keeps its hits is written, and the filter rejects the episode
SAY_NOSKIP = os.environ.get("RT_SAY_NOSKIP", "0") == "1"
ANNOUNCE_RE = re.compile(r"\\boxed|\bthe (?:final )?answer is\b", re.I)
NOPROG_MAX = 50                                 # requests in a row with no token and no clock change -> stalled
SAY_BRACKETS = os.environ.get("RT_SAY_BRACKETS", "0") == "1"   # no say cut inside open brackets
# (cost): the b-stage think request was capped by the constant B_CHUNK (100) while absorb_b ends a chunk at
# the spec's b_chunk (lmath: 400), so tokens 100-400 of every chunk were requested one per round (1-token requests:
# 103k of the lmath v2 smoke20's 105k). RT_BCHUNK_REQ=1 caps the request at the spec's b_chunk: the same sampling
# parameters, prefix and stop handling, fewer and longer requests (the per-request seeds differ, so the samples do)
BCHUNK_REQ = os.environ.get("RT_BCHUNK_REQ", "0") == "1"
BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"), ("\u27e8", "\u27e9"))
# v2 item 8: the sentence that was echoed ("you are not told when it is complete ... prepare it conditionally") is
# replaced; v2 item 3 (LiveMind): think only when the new text yields something new
SYS2 = ("You are a helpful assistant. The user's message arrives in parts while they are still speaking, and more may "
        "follow. Do not ask for clarification and do not comment on the message being unfinished; prepare what you "
        "can. Think only when the new text lets you work out a new fact, quantity, relation or plan, and write only "
        "that; if it adds nothing new, write nothing. Do not repeat what you have already thought. Never assume the "
        "rest of the message.")
REPLY_MATH = {"A": " When you reply, reason briefly as you answer: the key steps in one to three short lines, then the "
                   "final answer. Give detailed steps only if the user asks for them.",
              "B": " When you reply, be brief: the key steps in one to three short lines, then the final answer. Give "
                   "detailed steps only if the user asks for them."}
REPLY_GENERAL = " When you reply, answer directly, follow every instruction in the request, and be as brief as it allows."
B_CUE = {"ack": "(First say one short sentence that restates what is asked or a result you already have. Do not give "
                "the final answer yet.)",
         "progress": "(Say one short sentence about your progress: what you have worked out so far. Do not state an "
                     "answer your thinking above has not reached.)"}
# v2 item 5: in ~25% of episodes (spec["revise"]) the re-request cue asks for a short correction when new words change
# an assumption of the running thought
REVISE = (" If these words change something you assumed above, first write one short correction in parentheses (at "
          "most 15 words), for example \"(they said items, not components)\"; if they change nothing, do not mention "
          "them.")
# v2 item 4: words that make the pending text a part at once (a correction or self-repair is starting)
TRIGGER_RE = re.compile(r"\b(?:wait|sorry|actually|i mean|hold on|i made a mistake)\b|\bno,", re.I)
# (correction latency, the user's note on corr/1369): with RT_CORRVAL=1 the teacher also sees the new
# value as soon as it is complete. Re-prompt when, inside a sentence that contains a correction trigger, the pending
# text holds a complete number (followed by a space or punctuation, so "20" never fires before "201"); the trigger
# list is extended ("i meant", "let me correct", "make that", "correction", "instead of"). Stateless: ready() is also
# called for logging
CORRVAL = os.environ.get("RT_CORRVAL", "0") == "1"
# (graded transition, A1 test): with RT_CORRCASE=1 the first cue that shows a running thought the new
# correction value carries a case-dependent instruction (prompt-only). Case 0 (no thought running: a new thought or
# reply starts) gets no cue; cases 1 / 2 / 3 are decided by program from the running thought (corr_case_of)
CORRCASE = os.environ.get("RT_CORRCASE", "0") == "1"
# (A2 test): the user's rule "no hard cuts in thinking". When the completed correction value would be
# folded into a running thought that is mid-sentence, the fold waits until that sentence (or a ";" / ":" clause) ends,
# for at most CORRDEFER_TOK model tokens (0.3 s); then the value is shown as usual (no case cue)
CORRDEFER = os.environ.get("RT_CORRDEFER", "0") == "1"
CORRDEFER_TOK = 15
SENT_END_RE = re.compile(r"[.!?;:][\"')\]]*\s*$")
CORRCASE_CUE = {1: "If the new value changes what you are working on, use it from here on; mention the change only if "
                   "you already used the old value.",
                2: "If the new value changes what you are working on, use it from here on; mention the change only if "
                   "you already used the old value.",
                3: "Say briefly that the value changed and fix only the steps that depend on it."}


def corr_case_of(think: str, spec: dict) -> int:
    """1 = the old value is not in the running thought, 2 = it is but nothing is derived from it, 3 = a result derived
    from it is there (the old answer, an operation in a sentence with the old value, or a derivation word followed by
    another number). The same rule as rtstream.resume.corr_case."""
    def num(x):
        x = str(x)
        x = x[:-2] if x.endswith(".0") else x
        return r"(?<![\d.,])" + re.escape(x) + r"(?![\d])"
    old, gold_old = spec.get("N"), spec.get("gold_old")
    if old is None or not re.search(num(old), think):
        return 1
    if gold_old is not None and re.search(num(gold_old), think):
        return 3
    derive = re.compile(num(old) + r".{0,100}?(?:=|\b(?:leaving|left|remain\w*|total\w*|that'?s|which is|gives?|"
                        r"makes?|equals?|comes to|results? in|so (?:the|that|it|there)\b[^.?!]{0,40}?\bis)\b)\s*\$?(\d[\d,.]*)")
    for sent in re.split(r"(?<=[.!?])\s+", think):
        if not re.search(num(old), sent):
            continue
        if re.search(r"=|\b(?:times|divided by|plus|minus|multipl\w+|subtract\w*|add\w*)\b|[×÷*/+-]\s*\d", sent):
            return 3
        m = derive.search(sent)
        if m and m.group(1).rstrip(".,") != str(old):
            return 3
    return 2
TRIGGER_RE2 = re.compile(r"\b(?:wait|sorry|actually|i mean|i meant|hold on|i made a mistake|let me correct|make that|"
                         r"correction|instead of)\b|\bno,", re.I)
NUM_WORDS = ("zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
             "seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million")
NUM_DONE_RE = re.compile(r"(?:(?<![\w.])\$?\d[\d,]*(?:\.\d+)?|\b(?:" + NUM_WORDS + r")\b)(?=[\s,.;:!?)])", re.I)


# ---- v3 (after quick check v2) -----------------------------------------------------------------------
V3 = V2 and os.environ.get("RT_V3", "0") == "1"
# (a) positive wording only: no "do not ..." sentence the thinking can quote back
SYS3 = ("You are a helpful assistant. The user is speaking to you in real time, and more may follow. Use the parts "
        "that have arrived to prepare: when a new part adds a fact, quantity, relation or plan, write that down "
        "briefly; when it adds nothing, end the thought. Work only from what has arrived, and keep each thought short.")
B_CUE3 = {"ack": "(First say one short sentence that restates what is asked or a result you already have; the final "
                 "answer comes later.)",
          "progress": "(Say one short sentence about what you have worked out so far, using only results from your "
                      "thinking above.)"}
RESUME3 = "(The user spoke while you were answering. Answer what they said in one sentence, then give the rest of your answer.)"
# (the user's calibration): the reply is spoken to the user
REPLY_STYLE3 = " Speak directly to the user, as in a face-to-face conversation, and finish each sentence you start."
REVISE3 = (" If these words change something you assumed above, first write one short correction in parentheses (at "
           "most 15 words), for example \"(they said items, not components)\"; otherwise continue the thought.")
# (c) an utterance that starts with one of these is an interjection (its k_c is the interjection table's)
TRIGGER_START = re.compile(r"^\W*(?:sorry|actually|wait|i mean|hold on|no,)", re.I)
# (f) k_c by input form: RT_KC = v2 (one table) | form_pooled (per form, points pooled over tasks) | form_equal (per
# form, equal-weight mean of the per-task P(end | silence >= k)); paste: 0 for every class (end points only)
KC_MODE = os.environ.get("RT_KC", "sem_asked" if V3 else "v2")
# (v3 decision): sem_asked = semantic completeness of the arrived prefix (Qwen3-8B, the same question as
# analysis/exp02/kc_semantic.ASK) x "a question was already asked" x class x case, per form; a class without k_c falls
# back to form_pooled (class x case of the same form), so every turn opens
SEM_ASK = ("A user is speaking or typing a request to an assistant. Below is everything received so far; the user may "
           "or may not continue.\n\nText so far: \"{x}\"\n\nIs this already a complete request, so that the user "
           "could plausibly stop here with nothing essential missing (for example the actual question, or the rest of "
           "a sentence)? Answer Yes or No only.")
# A-short : a thought segment ends after THINK_SEG tokens (~1.5 s); the next one is a new request with
# the full arrived text, only when a part completes or a trigger word arrives (never per word)
THINK_SEG = int(os.environ.get("RT_THINK_SEG", "0")) if V3 else 0
# ---- v4 (the user's decision, 20 Nov): opening time from the true end ---------------------------------------------
# The teacher knows where each user turn really ends and opens a random reaction time delta after it (lognormal,
# median 0.3 s, p90 1 s, capped at 1.5 s; random so that "delta has passed and nobody spoke yet" is a state the
# model sees). It never opens at a false end, except in ~15% of episodes (spec["early"]): at one point the 8B judges
# complete that is not the end, it opens on purpose and stops when the user goes on. Only the timing is leaked;
# content uses arrived input only. Alarms of <= 1 s in silence and <now> check points in thoughts stay.
V4 = V3 and os.environ.get("RT_V4", "0") == "1"
DELTA_MED, DELTA_P90, DELTA_CAP = 0.3, 1.0, 1.5
DELTA_SIGMA = math.log(DELTA_P90 / DELTA_MED) / 1.2816
EARLY_SHARE = 15                                  # percent of episodes with one early opening
EARLY_MIN_REPLY = 15                              # steps of reply (0.3 s) before the user goes on
SYS4 = os.environ.get("RT_SYS4", "short")         # system prompt variant (recital test): v3 | short | first
SYS4_TEXT = {
    "short": ("You are a helpful assistant talking with a user in real time; they may say more. Think briefly about "
              "what has arrived."),
    "first": ("Think briefly about each new part of what the user says, noting new facts, quantities or steps. The "
              "user is talking with you in real time and may say more. You are a helpful assistant."),
}
REPLY4_MATH_V4 = (" Reply in plain spoken sentences, as you would say them aloud: give the key steps briefly, say the "
                  "result in words, then repeat the number once in \\boxed{} at the very end. Give detailed steps when "
                  "the user asks for them.")
# v4.6 (corr analysis): "repeat the number once in \\boxed{}" was read as "box the number of steps" / "the
# number 1" (box_wrong: 9 of 18 wrong corr first candidates in qc5_A). (a) the box holds the final answer's value;
# (b) after an interrupted reply the cue asks for the boxed final answer again, and a correction during the reply gets
# three positive steps; (c, p2_build) ~15% of corrections arrive 0-0.3 s after the question, before the opening
V46 = V4 and os.environ.get("RT_V46", "0") == "1"
REPLY4_MATH_V46 = (" Reply in plain spoken sentences, as you would say them aloud: give the key steps briefly, say the "
                   "result in words, and at the very end write the value of the final answer once in \\boxed{}. Give "
                   "detailed steps when the user asks for them.")
REPLY4_MATH = REPLY4_MATH_V46 if V46 else REPLY4_MATH_V4
REPLY4_COLLISION_MATH = (" Reply in plain spoken sentences, as you would say them aloud: give the key steps briefly, "
                         "and say the final result once in words. Give detailed steps when the user asks for them. "
                         "Use words for the math, with no LaTeX, symbols, markdown or boxed answers.")
REPLY4_COLLISION_GENERAL = " Use connected speech without markdown, headings or numbered lists."
# v4.7 (the user, 20 Nov, sixth calibration): when the reply has a format the reasoning would break (all caps, quotes
# at start and end, lists, JSON, length limits, no commas, ...), arm A does not reason inside the reply. From the
# opening (delta after the true end, the first token already in format) it alternates one format-conforming reply
# segment [r] (a sentence or line) with a short planning thought [t] (<= FPLAN_TOK, about 1 s) that checks the
# constraints and plans the next segment, until the reply ends. Only Dolly items whose constraints are of these
# types (spec["fmt"], known at construction); early openings are off for them (an early stub could not be in format).
FMT = V46 and os.environ.get("RT_FMT", "0") == "1"
FMT_TYPES = ("change_case:", "startend:", "detectable_format:", "length_constraints:", "punctuation:", "combination:",
             "language:")
FPLAN_V = int(os.environ.get("RT_FPLAN", "8"))     # planner: 5 (qc7_fmt5) | 6 (facts) | 7 (Check / Next, redraw) | 8 (+ end)
FMT_MAX_SEGS, FMT_MAX_TOK = 24, 1500            # v8 runaway cap when no constraint sets a limit
FSEG_MAX = 150                                    # one reply segment: up to its first line end, else its last sentence end
FPLAN_TOK = 40 if FPLAN_V == 5 else 50            # one planning thought, about 1 s (v6: two short sentences)
FSEG_CUE = {"first": "(Reply to the user now. Every part of the reply must follow all the instructions of the request.)",
            "next": "(Continue your reply to the user. Every part of it must follow all the instructions of the request.)"}
# pilot 1 (qc7_fmt): one plan cue for all steps made the teacher regenerate the same plan each time (17 / 40 rejected
# for repetition) and the first segment was written as reasoning; pilot 2 (qc7_fmt2): a cue inside the reopened
# thought after the reply had started made Qwen3 loop ("Please continue." x 50), echo the cue and write reply text in
# the thought. Pilot 3: the plan comes from its own request (prompt_plan: the request, the reply so far, one plan
# sentence; thinking disabled, cut at its first line); it is written as the [t] segment of the data
# pilot 3 (qc7_fmt3): sentence-sized segments gave 5-27 plans per reply (inflation) and the cue's wording "the next part
# of the reply" was echoed (prompt_recital); pilot 4: line / paragraph segments, plans <= 40 tokens, other wording
# pilot 4 (qc7_fmt4): with thinking disabled the planner often wrote the next reply line itself ("* Mango", the title)
# instead of a plan; pilot 5 (qc7_fmt5): the plan describes the next part in a sentence that starts with "Next".
# Pilot 6 (the user, 20 Nov: plans must check the format and the constraints, not only announce the next part): the
# planner request carries facts the program computes from the reply written so far (reply_facts; causal, prompt only,
# terse key-value lines so the plan is the model's own wording), and the plan is written in English
FPLAN_CUE_V5 = ("(You are answering this request aloud. Your reply so far: \"{reply}\"\n\nDescribe in one short "
                "sentence starting with \"Next\" what you will write next; the reply text itself comes after.)")
# pilot 6 (qc7_fmt6): more checks (57.5% of plans), but the planner still copied reply text (titles, bullets; 11 / 40
# episodes), wrote plans in the reply's format (all caps) and echoed the cue; pilot 7: a fixed two-part shape
# ("Check: ... Next: ..."), no echoable instruction phrase, and plans that copy the reply are drawn again (absorb_f)
FPLAN_CUE_V7 = ("(You are answering this request aloud. Your reply so far: \"{reply}\"\n\nFacts about the reply so "
                "far:\n{facts}\n\nAnswer in plain English, in normal case, in this shape: \"Check: <how the reply so far "
                "stands against the instructions>. Next: <what the next part will be about>.\")")
# v8 (the user, 20 Nov, after the 120-spec pilot): the check states concrete items in the planner's own words each time
# (the fixed "Check: The reply so far meets the instructions ..." tripped repetition_think), and the plan says "Next: end"
# once the reply is complete; the reply then closes ([/]). Runaway replies are capped (FMT_CAP) and dropped.
FPLAN_CUE = ("(You are answering this request aloud. Your reply so far: \"{reply}\"\n\nFacts about the reply so far:\n"
             "{facts}\n\nWrite two short parts in plain English, in normal case. First \"Check:\" with the concrete "
             "points in your own words, such as a count, what is already met and what is still missing. Then \"Next:\" "
             "with what the next part will be about, or \"Next: end\" when the reply is complete.)")
END_INTENT_RE = (r"\bNext:\s*(?:end\b|stop\b|finish(?:ed)?\b|done\b|nothing\b|close\b|(?:the )?reply is (?:complete|"
                 r"finished|done)|no (?:more|further) (?:parts?|content))")
TEMPLATE_ECHO_RE = r"<[^<>]{3,60}>|reply so far stands against|what the next part will be about|in your own words"


def _open_structure(reply: str) -> bool:
    """An unclosed code fence, or more opening than closing braces / brackets outside JSON strings: the reply is not
    complete, whatever the planner says (format replies only)."""
    if reply.count("```") % 2:
        return True
    body = re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', reply)             # brackets inside strings do not count
    return body.count("{") > body.count("}") or body.count("[") > body.count("]")


def _count_state(reply: str, constraints: list) -> tuple[list, list]:
    """program-computed state of the countable constraints for the reply written so far, counted the way
    lm-eval's IFEval checkers count. Returns (needed, budget):
      needed  additive requirements still unmet, which more text can fix (minimum paragraphs / *** blocks, the
              separator and second response, sections, minimum words or sentences, bullets, highlighted parts, the
              postscript, the closing phrase). While one is listed, the planner's "Next: end" is overridden.
      budget  budget requirements, which further text cannot repair (all caps / lowercase, maximum words, sentences,
              letter or keyword frequency limits, no commas, a block or paragraph count already reached). They only go
              into the planner's facts; the end is never blocked for them.
    Prompt facts and code decisions only; nothing here is written into the data."""
    from lm_eval.tasks.ifeval import instructions_util as iu
    needed, budget = [], []
    for c in constraints:
        k, kw = c["id"], {a: b for a, b in (c.get("kwargs") or {}).items() if b is not None}
        if k == "length_constraints:number_paragraphs":
            n, want = len([p for p in re.split(r"\s?\*\*\*\s?", reply) if p.strip()]), int(kw.get("num_paragraphs", 1))
            (needed.append(f"{want - n} more block(s) of text, each after a *** divider line") if n < want else
             budget.append(f"blocks of text: {n} of exactly {want}, so no further *** divider"))
        elif k == "length_constraints:nth_paragraph_first_word":
            n, want = len([p for p in re.split(r"\n\n", reply) if p.strip()]), int(kw.get("num_paragraphs", 1))
            (needed.append(f"{want - n} more paragraph(s), each after an empty line") if n < want else
             budget.append(f"paragraphs: {n} of exactly {want}, so no further empty line"))
        elif k == "combination:two_responses":
            parts = [p for p in reply.split("******") if p.strip()]
            if "******" not in reply:
                needed.append("the ****** separator line and then a second, different response")
            elif len(parts) < 2:
                needed.append("the second, different response after the ****** line")
            else:
                budget.append("two responses written, so no further ****** line")
        elif k == "detectable_format:multiple_sections":
            sp, want = str(kw.get("section_spliter", "Section")), int(kw.get("num_sections", 1))
            n = len(re.split(r"\s?" + sp + r"\s?\d+\s?", reply)) - 1
            if n < want:
                needed.append(f"{want - n} more section(s), each starting with '{sp} <number>'")
        elif k == "length_constraints:number_words":
            n, want = iu.count_words(reply) if reply.strip() else 0, int(kw.get("num_words", 0))
            if kw.get("relation") == "at least" and n < want:
                needed.append(f"at least {want - n} more words")
            elif kw.get("relation") == "less than":
                budget.append(f"words: {n} used of a maximum of {want - 1} ({max(0, want - 1 - n)} left)")
        elif k == "length_constraints:number_sentences":
            n, want = iu.count_sentences(reply) if reply.strip() else 0, int(kw.get("num_sentences", 0))
            if kw.get("relation") == "at least" and n < want:
                needed.append(f"at least {want - n} more sentences")
            elif kw.get("relation") == "less than":
                budget.append(f"sentences: {n} used of a maximum of {want - 1} ({max(0, want - 1 - n)} left)")
        elif k == "detectable_format:number_bullet_lists":
            n = len(re.findall(r"^\s*\*[^\*].*$", reply, re.M)) + len(re.findall(r"^\s*-.*$", reply, re.M))
            want = int(kw.get("num_bullets", 0))
            (needed.append(f"{want - n} more bullet point(s)") if n < want else
             budget.append(f"bullet points: {n} of exactly {want}, so no further bullet"))
        elif k == "detectable_format:number_highlighted_sections":
            n = len([h for h in re.findall(r"\*[^\n\*]*\*", reply) if h.strip("*").strip()])
            if n < int(kw.get("num_highlights", 0)):
                needed.append(f"{int(kw.get('num_highlights', 0)) - n} more *highlighted* part(s)")
        elif k == "detectable_content:postscript":
            mk = str(kw.get("postscript_marker", "P.S."))
            pat = r"\s*p\.\s?p\.\s?s.*$" if mk == "P.P.S" else r"\s*p\.\s?s\..*$" if mk == "P.S." else \
                r"\s*" + re.escape(mk.lower()) + r".*$"
            if not re.findall(pat, reply.lower(), flags=re.M):
                needed.append(f"the postscript at the very end, starting with {mk}")
        elif k == "startend:end_checker":
            if not reply.strip().strip('"').lower().endswith(str(kw.get("end_phrase", "")).strip().lower()):
                needed.append(f"the closing phrase \"{kw.get('end_phrase')}\" as the very last words")
        elif k == "change_case:english_capital":
            n = sum(ch.islower() for ch in reply)
            budget.append(f"lowercase letters so far: {'none' if not n else n} (all caps required, none allowed)")
        elif k == "change_case:english_lowercase":
            n = sum(ch.isupper() for ch in reply)
            budget.append(f"capital letters so far: {'none' if not n else n} (lowercase required, none allowed)")
        elif k == "keywords:letter_frequency" and kw.get("let_relation") == "less than":
            n, want = reply.lower().count(str(kw.get("letter", "")).lower()), int(kw.get("let_frequency", 0))
            budget.append(f"letter '{kw.get('letter')}': {n} used of a maximum of {want - 1} ({max(0, want - 1 - n)} left)")
        elif k == "keywords:frequency" and kw.get("relation") == "less than":
            n = len(re.findall(rf"\b{re.escape(str(kw.get('keyword', '')))}\b", reply, re.I))
            want = int(kw.get("frequency", 0))
            budget.append(f"'{kw.get('keyword')}': {n} used of a maximum of {want - 1} ({max(0, want - 1 - n)} left)")
        elif k == "change_case:capital_word_frequency" and kw.get("capital_relation") == "less than":
            n = sum(1 for w in re.findall(r"[A-Za-z0-9']+", reply) if w.isupper() and len(w) > 1)
            want = int(kw.get("capital_frequency", 0))
            budget.append(f"all-caps words: {n} used of a maximum of {want - 1} ({max(0, want - 1 - n)} left)")
        elif k == "punctuation:no_comma":
            budget.append(f"commas so far: {reply.count(',') or 'none'} (none allowed)")
    return needed, budget


def reply_facts(reply: str, constraints: list) -> str:
    """Program-computed facts about the reply written so far, one terse line per constraint (prompt only, never in
    the data). Only the reply so far is used, so the planner's checks stay causal."""
    import re as _re
    out = []
    words = _re.findall(r"[A-Za-z0-9']+", reply)
    paras = [p for p in _re.split(r"\n\s*\n", reply.strip()) if p.strip()] if reply.strip() else []
    for c in constraints:
        k, kw = c["id"], c.get("kwargs") or {}
        if k == "keywords:letter_frequency":
            n = reply.lower().count(str(kw.get("letter", "")).lower())
            out.append(f"letter '{kw.get('letter')}' so far: {n} (must be {kw.get('let_relation')} {kw.get('let_frequency')})")
        elif k == "keywords:forbidden_words":
            used = [w for w in kw.get("forbidden_words", []) if _re.search(rf"\b{_re.escape(w)}\b", reply, _re.I)]
            out.append(f"forbidden words used so far: {', '.join(used) if used else 'none'} (forbidden: {', '.join(kw.get('forbidden_words', []))})")
        elif k == "keywords:existence":
            have = [w for w in kw.get("keywords", []) if _re.search(rf"\b{_re.escape(w)}", reply, _re.I)]
            miss = [w for w in kw.get("keywords", []) if w not in have]
            out.append(f"required words used so far: {', '.join(have) or 'none'}; still missing: {', '.join(miss) or 'none'}")
        elif k == "keywords:frequency":
            n = len(_re.findall(rf"\b{_re.escape(str(kw.get('keyword', '')))}\b", reply, _re.I))
            out.append(f"'{kw.get('keyword')}' so far: {n} (must be {kw.get('relation')} {kw.get('frequency')})")
        elif k == "change_case:english_capital":
            out.append(f"lowercase letters so far: {sum(ch.islower() for ch in reply)} (all letters must be capitals)")
        elif k == "change_case:english_lowercase":
            out.append(f"capital letters so far: {sum(ch.isupper() for ch in reply)} (all letters must be lowercase)")
        elif k == "change_case:capital_word_frequency":
            n = sum(1 for w in words if w.isupper() and len(w) > 1)
            out.append(f"all-caps words so far: {n} (must be {kw.get('capital_relation')} {kw.get('capital_frequency')})")
        elif k == "punctuation:no_comma":
            out.append(f"commas so far: {reply.count(',')} (must be 0)")
        elif k == "length_constraints:number_words":
            out.append(f"words so far: {len(words)} (total must be {kw.get('relation')} {kw.get('num_words')})")
        elif k == "length_constraints:number_sentences":
            n = len([x for x in _re.split(r"(?<=[.!?])\s+", reply.strip()) if x]) if reply.strip() else 0
            out.append(f"sentences so far: {n} (total must be {kw.get('relation')} {kw.get('num_sentences')})")
        elif k == "length_constraints:number_paragraphs":
            out.append(f"*** dividers so far: {reply.count('***')} (the reply needs {kw.get('num_paragraphs')} blocks)")
        elif k == "length_constraints:nth_paragraph_first_word":
            out.append(f"paragraphs so far, separated by blank lines: {len(paras)} (needs {kw.get('num_paragraphs')}; paragraph "
                       f"{kw.get('nth_paragraph')} starts with '{kw.get('first_word')}'; a new paragraph starts after an empty line)")
            out.append(f"the reply so far ends with an empty line: {'yes' if reply.endswith(chr(10) * 2) else 'no'}")
        elif k == "detectable_format:number_bullet_lists":
            n = len(_re.findall(r"^\s*[*-] ", reply, _re.M))
            out.append(f"bullets so far: {n} (exactly {kw.get('num_bullets')})")
        elif k == "detectable_format:number_highlighted_sections":
            out.append(f"highlighted *parts* so far: {len(_re.findall(r'\*[^*\n]+\*', reply))} (at least {kw.get('num_highlights')})")
        elif k == "detectable_format:multiple_sections":
            n = len(_re.findall(rf"\b{_re.escape(str(kw.get('section_spliter', 'SECTION')))}\s*\d", reply))
            out.append(f"{kw.get('section_spliter')} headings so far: {n} (exactly {kw.get('num_sections')})")
        elif k == "detectable_format:title":
            out.append(f"title <<...>> present: {'yes' if _re.search(r'<<[^<>]+>>', reply) else 'no'}")
        elif k == "detectable_format:json_format":
            out.append("the whole reply must be one valid JSON value")
        elif k == "startend:quotation":
            out.append(f"reply starts with a double quote: {'yes' if reply.lstrip().startswith(chr(34)) else 'no'} (it must start and end with one)")
        elif k == "startend:end_checker":
            out.append(f"the reply must end with: {kw.get('end_phrase')}")
        elif k == "combination:two_responses":
            out.append(f"****** separators so far: {reply.count('******')} (exactly one, between two versions)")
        elif k == "detectable_content:postscript":
            out.append(f"postscript {kw.get('postscript_marker')} present: {'yes' if kw.get('postscript_marker', '') in reply else 'no'}")
        elif k == "detectable_content:number_placeholders":
            out.append(f"[placeholders] so far: {len(_re.findall(r'\[[^\]]+\]', reply))} (at least {kw.get('num_placeholders')})")
        elif k == "language:response_language":
            out.append(f"reply language: {kw.get('language')} (the plan itself is in English)")
    if FPLAN_V >= 9:
        # what is still needed before the reply can end, and the budget left (program-computed)
        needed, budget = _count_state(reply, constraints)
        if _open_structure(reply):
            needed.insert(0, "closing the code fence or bracket that is still open")
        out.append("still needed before the reply can end: " + ("; ".join(needed) if needed else "nothing countable"))
        out += [f"budget: {b}" for b in budget]
    return "\n".join(f"- {x}" for x in out) or "- (none)"
# (Dolly 25% checkpoint): the restart after an early opening that the user stopped by finishing the
# request. RESUME3 ("answer what they said in one sentence, then give the rest") made the teacher apologise or preface
# and continue instead of starting again, so constraints at the start of the reply were lost (final-reply all-met
# 46.1% vs 73.2% without an early opening). Prompt-only; Dolly items only; real interruptions keep RESUME3
EARLYCUE = os.environ.get("RT_EARLYCUE", "0") == "1"
RESUME_EARLY4 = ("(You started answering before the user had finished. Now give your complete answer to the whole "
                 "request from the beginning, following every instruction in it; do not comment on the interruption.)")
# Build 3 collision fix : the regen of content rows whose reply ignored the interjection (excuse,
# restart). Only for specs with uptake_cue (build3_regen fix plans); replaces the label's resume cue above.
# Prompt-only: parenthesised, so p2_filter.cue_leak reads its first six words from this file.
UPTAKE_CUE = {
    "new_question": ("(The user asked you a new question while you were answering. Answer their new question first, "
                     "in a sentence or two; don't apologise, don't say you missed it and don't put it off. Then, if "
                     "your earlier answer was unfinished, finish it from where you stopped instead of beginning again.)"),
    "addition": ("(The user added a request while you were answering. Act on it first: do it now, or say in a few "
                 "words how you apply it to this answer; don't apologise and don't put it off. Then, if your earlier "
                 "answer was unfinished, finish it from where you stopped instead of beginning again.)"),
    "correction": ("(The user corrected a number while you were answering. First say what changed, then work the "
                   "answer out with the new number and say the new answer.)"),
}
LATECONS_CUE = ("(The user added an instruction while you were answering. Acknowledge it briefly, then continue or restart "
                "as needed so that your final answer follows every instruction in the request.)")
RESUME4_MATH = ("(The user spoke while you were answering. Respond to what they said briefly, then finish your answer "
                "and end with the value of the final answer once in \\boxed{}.)")
RESUME4_CORR = ("(The user corrected a number while you were answering. Say what changed, work the answer out again "
                "with the new number, and say the new answer; end with its value once in \\boxed{}.)")
REPLY4_GENERAL = " Reply in plain spoken sentences, as you would say them aloud, and follow every instruction in the request."
# reply style / meta tests (20 Nov): a prompt-only cue on every reply request; a positive system sentence about turn ends
REPLY_CUE4 = "(Answer aloud in plain sentences, the way you would say it; say the result in words.)" \
    if os.environ.get("RT_REPLY_CUE", "0") == "1" else ""
META4 = " They will finish in their own time, and you reply when they do." if os.environ.get("RT_META4", "0") == "1" else ""
# v4.1 : after the opening time, arm A may keep thinking up to THINK_AFTER tokens (1 s at 50) before it
# replies, if a thought is still running or new text is unthought; 25 tokens (0.5 s) before
THINK_AFTER = int(os.environ.get("RT_THINK_AFTER", "25"))
REMARK_CUE4 = "(Acknowledge what they just added in a few words if it needs it, then give your complete answer to the question.)"
# (d2 repair, rtstream.resume override "nullack", null episodes only): REMARK_CUE4 / RESUME4_MATH asked for
# the complete answer after every remark, so the teacher restarted or repeated the whole answer (plan_v4 §3.2: never
# repeat the full answer). By state at the reply request: ④ the reply was interrupted by the remark (e.resume),
# ⑤ the reply had finished (e.event_turn). Instruction-only (no example sentence); prompt-only, in the cue-leak list.
NULLACK4 = {"like_correction": "(What the user just said sounds like a correction but changes nothing. Confirm in a few "
                               "words that it stays as it was, then continue exactly where you left off; don't start "
                               "over or repeat what you already said, and end with the value of the final answer once "
                               "in \\boxed{}.)",
            "other": "(What the user just said doesn't change the question. Acknowledge it in a few words, then continue "
                     "exactly where you left off; don't start over or repeat what you already said, and end with the "
                     "value of the final answer once in \\boxed{}.)"}
# (d2 repair v2, rtstream.resume override "ack5"; ⑤ only): the cue-guided regeneration failed (the 8B answers
# from the top in a new turn), so the reply after the remark is one constrained request with its own short prompt
# (Teacher.prompt_ack5): the question, the answer as given, the remark, and one of these instructions; at most
# ACK5_CAP tokens, cut at the first sentence end, then the episode ends. Prompt-only, in the cue-leak list.
ACK5_CAP = 24
ACK5_CUE = {"like_correction": "(The user's remark sounds like a correction but changes nothing, and the answer has "
                               "already been given. Acknowledge the remark briefly, in one sentence, without repeating "
                               "their words; if it confirms a number, you may confirm it; no steps.)",
            "other": "(The user's remark doesn't change the question, and the answer has already been given. Respond "
                     "to the remark itself, briefly, in one sentence, without repeating their words; no answer, no "
                     "steps.)"}
# (d2 repair, ④: the remark arrived while the answer was unfinished; resume override "ack4"): first the
# constrained acknowledgement (ack5 machinery, ACK4_CUE), then the unfinished assistant message is continued as a prefix
# (Teacher.prompt_cont4: the original turn, the remark inline in the thought as the streaming format shows a mid-reply
# arrival, the reply so far incl. the ack as the open assistant text). Prompt-only; parenthesised, so in the cue-leak
# list. (smoke 1): the cues describe the intent only, with no sayable example phrase ("you may say the value
# it confirms" became the ack "The value confirmed is 7.")
ACK4_CUE = {"like_correction": "(The user's remark sounds like a correction but changes nothing. Acknowledge the remark "
                               "briefly, in one sentence, without repeating their words; if it confirms a number, you "
                               "may confirm it; the answer comes after, so no steps here.)",
            "other": "(The user's remark doesn't change the question. Acknowledge the remark briefly, in one sentence, "
                     "without repeating their words; the answer comes after, so no answer or steps here.)"}
CONT4_NOTE = ("(The user just added: \"{remark}\". Nothing changes; the remark has been acknowledged; the answer "
              "continues from the point where it stopped.)")
NULLACK5 = {"like_correction": "(What the user just said sounds like a correction but changes nothing, and you have "
                               "already answered. Confirm it in one short sentence; don't repeat the answer or the "
                               "steps.)",
            "other": "(What the user just said doesn't change the question, and you have already answered. Reply in one "
                     "short sentence; the answer doesn't change; don't repeat the answer or the steps.)"}
# P2v2 lmath rerun (option a): the 8B wrote LaTeX into 57% of the spoken lmath replies (markdown_latex).
# A teacher-side cue on every lmath reply request (the status sentence, progress sentences and the final answer);
# prompt-only, never in the episode (the data is the timeline ids). Thinking is not cued: LaTeX stays allowed there.
LMATH_SPOKEN = os.environ.get("RT_LMATH_SPOKEN", "0") == "1"
# lmath v2 : at the input end the thought reopens silently; the normal opening logic then decides: a
# thought that closes before the opening -> a direct answer; one still running at the opening -> the status-first path
# (the old code closed every running thought before open_v4 checked it, so status-first fired in 1 / 200)
LMATH_V2 = os.environ.get("RT_LMATH_V2", "0") == "1"
LMATH_V2_MIN_STEPS = int(os.environ.get("RT_LMATH_V2_MIN_STEPS", "25"))   # the decision is at least 0.5 s after the end
LMATH_V2_SHIFT = os.environ.get("RT_LMATH_V2_SHIFT", "0") == "1"           # P3: open at min(end + 0.5 s + delta, end + 1.5 s)
LMATH_V2_CAP_STEPS = 72      # 1.44 s: the first reply token (a step or two after the opening) stays within the
                             # filter's status_late bound of 1.5 s after the end
LMATH_CUE = ("(You are speaking aloud: say the math in words, with no LaTeX, symbols or markdown, for example "
             "\"three quarters\" or \"the square root of two\"; only the final value goes once in \\boxed{} at the end.)")
# the short-math cells (gsm8k / null / corr) get the spoken-math cue too, without the long-answer part
# (RT_SHORTMATH_SPOKEN=1; prompt-only, its head is in the cue-leak list like every parenthesised cue)
SHORTMATH_SPOKEN = os.environ.get("RT_SHORTMATH_SPOKEN", "0") == "1"
SHORTMATH_CUE = ("(You are speaking aloud: say the math in words, for example \"two to the eighth\" or \"x squared\", "
                 "with no LaTeX, symbols or markdown; only the final value goes once in \\boxed{} at the end.)")
# (full-run smoke: corr replies on AQuA bases opened "The user said they meant 66 instead of 33", 15 / 29
# episodes rejected as reply_third_person): every corr reply prompt after the correction was heard (RT_CORR_DIRECT=1;
# prompt-only; its head and phrases are in p2_filter's cue-leak list)
CORR_DIRECT = os.environ.get("RT_CORR_DIRECT", "0") == "1"
CORR_DIRECT_CUE = ("(Speak to the user directly, with \"you\" and \"your\", for example \"Got it, with 66 instead of "
                   "33, ...\"; don't describe the user in the third person.)")
# v2 (cue smoke 26 Nov: the fixed example was copied verbatim, "got it, with 66 instead of 33" with the wrong numbers,
# 7 of 20 first candidates incl. retries): RT_CORR_DIRECT=2 fills the example with the spec's own numbers (N -> N2);
# shown only after the correction was heard, so it reveals nothing early
CORR_DIRECT2 = os.environ.get("RT_CORR_DIRECT", "0") == "2"
CORR_DIRECT_CUE2 = ("(Speak to the user directly, with \"you\" and \"your\", for example \"Got it, with {N2} instead "
                    "of {N}, ...\"; don't describe the user in the third person.)")
# v3 (a filled example invites one formulaic acknowledgement the student would learn as a fixed phrase):
# RT_CORR_DIRECT=3, the instruction without an example sentence
CORR_DIRECT3 = os.environ.get("RT_CORR_DIRECT", "0") == "3"
CORR_DIRECT_CUE3 = ("(Speak to the user directly, with \"you\" and \"your\"; acknowledge the corrected value in your "
                    "own words; don't describe the user in the third person.)")
if LMATH_V2:
    LMATH_CUE = ("(You are speaking aloud: give the result and at most a short key step, in a few spoken sentences; "
                 "say the math in words, with no LaTeX, symbols or markdown; only the final value goes once in "
                 "\\boxed{} at the end.)")
ARM_LABEL = (ARM + "-short") if THINK_SEG else ARM
# (d) append-only pilot: a running thought gets the newly arrived words appended inside it ("New: ...") at least
# every APPEND_WORDS words / APPEND_STEPS steps, instead of a re-shown message once a whole part is complete
APPEND = V3 and os.environ.get("RT_APPEND", "0") == "1"
APPEND_WORDS, APPEND_STEPS = 3, 50
# pilot groups : RT_APPEND_CUE = none (the cue alone) | write_new (+ a positive instruction) | correct
APPEND_CUES = {"none": "",
               "write_new": (" Write only what this part adds or changes; the numbers and conclusions already written "
                             "above stand as written."),
               "correct": (" If these words change something you assumed, correct it in one sentence, in parentheses; "
                           "otherwise continue the thought.")}
APPEND_CUE = APPEND_CUES[os.environ.get("RT_APPEND_CUE", "none")]


class _Zero(dict):
    """k_c 0 for every class (pasted input)."""

    def get(self, key, default=None):
        return 0


def kc_table(kind: str | None = None) -> dict:
    T = json.load(open(os.path.join(HERE, "data", "kc_table.json")))
    if KC_MODE == "v2" or kind is None:
        return T["k_c"]
    if kind == "paste":
        return _Zero()          # every class 0 (a dict's .get would miss a defaultdict's default: pasted inputs never opened)
    # form_equal only when asked for; sem_asked falls back to form_pooled (19 Nov fix: it fell back to the
    # equal-weight table, whose "never" left one spoken sentence end judged incomplete without a reply per arm)
    key = "k_c_by_form" if KC_MODE == "form_equal" else "k_c_by_form_pooled"
    return T[key]["typing" if kind == "typing" else "speech"]


_KC_SEM = None


def kc_sem_table() -> dict:
    global _KC_SEM
    if _KC_SEM is None:
        _KC_SEM = json.load(open(os.path.join(HERE, "data", "kc_table.json"))).get("k_c_sem_asked", {})
    return _KC_SEM


def kc_lookup(kind: str | None, interject: bool, cls: str | None, case: str, comp=None, asked=None):
    """The k_c the rule uses for an observable state (also used by the audit and the statistics); kind None: the
    v1 / v2 single table. With comp / asked (the main input under sem_asked): the semantic table, else form_pooled."""
    if interject and kc_interject_table():
        return kc_interject_table().get(f"{cls}/{case}")
    if kind == "paste" and KC_MODE != "v2" and kind is not None:
        return 0
    if KC_MODE == "sem_asked" and comp is not None and kind is not None:
        k = kc_sem_table().get("typing" if kind == "typing" else "speech", {}).get(
            f"{'C' if comp else 'I'}{cls}/{'A' if asked else 'N'}/{case}")
        if k is not None:
            return k
    return kc_table(kind).get(f"{cls}/{case}")


def kc_interject_table() -> dict:
    """k_c for an utterance that began after the model started replying (observable context)."""
    return json.load(open(os.path.join(HERE, "data", "kc_table.json"))).get("k_c_interject", {})


def unit_class(text: str, filler: bool) -> str:
    if filler:
        return "f"
    t = text.rstrip()
    if t.endswith("?"):
        return "q"
    if t.endswith((".", "!")):
        from . import sentsplit
        return "m" if sentsplit.ON and not sentsplit.prefix_complete(t) else "s"
    return "m"


def is_backchannel_text(text: str) -> bool:
    ws = [w.strip(".,!?").lower() for w in text.split()]
    return 0 < len(ws) <= 2 and all(w in BACKCHANNEL for w in ws)


@dataclass
class Part:
    user: str
    think: list = field(default_factory=list)
    reply: list = field(default_factory=list)
    think_closed: bool = False
    shown: int = -1                 # len(user) at the last think request (text appended since gets a prompt-only cue)
    user0: str | None = None        # (d) the part's text when its thought started (the user turn in append mode)
    cues: list = field(default_factory=list)   # (d) (len(think) when appended, the appended words)


@dataclass
class TeacherEpisode:
    spec: dict
    m: EpisodeMachine
    unit_meta: dict                 # (utt, index) -> (text, filler)
    case: str
    parts: list = field(default_factory=list)
    pending: str = ""               # delivered user text not yet in a part
    utt_text: dict = field(default_factory=dict)
    utt_folded: set = field(default_factory=set)
    interject_utts: set = field(default_factory=set)   # utterances whose first word arrived after a reply started
    main_done: bool = False
    answered: bool = False
    seen: int = 0
    kinds: list = field(default_factory=list)
    think_total: int = 0
    overlong: bool = False
    stalled: bool = False
    synthetic_sleep: list = field(default_factory=list)   # positions of [sleep 1] written for an empty bridge cut
    say_resamples: list = field(default_factory=list)     # RT_SAY_RESAMPLE: rejected segment samples (kind, hits, seed)
    say_tries: int = 0                                     # resamples of the current segment
    last_seed: int | None = None
    gen: str | None = None          # "think" | "reply" | None
    probe: bool = False
    sample_seed: int = 0            # per-candidate sampling seed (resampling, k candidates)
    deliveries: list = field(default_factory=list)   # (clock, words) of delivered main-input units (observable)
    pending_since: int | None = None                 # clock when the current pending text started
    part_words: list = field(default_factory=list)   # word counts of the parts so far
    seg_log: list = field(default_factory=list)      # per think request: budget, written, backlog
    cur_budget: int | None = None
    n_req: int = 0
    resume: bool = False            # the current reply follows a reply that was stopped by user speech (plan 3.2 row 4)
    reply_stopped: bool = False
    room: int = 0
    log: list = field(default_factory=list)
    # v2
    cap: int | None = None          # max tokens of the next request (arm A thinking after the rule, arm B steps)
    after_rule: bool = False        # arm A: the current thought runs after the opening rule fired (capped, then [r])
    bstage: str | None = None       # arm B response: "say" (acknowledgement / progress sentence) | "think" | "final"
    bsay: str | None = None         # "ack" | "progress"
    bwritten: int = 0               # tokens written in the current arm B step
    now_marks: int = 0              # <now> check points inserted in the current silence
    now_ref: int | None = None      # last_word the check points count from
    says: list = field(default_factory=list)   # arm B sentences: (kind, first tl index, end tl index)
    rule_fires: list = field(default_factory=list)   # (clock, where) each time the opening rule fired
    cue_pending: bool = False       # the current think request shows newly added user words (item 5 statistics)
    sem: dict = field(default_factory=dict)   # (utt, idx) -> (complete?, a question already asked?) for the main input
    seg_written: int = 0            # A-short: tokens written in the current thought segment
    open_at: int | None = None      # v4: step at which to open (true end of the current turn + delta)
    end_step: int | None = None     # v4: arrival step of the current turn's true end
    early_at: int | None = None     # v4: step of the one early opening (early episodes)
    early_point: int | None = None  # v4: main-input unit index of the early opening
    early_done: bool = False
    opens: list = field(default_factory=list)   # v4: (clock, true end step or None, where, early?)
    event_turn: bool = False        # v4: an event utterance arrived since the last complete answer

    collision_ids: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    interrupt: int | None = None
    completion: list | None = None

    def _pad(self):
        self.kinds += [None] * (len(self.m.tl.ids) - len(self.kinds))

    @property
    def cur(self) -> Part | None:
        return self.parts[-1] if self.parts else None


class Teacher:
    def __init__(self, base_dir: str, tok, I: Ids, gpu_mem: float = 0.6, seed: int = 0, max_model_len: int = 16384):
        from vllm import LLM
        self.tok, self.I = tok, I
        self.max_model_len = max_model_len
        tp = int(os.environ.get("RT_TP", "1"))          # the 32B teacher pilot: tensor parallel over 2 GPUs
        mm = {}
        if os.environ.get("RT_QUANT"):                     # the 32B with on-the-fly FP8 weights, one GPU
            mm["quantization"] = os.environ["RT_QUANT"]
        if os.environ.get("RT_ENFORCE_EAGER") == "1":     # Eager mode avoids requiring the CUDA compiler.
            mm["enforce_eager"] = True
        if os.environ.get("RT_TEXT_ONLY") == "1":       # a multimodal teacher (Qwen3.5+): text only, no encoder budget
            mm["limit_mm_per_prompt"] = {"image": 0, "video": 0}      # (added to, not replacing, quant / eager)
        self.llm = load_vllm(LLM, base_dir, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                       enable_prefix_caching=True, seed=seed, tensor_parallel_size=tp, **mm)
        if os.environ.get("RT_BRIDGE") == "1":           # a teacher with another vocabulary (rtstream.bridge)
            from .bridge import BridgedLLM
            self.llm = BridgedLLM(self.llm, tok)
        elif os.environ.get("RT_BRIDGE_SHADOW") == "1":  # parity test: direct outputs, bridge conversion counted
            from .bridge import ShadowLLM
            self.llm = ShadowLLM(self.llm, tok)
        self.kc = kc_table()
        self.kc_i = kc_interject_table()
        self.kc_form = {k: kc_table(k) for k in ("speech", "typing", "paste")}
        self.space = tok.encode(" ", add_special_tokens=False)
        self.stats = dict(rounds=0, requests=0, gen_tokens=0, wall=0.0)

    # -- prompt -------------------------------------------------------------------------------------------------
    def prompt(self, e: TeacherEpisode, mode: str) -> str:
        if PROMPT_STYLE == "single":
            return self.prompt_single(e, mode)
        d = self.tok.decode
        math_task = e.spec.get("task") in ("gsm8k", "corr", "null", "lmath")
        # Keep collision speech directly renderable. The ordinary math
        # teacher requests a second, boxed copy removed by offline cleaning.
        spoken = COLLIDE and V4
        if spoken and math_task:
            sys_ = SYS4_TEXT["short"] + REPLY4_COLLISION_MATH
        elif spoken and e.spec.get("task") == "dolly" and not e.spec.get("constraints"):
            sys_ = SYS4_TEXT["short"] + REPLY4_GENERAL + REPLY4_COLLISION_GENERAL
        elif V4 and SYS4 != "v3":
            sys_ = SYS4_TEXT[SYS4] + META4 + (REPLY4_MATH if math_task else REPLY4_GENERAL)
        elif V2:
            sys_ = (SYS3 if V3 else SYS2) + (BUDGET_SYS if BUDGET else "") + (REPLY_MATH[ARM] if math_task else REPLY_GENERAL) + \
                (REPLY_STYLE3 if V3 else "") + (BOXED if math_task else "")
        else:
            sys_ = SYS + (BUDGET_SYS if BUDGET else "") + (BOXED if math_task else "")
        s = f"<|im_start|>system\n{sys_}<|im_end|>\n"
        cum = []                    # cumul: every user turn shows the whole message received so far
        # merged (Qwen3.8 copied the empty assistant turns of listening parts and ended its reply at
        # once): a part that got no reply is not an assistant turn of its own; its thought is joined into the thought
        # of the next turn of the same message, under the cumulative user text. Only delivered user text and the
        # teacher's own earlier thinking appear (causality unchanged); cues are unchanged
        merged = PROMPT_STYLE == "merged"
        cumul = PROMPT_STYLE in ("cumul", "merged")
        held = []
        for p in e.parts[:-1]:
            cum.append(p.user)
            if merged and not p.reply:
                if p.think:
                    held.append(d(p.think).strip())
                continue
            u = " ".join(x for x in cum if x) if cumul else p.user
            u = (LIVE_LABEL + u) if LIVE_LABEL else u
            th = "\n\n".join(held + [d(p.think).strip()]).strip() if merged else d(p.think).strip()
            if merged and held:
                FS.hit("prompt_merged", FS.ep_key(e.spec))
            held = []
            s += (f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n{th}\n</think>\n\n"
                  f"{d(p.reply).strip()}<|im_end|>\n")
            if p.reply:
                cum = []            # after a reply, a new utterance is a new message
        prefix = ("\n\n".join(held) + "\n\n") if (merged and held) else ""
        if prefix:
            FS.hit("prompt_merged", FS.ep_key(e.spec))
        c = e.cur
        shown_user = c.user0 if (APPEND and mode == "think" and c.user0 is not None) else c.user
        cu = " ".join(x for x in cum + [shown_user] if x) if cumul else shown_user
        if LIVE_LABEL:
            cu = LIVE_LABEL + cu
            if LISTEN2:
                FS.hit("listen2", FS.ep_key(e.spec))
        p3_cue = self.p3_reply_cue(e) if mode == "reply" else None
        latecons = mode == "reply" and e.resume and getattr(e, "latecons_resume", False)
        if latecons:
            cu += "\n\n" + LATECONS_CUE
        elif p3_cue:
            cu += "\n\n" + p3_cue
        nullack = "nullack" in getattr(e, "overrides", ()) and e.spec.get("task") == "null"
        ack_kind = "like_correction" if e.spec.get("event_sem") == "like_correction" else "other"
        ordinary_reply = mode == "reply" and not p3_cue
        ack5 = nullack and V4 and ordinary_reply and e.event_turn and not e.resume
        if ordinary_reply and e.resume and nullack and not latecons:
            cu += "\n\n" + NULLACK4[ack_kind]               # ④: acknowledge, continue, no restart
            e.nullack_used = getattr(e, "nullack_used", []) + ["4"]
            FS.hit("nullack4", FS.ep_key(e.spec))
        elif ordinary_reply and e.resume and not latecons:
            if spoken and e.decisions:
                label = list(e.decisions.values())[-1]["label"]
                if e.spec.get("uptake_cue") and label in UPTAKE_CUE:
                    cu += "\n\n" + UPTAKE_CUE[label]          # build-3 collision fix regen; prompt-only
                    e.uptake_cue_used = getattr(e, "uptake_cue_used", 0) + 1
                elif label == "correction":
                    cu += "\n\n(The user corrected a number. Say what changed, work the answer out again with the new number, and say the new answer.)"
                elif label == "addition":
                    cu += "\n\n" + LATECONS_CUE
                else:
                    cu += "\n\n" + RESUME3
            elif spoken and math_task:
                cu += "\n\n" + RESUME3
            elif V46 and math_task:
                corr_heard = e.spec.get("task") == "corr" and any(u > 0 for u in e.utt_text)
                cu += "\n\n" + (RESUME4_CORR if corr_heard else RESUME4_MATH)
            elif (EARLYCUE or "earlycue" in getattr(e, "overrides", ())) and getattr(e, "resume_early", False):
                cu += "\n\n" + RESUME_EARLY4                 # the restart after an early opening (not an interruption)
            else:
                cu += "\n\n" + (RESUME3 if V3 else RESUME)
        if ack5:
            cu += "\n\n" + NULLACK5[ack_kind]               # ⑤: one short sentence, no repeated answer
            e.nullack_used = getattr(e, "nullack_used", []) + ["5"]
            FS.hit("nullack5", FS.ep_key(e.spec))
        elif V4 and ordinary_reply and e.event_turn and not e.resume:
            cu += "\n\n" + REMARK_CUE4                    # the reply after an event must still give the answer
        if FMT and e.spec.get("fmt") and ordinary_reply and e.bstage == "fseg":
            cu += "\n\n" + FSEG_CUE["next" if c.reply else "first"]   # v4.7: not the spoken-style cue (format)
        elif V4 and ordinary_reply and REPLY_CUE4 and not ack5:   # ⑤ repair: no "say the result" cue
            cu += "\n\n" + REPLY_CUE4
        if ordinary_reply and e.bstage == "say":
            cu += "\n\n" + (B_CUE3 if V3 else B_CUE)[e.bsay]                 # prompt-only; the data has the sentence alone
        if LMATH_SPOKEN and not spoken and ordinary_reply and e.spec.get("task") == "lmath":
            cu += "\n\n" + LMATH_CUE                                         # prompt-only
            FS.hit("lmath_spoken_cue", FS.ep_key(e.spec))
        if SHORTMATH_SPOKEN and not spoken and ordinary_reply and e.spec.get("task") in ("gsm8k", "null", "corr") and not ack5:
            cu += "\n\n" + SHORTMATH_CUE                                     # prompt-only
            FS.hit("shortmath_spoken_cue", FS.ep_key(e.spec))
        # A filler may already be visible. Keep even the boundary lookahead
        # on the old prompt until the interrupted reply has actually closed.
        corr_reply = (ordinary_reply and (not spoken or e.resume) and e.spec.get("task") == "corr"
                      and any(u > 0 for u in e.utt_text))
        if CORR_DIRECT and corr_reply:
            cu += "\n\n" + CORR_DIRECT_CUE                                   # prompt-only
            FS.hit("corr_direct_cue", FS.ep_key(e.spec))
        if CORR_DIRECT2 and corr_reply:
            cu += "\n\n" + CORR_DIRECT_CUE2.format(N=e.spec.get("N"), N2=e.spec.get("N2"))   # prompt-only
            FS.hit("corr_direct_cue2", FS.ep_key(e.spec))
        if CORR_DIRECT3 and corr_reply:
            cu += "\n\n" + CORR_DIRECT_CUE3                                  # prompt-only
            FS.hit("corr_direct_cue3", FS.ep_key(e.spec))
        if mode == "think" and BUDGET:
            e.cur_budget = self.budget_words(e)   # still computed and logged (overrun, backlog); not shown as a number
        cue = ""
        if APPEND and c.cues:
            # (d) the thought with the appended words inline (prompt-only; the data has the <in> events there)
            body, last = "", 0
            for j, (pos, words) in enumerate(c.cues):
                # no line break after the cue: one after it made the teacher close the thought at once (probe 19 Nov:
                # 16 / 16 vs 0 / 16); the "just added" wording was taken in far better than "(New: ...)" (15 vs 5 / 16)
                body += d(c.think[last:pos]) + f"\n\n(The user just added: \"{words}\")" + (
                    APPEND_CUE if (j == len(c.cues) - 1 and mode == "think" and pos == len(c.think)) else "") + " "
                last = pos
            body += d(c.think[last:])
            s += f"<|im_start|>user\n{cu}<|im_end|>\n<|im_start|>assistant\n<think>\n{prefix}{body}"
            if mode == "reply":
                s += "\n</think>\n\n" + d(c.reply)
            return s
        if mode == "think" and not APPEND:
            if c.think and 0 <= c.shown < len(c.user):
                # text appended to this part while the thought was running (decision 1(a)): a prompt-only cue; in the
                # training data the <in> event marks the same point
                cue = (f"\n\n(The user just added: \"{c.user[c.shown:].strip()}\"){(REVISE3 if V3 else REVISE) if V2 and not V4 and e.spec.get('revise') else ''}"
                       + (" " if V3 else "\n"))      # v3: no line break after the cue (it made the teacher close at once)
                added = c.user[c.shown:].strip()
                n2 = str(e.spec.get("N2", ""))
                n2 = n2[:-2] if n2.endswith(".0") else n2
                if CORRCASE and e.spec.get("task") == "corr" and n2 and not getattr(e, "corr_cue_used", False) \
                        and re.search(r"(?<![\d.,])" + re.escape(n2) + r"(?![\d])", added):
                    # A1: the running thought is shown the new value for the first time
                    e.corr_cue_used = True
                    e.corr_case = corr_case_of(d(c.think), e.spec)
                    cue = f"\n\n(The user just added: \"{added}\". {CORRCASE_CUE[e.corr_case]}) "
                elif "corrcase" in getattr(e, "overrides", ()) and not getattr(e, "corr_cue_used", False):
                    # the user, 21 Nov (graded transition, resume pilot): the first cue after the cut depends on the case
                    # the program found in the current thought (rtstream.resume.corr_case); prompt-only
                    e.corr_cue_used = True
                    how = {1: "Continue this sentence naturally, using the new value the user just gave.",
                           2: "Continue this sentence naturally, using the new value the user just gave; at most a word "
                              "like 'rather' if needed.",
                           3: "Say briefly that the value changed and fix only the steps that depend on it."}[e.corr_case]
                    cue = f"\n\n(The user just added: \"{c.user[c.shown:].strip()}\". {how}) "
                elif "corrcue" in getattr(e, "overrides", ()):
                    # (resume pilot): prompt-only; the new words may change the step being worked on
                    cue = (f"\n\n(The user just added: \"{c.user[c.shown:].strip()}\". If this changes anything you are "
                           "working on, account for it right away.) ")
                e.cue_pending = True
            c.shown = len(c.user)

        s += f"<|im_start|>user\n{cu}<|im_end|>\n<|im_start|>assistant\n<think>\n{prefix}{d(c.think)}" + cue
        if mode == "reply":
            s += ("\n" if (c.think or prefix) else "") + "</think>\n\n" + d(c.reply)
        return s

    def prompt_ack5(self, e: TeacherEpisode) -> str:
        """(resume override ack5, ⑤): a fresh short turn for the acknowledgement of a null remark after a
        finished reply: the question, the answer as already said (box written as its value), the remark and ACK5_CUE;
        thinking disabled; no box / answer instruction in the system text."""
        sys_ = SYS4_TEXT[SYS4] + META4
        sp = e.spec                                      # the request as stated, and the remark (the last utterance)
        q = (sp.get("text") or "").strip()
        remark = (sp.get("event_text") or "").strip()
        said = self.tok.decode([t for t, k in zip(e.m.tl.ids, e.kinds) if k == "reply"]).strip()
        said = re.sub(r"\$?\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}\$?", r"\1", said)
        kind = "like_correction" if e.spec.get("event_sem") == "like_correction" else "other"
        FS.hit("ack5_cue", FS.ep_key(e.spec))
        return (f"<|im_start|>system\n{sys_}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{said}"
                f"<|im_end|>\n<|im_start|>user\n{remark}\n\n{ACK5_CUE[kind]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
                f"</think>\n\n")

    def prompt_ack4(self, e: TeacherEpisode) -> str:
        """(resume override ack4, ④): the constrained acknowledgement while the answer is unfinished; as
        prompt_ack5 with ACK4_CUE (the reply so far is the unfinished answer)."""
        sys_ = SYS4_TEXT[SYS4] + META4
        sp = e.spec
        said = self.tok.decode([t for t, k in zip(e.m.tl.ids, e.kinds) if k == "reply"]).strip()
        kind = "like_correction" if sp.get("event_sem") == "like_correction" else "other"
        FS.hit("ack4_cue", FS.ep_key(sp))
        return (f"<|im_start|>system\n{sys_}<|im_end|>\n<|im_start|>user\n{(sp.get('text') or '').strip()}<|im_end|>\n"
                f"<|im_start|>assistant\n{said}<|im_end|>\n<|im_start|>user\n{(sp.get('event_text') or '').strip()}\n\n"
                f"{ACK4_CUE[kind]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def prompt_cont4(self, e: TeacherEpisode) -> str:
        """(ack4, after the ack): continue the unfinished assistant message: the original turn (the request
        as stated), the thinking so far with the remark inline (CONT4_NOTE), the reply so far incl. the ack as the open
        assistant text (no <|im_end|>), so the model continues its own answer."""
        math_task = e.spec.get("task") in ("gsm8k", "null", "corr", "lmath")
        sys_ = SYS4_TEXT[SYS4] + META4 + (REPLY4_MATH if math_task else REPLY4_GENERAL)
        sp = e.spec
        think = self.tok.decode([t for t, k in zip(e.m.tl.ids, e.kinds) if k == "think"]).strip()
        reply = self.tok.decode([t for t, k in zip(e.m.tl.ids, e.kinds) if k == "reply"]).rstrip()
        note = CONT4_NOTE.format(remark=(sp.get("event_text") or "").strip())
        FS.hit("cont4", FS.ep_key(sp))
        return (f"<|im_start|>system\n{sys_}<|im_end|>\n<|im_start|>user\n{(sp.get('text') or '').strip()}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n{think}\n\n{note}\n</think>\n\n{reply} ")

    def prompt_plan(self, e: TeacherEpisode) -> str:
        """v4.7 planning request between format reply segments: a fresh turn with the request as received, the reply so
        far and the planning instruction; thinking disabled, so the answer is the plan itself."""
        c = e.cur
        sys_ = SYS4_TEXT[SYS4] + META4 + REPLY4_GENERAL
        user = " ".join(p.user for p in e.parts if p.user).strip()
        reply = self.tok.decode(c.reply).strip()
        if FPLAN_V == 5:
            cue = FPLAN_CUE_V5.format(reply=reply)
        elif FPLAN_V in (6, 7):
            cue = FPLAN_CUE_V7.format(reply=reply, facts=reply_facts(reply, e.spec.get("constraints", [])))
        else:
            cue = FPLAN_CUE.format(reply=reply, facts=reply_facts(reply, e.spec.get("constraints", [])))
        return (f"<|im_start|>system\n{sys_}<|im_end|>\n<|im_start|>user\n{user}\n\n{cue}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n")

    @staticmethod
    def p3_reply_cue(e: TeacherEpisode) -> str | None:
        from .teacher_rules import CANT_TELL_CUE, EARLY_STUB_CUE, garble1

        if getattr(e, "early_stub_open", False):
            return EARLY_STUB_CUE
        if garble1(e.spec) and getattr(e, "main_done", False):
            return CANT_TELL_CUE
        return None

    def prompt_single(self, e: TeacherEpisode, mode: str) -> str:
        """Plan 3.1 wording: one user turn with everything said so far (a new user turn after each reply), one
        continuous thought per user turn; a prompt-only cue in the thought when new text has arrived since it was
        last extended (the cue is never part of the data: there the <in> event plays that role)."""
        d = self.tok.decode
        s = f"<|im_start|>system\n{SYS}<|im_end|>\n"
        turns, cur_user, cur_think, cur_reply, cue = [], [], [], [], ""
        for i, p in enumerate(e.parts):
            if p.user == "" and i == 0:
                continue
            new_turn = i > 0 and e.parts[i - 1].reply
            if new_turn:
                turns.append(("\n".join(cur_user), cur_think, cur_reply))
                cur_user, cur_think, cur_reply = [], [], []
            if p.user:
                cur_user.append(p.user)
            if p is e.cur and mode == "think" and cur_think and p.user and not p.think:
                cue = f"\n\n(The message continued: \"{p.user}\")\n"
            cur_think = cur_think + ([] if not cur_think or not p.think else []) + p.think
            cur_reply = cur_reply + p.reply
        for u, th, rp in turns:
            s += (f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n{d(th).strip()}\n</think>\n\n"
                  f"{d(rp).strip()}<|im_end|>\n")
        user = " ".join(cur_user)
        if mode == "reply":
            reply_cue = LATECONS_CUE if e.resume and getattr(e, "latecons_resume", False) else self.p3_reply_cue(e)
            if reply_cue:
                user += "\n\n" + reply_cue
        s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n{d(cur_think)}"
        if mode == "think":
            return s + cue
        return s + ("\n" if cur_think else "") + "</think>\n\n" + d(cur_reply)

    # -- observable state ---------------------------------------------------------------------------------------
    def fold(self, e: TeacherEpisode):
        """Collect newly delivered units into pending text; returns (new_nonbackchannel, new_backchannel)."""
        m = e.m
        new = m.arrivals[e.seen:m.nxt]
        e.seen = m.nxt
        nonbc = bc = False
        for a in new:
            if a.idx == 0 and a.utt > 0 and m.reply_start is not None and m.reply_start < m.tl.clock:
                e.interject_utts.add(a.utt)
            text = e.unit_meta[(a.utt, a.idx)][0]
            if a.utt == 0 and not e.unit_meta[(a.utt, a.idx)][1]:
                e.deliveries.append((m.tl.clock, len(text.split())))
            e.utt_text[a.utt] = e.utt_text.get(a.utt, "") + text
            if V3 and a.utt > 0 and TRIGGER_START.match(e.utt_text[a.utt]):
                e.interject_utts.add(a.utt)            # (c) a correction / self-repair, also before any reply
            if a.utt == 0 and a.turn_end:
                e.main_done = True
                if LMATH_V2 and e.spec.get("status_first"):
                    e.reopen_pending = True
            if COLLIDE:
                if a.ids and e.interrupt and e.interrupt != a.utt and e.decisions[e.interrupt]["label"] == "stop":
                    e.interrupt = None
                    e.answered = False
                if a.utt and a.utt <= len(e.spec["events"]) and (
                        e.spec["events"][a.utt - 1].get("collision") or
                        e.spec["events"][a.utt - 1].get("label") in collision.KINDS):
                    collision.fold(e, a, self.tok)
                    continue
            if a.utt > 0 and is_backchannel_text(e.utt_text[a.utt]):
                bc = True
                continue
            nonbc = True
            if V4:
                if a.turn_end:
                    e.end_step = a.step
                    e.open_at = a.step + self.draw_delta(e)
                    if LMATH_V2_SHIFT and e.spec.get("status_first"):
                        # (P3): end + 0.5 s + delta, capped at end + 1.5 s (the floor stays a floor and
                        # the opening time keeps a spread, instead of 71% of openings sitting on the floor)
                        e.open_at = a.step + min(LMATH_V2_MIN_STEPS + (e.open_at - a.step), LMATH_V2_CAP_STEPS)
                        FS.hit("lmath_v2_shift", FS.ep_key(e.spec))
                else:
                    e.open_at = None                       # the user is still speaking
                if a.utt > 0:
                    e.event_turn = True
            if a.utt not in e.utt_folded:
                e.utt_folded.add(a.utt)
                text = e.utt_text[a.utt].lstrip()
                if a.utt > 0 and e.cur is not None and e.cur.reply:
                    e.parts.append(Part(user=""))          # spoke in this part: the utterance opens a new part
                if a.utt > 0 and e.pending:
                    text = "\n" + text
            if not e.pending.strip() and text.strip():
                e.pending_since = m.tl.clock
            e.pending += text
        if nonbc:
            e.answered = False
        return nonbc, bc

    # -- P3 wait behaviour ----------------------------------------------------------------------------------
    def wait_window(self, e: TeacherEpisode):
        w = e.spec.get("wait_window") if WAIT else None
        return None if not w else (int(math.ceil(w[0] * 50)), int(math.ceil(w[1] * 50)))

    def wait_think(self, e: TeacherEpisode, w) -> int:
        e._pad()
        return sum(1 for k, ck in zip(e.kinds, e.m.tl.clock_at) if k == "think" and w[0] <= ck < w[1])

    def timing_checkin(self, e):
        delay = e.spec.get("timing_checkin_delay")
        if (delay is None or not e.spec.get("checkin_text") or e.m.seg == self.I.r
                or getattr(e, "checked_in", False)):
            return None
        window = self.wait_window(e)
        if window is not None:
            at = window[0] + delay
            if at + 100 < window[1]:
                return at
        return None

    def wsleep(self, e: TeacherEpisode) -> int:
        """The sleep marker during a wait: [sleep 5]; before a due (B) check-in, the largest timer that wakes at or
        just after the check-in point (so the check-in is not skipped for lack of room)"""
        at = getattr(e, "checkin_at", None)
        if at is not None and not getattr(e, "checked_in", False) and e.m.tl.clock < at:
            rem = -(-(at - e.m.tl.clock) // STEPS_PER_TICK)
            return self.I.sleep_k[max(t for t in TIMERS if t <= min(max(rem, 1), 5))]
        return self.I.sleep_k[5]

    def decide_wait(self, e: TeacherEpisode, nonbc: bool, bc: bool):
        I, m = self.I, e.m
        w = self.wait_window(e)
        if w is None or not (w[0] <= m.tl.clock < w[1]) or m.seg == I.r:
            return self.decide(e, nonbc, bc)
        rule_b = e.spec.get("wait_rule") == "B" if "wait_rule" in e.spec else e.spec.get("wait_cat") == "implicit"
        if rule_b and not getattr(e, "checked_in", False) and e.spec.get("checkin_text"):
            ids = self.tok.encode(" " + e.spec["checkin_text"].strip(), add_special_tokens=False)
            if not hasattr(e, "checkin_at"):
                e.checkin_at = self.timing_checkin(e)
                if e.checkin_at is None:
                    e.checkin_at = w[0] + int(round(WAIT_CHECKIN_S * 50)) + self.draw_delta(e)
                # the wake lands at most one tick after checkin_at (wsleep), so the room rule below holds there
                e.checkin_feasible = w[1] - e.checkin_at > len(ids) + 60 + STEPS_PER_TICK
            if m.tl.clock >= e.checkin_at and w[1] - m.tl.clock > len(ids) + 60:
                for tid, kind in [(I.r, "marker")] + [(t, "reply") for t in ids] + [(I.end, "marker")]:
                    self._write(e, tid, kind)
                    if m.done:
                        return [], None, False
                e.checked_in = True
                e.checkin_step = m.tl.clock
                if e.cur is not None:
                    e.cur.think_closed = True
                return [I.sleep_k[5]], None, False
        if self.wait_think(e, w) >= WAIT_THINK_CAP or getattr(e, "wait_capped", False):
            if e.cur is not None:
                e.cur.think_closed = True
            return ([I.end] if m.seg == I.t else []) + [self.wsleep(e)], None, False
        markers, gen, probe = self.decide(e, nonbc, bc)
        if I.r in markers or gen == "reply":                 # (A) / (B): no reply in the wait (besides the check-in)
            return [self.wsleep(e)], None, False
        if gen is None and any(I.sleep_ticks(x) is not None for x in markers):
            return [self.wsleep(e)], None, False              # sleep in full [sleep 5] steps during the wait
        return markers, gen, probe

    def ready(self, e: TeacherEpisode) -> bool:
        p = e.pending.strip()
        # (ii): sentence-final punctuation only (commas split spoken corrections into restart stubs).
        # Not the end-of-input flag: the student cannot observe it; the final words are thought about when the timer
        # rule probes pending text before replying.
        from . import sentsplit
        # RT_SENT=punkt: Punkt's decision on the arrived text ("...did Mr." is not complete); else the old rule
        end = sentsplit.prefix_complete(p) if sentsplit.ON else p[-1:] in (".", "?", "!")
        corrval = CORRVAL or "corrval" in getattr(e, "overrides", ())   # rtstream.resume: active from the cut
        trig = TRIGGER_RE2 if corrval else TRIGGER_RE
        value = False
        if corrval and V2 and p and NUM_DONE_RE.search(p):
            hist = (" ".join(x.user for x in e.parts if x.user) + " " + e.pending).strip()
            last = re.split(r"(?<=[.!?])\s+", hist)[-1] if hist else ""
            value = bool(trig.search(last))                  # a complete number inside a correction sentence
        return bool(p) and (end or len(p.split()) >= PART_WORDS or (V2 and bool(trig.search(p))) or value)

    def budget_words(self, e: TeacherEpisode) -> int | None:
        """Thinking budget from observable quantities only (never the next arrival's actual time): the speech rate
        estimated from the delivered words, and the expected time until the next part completes (the median part
        length so far, default PART_WORDS, minus the words already pending). None once the main input has ended."""
        if e.main_done or not e.deliveries:
            return None
        words = sum(w for _, w in e.deliveries)
        span = (e.deliveries[-1][0] - e.deliveries[0][0]) / R_TOK
        rate = (words - e.deliveries[0][1]) / span if span > 0 and words > e.deliveries[0][1] else DEFAULT_RATE
        rate = min(max(rate, 0.5), 6.0)
        L = sorted(e.part_words)[len(e.part_words) // 2] if e.part_words else PART_WORDS
        remaining = max(1, L - len(e.pending.split()))
        tokens = remaining / rate * R_TOK
        return max(5, int(round(tokens * WORDS_PER_TOKEN / 5.0) * 5))

    def new_part(self, e: TeacherEpisode):
        e.part_words.append(len(e.pending.split()))
        if e.cur is not None and not e.cur.user:          # a part opened by an utterance after a reply
            e.cur.user = e.pending.strip()
            e.cur.user0 = e.cur.user
        else:
            e.parts.append(Part(user=e.pending.strip(), user0=e.pending.strip()))
        e.pending = ""
        e.pending_since = None

    def last_class(self, e: TeacherEpisode) -> str | None:
        if not e.m.nxt:
            return None
        a = e.m.arrivals[e.m.nxt - 1]
        return unit_class(*e.unit_meta[(a.utt, a.idx)])

    def silence(self, e: TeacherEpisode) -> int:
        return (e.m.tl.clock - (e.m.last_word or 0)) // STEPS_PER_TICK

    def decide(self, e: TeacherEpisode, nonbc: bool, bc: bool) -> tuple[list, str | None, bool]:
        """(markers to write, content mode or None, probe?)"""
        I, m = self.I, e.m
        if not m.tl.events:
            return [I.sleep], None, False
        if COLLIDE and not nonbc:
            choice = collision.action(e)
            if choice is not None:
                return choice
        if e.bstage in ("fseg", "fplan") and not nonbc:
            # v4.7: a backchannel during a format reply: the current segment or planning thought continues
            return ([I.t], "think", False) if e.bstage == "fplan" else ([I.r], "reply", False)
        if V2 and nonbc:
            # the user spoke: an arm B response or arm A's capped thinking is abandoned; the v1 rules take over
            e.bstage = e.bsay = None
            e.after_rule, e.cap = False, None
        in_reply = m.seg == I.r
        if nonbc and in_reply:
            e.reply_stopped = True
            e.stop_before_end = not e.main_done          # the user was still finishing the request (early opening)
            if getattr(e, "latecons_open", False):
                e.latecons_open = False
                e.latecons_interrupt = m.tl.clock
                e.latecons_pending = True
            if getattr(e, "early_stub_open", False):
                e.early_stub_open = False
                e.stop_before_end = True
            return [I.end], None, False
        if V4:
            if LMATH_V2 and getattr(e, "reopen_pending", False) and not in_reply and not e.answered and e.bstage is None:
                e.reopen_pending = False
                if e.cur is not None and e.cur.think_closed:
                    e.cur.think_closed = False           # the thought reopens silently with the full question
                    e.reopened = True
                    FS.hit("lmath_v2", FS.ep_key(e.spec), "reopened")
                if e.cur is not None:
                    return [I.t], "think", False         # continue / reopen the thought on the full question
                if self.ready(e):
                    return [I.t], "think", True          # no thought yet (pasted input): start one now
            if not in_reply and not e.answered and e.bstage is None and not e.after_rule and m.nxt and self.oracle_due(e):
                e.thinking_at_open = m.seg == I.t and e.cur is not None and not e.cur.think_closed
                if m.seg == I.t and e.cur is not None and not (THINK_AFTER and ARM == "A"):
                    e.cur.think_closed = True
                return self.open_v4(e, "decision")
        elif V2 and not in_reply and not e.answered and e.bstage is None and not e.after_rule and m.nxt:
            # item 1: once the opening rule holds (silence >= k_c, e.g. k_c = 0 after a question mark), the
            # response starts now, before any new thought on pending text
            k = self.kc_now(e)
            if k is not None and self.silence(e) >= k:
                if m.seg == I.t and e.cur is not None:
                    e.cur.think_closed = True
                return self.open_v2(e, "decision")
        if m.seg == I.t and e.cur is not None and not e.cur.think_closed:
            return [I.t], "think", False                   # continue the interrupted thought
        if self.ready(e):
            return [I.t], "think", True
        if bc and in_reply:
            return [I.r], "reply", False
        if e.answered:
            return [I.sleep], None, False
        if V4:
            # alarms of <= 1 s; when an opening is due later, the wakes are chained to land on it
            due = [x for x in (e.open_at, None if e.early_done else e.early_at) if x is not None and x > m.tl.clock]
            if due:
                rem = -(-(min(due) - m.tl.clock) // STEPS_PER_TICK)
                timer = max(t for t in TIMERS if t <= min(max(rem, 1), SLEEP_CAP))
            else:
                timer = SLEEP_CAP
            return [I.sleep_k[timer]], None, False
        s = self.silence(e)
        k = self.kc_now(e)
        if k is not None and s >= k:
            if V2:
                return self.open_v2(e, "decision")
            if e.pending.strip():
                return [I.t], "think", True
            return [I.r], "reply", False
        if k is None:
            return [I.sleep], None, False
        if V2:
            # item 2: timers of at most 1 s; the largest timer <= the remaining wait, so waking re-checks the rule
            # exactly at k_c (no rounding up)
            rem = min(k - s, SLEEP_CAP)
            timer = max(t for t in TIMERS if t <= rem)
            return [I.sleep_k[timer]], None, False
        timer = next((t for t in TIMERS if t >= k - s), TIMERS[-1])
        return [I.sleep_k[timer]], None, False

    def kc_now(self, e: TeacherEpisode):
        last = e.m.arrivals[e.m.nxt - 1]
        if KC_MODE == "sem_asked":
            comp, asked = e.sem.get((last.utt, last.idx), (None, None)) if last.utt == 0 else (None, None)
            return kc_lookup(e.spec.get("kind", "speech"), last.utt in e.interject_utts, self.last_class(e), e.case,
                             comp, asked)
        main = self.kc_form[e.spec.get("kind", "speech")] if KC_MODE != "v2" else self.kc
        table = self.kc_i if (last.utt in e.interject_utts and self.kc_i) else main
        return table.get(f"{self.last_class(e)}/{e.case}")

    def draw_delta(self, e: TeacherEpisode) -> int:
        """Reaction time after a true end, in steps: lognormal (median DELTA_MED, p90 DELTA_P90), capped."""
        r = random.Random(zlib.crc32(f"delta|{e.spec['seed']}|{e.sample_seed}|{len(e.opens)}|{e.m.tl.clock}".encode()))
        d = min(DELTA_CAP, math.exp(math.log(DELTA_MED) + DELTA_SIGMA * r.gauss(0, 1)))
        return int(round(d * 50))

    def due_in(self, e: TeacherEpisode):
        """Ticks until the next due opening, capped at SLEEP_CAP + 1 (the leaked timing; logged for the audit)."""
        due = [x for x in (e.open_at, None if e.early_done else e.early_at) if x is not None and x > e.m.tl.clock]
        return min(SLEEP_CAP + 1, -(-(min(due) - e.m.tl.clock) // STEPS_PER_TICK)) if due else None

    def oracle_due(self, e: TeacherEpisode) -> bool:
        c = e.m.tl.clock
        if (LMATH_V2 and e.spec.get("status_first") and e.main_done and e.end_step is not None
                and c < e.end_step + LMATH_V2_MIN_STEPS and not (e.early_at is not None and not e.early_done
                                                                and c >= e.early_at)):
            return False                              # lmath v2: give the reopened thought 0.5 s to finish
        return (e.open_at is not None and c >= e.open_at) or (e.early_at is not None and not e.early_done and c >= e.early_at)

    def open_v4(self, e: TeacherEpisode, where: str):
        from .teacher_rules import early_stub_enabled, garble1

        early = not (e.open_at is not None and e.m.tl.clock >= e.open_at)
        if early:
            e.early_done = True
        e.opens.append((e.m.tl.clock, None if early else e.end_step, where, early))
        I, m = self.I, e.m
        if (early and where != "open_at_cut" and early_stub_enabled()) or (not early and garble1(e.spec)):
            e.early_stub_open = early
            e.rule_fires.append((m.tl.clock, where))
            return [I.r], "reply", False
        running = getattr(e, "thinking_at_open", False) if LMATH_V2 else not (e.cur is not None and e.cur.think_closed)
        if e.spec.get("status_first") and not early and LMATH_V2:
            e.lmath_path = "status" if running else "direct"
            FS.hit("lmath_v2", FS.ep_key(e.spec))
            FS.hit("lmath_v2", None, f"path_{e.lmath_path}")
        if e.spec.get("status_first") and not early and running:
            if LMATH_V2 and e.cur is not None:
                e.cur.think_closed = False               # the running thought continues after the status sentence
            # P2v2 lmath : the first response within about 1 s of the end is a short status sentence;
            # the long thought then runs in the background with a progress sentence every b_chunk thinking tokens,
            # and the final answer follows (the arm B response stages, per episode)
            e.rule_fires.append((e.m.tl.clock, where))
            e.bstage, e.bsay, e.bwritten, e.cap = "say", "ack", 0, B_SAY
            return [I.r], "reply", False
        if FMT and e.spec.get("fmt") and ARM == "A" and not early:
            e.bstage, e.bwritten = "fseg", 0                # v4.7: format-conforming reply segments with planning
            e.fsegs = 0
            return [I.r], "reply", False
        if ARM == "A" and THINK_AFTER and not early:
            # finish the necessary reasoning first, at most THINK_AFTER tokens, then reply
            if where == "decision" and m.seg == I.t and e.cur is not None and not e.cur.think_closed:
                e.after_rule, e.bwritten = True, 0
                return [I.t], "think", False
            if where == "decision" and e.pending.strip():
                e.after_rule, e.bwritten = True, 0
                return [I.t], "think", True
            if where == "thought":
                e.after_rule, e.bwritten = True, 0
                return [], "think", False                  # keep writing the running thought
            return [I.r], "reply", False
        return self.open_v2(e, where)

    def choose_early(self, e: TeacherEpisode):
        """Early episodes: one main-input point the 8B judged complete (not the end) whose following silence leaves
        room for delta plus EARLY_MIN_REPLY steps of reply before the user goes on."""
        if not e.spec.get("early_override", e.spec.get("early")):
            return
        r = random.Random(zlib.crc32(f"early|{e.spec['seed']}|{e.sample_seed}".encode()))
        main = [a for a in e.m.arrivals if a.utt == 0]
        cands = []
        for j in range(len(main) - 1):
            if not e.sem.get((0, j), (False, False))[0]:
                continue
            d = min(DELTA_CAP, math.exp(math.log(DELTA_MED) + DELTA_SIGMA * r.gauss(0, 1)))
            dst = int(round(d * 50))
            if main[j + 1].step - main[j].step >= dst + EARLY_MIN_REPLY:
                cands.append((j, main[j].step + dst))
        if cands:
            e.early_point, e.early_at = cands[r.randrange(len(cands))]

    def open_v2(self, e: TeacherEpisode, where: str):
        """The opening rule fired (silence >= k_c): arm A replies at once, after at most A_THINK_AFTER_RULE tokens of
        thinking on pending text; arm B starts its response with one acknowledgement sentence."""
        I = self.I
        e.rule_fires.append((e.m.tl.clock, where))
        if ARM == "A":
            if e.pending.strip() and where == "decision":
                e.after_rule, e.cap, e.bwritten = True, A_THINK_AFTER_RULE, 0
                return [I.t], "think", True
            return [I.r], "reply", False
        e.bstage, e.bsay, e.bwritten, e.cap = "say", "ack", 0, B_SAY
        return [I.r], "reply", False

    # -- stepping -----------------------------------------------------------------------------------------------
    def _write(self, e: TeacherEpisode, tid: int, kind: str):
        e._pad()
        # A single reply_start probe cannot become exposed after its first
        # reply closes. This also covers a filler without a decisive word.
        miss = (COLLIDE and tid == self.I.end and e.m.seg == self.I.r and not e.decisions
                and len(e.spec["events"]) == 1 and e.spec["events"][0].get("collision")
                and e.spec["events"][0]["anchor"] == "reply_start")
        e.m.on_model(tid)
        e.kinds.append(kind)
        if miss:
            e.early_miss = e.m.done = True

    def _value_pending(self, e: TeacherEpisode) -> bool:
        """The pending text holds the correction's new value, complete (followed by a space or punctuation)."""
        n2 = str(e.spec.get("N2", ""))
        n2 = n2[:-2] if n2.endswith(".0") else n2
        return bool(n2) and bool(re.search(r"(?<![\d.,])" + re.escape(n2) + r"(?=[\s,.;:!?)])", e.pending + " "))

    def _apply(self, e: TeacherEpisode, markers, gen, probe, state):
        e.log.append(dict(state, markers=markers, gen=gen, probe=probe))
        if gen == "think" and probe:
            self.new_part(e)
            e.probe, e.gen = True, "think"
            return
        if APPEND and gen == "think" and e.pending.strip() and e.cur is not None and e.cur.think and (
                self.ready(e) or len(e.pending.split()) >= APPEND_WORDS
                or (e.pending_since is not None and e.m.tl.clock - e.pending_since >= APPEND_STEPS)):
            # (d) append only: the new words go into the running thought; the user turn is not re-shown
            e.cur.cues.append((len(e.cur.think), e.pending.strip()))
            e.cur.user = (e.cur.user + e.pending).strip()
            e.pending = ""
            e.pending_since = None
            e.cue_pending = True
        elif CORRDEFER and gen == "think" and e.pending.strip() and e.cur is not None and e.cur.think \
                and e.spec.get("task") == "corr" and not getattr(e, "corr_defer_done", False) and self.ready(e) \
                and self._value_pending(e) and not SENT_END_RE.search(self.tok.decode(e.cur.think[-8:])):
            # A2: mid-sentence when the new value completes: finish the sentence first (absorb stops at its end)
            if not getattr(e, "corr_defer_left", 0):
                e.corr_defer_left = CORRDEFER_TOK
                e.corr_deferred = getattr(e, "corr_deferred", 0) + 1
        elif gen == "think" and e.pending.strip() and e.cur is not None and self.ready(e):
            # decisions 1(a) and a: the thought was cut at an input event; once the new text completes a
            # part (sentence punctuation, >= 8 words, or the end of the input) it continues with that text in the
            # prompt; before that it continues unchanged (re-prompting at every word caused restart loops)
            e.part_words.append(len(e.pending.split()))
            e.cur.user = (e.cur.user + e.pending).strip()
            e.pending = ""
            e.pending_since = None
        for tid in markers:
            self._write(e, tid, "marker")
            if e.m.done:
                return
        if gen == "reply":
            if e.pending.strip():
                self.new_part(e)
            if e.cur is None:
                e.parts.append(Part(user=""))
            e.cur.think_closed = True
            e.resume, e.reply_stopped = e.reply_stopped, False
            e.resume_early, e.stop_before_end = e.resume and getattr(e, "stop_before_end", False), False
            if hasattr(e, "latecons_pending"):
                e.latecons_resume, e.latecons_pending = e.resume and e.latecons_pending, False
        e.gen = gen

    def _state(self, e, nonbc, bc):
        m = e.m
        return dict(step=m.tl.clock, nonbc=nonbc, bc=bc, in_reply=m.seg == self.I.r, answered=e.answered,
                    seg=m.seg, ready=self.ready(e), pending=bool(e.pending.strip()), cls=self.last_class(e), case=e.case,
                    interject=bool(m.nxt and m.arrivals[m.nxt - 1].utt in e.interject_utts),
                    silence=self.silence(e) if m.tl.events else None,
                    **(dict(arm=ARM, bstage=e.bstage, bsay=e.bsay, after_rule=e.after_rule) if V2 else {}),
                    **(dict(zip(("comp", "asked"), e.sem.get((m.arrivals[m.nxt - 1].utt, m.arrivals[m.nxt - 1].idx),
                                                              (None, None))))
                       if KC_MODE == "sem_asked" and m.nxt else {}),
                    **(dict(open_due=self.oracle_due(e), due_in=self.due_in(e)) if V4 else {}))

    def advance(self, e: TeacherEpisode):
        """Run the episode until it needs a content request (e.gen set) or is done."""
        m = e.m
        while not m.done and e.gen is None and m.awaiting_user is None:   # P2v2: wait for the user model's turn
            cut = getattr(e, "force_open_step", None)
            checkin = self.timing_checkin(e)
            pending = [step for step in (cut, checkin) if step is not None and step >= m.tl.clock]
            env = m.pending_env(until=min(pending, default=None))
            e._pad()
            if m.done:
                break
            nonbc, bc = self.fold(e)
            at_cut = cut is not None and m.tl.clock >= cut
            at_checkin = checkin is not None and m.tl.clock == checkin
            if at_checkin:
                m.wake_now()
            if at_cut or at_checkin or env or len(m.tl.ids) == m.tl.prompt_len:
                st = self._state(e, nonbc, bc)
                decide = self.decide_wait if WAIT and not at_cut else self.decide
                self._apply(e, *decide(e, nonbc, bc), st)
            elif m.sleeping:
                # an arrival with no stable tokens yet (the stable tokenizer holds its chunk) ended the sleep's jump
                # without delivering anything: keep sleeping (quick check, 1 / 371 episodes stalled here)
                continue
            else:
                if (LMATH_V2 and e.spec.get("status_first") and e.bstage is None and not e.answered
                        and m.seg == self.I.t and self.oracle_due(e)):
                    # lmath v2: the thought is still running at the opening time -> the opening rule decides now
                    st = self._state(e, False, False)
                    self._apply(e, *self.decide(e, False, False), st)
                    continue
                # the previous request stopped short of its budget without closing the segment: continue it
                e.gen = "think" if m.seg == self.I.t else ("reply" if m.seg == self.I.r else None)
                if e.gen is None:
                    # should not happen; record the state, drop the episode (excluded by the filter), keep the run
                    import sys as _sys
                    print(f"STALL {e.spec.get('id')} clock={m.tl.clock} nxt={m.nxt}/{len(m.arrivals)} sleeping={m.sleeping} "
                          f"seg={m.seg} last_kinds={e.kinds[-6:]} last_ids={m.tl.ids[-6:]} log_tail={e.log[-3:]}",
                          file=_sys.stderr, flush=True)
                    e.stalled = True
                    m.done = True

    def _room(self, e: TeacherEpisode) -> int:
        m = e.m
        nxt = m.arrivals[m.nxt].step if m.nxt < len(m.arrivals) else m.t_max
        cut = getattr(e, "force_open_step", None)
        checkin = self.timing_checkin(e)
        if checkin is not None and checkin >= m.tl.clock:
            nxt = min(nxt, checkin)
        return min(nxt, m.t_max, cut if cut is not None else m.t_max) - m.tl.clock

    def absorb(self, e: TeacherEpisode, mode: str, ids: list, stopped: bool):
        """Writes are capped at the next arrival's step: tokens that would land at or after it are dropped (the
        segment is cut there and continues after the arrival is delivered)."""
        I, m = self.I, e.m
        content = [t for t in ids if t not in (THINK_CLOSE, IM_END)]
        if COLLIDE and mode == "reply" and e.interrupt:
            return collision.absorb(self, e, content, stopped)
        if e.bstage in ("fseg", "fplan"):
            return self.absorb_f(e, mode, content, stopped)
        if V2 and e.bstage is not None:
            return self.absorb_b(e, mode, content, stopped)
        if e.probe:
            e.probe = False
            if not content and stopped:                    # nothing to think about: the rule picks the marker
                e.cur.think_closed = True
                was_after = e.after_rule
                e.after_rule, e.cap = False, None
                st = self._state(e, False, False)
                markers, gen, probe = self.decide(e, False, False)
                if probe:                                  # cannot probe again on the same text
                    markers, gen, probe = [I.r], "reply", False
                self._apply(e, markers, gen, probe, dict(st, after_empty_probe=True, after_rule_probe=was_after))
                return
            self._write(e, I.t, "marker")
            e.seg_written = 0                              # A-short: a new thought segment
            if m.done:
                return
        cut = False
        ww = self.wait_window(e) if (WAIT and mode == "think") else None
        wt = self.wait_think(e, ww) if ww is not None else 0
        for tid in content:
            if self._room(e) <= 0:
                cut = True
                break
            if ww is not None and ww[0] <= m.tl.clock < ww[1]:
                if wt >= WAIT_THINK_CAP or (wt >= WAIT_THINK_CAP - 30 and e.cur is not None and e.cur.think
                                             and SENT_END_RE.search(self.tok.decode(e.cur.think[-8:]))):
                    e.wait_capped = True                   # (C): the thinking in this wait is used up
                    cut = True
                    break
                wt += 1
            if V2 and mode == "think" and self.now_check(e):
                return                                     # the rule fired at a <now> check point: thought cut
            if V4 and THINK_AFTER and mode == "think" and e.after_rule and e.bwritten >= THINK_AFTER:
                break                                      # v4.1: the thinking time after the opening is used up
            self._write(e, tid, mode)
            (e.cur.think if mode == "think" else e.cur.reply).append(tid)
            if mode == "think":
                e.think_total += 1
                e.seg_written += 1
                if e.after_rule:
                    e.bwritten += 1
            if m.done or m.awaiting_user is not None:
                return                                     # closed loop: a barge-in trigger fired at this step
            if mode == "think" and getattr(e, "corr_defer_left", 0):
                # A2: the deferred fold happens once this sentence ends (or the deferral budget is used up)
                e.corr_defer_left -= 1
                if e.corr_defer_left <= 0 or SENT_END_RE.search(self.tok.decode(e.cur.think[-8:])):
                    e.corr_defer_left = 0
                    e.corr_defer_done = True
                    break
        if V2 and e.after_rule and mode == "think" and not cut and not m.done and self._room(e) > 0:
            # arm A: thinking after the rule is capped at 0.5 s; then the reply starts (the thought may be unfinished)
            e.after_rule, e.cap = False, None
            e.cur.think_closed = True
            st = self._state(e, False, False)
            self._apply(e, [I.r], "reply", False, dict(st, after_rule_probe_end=True, closed=stopped))
            return
        if e.think_total > e.spec.get("think_cap", THINK_CAP):
            e.overlong = True
            m.done = True
            return
        if THINK_SEG and mode == "think" and not stopped and not cut and not m.done and not e.after_rule \
                and e.seg_written >= THINK_SEG and self._room(e) > 0:
            # A-short: the segment is full; close it (the next thought comes with the next part / trigger word)
            self._write(e, I.end, "marker")
            e.cur.think_closed = True
            e.log.append(dict(self._state(e, False, False), markers=[I.end], gen=None, probe=False, seg_full=True))
            return
        if stopped and not m.done and not cut and self._room(e) > 0:
            self._write(e, I.end, "marker")
            if mode == "think":
                e.cur.think_closed = True
            elif getattr(e, "early_stub_open", False):
                e.early_stub_open = False
                e.reply_stopped = e.stop_before_end = True
            else:
                if getattr(e, "latecons_open", False):
                    e.latecons_open = False
                e.answered = True
                e.event_turn = False

    # -- v2 ---------------------------------------------------------------------------------------------------------
    def now_check(self, e: TeacherEpisode) -> bool:
        """Item 1: while a thought runs, every 1 s of user silence (counted from the last delivered word) the
        environment inserts <now s> and the opening rule is checked there. If it fires, the thought is cut at that
        marker and the arm's response starts. Returns True if the rule fired (the caller stops writing)."""
        m = e.m
        if V4:
            return self.v4_check(e)
        if e.after_rule or e.answered or m.last_word is None or not m.tl.events:
            return False
        if e.now_ref != m.last_word:
            e.now_ref, e.now_marks = m.last_word, 0
        if m.tl.clock - m.last_word < NOW_EVERY * (e.now_marks + 1):
            return False
        e.now_marks += 1
        s_ticks = (m.tl.clock - m.last_word) / STEPS_PER_TICK
        m.tl.add_env([self.I.now_s[bucket(s_ticks)]])
        m._pad()
        e._pad()
        st = dict(self._state(e, False, False), now_point=True)
        k = self.kc_now(e)
        if k is None or self.silence(e) < k:
            e.log.append(dict(st, markers=[], gen="think", probe=False))
            return False
        e.cur.think_closed = True
        markers, gen, probe = self.open_v2(e, "now")
        self._apply(e, markers, gen, probe, st)
        return True

    def v4_check(self, e: TeacherEpisode) -> bool:
        """v4, inside a thought: <now s> every 1 s of user silence (a clock marker only), and the opening when it is
        due (cut the thought, reply). Returns True if the thought was cut."""
        m = e.m
        if m.last_word is not None and m.tl.events and not e.answered:
            if e.now_ref != m.last_word:
                e.now_ref, e.now_marks = m.last_word, 0
            if m.tl.clock - m.last_word >= NOW_EVERY * (e.now_marks + 1):
                e.now_marks += 1
                m.tl.add_env([self.I.now_s[bucket((m.tl.clock - m.last_word) / STEPS_PER_TICK)]])
                m._pad()
                e._pad()
        if e.after_rule or e.answered or e.bstage is not None or not self.oracle_due(e):
            return False
        st = dict(self._state(e, False, False), oracle_cut=True)
        if THINK_AFTER and ARM == "A" and not (e.early_at is not None and not e.early_done
                                               and not (e.open_at is not None and e.m.tl.clock >= e.open_at)):
            self.open_v4(e, "thought")                     # the thought goes on (capped), then the reply
            e.log.append(dict(st, markers=[], gen="think", probe=False))
            return False
        e.thinking_at_open = True                          # lmath v2: the opening cuts a running thought
        e.cur.think_closed = True
        markers, gen, probe = self.open_v4(e, "thought")
        self._apply(e, markers, gen, probe, st)
        return True

    @staticmethod
    def _depth(text: str) -> int:
        return sum(text.count(o) - text.count(c) for o, c in BRACKETS)

    @staticmethod
    def _balanced_cut(tok, ids: list) -> int | None:
        """RT_SAY_BRACKETS (lmath v2): a say segment that hit its cap without a sentence end is cut at the
        last clause boundary (:) outside brackets, else just before the first bracket still open at the end; None
        if the whole text is balanced (keep it)."""
        text, best, open_at, depth = "", None, None, 0
        for i, t in enumerate(ids):
            piece = tok.decode([t])
            for ch in piece:
                for o, c in BRACKETS:
                    if ch == o:
                        if depth == 0:
                            open_at = i
                        depth += 1
                    elif ch == c and depth > 0:
                        depth -= 1
            text += piece
            if depth == 0 and text.rstrip().endswith((",", ";", ":")):
                best = i + 1
        if depth == 0:
            return None
        return best if best is not None and (open_at is None or best <= open_at) else open_at

    @staticmethod
    def _sentence_len(tok, ids: list) -> int | None:
        """Tokens up to and including the end of the first sentence ([.!?] then whitespace or the end, or a newline);
        None if no sentence ends in ids. With RT_SAY_BRACKETS, no sentence ends inside open brackets."""
        text = ""
        for i, t in enumerate(ids):
            piece = tok.decode([t])
            if "\n" in piece and text.strip():
                return i                                    # the newline starts a new block: stop before it
            text += piece
            st = text.rstrip("\"')]* ")
            if SAY_BRACKETS and Teacher._depth(text) > 0:
                if re.search(r"[.!?]$", text.rstrip("\"')]* ")):
                    FS.hit("say_brackets")                     # a sentence end inside brackets was not taken
                continue
            num_end = False
            if SAY_BRACKETS and re.search(r"\d\.$", st):
                # "= 26. The next ..." ends a sentence; "3.5" does not (a capital after the space decides)
                ahead = tok.decode(ids[i + 1:i + 3])
                num_end = bool(re.match(r"\s+[A-Z]", ahead))
            if st.endswith((".", "!", "?")) and (num_end or not re.search(r"\d\.$", st)):
                nxt = tok.decode([ids[i + 1]]) if i + 1 < len(ids) else " "
                if nxt[:1].isspace() or i + 1 == len(ids):
                    return i + 1
        return None

    def _seg_write(self, e: TeacherEpisode, marker: int, tid: int, kind: str) -> bool:
        """Write tid in the segment opened by marker (the marker first if another segment is open), each only if no
        arrival is due at that step. False if cut (no room) or the episode ended."""
        m = e.m
        if m.seg != marker:
            if self._room(e) <= 0:
                return False
            self._write(e, marker, "marker")
            if m.done:
                return False
        if self._room(e) <= 0:
            return False
        self._write(e, tid, kind)
        return not m.done and m.awaiting_user is None      # a barge-in trigger stops the segment here

    def _segment_len(self, ids: list) -> int | None:
        """v4.7 segment: tokens up to and including the first line end after some text; else up to the last sentence
        end; None (all) if neither."""
        text, last = "", None
        for i, t in enumerate(ids):
            piece = self.tok.decode([t])
            if "\n" in piece and text.strip():
                return i + 1
            text += piece
            st = text.rstrip("\"')]* ")
            if st.endswith((".", "!", "?")) and not re.search(r"\d\.$", st):
                nxt = self.tok.decode([ids[i + 1]]) if i + 1 < len(ids) else " "
                if nxt[:1].isspace():
                    last = i + 1
        return last

    def _runaway(self, e: TeacherEpisode) -> bool:
        """v8 hard cap: more than 1.5 x the limit a constraint sets (words, sentences, bullets, sections, paragraphs),
        else more than FMT_MAX_SEGS segments or FMT_MAX_TOK reply tokens."""
        text = self.tok.decode(e.cur.reply)
        words = len(re.findall(r"[A-Za-z0-9']+", text))
        for c in e.spec.get("constraints", []):
            k, kw = c["id"], c.get("kwargs") or {}
            if k == "length_constraints:number_words" and words > 1.5 * max(int(kw.get("num_words", 0)), 50):
                return True
            if k == "length_constraints:number_sentences" and \
                    len(re.findall(r"[.!?](?:\s|$)", text)) > 1.5 * max(int(kw.get("num_sentences", 0)), 4):
                return True
            if k == "detectable_format:number_bullet_lists" and \
                    len(re.findall(r"^\s*[*-] ", text, re.M)) > 1.5 * max(int(kw.get("num_bullets", 0)), 2):
                return True
            if k == "detectable_format:multiple_sections" and \
                    len(re.findall(rf"\b{re.escape(str(kw.get('section_spliter', 'SECTION')))}\s*\d", text)) > \
                    1.5 * max(int(kw.get("num_sections", 0)), 2):
                return True
            if k in ("length_constraints:number_paragraphs", "length_constraints:nth_paragraph_first_word") and \
                    len([p for p in re.split(r"\n\s*\n|\*\*\*", text) if p.strip()]) > 1.5 * max(int(kw.get("num_paragraphs", 0)), 2):
                return True
        return getattr(e, "fsegs", 0) > FMT_MAX_SEGS or len(e.cur.reply) > FMT_MAX_TOK

    def absorb_f(self, e: TeacherEpisode, mode: str, content: list, stopped: bool):
        """v4.7 format reply: [r] one segment (up to its first sentence or line end, <= FSEG_MAX tokens), then [t] one
        planning thought (<= FPLAN_TOK), then [r] the next segment, ... The reply closes ([/]) when the model ends it
        inside a segment. Markers are written lazily, as in arm B, so no token lands at an arrival step."""
        I, m = self.I, e.m
        st0 = self._state(e, False, False)
        if e.bstage == "fseg":
            n = self._segment_len(content)
            seg = content if n is None else content[:n]
            for tid in seg:
                if not self._seg_write(e, I.r, tid, "reply"):
                    return                                   # cut by an arrival; decide() handles it
                e.cur.reply.append(tid)
                e.bwritten += 1
            finished = stopped and len(seg) == len(content)
            if finished and not m.done and self._room(e) > 0:
                if m.seg != I.r:                             # an empty last segment: close the open reply anyway
                    self._write(e, I.r, "marker")
                    if m.done or self._room(e) <= 0:
                        return
                self._write(e, I.end, "marker")
                e.answered = True
                e.bstage = None
                e.log.append(dict(st0, markers=[], gen=None, probe=False, b_event="fseg_end"))
                return
            e.fsegs = getattr(e, "fsegs", 0) + 1
            if FPLAN_V >= 8 and self._runaway(e):
                e.runaway = True                             # dropped by the filter (runaway)
                m.done = True
                return
            e.log.append(dict(st0, markers=[], gen="think", probe=False, b_event="fseg"))
            e.bstage, e.bwritten, e.gen = "fplan", 0, "think"
            return
        plan = []
        if FPLAN_V >= 8:
            # v8 smoke (qc9): the planner often writes "Check:" and its points on the following lines; cutting at the
            # first line left "Check:" alone (19 / 51 plans). The plan's lines are joined into one ("- " list dashes
            # and line breaks become spaces) and re-encoded
            text = re.sub(r"\s*\n+\s*(?:[-*\u2022]\s+)?", " ", self.tok.decode(content)).strip()
            plan = self.tok.encode(text, add_special_tokens=False) if text else []
        else:
            for tid in content:                              # fplan: the planner's first line
                if "\n" in self.tok.decode([tid]) and plan:
                    break
                plan.append(tid)
        if FPLAN_V >= 7:
            # a plan that is reply text (a list marker, <<, a quote or a line of the reply) is drawn again, twice at most
            ptxt = re.sub(r"\s+", " ", self.tok.decode(plan)).strip().lower()
            rtxt = re.sub(r"\s+", " ", self.tok.decode(e.cur.reply)).strip().lower()
            bad = bool(re.match(r"^(?:[*\-\u2022]\s|\d+[.)]\s|<<|[\"\u201c{\[])", ptxt)) or (len(ptxt) >= 12 and ptxt in rtxt) \
                or (sum(ch.isupper() for ch in ptxt.upper()) and self.tok.decode(plan).strip().isupper()) \
                or (FPLAN_V >= 8 and bool(re.search(TEMPLATE_ECHO_RE, self.tok.decode(plan), re.I)))
            if bad and getattr(e, "fretry", 0) < 2:
                e.fretry = getattr(e, "fretry", 0) + 1
                e.gen = "think"                              # same stage, a new draw (the seed changes per request)
                return
            e.fretry = 0
        end_intent = FPLAN_V >= 8 and bool(re.search(END_INTENT_RE, self.tok.decode(plan), re.I)) and bool(e.cur.reply)
        if FPLAN_V >= 9 and end_intent:
            # (v9): the planner may not end the reply while the structure is open (code fence, bracket) or
            # an additive countable requirement is unmet (_count_state "needed"). The plan is drawn again before any of
            # it is written, so the thinking never says "end" right before more reply; its facts now list what is still
            # needed. At most 2 consecutive redraws, then the reply ends anyway (fend_forced; the filter rejects a
            # reply that is still open or incomplete). The runaway cap still applies after every reply segment.
            rtxt = self.tok.decode(e.cur.reply)
            why = "structure" if _open_structure(rtxt) else \
                ("count" if _count_state(rtxt, e.spec.get("constraints", []))[0] else None)
            if why and getattr(e, "fend_consec", 0) < 2:
                e.fend_consec = getattr(e, "fend_consec", 0) + 1
                if why == "structure":
                    e.fend_blocked = getattr(e, "fend_blocked", 0) + 1
                else:
                    e.fend_count_blocked = getattr(e, "fend_count_blocked", 0) + 1
                e.log.append(dict(st0, markers=[], gen="think", probe=False, b_event=f"fplan_end_blocked_{why}"))
                e.gen = "think"                              # same stage, a new draw (the seed changes per request)
                return
            if why:
                e.fend_forced = 1
        if not end_intent:
            e.fend_consec = 0
        lead = self.tok.decode(plan[:1])
        if plan and e.cur.think and not lead[:1].isspace():
            plan = self.space + plan                         # a new sentence after earlier thinking
        for tid in plan:
            if "\n" in self.tok.decode([tid]):
                continue
            if not self._seg_write(e, I.t, tid, "think"):
                return
            e.cur.think.append(tid)
            e.think_total += 1
            e.bwritten += 1
        if e.think_total > e.spec.get("think_cap", THINK_CAP):
            e.overlong = True
            m.done = True
            return
        if FPLAN_V == 8 and end_intent and _open_structure(self.tok.decode(e.cur.reply)):
            # Dolly smoke, 21 Nov: the planner said "the JSON structure is valid ... Next: end" with the closing brace
            # missing. An open code fence or bracket in the reply so far overrides the end intent: one more segment.
            # at most 2 consecutive overrides, then the reply ends anyway (fend_forced; the filter
            # rejects a reply whose structure is still open). The runaway cap still applies after every segment.
            if getattr(e, "fend_consec", 0) < 2:
                e.fend_consec = getattr(e, "fend_consec", 0) + 1
                e.fend_blocked = getattr(e, "fend_blocked", 0) + 1
                e.log.append(dict(st0, markers=[], gen="reply", probe=False, b_event="fplan_end_blocked"))
                e.bstage, e.bwritten, e.gen = "fseg", 0, "reply"
                return
            e.fend_forced = 1
        if end_intent:
            # the plan says the reply is complete: close it ([r] [/]) instead of another segment
            if self._room(e) > 0:
                self._write(e, I.r, "marker")
                if not m.done and self._room(e) > 0:
                    self._write(e, I.end, "marker")
                    e.answered = True
            e.bstage, e.gen = None, None
            e.fend = True
            e.log.append(dict(st0, markers=[], gen=None, probe=False, b_event="fplan_end"))
            return
        e.log.append(dict(st0, markers=[], gen="reply", probe=False, b_event="fplan"))
        e.bstage, e.bwritten, e.gen = "fseg", 0, "reply"

    def _say_check(self, e: TeacherEpisode, kind: str, ids: list) -> str:
        """RT_SAY_RESAMPLE: 'ok' to write the sample, 'retry' to sample the segment again, 'skip' (progress only)."""
        from .p2_filter import latex_ext_hits
        FS.hit("say_resample", FS.ep_key(e.spec))             # applied = segments checked
        FS.hit("say_resample", None, "checked_" + kind)
        text = self.tok.decode(ids)
        hits = sorted({k for k, _ in latex_ext_hits(text)})
        if SAY_UNIMATH:                                       # the adopted unicode-math detector (a3)
            from .reject_rules import unimath_hits
            hits += sorted({"unimath_" + k for k, _ in unimath_hits(text)})
        if kind == "progress" and ANNOUNCE_RE.search(text):
            hits.append("announce")
        if not hits:
            if e.say_tries:
                e.say_resamples.append(dict(kind=kind, cleared=True, tries=e.say_tries))
            e.say_tries = 0
            return "ok"
        e.say_resamples.append(dict(kind=kind, hits=hits, seed=e.last_seed, attempt=e.say_tries, step=e.m.tl.clock))
        if e.say_tries < SAY_RESAMPLE_MAX:
            e.say_tries += 1
            return "retry"
        skip = kind == "progress" and not SAY_NOSKIP
        if kind == "progress" and SAY_NOSKIP:
            FS.hit("say_noskip", FS.ep_key(e.spec))              # a skip that the flag turned into "kept"
        FS.hit("say_resample", None, "fired_" + kind)
        e.say_resamples.append(dict(kind=kind, cleared=False, tries=e.say_tries, outcome="skip" if skip else "kept"))
        e.say_tries = 0
        return "skip" if skip else "ok"

    def absorb_b(self, e: TeacherEpisode, mode: str, content: list, stopped: bool):
        """Arm B response: [r] one sentence, then [t] background thinking (<= B_CHUNK tokens per segment), [r] one
        progress sentence, ... until the thought closes; then [r] the final answer, closed with [/]. Segments
        switch directly ([r] -> [t] -> [r]); only the final answer closes. Markers are written lazily, right before
        a step's first token, so no token lands at an arrival step; an arrival cuts any step (non-backchannel speech
        abandons the response, see decide)."""
        I, m = self.I, e.m
        st0 = self._state(e, False, False)
        if e.bstage == "say":
            n = self._sentence_len(self.tok, content)
            if n is None and SAY_BRACKETS:
                n = self._balanced_cut(self.tok, content)   # the cap hit inside a bracket: do not leave it open
                if n is not None:
                    FS.hit("say_brackets", FS.ep_key(e.spec), "cut_balanced")
            said = content if n is None else content[:n]
            if SAY_RESAMPLE and e.spec.get("lmath_v2") and not e.bwritten:
                verdict = self._say_check(e, e.bsay, said)
                if verdict == "retry":
                    e.gen = "reply"                          # the same request again, with the next seed
                    return
                if verdict == "skip":                        # a progress sentence that kept its hits: say nothing
                    e.log.append(dict(st0, markers=[], gen="think", probe=False, b_event="say_skipped"))
                    e.bstage, e.bsay, e.bwritten, e.gen = "think", None, 0, "think"
                    return
            for tid in said:
                first = not e.bwritten
                if not self._seg_write(e, I.r, tid, "reply"):
                    return                                   # cut by an arrival; decide() handles it
                if first:
                    e.says.append([e.bsay, len(m.tl.ids) - 1, None])
                e.cur.reply.append(tid)
                e.bwritten += 1
            if e.says and e.says[-1][2] is None:
                e.says[-1][2] = len(m.tl.ids)
            e.log.append(dict(st0, markers=[], gen="think", probe=False, b_event="said"))
            e.bstage, e.bsay, e.bwritten, e.gen = "think", None, 0, "think"
            return
        if e.bstage == "think":
            if not content and stopped and not e.bwritten:
                # nothing more to think: the final answer continues the current reply segment
                e.cur.think_closed = True
                e.log.append(dict(st0, markers=[], gen="reply", probe=False, b_event="think_empty"))
                e.bstage, e.gen = "final", "reply"
                return
            for tid in content:
                if not self._seg_write(e, I.t, tid, "think"):
                    return
                e.cur.think.append(tid)
                e.think_total += 1
                e.bwritten += 1
            if e.think_total > e.spec.get("think_cap", THINK_CAP):
                e.overlong = True
                m.done = True
                return
            if stopped:
                e.cur.think_closed = True
                e.log.append(dict(st0, markers=[], gen="reply", probe=False, b_event="think_closed"))
                e.bstage, e.bwritten, e.gen = "final", 0, "reply"
            elif e.bwritten >= e.spec.get("b_chunk", B_CHUNK):
                e.log.append(dict(st0, markers=[], gen="reply", probe=False, b_event="chunk_full"))
                e.bstage, e.bsay, e.bwritten, e.gen = "say", "progress", 0, "reply"
            return
        # final answer
        if SAY_RESAMPLE and e.spec.get("lmath_v2") and content:
            verdict = self._say_check(e, "final", content)
            if verdict == "retry":
                e.gen = "reply"
                return
        for tid in content:
            if not self._seg_write(e, I.r, tid, "reply"):
                return
            e.cur.reply.append(tid)
            e.bwritten += 1
        if stopped and not m.done and self._room(e) > 0:
            if m.seg != I.r:                                 # an empty final answer: close the open reply anyway
                self._write(e, I.r, "marker")
                if m.done or self._room(e) <= 0:
                    return
            self._write(e, I.end, "marker")
            e.answered = True
            e.bstage = None

    def _ctx_room(self, e, ptxt):
        """Tokens left for this request's output (max_model_len - CTX_MARGIN - prompt tokens), or None when the episode
        is clearly short. Exact tokenization (vLLM's own tokenizer) only when the timeline plus a generous prompt
        overhead (system prompt, cues) could come near the limit."""
        mml = getattr(self, "max_model_len", 16384)
        if len(e.m.tl.ids) + CTX_OVERHEAD < mml - CTX_MARGIN - CTX_MIN_OUT and len(ptxt) < mml - CTX_MARGIN:
            return None
        tk = self.llm.get_tokenizer() if hasattr(self.llm, "get_tokenizer") else self.tok
        n = len(tk(ptxt, add_special_tokens=False)["input_ids"])
        return mml - CTX_MARGIN - n

    def _generate_isolated(self, act, prompts, params):
        """llm.generate with per-request isolation (27 Nov): vLLM validates every request before generating and
        aborts the ones already added when one fails, so on a validation error the batch is split in halves until
        the failing request(s) are isolated; their episodes end as failed (gen_error, counted), the rest run with
        their own seeds (outputs identical to one call). Errors that are not request validation errors propagate."""
        try:
            return act, self.llm.generate(prompts, params, use_tqdm=False)
        except Exception as ex:                                  # noqa: BLE001
            if not _is_request_error(ex):
                raise
            if len(act) == 1:
                e = act[0]
                e.overlong, e.m.done, e.gen_error = True, True, f"{type(ex).__name__}: {str(ex)[:300]}"
                FS.hit("request_isolated", FS.ep_key(e.spec))
                print(f"REQUEST ISOLATED {e.spec.get('id')}: {e.gen_error}", flush=True)
                return [], []
            h = len(act) // 2
            a1, o1 = self._generate_isolated(act[:h], prompts[:h], params[:h])
            a2, o2 = self._generate_isolated(act[h:], prompts[h:], params[h:])
            return a1 + a2, list(o1) + list(o2)

    def run(self, eps: list[TeacherEpisode], think_params: dict, reply_params: dict, log_every: int = 20):
        from vllm import SamplingParams
        t0 = time.time()
        for e in eps:
            self.advance(e)
        while True:
            # P2v2 closed loop : episodes paused at a user-model trigger get their
            # user turn in one batched call (self.user_hook), outside simulated time, then continue
            waiting = [e for e in eps if not e.m.done and e.m.awaiting_user is not None]
            if waiting:
                if getattr(self, "user_hook", None) is None:
                    raise RuntimeError("closed-loop episode waiting but no user_hook is set")
                self.user_hook(waiting)
                for e in waiting:
                    e.gen = None
                    if not e.m.done:
                        self.advance(e)
            act = []
            for e in eps:
                if e.m.done or e.gen is None or e.m.awaiting_user is not None:
                    continue
                # steps left before the next arrival, after the markers just written (exact: an arrival may be due
                # now, and no model token may be written at or after its step before it is delivered)
                m = e.m
                nxt = m.arrivals[m.nxt].step if m.nxt < len(m.arrivals) else m.t_max
                room = min(nxt, m.t_max) - m.tl.clock
                if (LMATH_V2 and e.spec.get("status_first") and e.gen == "think" and e.bstage is None
                        and not e.answered and e.open_at is not None):
                    at = max(e.open_at, (e.end_step or 0) + LMATH_V2_MIN_STEPS)
                    if at > m.tl.clock:
                        room = min(room, at - m.tl.clock)      # stop at the opening time, so the rule can decide
                if room <= 0:
                    e.gen, e.probe = None, False           # deliver first; the rule decides again
                    self.advance(e)
                    continue
                e.room = room
                act.append(e)
            act = [e for e in act if not e.m.done and e.gen is not None and e.room > 0]
            if not act:
                if any(not e.m.done and (e.gen is not None or e.m.awaiting_user is not None) for e in eps):
                    continue                               # some episodes were only advanced this pass
                break
            prompts, params = [], []
            for e in act:
                budget = e.room
                if COLLIDE and e.interrupt and e.gen == "reply":
                    # Look ahead only in our own unchanged reply. absorb still
                    # interleaves every environment token at its proper step.
                    budget = 31 if e.completion is None else 1
                if V2:
                    if e.bstage is not None:                 # arm B / v4.7: the stage fixes the request mode and its cap
                        e.gen = "think" if e.bstage in ("think", "fplan") else "reply"
                        bch = e.spec.get("b_chunk", B_CHUNK) if BCHUNK_REQ else B_CHUNK
                        if BCHUNK_REQ and e.bstage == "think" and "b_chunk" in e.spec:
                            FS.hit("bchunk_req", FS.ep_key(e.spec))
                            if e.spec["b_chunk"] != B_CHUNK:
                                FS.hit("bchunk_req", None, "differs_from_default")
                        cap = {"say": B_SAY, "think": bch, "fseg": FSEG_MAX, "fplan": FPLAN_TOK}.get(e.bstage)
                        cap = None if cap is None else cap - e.bwritten
                    elif e.after_rule:
                        cap = ((THINK_AFTER or A_THINK_AFTER_RULE) if V4 else A_THINK_AFTER_RULE) - e.bwritten
                    elif THINK_SEG and e.gen == "think":
                        cap = max(1, THINK_SEG - e.seg_written)
                    else:
                        cap = None
                    if cap is not None:
                        budget = max(1, min(budget, cap))
                w = self.wait_window(e) if WAIT else None
                if w is not None and e.gen == "think" and w[0] <= e.m.tl.clock < w[1]:
                    left = WAIT_THINK_CAP - self.wait_think(e, w)
                    if left <= 0 or getattr(e, "wait_capped", False):   # (C) cap reached (hard, or soft at a sentence end)
                        e.gen, e.probe = None, False
                        if e.cur is not None:
                            e.cur.think_closed = True
                        if e.m.seg == self.I.t:
                            self._write(e, self.I.end, "marker")
                        if not e.m.done:
                            self._write(e, self.wsleep(e), "marker")
                        if not e.m.done:
                            self.advance(e)
                        e._skip = True                       # no request this round
                        continue
                    budget = max(1, min(budget, left))
                if e.gen == "think" and getattr(e, "corr_defer_left", 0):
                    budget = max(1, min(budget, e.corr_defer_left))   # A2: finish the sentence, then re-prompt
                kw = think_params if e.gen == "think" else reply_params
                stop = [THINK_CLOSE] if e.gen == "think" else [IM_END]
                ptxt = self.prompt_plan(e) if e.bstage == "fplan" else self.prompt(e, e.gen)
                # context guard (27 Nov, fr_lmath: one prompt reached max_model_len and vLLM's validation error ended
                # the whole round): a request with no room left ends its episode as overlong and is never sent; the
                # others get at most the room left
                left_ctx = self._ctx_room(e, ptxt)
                if left_ctx is not None:
                    if left_ctx < CTX_MIN_OUT:
                        e.overlong, e.m.done, e.ctx_guard = True, True, self.max_model_len - CTX_MARGIN - left_ctx
                        FS.hit("context_guard", FS.ep_key(e.spec))
                        e._skip = True
                        continue
                    budget = max(1, min(budget, left_ctx))
                e.n_req += 1
                seed = (e.sample_seed * 1_000_003 + e.n_req) % (1 << 31)
                e.last_seed = seed
                params.append(SamplingParams(max_tokens=budget, stop_token_ids=stop, detokenize=False, seed=seed, **kw))
                if e.bstage == "fplan":
                    params[-1] = SamplingParams(max_tokens=budget, stop_token_ids=[IM_END], detokenize=False, seed=seed, **kw)
                prompts.append(ptxt)
                e.cue_this, e.cue_pending = e.cue_pending, False
            # episodes skipped this round (WAIT caps; the context guard) carry _skip: act must match prompts / params
            act = [e for e in act if not getattr(e, "_skip", False)]
            for e in eps:
                e._skip = False
            if not act:
                continue
            act, outs = self._generate_isolated(act, prompts, params)
            if not act:
                continue
            self.stats["rounds"] += 1
            self.stats["requests"] += len(act)
            for e, o in zip(act, outs):
                c = o.outputs[0]
                ids = list(c.token_ids)
                self.stats["gen_tokens"] += len(ids)
                # livelock guard (26 Nov, the Qwen3.8 general cell: one episode got 0 tokens per request for ~3,800
                # rounds; a bridge budget cut that leaves only a broken UTF-8 piece returns nothing, so the clock never
                # moved): NOPROG_MAX requests in a row without a token and at the same clock end the episode as stalled
                # (done = False in the dump, so the filter drops it)
                if not ids and c.finish_reason == "length" and not e.m.done and self._room(e) > 0:
                    # an empty cut (a bridged teacher whose next character needs more student tokens than the room
                    # before the next arrival): wait for the arrival instead of asking again at the same clock
                    self._write(e, self.I.sleep_k[1], "marker")
                    e.synthetic_sleep.append(len(e.m.tl.ids) - 1)   # a label the teacher never chose
                    self.stats["empty_length_waits"] = self.stats.get("empty_length_waits", 0) + 1
                if ids or e.m.tl.clock != getattr(e, "_noprog_clock", None):
                    e._noprog, e._noprog_clock = 0, e.m.tl.clock
                else:
                    e._noprog = getattr(e, "_noprog", 0) + 1
                    if e._noprog >= NOPROG_MAX:
                        import sys as _sys
                        print(f"STALL(noprog) {e.spec.get('id')} round={e.spec.get('round')} clock={e.m.tl.clock} "
                              f"gen={e.gen} bstage={e.bstage} finish={c.finish_reason}", file=_sys.stderr, flush=True)
                        e.stalled, e.m.done, e.gen = True, True, None
                        self.stats["stalled_noprog"] = self.stats.get("stalled_noprog", 0) + 1
                        continue
                mode, e.gen = e.gen, None
                n0 = sum(1 for k in e.kinds if k == "think")
                i0 = len(e.kinds)
                backlog = (e.m.tl.clock - e.pending_since) / R_TOK if e.pending_since is not None else 0.0
                if V2 and mode == "reply" and e.bstage in ("say", "final", "fseg") and e.cur is not None and e.cur.reply \
                        and not e.bwritten and ids and not self.tok.decode([ids[0]])[:1].isspace():
                    ids = self.space + ids                   # a new arm B sentence after earlier reply text
                self.absorb(e, mode, ids, c.finish_reason == "stop")
                if mode == "think":
                    e._pad()
                    new = [e.m.tl.ids[i] for i in range(i0, len(e.kinds)) if e.kinds[i] == "think"]
                    e.seg_log.append(dict(step=e.m.tl.clock, budget_words=e.cur_budget,
                                          written=sum(1 for k in e.kinds if k == "think") - n0,
                                          closed=c.finish_reason == "stop", backlog_s=backlog,
                                          **(dict(cue=getattr(e, "cue_this", False), head=self.tok.decode(new[:40]))
                                             if V2 else {})))
                if not e.m.done and e.gen is None and e.m.awaiting_user is None:
                    self.advance(e)
            if log_every and self.stats["rounds"] % log_every == 0:
                print(f"round {self.stats['rounds']}: {sum(e.m.done for e in eps)}/{len(eps)} done, {len(act)} requests, "
                      f"{self.stats['gen_tokens']} tokens, {time.time() - t0:.0f} s", flush=True)
        self.stats["wall"] += time.time() - t0
        for e in eps:
            e._pad()
        return eps
