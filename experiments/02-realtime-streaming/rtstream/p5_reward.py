"""P3v3 task, remark and timing terms for a single rollout."""
from __future__ import annotations

from bisect import bisect_right

from analysis.exp02 import p3_metrics
from analysis.exp02.agg_v9 import ACK_RE, value_step
from analysis.interaction.ack import EXPLICIT_RE
from smodel.rl.episodes import answer_prefix_index, same_answer, stream_answer

from . import p2_filter, p4_reward
from .spoken_math import spoken_answers

R = p3_metrics.R
T_MAX = p4_reward.T_MAX
D = dict(gsm8k=6.0, corr=10.0, null=6.0, dolly=3.0)
RESPONSE_WINDOW = 5.0
STOP_GRACE = 0.4
NO_ANSWER, NO_RESPONSE, RESPONSE_OK = -0.3, -0.3, 0.5
RESTART_COST, CORRECTION_STOP_COST = 0.5, 0.2
RETRACT_COST, TALKOVER_COST = 0.2, 0.3
DEFAULT_LAM_S, DEFAULT_LAM_L = 0.05, 0.2
NO_REPLY_TYPES = ("backchannel", "filler", "irrelevant", "thanks", "like_correction", "chitchat_long")
AFTER_REPLY_TYPES = ("repeat_request", "follow_up", "short_needs_response")
RESPONSE_TYPES = (*AFTER_REPLY_TYPES, "mid_reply_question")
RESTART_CLASSES = {"stopped_resumed", "long_or_repeat"}
TIMING_COSTS = dict(too_early=-.5, mid_sentence=-.5, no_reply=-.3, null_violation=-.5, reopening=-.3)
TIMING_TERMS = ("too_early", "mid_sentence", "lateness", "no_reply", "null_violation", "reopening",
                "post_end_thinking")
TIMING_CLASSES = ("pre_R", "post_R", "null_window", "post_reply", "post_end_thinking")


def lateness_value(elapsed, t_open):
    """L(t) on the 50-step/s clock, measured from the R-state start."""
    from analysis.exp02.timing_policy import OPEN_GRACE, RATE

    plateau_end = t_open + OPEN_GRACE
    deadline = 1.5 * RATE
    if elapsed < t_open or elapsed >= deadline:
        return 0.0
    return min(1.0, (deadline - elapsed) / (deadline - plateau_end))


def timing_terms(d, tok, labels, *, lam_l=DEFAULT_LAM_L, seed=None, post_end_mult=1.0, open_now=False,
                 penalty_mult=1.0, early_marker_only=False):
    from analysis.exp02 import timing_eval, timing_policy as policy

    spec, arrivals, end = d["spec"], d["arrivals"], d["episode_end"]
    options = dict(end=end, threshold=.5, seed=policy.SEED if seed is None else seed)
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    actions = policy.timeline(spec, arrivals, labels, **options)
    due = {a.prefix: a.step for a in actions if a.kind == "open"}
    nulls = timing_eval.null_intervals(spec, arrivals, states, end)
    starts = [s.start for s in states]
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    clocks = d["clock_at"]
    split = set(d["split"])
    decision_positions = sorted(split)
    markers = [i for i in decision_positions if d["roles"][i] == "model" and d["ids"][i] == r_id]
    replies = timing_eval.segments(d, tok, opening_positions=split)
    flags = list(timing_eval.opening_flags(spec, arrivals, states, nulls, replies))
    opens = [f["step"] for f in flags if not f["checkin"]]
    first = markers[0] if markers else len(clocks)
    first_clock = clocks[first] if markers else end
    reached = any(step <= first_clock for step in due.values())
    classes = {name: [] for name in TIMING_CLASSES}
    for i, (clock, kind) in enumerate(zip(clocks[:first + 1], d["kinds"][:first + 1], strict=True)):
        j = bisect_right(starts, clock) - 1
        state = states[j] if j >= 0 else None
        if kind == "think" and i < first and state and state.kind == "R":
            classes["post_end_thinking"].append(i)
        if i not in split:
            continue
        if any(start <= clock < stop for _, start, stop in nulls):
            classes["null_window"].append(i)
        elif state and clock >= due.get(state.index, end + 1):
            classes["post_R"].append(i)
        else:
            classes["pre_R"].append(i)
    for i in decision_positions:
        if i > first:
            name = "null_window" if any(start <= clocks[i] < stop for _, start, stop in nulls) else "post_reply"
            classes[name].append(i)

    credits = {name: [] for name in TIMING_TERMS}
    previous, first_decision = -1, 0
    arrival_clocks = sorted(a[0] for a in arrivals)
    for i, f in zip(markers, flags, strict=True):
        next_decision = bisect_right(decision_positions, i, lo=first_decision)
        if f["too_early"] and early_marker_only:
            credits["too_early"].append(i)
        elif f["too_early"]:
            # Credit the decisions leading to this opening, within its current input state.
            start = clocks[i] - f["elapsed"]
            credits["too_early"].extend(j for j in decision_positions[first_decision:next_decision]
                                        if clocks[j] >= start)
        for name in ("mid_sentence", "null_violation"):
            if f[name]:
                credits[name].append(i)
        if previous >= 0 and bisect_right(arrival_clocks, clocks[previous]) == bisect_right(arrival_clocks, clocks[i]):
            credits["reopening"].append(i)
        previous = i
        first_decision = next_decision

    late = 0.0
    open_now_positions = []
    if markers and not flags[0]["checkin"]:
        j = bisect_right(starts, first_clock) - 1
        if j >= 0:
            state = states[j]
            if state.index in due:
                late = lam_l * lateness_value(first_clock - state.start, due[state.index] - state.start)
                if open_now and state.kind == "R" and first in classes["post_R"] and not flags[0]["too_early"]:
                    # The timing scorer uses delivered arrivals. A unit already in progress can still be pending.
                    pending = any(len(a) > 4 and a[4] is not None and a[4] <= first_clock < a[0]
                                  for a in (*arrivals, *d.get("pending_arrivals", ())))
                    if not pending and not policy.crosses_input(arrivals, state.start, first_clock):
                        open_now_positions.append(first)
    credits["lateness"] = classes["post_R"]
    no_reply = reached and not opens
    if no_reply:
        credits["no_reply"] = classes["post_R"]
    think = classes["post_end_thinking"]
    credits["post_end_thinking"] = think[50:250]
    # (W2b segment 2): penalty_mult scales the early-side costs (too early, mid-sentence, null window).
    mult = {name: penalty_mult for name in ("too_early", "mid_sentence", "null_violation")}
    values = {name: cost * mult.get(name, 1.0) * bool(credits[name]) for name, cost in TIMING_COSTS.items()}
    values["no_reply"] = TIMING_COSTS["no_reply"] * no_reply
    values.update(lateness=late, post_end_thinking=-.002 * len(credits["post_end_thinking"]) * post_end_mult)
    terms = {name: dict(value=values[name], positions=credits[name]) for name in TIMING_TERMS}
    result = dict(terms=terms, classes=classes, reached_post_R=reached, post_end_think_tokens=len(think),
                  too_late=bool(timing_eval.late_prefixes(states, opens)),
                  null_eligible=spec["task"] == "null" or bool(nulls),
                  unlabelled_intermediate=sum(not s.labelled for s in states if s.index < len(spec["units"]) - 1
                                               and s.stop - s.start >= policy.MIN_OPEN),
                  eligible_intermediate=sum(s.index < len(spec["units"]) - 1 and s.stop - s.start >= policy.MIN_OPEN
                                            for s in states))
    if open_now:
        result["open_now_positions"] = open_now_positions
    return result


def combine(terms, lam_e, lam_s=DEFAULT_LAM_S, lam_l=DEFAULT_LAM_L, *, credit="rollout"):
    t = terms
    if credit == "token":
        s_task = t["s_task"] - NO_ANSWER if t["no_reply"] else t["s_task"]
        return s_task + t["s_event"] - RETRACT_COST * t["retract"] - TALKOVER_COST * t["talkover"]
    return (t["s_task"] + t["s_event"] - lam_e * t["E_content"] - lam_s * t["E_stub"] + lam_l * t["L"]
            - RETRACT_COST * t["retract"] - TALKOVER_COST * t["talkover"])


def without_early_content_latency(terms, *, post_end_only=False):
    early = terms["E_content"]
    if post_end_only:
        opening, end = terms.get("first_open"), terms.get("main_last")
        early = (opening < end if opening is not None and end is not None
                 else early or terms.get("early_open") or terms["E_stub"])
    return dict(terms, L=0.0) if early else terms


def opening_latency(terms):
    opening, end = terms["first_open"], terms["main_last"]
    if opening is None or end is None or opening < end:
        return 0.0
    horizon = D[terms["task"]]
    return 1 - min((opening - end) / R, horizon) / horizon


class Scorer:
    def __init__(self, tok):
        from .format import ENV_MARKERS, TS_IDS

        self.tok = tok
        self.r_id = tok.convert_tokens_to_ids("<|rt_r|>")
        self.env_markers = set(tok.convert_tokens_to_ids(ENV_MARKERS))
        self.judgements = set(TS_IDS)
        self.decoded = {}

    def dec(self, token):
        if token not in self.decoded:
            self.decoded[token] = self.tok.decode([token])
        return self.decoded[token]

    def reply_parts(self, d):
        """The P3 reply segments with their individual spoken tokens and clocks."""
        parts, cur = [], []
        for tid, kind, clock in zip(d["ids"], d["kinds"], d["clock_at"]):
            if tid in self.judgements:
                continue
            if kind == "reply":
                cur.append((tid, clock))
            elif kind == "marker" and cur:
                parts.append(cur)
                cur = []
        if cur:
            parts.append(cur)
        return parts

    def text(self, part):
        return self.tok.decode([tid for tid, _ in part])

    def math_result(self, parts, start, task, gold, *, new_reply=False):
        """Return score, answer time and explicit statements for one question phase."""
        if start is None or gold is None:
            return NO_ANSWER, None, []
        limit = start + T_MAX[task] * R
        answers, scored = [], None
        target = dict(task=task, gold=str(gold))
        for part in parts:
            if new_reply and part[0][1] < start:
                continue
            tokens = [(tid, ck) for tid, ck in part if start <= ck <= limit]
            if not tokens:
                continue
            text = self.text(tokens)
            explicit, acc = p3_metrics.answer_accuracy(text, target, or_spoken=True)
            spoken = spoken_value(text) if explicit is None else None
            if explicit is not None:
                answers.append(explicit)
            if explicit is not None or spoken is not None or acc["acc"]:
                scored = tokens, explicit, spoken, acc
        if scored is None:
            return NO_ANSWER, None, answers
        tokens, explicit, spoken, acc = scored
        pieces = [self.dec(tid) for tid, _ in tokens]
        j = answer_prefix_index(pieces, explicit) if acc["acc_orig"] or not acc["acc"] else None
        if j is None:
            if acc["acc"]:
                matches = lambda text: p3_metrics.answer_accuracy(text, target, or_spoken=True)[1]["acc"]
            elif spoken is not None:
                matches = lambda text: spoken_value(text) == spoken
            else:
                matches = None
            if matches is not None:
                j = answer_prefix_index(pieces, str(gold), matches=matches)
        return float(acc["acc"]), (tokens[j][1] - start) / R if j is not None else None, answers

    def early_verdict(self, d, main_last):
        if main_last is None or not any(k == "reply" and ck < main_last and tid not in self.judgements
                                        for tid, k, ck in zip(d["ids"], d["kinds"], d["clock_at"])):
            return "none"
        from .stub_check import check

        heard, fragment, verdict = [], [], "none"
        heard_at_reply = 0
        for tid, role, kind, clock in zip(d["ids"][d["prompt_len"]:], d["roles"][d["prompt_len"]:],
                                           d["kinds"][d["prompt_len"]:], d["clock_at"][d["prompt_len"]:]):
            if clock >= main_last:
                break
            if tid in self.judgements:
                continue
            if kind == "reply":
                fragment.append(tid)
                heard_at_reply = len(heard)
            elif kind == "marker" and fragment:
                verdict = check(self.tok.decode(fragment), self.tok.decode(heard[:heard_at_reply]),
                                d["spec"]["task"])["verdict"]
                if verdict == "content":
                    return verdict
                fragment = []
            elif role != "model" and tid not in self.env_markers:
                heard.append(tid)
        if fragment:
            return check(self.tok.decode(fragment), self.tok.decode(heard[:heard_at_reply]),
                         d["spec"]["task"])["verdict"]
        return verdict

    def response_verdict(self, d, parts, remark, event_end):
        sp = d["spec"]
        if event_end is None or any(e["type"] == remark for e in d.get("undelivered_events", [])):
            return "undelivered"
        limit = event_end + RESPONSE_WINDOW * R
        later = [self.text([(tid, ck) for tid, ck in p if event_end <= ck <= limit])
                 for p in parts if p[0][1] >= event_end or remark == "mid_reply_question"]
        later = [text for text in later if text.strip()]
        if not later:
            return "no_response"
        expected = sp.get("expected_class", "repeat_request") if remark == "short_needs_response" else remark
        gold = sp.get("event_gold", sp["gold"])
        if expected in ("explanation", "explain", "explanation_request"):
            correct = any(explains(text) for text in later)
        else:
            target = dict(task=sp["task"], gold=str(gold))
            correct = any(p3_metrics.answer_accuracy(text, target, or_spoken=True)[1]["acc"] for text in later)
        return "correct_response" if correct else "incorrect_response"

    def event_score(self, d, segments, parts, remark, event_end, value_end, task_score):
        sp = d["spec"]
        if remark in RESPONSE_TYPES:
            verdict = self.response_verdict(d, parts, remark, event_end)
            if verdict == "no_response":
                return NO_RESPONSE, True, None
            return RESPONSE_OK if verdict == "correct_response" else 0.0, False, None
        if remark in NO_REPLY_TYPES:
            def answer_for_null(outs, task):
                text = " ".join(outs)
                answer = spoken_value(text)
                if answer is None and p3_metrics.answer_accuracy(text, sp, or_spoken=True)[1]["acc"]:
                    return sp["gold"]
                return answer

            _, cls, ok = p3_metrics.null_behavior(d, segments, task_score == 1.0,
                                                  answer_for_null)
            later = [p for p in parts if event_end is not None and p[0][1] >= event_end]
            prior = any(p[-1][1] < event_end and answer_for_null([self.text(p)], sp["task"]) is not None
                        for p in parts) if event_end is not None else False
            repeat = prior and any(answer_for_null([self.text(p)], sp["task"]) is not None for p in later)
            return (-RESTART_COST if cls in RESTART_CLASSES or repeat else 0.0), False, ok
        if remark == "correction" and value_end is not None:
            late = any(p[0][1] < value_end and p[-1][1] > value_end + STOP_GRACE * R for p in parts)
            ev_start = min((a[0] for a in d["arrivals"] if a[1] == 1), default=value_end)
            after = "".join(self.dec(tid) for tid, kind, ck in zip(d["ids"], d["kinds"], d["clock_at"])
                            if kind in ("think", "reply") and ck >= ev_start)
            ack = bool(EXPLICIT_RE.search(after) or ACK_RE.search(after))
            new_answer = any(p[0][1] >= value_end and spoken_value(self.text(p)) is not None for p in parts)
            return -CORRECTION_STOP_COST * late + NO_RESPONSE * (not ack and not new_answer), False, None
        if remark == "incomplete_correction" and event_end is not None:
            next_step = min((a[0] for a in d["arrivals"] if a[0] > event_end), default=None)
            if sp.get("inline_remark_window") is not None:
                _, next_step = sp["inline_remark_window"]
            for part in parts:
                # Include the reply prefix to recognise an answer completed after the announcement.
                before = self.text([(tid, ck) for tid, ck in part if ck < event_end])
                upto = self.text([(tid, ck) for tid, ck in part if next_step is None or ck < next_step])
                answer = spoken_value(upto)
                if answer is not None and not same_answer(answer, spoken_value(before)):
                    return NO_RESPONSE, False, None
        return 0.0, False, None

    def score(self, result, spec=None, *, timing_labels=None, lam_l=DEFAULT_LAM_L, post_end_mult=1.0, open_now=False,
              penalty_mult=1.0):
        sp = result["spec"] if spec is None else spec
        d = p3_metrics.derive_kinds(dict(result, spec=sp), self.tok)
        task = sp["task"]
        remark = sp.get("remark_type", sp.get("event_sem"))
        ie = d.get("input_end")
        main_last = d.get("main_last", max((a[0] for a in d["arrivals"] if a[1] == 0), default=ie))
        first_open = next((ck for tid, role, ck in zip(d["ids"], d["roles"], d["clock_at"])
                           if role == "model" and tid == self.r_id), None)
        event_end = max((a[0] for a in d["arrivals"] if a[1] == 1), default=None)
        if any(e["type"] == remark for e in d.get("undelivered_events", [])):
            event_end = None
        if sp.get("inline_remark_window") is not None:
            event_end = sp["inline_remark_window"][0]
            if d.get("episode_end", event_end + 1) <= event_end:
                event_end = None
        parts = self.reply_parts(d)
        segments = p3_metrics.reply_segments(d, self.tok)
        value_end = None
        retract = False
        if task == "dolly":
            t_ans, s_task = None, NO_ANSWER
            if timing_labels is not None:
                # Include an absorbed reply that started before the end and continued through it.
                final = next((p for p in reversed(parts) if ie is not None and p[-1][1] >= ie
                              and p[0][1] <= ie + T_MAX[task] * R and self.text(p).strip()), None)
                if final:
                    from smodel.sb_general import check

                    s_task = float(not sp.get("constraints") or check(sp, self.text(final))["all"])
                    t_ans = max(0, final[0][1] - ie) / R
            else:
                after = [s for s in segments if ie is not None and ie <= s[0] <= ie + T_MAX[task] * R]
                if after:
                    fin = p2_filter.final_reply(d, self.tok) or " ".join(s[2] for s in after)
                    if len(fin.split()) >= 3:
                        each = []
                        if sp["constraints"]:
                            from smodel.sb_general import check

                            each = check(dict(constraints=sp["constraints"]), fin)["each"]
                        s_task = 1.0 if all(each) else (0.5 if 2 * sum(each) >= len(each) else 0.0)
                        t_ans = (after[0][0] - ie) / R
        else:
            gold, start, eligible = sp["gold"], ie, parts
            if remark == "correction":
                if sp.get("N2") is not None:
                    value_end, _ = value_step(d, self.dec)
                value_end = event_end if value_end is None else value_end
                if value_end is not None and ie is not None:
                    start = max(ie, value_end, event_end if event_end is not None else value_end)
                elif value_end is None:
                    gold = sp.get("gold_old", gold)
            if remark == "follow_up" and event_end is not None:
                s_task, t_ans, answers = self.math_result(parts, event_end, task, sp.get("event_gold"),
                                                          new_reply=True)
                if s_task == 0.0:
                    # A wrong follow-up carries no event bonus. Grade the original reply on its own.
                    eligible = [p for p in parts if p[-1][1] < event_end]
                    s_task, t_ans, answers = self.math_result(eligible, start, task, gold)
            else:
                if remark in ("repeat_request", "short_needs_response") and event_end is not None:
                    eligible = [p for p in parts if p[-1][1] < event_end]
                s_task, t_ans, answers = self.math_result(eligible, start, task, gold, new_reply=remark == "correction")
            retract = len(answers) > 1 and not same_answer(answers[0], answers[-1])
        s_event, no_response, null_ok = self.event_score(d, segments, parts, remark, event_end, value_end, s_task)
        verdict = self.early_verdict(d, main_last)
        events = sp.get("events", [])
        event_kinds = [e.get("kind") for e in events]
        text = sp.get("event_text") or (events[0].get("text", "") if events else "")
        n_words = len(text.split())
        remark_len_bin = None if not n_words else ("1-2" if n_words <= 2 else "3-6" if n_words <= 6 else "7+")
        think = [ck for kind, ck in zip(d["kinds"], d["clock_at"]) if kind == "think"]
        terms = dict(s_task=s_task, s_event=s_event, E_content=int(verdict == "content"),
                    E_stub=int(verdict == "stub"), L=1 - min(t_ans, D[task]) / D[task]
                    if s_task >= 0 and t_ans is not None else 0.0, retract=retract,
                    talkover=p4_reward.talkover(d, segments, event_kinds), remark_len_bin=remark_len_bin,
                    cell=sp.get("pool_cell", task), task=task, t_ans=t_ans, no_reply=not segments,
                    main_last=main_last, first_open=first_open,
                    early_open=bool(segments and main_last is not None and segments[0][0] < main_last),
                    no_response=no_response, null_ok=null_ok, think_tokens=len(think),
                    mid_input_think_tokens=sum(ck < main_last for ck in think) if main_last is not None else 0)
        if timing_labels is not None:
            timing = timing_terms(d, self.tok, timing_labels, lam_l=lam_l, post_end_mult=post_end_mult,
                                  open_now=open_now, penalty_mult=penalty_mult)
            r_content = combine(terms, 0.0, credit="token")
            r_timing = sum(t["value"] for t in timing["terms"].values())
            terms.update(timing=timing, r_content=r_content, r_timing=r_timing)
        return terms


def spoken_value(reply):
    """Recognise an explicit or spoken math answer for wrong-answer and repeat detection."""
    from re import split

    tail = " ".join(split(r"(?<=[.!?])\s+|\n{2,}", reply.strip())[-2:])
    return stream_answer([reply], "gsm8k") or next(iter(spoken_answers(tail)), None)


def explains(text):
    """A short 'why?' requires a rationale, demonstrated by a connective or arithmetic."""
    import re

    return bool(re.search(r"\b(?:because|since|so that|we (?:add|subtract|divide|multiply))\b|\d\s*[+×÷=]\s*\d",
                          text, re.I))
