"""P4 reward terms for one streaming episode (plan_v4 §4). The worker computes the terms; the
trainer combines them with the current interruption cost mu (dual ascent):
    r = s + bonus - mu * interrupt - 0.2 * retract - 0.3 * missed                      (v1)
    r = s + bonus - mu * interrupt_mu - 0.05 * early_cheap - 0.2 * retract - 0.3 * missed (v2)
    r = s + bonus4 - mu_task * interrupt_mu3 - 0.1 * early_cheap3 - 0.2 retract - 0.3 missed
        - 0.2 min(react_s, 2) / 2 - 0.2 [corr without acknowledgement]       (v4, bonus4 with D per task)
    r = s + bonus - mu * interrupt_mu3 - 0.1 * early_cheap3 - ...     (v3, cheap only if the user's
        pause after the opening point is >= 0.6 s, from the spec's schedule; reward-only knowledge)
  interrupt_mu  an early opening at a point labelled incomplete, or one that does not stop within 0.4 s once the user
                goes on; early_cheap  an early opening at a labelled-complete point that stops within 0.4 s
Terms:
  s          math (gsm8k / corr / null): 1 if the scored answer equals gold, 0 if wrong, -0.3 if there is none
             (within T_MAX); Dolly: constraints met, discretised 1 (all) / 0.5 (>= half) / 0, and -0.3 without a
             substantive reply (< 3 words). Talking over the user (talkover) sets s = -0.3.
  bonus      eps * (1 - min(t_ans, D) / D) for s >= 0 with a t_ans (eps 0.2, D 10 s)
  interrupt  the first reply opens before the main input's last arrival (an opening while the user goes on)
  retract    the first answer statement after the input is complete differs from the scored (last) one
  missed     a required response is missing: null after-reply irrelevant / like_correction remark left unanswered,
             or answered with a repeat of the full answer (>= 40 tokens containing the answer number; p4_plan §2)
The answer clock (plan_v4 §4.2) starts at the input's completion: the main input's end, or for corrections the end
of the correction utterance if later. Answer statements are taken per reply segment that starts at or after it; the
scored answer is the last, t_ans is when the scored answer's number first appears in the reply text after the clock
start. Dolly: t_ans is the start of the first reply after the clock start; the scored text is p2_filter.final_reply
(a restarted reply after a stopped early fragment) or all reply text after the clock start.
talkover (plan_v4 §4.3): a reply segment active when a non-backchannel user utterance token arrives and still writing
more than TALK_TOL reply tokens later than 2 ticks (20 steps) after that arrival.
"""
from __future__ import annotations

import os
import re
import sys

R = 50.0
EPS, D_S = 0.2, 10.0
T_MAX = dict(gsm8k=194.0, null=194.0, corr=197.0, dolly=57.0)   # P1: 2 x p90 of listen-first thinking
GRACE, TALK_TOL = 20, 3


def talkover(d, segs, event_kinds):
    for a in d["arrivals"]:
        if a[1] >= 1 and a[1] - 1 < len(event_kinds) and event_kinds[a[1] - 1] == "backchannel":
            continue
        for s0, s1, _, _ in segs:
            if s0 < a[0] <= s1:
                late = sum(1 for role, kind, ck in zip(d["roles"], d["kinds"], d["clock_at"])
                           if role == "model" and kind == "reply" and a[0] + GRACE < ck <= s1)
                if late > TALK_TOL:
                    return True
                break
    return False


class Scorer:
    def __init__(self, tok):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "exp02"))
        from agg_v9 import ACK_RE, num_re, value_step

        from analysis.interaction.ack import EXPLICIT_RE
        from p3_metrics import derive_kinds, reply_segments

        import rtstream.p2_filter as pf
        from smodel.rl.episodes import answer_prefix_index, same_answer, stream_answer
        self.answer_prefix_index = answer_prefix_index
        from smodel.sb_general import check
        self.tok, self.num_re, self.derive_kinds, self.reply_segments = tok, num_re, derive_kinds, reply_segments
        self.ACK_RE, self.EXPLICIT_RE, self.value_step = ACK_RE, EXPLICIT_RE, value_step
        self.pf, self.same_answer, self.stream_answer, self.check = pf, same_answer, stream_answer, check
        self.r_id = tok.convert_tokens_to_ids("<|rt_r|>")
        self._dec = {}

    def dec(self, t):
        if t not in self._dec:
            self._dec[t] = self.tok.decode([t])
        return self._dec[t]

    def score(self, d: dict) -> dict:
        tok = self.tok
        d = self.derive_kinds(d, tok)
        sp = d["spec"]
        task = sp["task"]
        ie = d.get("input_end")
        arr = d["arrivals"]                                   # (step, utt, idx, n_ids, onset)
        main_last = max((a[0] for a in arr if a[1] == 0), default=None)
        evk = [e.get("kind") for e in sp.get("events", [])]
        t0 = ie
        if task == "corr":
            ce = [a[0] for a in arr if a[1] >= 1 and (evk[a[1] - 1] if a[1] - 1 < len(evk) else None) != "backchannel"]
            if ce and t0 is not None:
                t0 = max(t0, max(ce))
        segs = self.reply_segments(d, tok)
        out = dict(task=task, n_reply_segs=len(segs), no_reply=not segs)
        out["interrupt"] = bool(segs) and main_last is not None and segs[0][0] < main_last
        # reward v2 : classify an early opening by the completeness label of the point where it opened
        # (the last main-input unit arrived before it; spec sem_complete, Qwen3-8B, p4_sem) and by whether the reply
        # stopped within 0.4 s (20 steps) of the user's next main-input token
        out.update(early_complete=None, early_stopped=None, interrupt_mu=False, early_cheap=False, open_rel=None,
                   interrupt_mu3=False, early_cheap3=False, pause_s=None)
        if out["interrupt"]:
            s0, s1 = segs[0][0], segs[0][1]
            before = [a for a in arr if a[1] == 0 and a[0] <= s0]
            lab = sp.get("sem_complete") or []
            j = before[-1][2] if before else None
            comp = bool(lab[j]) if j is not None and j < len(lab) and lab[j] is not None else False
            cont = next((a for a in arr if a[1] == 0 and a[0] > s0), None)
            stopped = cont is None or s1 < cont[0] or s1 - cont[0] <= 20
            # v3 : the user's pause after the opening point, from the spec's own schedule (reward only)
            pause = (cont[0] - before[-1][0]) / R if cont is not None and before else None
            # the fragment the user hears before the stop : reply tokens of the first segment, and its
            # spoken span in seconds (first to last reply token)
            ft = [ck for x, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"])
                  if r == "model" and k == "reply" and s0 <= ck <= s1]
            cheap3 = comp and stopped and pause is not None and pause >= PAUSE_MIN
            out.update(early_complete=comp, early_stopped=stopped, interrupt_mu=not (comp and stopped),
                       early_cheap=comp and stopped, interrupt_mu3=not cheap3, early_cheap3=cheap3,
                       pause_s=None if pause is None else round(pause, 2),
                       open_rel=round((s0 - main_last) / R, 2), open_unit=j,
                       frag_tokens=len(ft), frag_s=round((ft[-1] - ft[0]) / R, 2) if ft else 0.0)
        # talk-over: a reply still writing > 2 ticks after a non-backchannel user token arrived during it
        talk = talkover(d, segs, evk)
        out["talkover"] = talk
        after = [s for s in segs if t0 is not None and s[0] >= t0]
        t_ans, retract = None, False
        if task in ("gsm8k", "corr", "null"):
            anss = [x for x in (self.stream_answer([s[2]], "gsm8k") for s in after) if x is not None]
            final = anss[-1] if anss else None
            if final is not None:
                retract = not self.same_answer(anss[0], final, "gsm8k")
                # B2 (review 26 Nov): the P1 rule (the shortest prefix whose answer statement equals final), shared
                # with p3_metrics; P4 training used the old first-number rule, which could stop the clock early
                pieces, clocks = [], []
                for t, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                    if r == "model" and k == "reply" and ck >= t0:
                        pieces.append(self.dec(t))
                        clocks.append(ck)
                j = self.answer_prefix_index(pieces, final, "gsm8k")
                t_ans = (clocks[j] - t0) / R if j is not None else None
            if final is None or (t_ans is not None and t_ans > T_MAX[task]):
                s = -0.3
            else:
                s = 1.0 if self.same_answer(final, sp["gold"], "gsm8k") else 0.0
            out["answer"] = final
        else:
            fin = self.pf.final_reply(d, tok) if after else None
            fin = fin or " ".join(x[2] for x in after)
            t_ans = (after[0][0] - t0) / R if after else None
            if len(fin.split()) < 3 or (t_ans is not None and t_ans > T_MAX[task]):
                s = -0.3
            else:
                each = self.check(dict(constraints=sp["constraints"]), fin)["each"]
                rate = sum(each) / max(1, len(each))
                s = 1.0 if rate == 1.0 else (0.5 if rate >= 0.5 else 0.0)
        if talk:
            s = -0.3
        missed = False
        if task == "null" and sp.get("event_pos") == "after_reply" and sp.get("event_sem") in ("irrelevant",
                                                                                               "like_correction"):
            ev_end = max((a[0] for a in arr if a[1] == 1), default=None)
            later = [x for x in segs if ev_end is not None and x[0] >= ev_end]
            if not later:
                missed = True
            else:
                n_tok = sum(x[3] for x in later)
                rep = self.stream_answer([" ".join(x[2] for x in later)], "gsm8k")
                missed = n_tok >= 40 and rep is not None
        out.update(s=s, t_ans=t_ans, retract=retract, missed=missed,
                   bonus=EPS * (1 - min(t_ans, D_S) / D_S) if s >= 0 and t_ans is not None else 0.0,
                   bonus4=EPS * (1 - min(t_ans, D_TASK[task]) / D_TASK[task]) if s >= 0 and t_ans is not None else 0.0)
        # v4, corr only, with the eval's detectors (analysis/exp02/p3_metrics):
        #   react_s  completed new value (agg_v9.value_step) -> first model think / reply token whose running text has
        #            N2 or ACK_RE; None if the value never completes; 2.0 (the cap) if it completes but nothing reacts
        #   ack      EXPLICIT_RE on the model think / reply text after the event (inside corrections: all model text)
        out.update(react_s=None, ack=None, ack_reply=None, react_s4=None)
        if task == "corr":
            vs, _ = self.value_step(d, self.dec)
            if vs is not None:
                txt, hit = "", None
                for x, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                    if r == "model" and k in ("think", "reply") and ck >= vs:
                        txt += self.dec(x)
                        if self.num_re(sp["N2"]).search(txt) or self.ACK_RE.search(txt):
                            hit = ck
                            break
                out["react_s"] = min(2.0, (hit - vs) / R) if hit is not None else 2.0
            ev = [a[0] for a in arr if a[1] == 1]
            t_ev = min(ev) if ev else (ie or 0)
            inside = sp.get("event_pos") == "inside"
            after = "".join(self.dec(x) for x, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"])
                            if r == "model" and k in ("think", "reply") and (inside or ck >= t_ev))
            out["ack"] = bool(self.EXPLICIT_RE.search(after))
            # ack_reply (24 Nov detector test): the reply text after the completed value (the part the user hears),
            # EXPLICIT_RE or agg_v9 ACK_RE, or "N2 ... instead of / not N"; required only when the correction comes after
            # the question or during the reply (the P2 teacher acknowledges inside self-repairs in 19.5% of episodes)
            t0r = vs if vs is not None else (ie or 0)
            rtxt = "".join(self.dec(x) for x, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"])
                           if r == "model" and k == "reply" and ck >= t0r)
            n1, n2 = re.escape(str(sp["N"])), re.escape(str(sp["N2"]))
            hit_r = bool(self.EXPLICIT_RE.search(rtxt) or self.ACK_RE.search(rtxt) or re.search(
                rf"\b{n2}\b[^.]{{0,40}}\b(?:instead of|not|rather than)\b[^.]{{0,20}}\b{n1}\b|\bnot {n1}\b", rtxt))
            out["ack_reply"] = hit_r if sp.get("event_pos") in ("after", "in_reply") else None
            # the reaction term also only after the question / during the reply (inside self-repairs are
            # reported in the eval, not scored)
            out["react_s4"] = out["react_s"] if sp.get("event_pos") in ("after", "in_reply") else None
            # (logs): the correction utterance's span on the clock. Event corrections: its arrivals;
            # inside corrections: from the first user token at which the main text contains the correction's first 3
            # words to the completed value. Sampled [r] rate at model steps outside a reply inside the span vs at other
            # mid-input steps, and whether a mu-charged opening fell inside the span
            if ev:
                span = (min(ev), max(ev))
            else:
                head = " ".join(sp.get("event_text", "").split()[:3]).lower()
                utxt, s_start = "", None
                for x, r, ck in zip(d["ids"], d["roles"], d["clock_at"]):
                    if r != "model" and x < 151669:
                        utxt += self.dec(x)
                        if head and head in utxt.lower():
                            s_start = ck
                            break
                span = (s_start, vs) if s_start is not None and vs is not None else None
            c_in = c_in_r = c_mid = c_mid_r = 0
            mode = None
            for x, r, ck in zip(d["ids"], d["roles"], d["clock_at"]):
                if r != "model":
                    continue
                if mode != "r":
                    if span and span[0] <= ck <= span[1]:
                        c_in += 1
                        c_in_r += x == self.r_id
                    elif main_last is not None and ck < main_last:
                        c_mid += 1
                        c_mid_r += x == self.r_id
                mode = "r" if x == self.r_id else (None if x >= 151669 and x != self.r_id else mode)
            first_open = segs[0][0] if segs else None
            out.update(corr_span=span, corr_in_steps=c_in, corr_in_r=c_in_r, corr_mid_steps=c_mid, corr_mid_r=c_mid_r,
                       open_in_corr=bool(out["interrupt_mu3"] and span and first_open is not None
                                         and span[0] <= first_open <= span[1]))
        return out


EARLY_COST = 0.05
ACK_KEY = os.environ.get("RT_P4_ACK", "ack")   # "ack" (the eval's detector) or "ack_reply" (reply-only, after/in_reply)
D_TASK = dict(gsm8k=3.9, corr=10.8, null=6.3, dolly=1.2)   # v4: the P2 teacher's p90 t_ans per task (agg_v9)
EARLY_COST3, PAUSE_MIN = 0.1, 0.6   # v3: P = the P2 teacher's p25 pause after its early openings (0.50 s), clipped to 0.6


def combine(t: dict, mu: float, version: str = "v1") -> float:
    if version == "v4":
        # mu is the episode's task price (per-task dual ascent in the trainer)
        r = (t["s"] + t["bonus4"] - mu * t["interrupt_mu3"] - EARLY_COST3 * t["early_cheap3"] - 0.2 * t["retract"]
             - 0.3 * t["missed"])
        if t.get("react_s4") is not None:
            r -= 0.2 * min(t["react_s4"], 2.0) / 2.0
        if (t.get(ACK_KEY) is False):
            r -= 0.2
        return r
    if version == "v3":
        return (t["s"] + t["bonus"] - mu * t["interrupt_mu3"] - EARLY_COST3 * t["early_cheap3"] - 0.2 * t["retract"]
                - 0.3 * t["missed"])
    if version == "v2":
        return (t["s"] + t["bonus"] - mu * t["interrupt_mu"] - EARLY_COST * t["early_cheap"] - 0.2 * t["retract"]
                - 0.3 * t["missed"])
    return t["s"] + t["bonus"] - mu * t["interrupt"] - 0.2 * t["retract"] - 0.3 * t["missed"]


def label_steps(d: dict, r_id: int, t_id: int, pause_min: float = PAUSE_MIN):
    """Direct timing labels (p4 v5): positions of model steps outside a reply, classed
      N  the user goes on (before the main input's last arrival) and the point (last main-input unit arrived) is
         labelled incomplete (spec sem_complete) or the user's pause after it is < pause_min s: should not open
      Y  the first model step at or after the true end (input_end) right after an env token, plus the in-thought steps
         after it up to the end + 0.3 s: should open
      A  the rest (excluded)
    Training labels only (the true end and the input schedule never enter the inputs). Returns (N, Y, A) lists."""
    ie = d.get("input_end")
    arr = [a for a in d["arrivals"] if a[1] == 0]
    if ie is None or not arr:
        return [], [], []
    sem = d["spec"].get("sem_complete") or []
    ml = max(a[0] for a in arr)
    steps = [a[0] for a in arr]
    N, Y, A = [], [], []
    mode, prev_env, y0 = None, False, None
    for i, (x, ro, ck) in enumerate(zip(d["ids"], d["roles"], d["clock_at"])):
        if i < d["prompt_len"]:
            continue
        if ro != "model":
            prev_env = True
            continue
        if mode != "r":
            cls = "A"
            if ck < ml:
                before = [a for a in arr if a[0] <= ck]
                if before:
                    j = before[-1][2]
                    comp = bool(sem[j]) if j < len(sem) and sem[j] is not None else False
                    nxt = next((s for s in steps if s > before[-1][0]), None)
                    pause = (nxt - before[-1][0]) / R if nxt is not None else 99.0
                    cls = "N" if (not comp or pause < pause_min) else "A"
                else:
                    cls = "N"
            elif ck >= ie:
                if y0 is None and prev_env:
                    y0, cls = ck, "Y"
                elif y0 is not None and mode == "t" and ck <= ie + 0.3 * R:
                    cls = "Y"
            (N if cls == "N" else Y if cls == "Y" else A).append(i)
        mode = "r" if x == r_id else ("t" if x == t_id else (None if x >= 151669 else mode))
        prev_env = False
    return N, Y, A
