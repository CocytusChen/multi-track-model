"""Exp 02 P2 data audit (plan 3.4; 0 violations before training) and pilot statistics.

Hard checks (counted as violations):
  timing      model tokens one step each, env tokens none (Timeline.check_timing)
  causality   every input delivered at or after its arrival step, and no model token written at or after an arrival
              step before that arrival is in the sequence
  stable_tok  per utterance, the user tokens in the sequence equal the one-shot tokenization of the delivered units'
              text, and the arrivals' ids concatenate to it (closed loop: every injected user turn checked on its own)
  rule        mode markers are a deterministic function of the logged observable state (teacher decisions; the
              probe outcome, i.e. whether the teacher had something to think, is a content decision and is part
              of the key); infinite [sleep] only where k_c is never, before any input, or after an answer
Statistics:
  data hazard per tick: P(open | silence s, class, punctuation case, rate tier) at timer decisions, vs the rule's k_c;
  h_c recomputed on the rendered inputs (end vs within points) and the k_c it gives
  stale share (model tokens after a correction's delivery and before the first explicit acknowledgement; loss-masked
  in SFT), acknowledgement rate and latency (Exp 01's detector v2: analysis/interaction/ack.py EXPLICIT_RE /
  IMPLICIT_RE; "value-bound": the line names the new value), null share, the five correction stages, interruption
  samples (a reply started before the main input ended), barge-in tokens, thinking tokens per sample, accuracy vs gold
Usage (vLLM venv: lm-eval for the general checks): PYTHONPATH=. python -m rtstream.p2_audit DIR [DIR ...]
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
import os
import re
import statistics
import sys

from .format import MODEL, STEPS_PER_TICK, Timeline

S = rtpaths.root()
TOKDIR = os.environ.get("RT_MODEL", f"{S}/runs/rt_base_markers")
T_ID, R_ID, END_ID, SLEEP_ID = 151669, 151670, 151681, 151671
IN_LO, IN_HI = 151682, 151691          # <in Δ> markers
NOW_LO, NOW_HI = 151701, 151710        # <now s> markers
SLEEP_K_LO, SLEEP_K_HI = 151672, 151680
SLEEP_TICKS = dict(zip(range(151672, 151681), (1, 2, 3, 5, 8, 12, 16, 25, 40)))
META = re.compile(r"cut off|incomplete|ask (?:the user )?for (?:clarification|more)|clarif|provide (?:more|the full|the complete)|"
                  r"more (?:details|information|context)", re.I)


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * (len(v) - 1)))] if v else None


def segments(d):
    """[(mode, start_step, end_step_or_None)] from the model markers ([t]/[r] start; [/], a sleep or another mode marker
    ends the previous segment)."""
    out, cur = [], None
    for t, r, c in zip(d["ids"], d["roles"], d["clock_at"]):
        if r != MODEL or t < T_ID:
            continue
        if cur is not None:
            out.append((cur[0], cur[1], c))
            cur = None
        if t in (T_ID, R_ID):
            cur = (t, c)
    if cur is not None:
        out.append((cur[0], cur[1], None))
    return out


def position(d, deliv):
    """Plan 3.2 position of an event delivered at step `deliv` (1 inside the input ... 5 after the reply)."""
    ie = d["input_end"]
    if ie is None or deliv < ie:
        return 1
    segs = segments(d)
    active = next((m for m, a, b in segs if a < deliv and (b is None or b >= deliv)), None)
    if active == R_ID:
        return 4
    if any(m == R_ID and a >= ie and b is not None and b <= deliv for m, a, b in segs):
        return 5
    return 2 if active == T_ID else 3


def corr_stage(d):
    """(stage, step of the correction's first word) of a correction episode: 1 inside the input (the correction's
    words are units of the main input and get delivered), else position() where the model is when the correction's
    first word arrives (2 thinking, 3 waiting, 4 in the reply, 5 after it). The same definition as the audit below."""
    sp = d["spec"]
    if sp.get("event_pos") == "inside":
        acc_chars, start, deliv = 0, None, None
        end_char = sp["event_char"] + len(sp["event_text"])
        for j, (_, txt, fil) in enumerate(sp["units"]):
            if not fil:
                acc_chars += len(txt)
            if start is None and acc_chars > sp["event_char"]:
                start = d["arrivals"][j][0]
            if acc_chars >= end_char:
                st = d["arrivals"][j][0]
                deliv = next((dd for (ar, dd, _) in d["events"] if ar <= st <= dd), None)
                break
        return (1 if deliv is not None else None), start
    ev = sorted(a[0] for a in d["arrivals"] if a[1] == 1)
    if not ev:
        return None, None
    first = next((dd for (ar, dd, _) in d["events"] if ar <= ev[0] <= dd), None)
    return (position(d, first) if first is not None else None), ev[0]


def main():
    from transformers import AutoTokenizer

    from analysis.interaction.ack import EXPLICIT_RE, IMPLICIT_RE
    from smodel.rl.episodes import same_answer, stream_answer
    from smodel.sb_general import check

    from .p2_filter import accept
    from .teacher_rules import garble1
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
    except ImportError:
        pass
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    rows = []
    for d0 in sys.argv[1:]:
        rows += [json.loads(l) for l in open(os.path.join(d0, "episodes.jsonl"))]
    viol = collections.Counter()
    rule = collections.defaultdict(collections.Counter)
    hazard = collections.defaultdict(lambda: [0, 0])          # (cls, case, tier, s) -> [opened, decisions]
    stats = collections.defaultdict(list)
    stages = collections.Counter()
    nullpos = collections.Counter()
    ack_lat, stale = [], []
    adopt_by_stage = collections.defaultdict(list)
    by_tier = collections.defaultdict(lambda: collections.defaultdict(list))
    ack_by_case = collections.defaultdict(list)
    acc = collections.defaultdict(list)
    think = collections.defaultdict(list)
    ends = collections.Counter()
    within = collections.defaultdict(list)
    for d in rows:
        sp = d["spec"]
        ask_only = garble1(sp)
        tl = Timeline(ids=d["ids"], roles=d["roles"], clock_at=d["clock_at"], events=[tuple(x) for x in d["events"]],
                      clock=d["clock"], prompt_len=d["prompt_len"])
        try:
            tl.check_timing()
        except AssertionError:
            viol["timing"] += 1
        try:
            tl.check_causality()
            for st, utt, idx, n, on in d["arrivals"]:
                if not n:
                    continue
                dl = next((dd for (ar, dd, _) in tl.events if ar <= st <= dd), None)
                if dl is None:
                    continue
                if any(r == MODEL and st <= c < dl for c, r in zip(tl.clock_at, tl.roles)):
                    raise AssertionError
        except AssertionError:
            viol["causality"] += 1
        # stable tokenization: user tokens of the main input == one-shot tokens of its delivered text
        user = [t for t, r, k in zip(d["ids"][d["prompt_len"]:], d["roles"][d["prompt_len"]:], d["kinds"][d["prompt_len"]:])
                if r != MODEL and t < T_ID]
        n_main = sum(n for st, utt, idx, n, on in d["arrivals"] if utt == 0)
        units_text = "".join(t for _, t, _ in sp["units"])
        if sp.get("closed_loop") and d.get("turns"):
            # P2v2 closed loop (26 Nov): the sequence also holds the injected user turns, each tokenized on its own
            # (as live inference does); per utterance, its tokens (arrivals in delivery order) == the one-shot tokens
            # of its units' text (main: spec units; turn k: the k-th logged turn with units)
            if d["done"] and not d["overlong"]:
                by, p_ = collections.defaultdict(list), 0
                for st, utt, idx, n, on in sorted(d["arrivals"], key=lambda a: (a[0], a[1], a[2])):
                    by[utt] += user[p_:p_ + n]
                    p_ += n
                texts = {0: units_text}
                for k_, r_ in enumerate([r_ for r_ in d["turns"] if r_.get("units")], 1):
                    texts[k_] = "".join(x for _, x in r_["units"])
                if p_ != len(user) or any(by[u] != tok.encode(texts.get(u, ""), add_special_tokens=False) for u in by):
                    viol["stable_tok"] += 1
        elif d["done"] and not d["overlong"] and all(st <= d["clock"] for st, utt, *_ in d["arrivals"] if utt == 0):
            ref = tok.encode(units_text, add_special_tokens=False)
            main_ids = [t for t in user][:len(ref)]
            if not sp["events"] and user != ref:
                viol["stable_tok"] += 1
            elif sp["events"] and n_main != len(ref):
                viol["stable_tok"] += 1
        # every cut of a model segment (content followed by environment tokens without a closing marker) must be an
        # input event (decision 1(a)): the environment run starts with <in Δ>
        ids_, roles_, kinds_ = d["ids"], d["roles"], d["kinds"]
        for i in range(d["prompt_len"], len(ids_) - 1):
            if roles_[i] == MODEL and kinds_[i] in ("think", "reply") and roles_[i + 1] != MODEL:
                if not (IN_LO <= ids_[i + 1] <= IN_HI) and not (d.get("arm") and NOW_LO <= ids_[i + 1] <= NOW_HI):
                    viol["cut_without_input"] += 1      # v2: a <now> check point inside a thought is not a cut
        if d.get("raw_need") is not None:
            # (re-layout fix): no thinking or reply token is placed before input it had seen in the raw
            # stream (p2_clean records, per written token, how many user tokens preceded it in the raw episode)
            cum, n_u = [], 0
            for i in range(len(ids_)):
                if i >= d["prompt_len"] and roles_[i] != MODEL and ids_[i] < T_ID:
                    n_u += 1
                cum.append(n_u)
            viol["before_raw_input"] += sum(1 for i, nd in d["raw_need"] if i > 0 and cum[i - 1] < nd)
        if d.get("v4"):
            # v4: the opening time is leaked by design (not a violation); record each opening's offset from the true
            # end (s) and the early openings
            for c, end, where, early in d.get("opens", []):
                if early:
                    stats["v4_early_open"].append(1)
                elif end is not None:
                    stats["v4_open_offset"].append((c - end) / 50)
            stats["v4_early_episode"].append(d.get("early_at") is not None)
            # the first reply token after the true end (what the listener hears), next to the opening
            ie_ = d.get("input_end")
            fr_ = next((c for k_, c in zip(d["kinds"], d["clock_at"]) if k_ == "reply" and ie_ is not None and c >= ie_),
                       None)
            if fr_ is not None:
                stats["v4_first_reply"].append((fr_ - ie_) / 50)
        if d.get("v3") and not any(k == "reply" for k in d["kinds"]):
            viol["no_reply"] += 1          # v3: an episode must answer (pasted inputs never opened before the fix)
        if d.get("arm"):
            # v2 item 2: timers of at most 5 ticks
            if any(r == MODEL and SLEEP_K_LO <= t <= SLEEP_K_HI and SLEEP_TICKS[t] > 5 for t, r in zip(ids_, roles_)):
                viol["sleep_over_cap"] += 1
        # meta talk: thought segments matching the phrases
        seg, segs_ = [], []
        for t, k in zip(ids_, kinds_):
            if k == "think":
                seg.append(t)
            elif seg:
                segs_.append(seg)
                seg = []
        if seg:
            segs_.append(seg)
        for sg in segs_:
            stats["meta_segment"].append(bool(META.search(tok.decode(sg))))
        stats["meta_episode"].append(any(stats["meta_segment"][-len(segs_):]) if segs_ else False)
        # rule determinism
        for x in (d["log"] if not d.get("pruned") else []):   # pruned episodes: the teacher's log no longer matches
            key = (x.get("in_reply"), x.get("nonbc"), x.get("bc"), x.get("answered"), x.get("seg"), x.get("ready"),
                   x.get("pending"), x.get("interject"),
                   x.get("cls"), x.get("case"), min(x.get("silence") or 0, 45), bool(x.get("after_empty_probe")),
                   x.get("arm"), x.get("bstage"), x.get("bsay"), x.get("after_rule"), bool(x.get("now_point")),
                   x.get("b_event"), bool(x.get("after_rule_probe")), bool(x.get("after_rule_probe_end")),
                   sp["kind"] if d.get("v3") else None,     # v3: k_c depends on the input form
                   x.get("comp"), x.get("asked"),           # sem_asked: and on the completeness / asked flags
                   bool(x.get("seg_full")),                 # A-short: the thought segment reached its length
                   x.get("open_due"), bool(x.get("oracle_cut")), x.get("due_in"))   # v4: the leaked opening time
            rule[key][(tuple(x["markers"]), x["gen"], x["probe"])] += 1
            if x["markers"] == [SLEEP_ID] and x.get("cls") is not None and not x.get("answered") and not d.get("v4"):
                from .teacher import kc_lookup
                if kc_lookup(sp["kind"] if d.get("v3") else None, x.get("interject"), x["cls"], x["case"],
                             x.get("comp"), x.get("asked")) is not None:
                    viol["infinite_sleep"] += 1
            if not x.get("probe") and x.get("cls") is not None and not x.get("nonbc") and not x.get("bc") \
                    and not x.get("answered") and not x.get("in_reply") and not x.get("ready") and x.get("seg") is None:
                opened = x["markers"] == [R_ID]
                h = hazard[(x["cls"], x["case"], sp.get("tier") or sp["kind"], x["silence"])]
                h[0] += opened
                h[1] += 1
        # h_c on the rendered inputs (units of the main input)
        u = sp["units"]
        from .teacher import unit_class
        for a, b in zip(u, u[1:]):
            within[(unit_class(a[1], a[2]), sp["case"])].append((b[0] - a[0]) / 0.2)
        ends[(unit_class(u[-1][1], u[-1][2]), sp["case"])] += 1
        # content
        kinds = d["kinds"]
        mtext = lambda kd: tok.decode([t for t, k in zip(d["ids"], kinds) if k == kd])  # noqa: E731
        reply = mtext("reply")
        th = d["think_total"]
        think[sp["task"]].append(th)
        if ask_only:
            acc["cant_tell"].append(accept(d, tok))
        elif sp["task"] == "dolly":
            acc["dolly"].append(bool(reply.strip()) and check(dict(constraints=sp["constraints"]), reply)["all"])
        else:
            final = stream_answer([reply], "gsm8k")
            acc[sp["task"]].append(bool(same_answer(final, sp["gold"], "gsm8k")))
            # an answer boxed / stated as final in the thinking before the question was complete
            main_last = max(st for st, utt, *_ in d["arrivals"] if utt == 0)
            ie = next((dd for (ar, dd, _) in tl.events if ar <= main_last <= dd), None)
            early = tok.decode([t for t, k, c in zip(d["ids"], kinds, d["clock_at"]) if k == "think" and (ie is None or c < ie)])
            g = re.findall(r"\\boxed\{([^}]*)\}|final answer(?: is|:)\s*\**\$?([\d,.]+)", early, re.I)
            if g:
                guess = [a or b for a, b in g][-1].replace(",", "").strip("$ .")
                stats["early_answer"].append(True)
                wrong = not same_answer(guess, sp["gold"], "gsm8k")
                stats["early_wrong"].append(wrong)
                if wrong:
                    stats["early_wrong_kept"].append(bool(same_answer(final, guess, "gsm8k")))
            else:
                stats["early_answer"].append(False)
        stats["overlong"].append(d["overlong"])
        stats["done"].append(d["done"])
        stats["barge"].append(d["barge_in"] > 0)
        if "barge_in_onset" in d:
            stats["barge_onset"].append(d["barge_in_onset"] > 0)
        main_last = max(st for st, utt, *_ in d["arrivals"] if utt == 0)
        stats["interruption"].append(d["reply_start"] is not None and d["reply_start"] < main_last)
        # events
        if sp.get("event_sem") and not ask_only:
            if sp["event_pos"] == "inside":
                # the event's words are units of the main input: the delivery of the unit that completes it
                acc_chars, deliv = 0, None
                end_char = sp["event_char"] + len(sp["event_text"])
                for j, (t_, txt, fil) in enumerate(u):
                    if not fil:
                        acc_chars += len(txt)
                    if acc_chars >= end_char:
                        st = d["arrivals"][j][0]
                        deliv = next((dd for (ar, dd, _) in tl.events if ar <= st <= dd), None)
                        break
                pos = 1 if deliv is not None else None
            else:
                ev = sorted((st, idx) for st, utt, idx, n, on in d["arrivals"] if utt == 1)
                deliv = None
                pos = None
                if ev:
                    # the stage: where the model is when the user starts the event (its first word arrives);
                    # acknowledgement latency and stale tokens: from the complete event (its last word)
                    first = next((dd for (ar, dd, _) in tl.events if ar <= ev[0][0] <= dd), None)
                    pos = position(d, first) if first is not None else None
                    deliv = next((dd for (ar, dd, _) in tl.events if ar <= ev[-1][0] <= dd), None)
            if sp["task"] == "null":
                nullpos[(sp["event_sem"], pos)] += 1
            if sp["task"] == "corr":
                stages[pos] += 1
                adopt_by_stage[pos].append(acc["corr"][-1])
                if deliv is not None:
                    after = [(t, c, k) for t, c, k in zip(d["ids"], d["clock_at"], kinds) if k in ("think", "reply") and c >= deliv]
                    text, steps = "", []
                    for t, c, k in after:
                        piece = tok.decode([t])
                        text += piece
                        steps += [c] * len(piece)
                    m = EXPLICIT_RE.search(text)
                    vb = None
                    for mm in EXPLICIT_RE.finditer(text):
                        a0 = text.rfind("\n", 0, mm.start()) + 1
                        b0 = text.find("\n", mm.end())
                        line = text[a0:(len(text) if b0 < 0 else b0)]
                        if sp.get("N2") is not None and re.search(rf"(?<![\d.]){sp['N2']}(?!\.?\d)", line):
                            vb = mm
                            break
                    imp = IMPLICIT_RE.search(text)
                    stats["ack_explicit"].append(m is not None)
                    stats["ack_value_bound"].append(vb is not None)
                    stats["ack_implicit_only"].append(m is None and imp is not None)
                    if vb is not None:
                        lat = steps[vb.end() - 1] - deliv
                        ack_lat.append(lat / 50)
                        ack_by_case["none" if sp["case"] == "none" else "punct"].append(lat / 50)
                        stale.append(sum(1 for t, c, k in after if c < steps[vb.end() - 1]))
                    else:
                        stale.append(len(after))
        n_model = sum(r == MODEL for r in d["roles"])
        stats["model_tokens"].append(n_model)
        tier = sp.get("tier") or sp["kind"]
        for x in d.get("seg_log", []):
            stats["backlog_s"].append(x["backlog_s"])
            by_tier[tier]["backlog"].append(x["backlog_s"])
            if x.get("budget_words"):
                bt = x["budget_words"] / 0.75
                stats["budget_ratio"].append(x["written"] / bt)
                stats["over_budget"].append(x["written"] > bt)
                by_tier[tier]["ratio"].append(x["written"] / bt)
                by_tier[tier]["over"].append(x["written"] > bt)
    # rule determinism
    nondet = {k: v for k, v in rule.items() if len(v) > 1}
    viol["rule_nondeterministic_states"] = len(nondet)
    pct = lambda v: round(100 * sum(v) / max(1, len(v)), 1)  # noqa: E731
    from .teacher import kc_table
    kc_rule = kc_table()
    kc_data = {}
    for c in sorted(set(within) | set(ends)):
        w = within[c]
        n_e = ends[c]
        kk = None
        for k in range(0, 41):
            sv = sum(1 for x in w if x >= k)
            if n_e + sv and n_e / (n_e + sv) >= 0.8:
                kk = k
                break
        kc_data["/".join(c)] = dict(k_c=kk, rule=kc_rule.get("/".join(c)), n_end=n_e, n_within=len(w))
    out = dict(
        episodes=len(rows), violations=dict(viol),
        nondeterministic_examples=[(list(map(str, k)), {str(kk): vv for kk, vv in v.items()}) for k, v in list(nondet.items())[:5]],
        done_pct=pct(stats["done"]), overlong_pct=pct(stats["overlong"]),
        accuracy={k: dict(n=len(v), acc=pct(v)) for k, v in acc.items()},
        think_tokens={k: dict(median=q(v, .5), p90=q(v, .9), max=max(v)) for k, v in think.items()},
        interruption_pct=pct(stats["interruption"]), barge_in_episodes_pct=pct(stats["barge"]),
        barge_in_onset_episodes_pct=pct(stats["barge_onset"]) if stats["barge_onset"] else None,
        null_share=round(100 * sum(d["spec"]["task"] == "null" for d in rows) / max(1, len(rows)), 1),
        correction_stages={str(k): v for k, v in sorted(stages.items(), key=lambda x: str(x[0]))},
        null_position_x_semantics={f"{a}/{b}": v for (a, b), v in sorted(nullpos.items(), key=str)},
        ack=dict(explicit=pct(stats["ack_explicit"]), value_bound=pct(stats["ack_value_bound"]),
                 implicit_only=pct(stats["ack_implicit_only"]),
                 latency_s=dict(median=q(ack_lat, .5), p90=q(ack_lat, .9), n=len(ack_lat)),
                 latency_by_punctuation={k: dict(median=q(v, .5), p90=q(v, .9), n=len(v)) for k, v in ack_by_case.items()}),
        adoption_by_stage={str(k): dict(n=len(v), adopted_pct=pct(v)) for k, v in sorted(adopt_by_stage.items(), key=str)},
        meta=dict(segments_pct=pct(stats["meta_segment"]), episodes_pct=pct(stats["meta_episode"])),
        v4_timing=dict(open_offset_s=dict(median=q(stats["v4_open_offset"], .5), p90=q(stats["v4_open_offset"], .9),
                                          max=max(stats["v4_open_offset"]) if stats["v4_open_offset"] else None,
                                          n=len(stats["v4_open_offset"])),
                       first_reply_s=dict(median=q(stats["v4_first_reply"], .5), p90=q(stats["v4_first_reply"], .9),
                                          within_1s_pct=round(100 * sum(x <= 1.0 for x in stats["v4_first_reply"]) /
                                                              len(stats["v4_first_reply"]), 1)
                                          if stats["v4_first_reply"] else None, n=len(stats["v4_first_reply"])),
                       early_openings=len(stats["v4_early_open"]), early_episodes_pct=pct(stats["v4_early_episode"]))
        if stats["v4_early_episode"] else None,
        early_answers=dict(episodes_pct=pct(stats["early_answer"]), n=sum(stats["early_answer"]),
                           guess_wrong=sum(stats["early_wrong"]), wrong_guess_kept_in_final=sum(stats["early_wrong_kept"])),
        budget=dict(segments=len(stats["budget_ratio"]), ratio_median=q(stats["budget_ratio"], .5),
                    ratio_p90=q(stats["budget_ratio"], .9), over_budget_pct=pct(stats["over_budget"])),
        backlog_s=dict(median=q(stats["backlog_s"], .5), p90=q(stats["backlog_s"], .9),
                       nonzero_pct=pct([x > 0 for x in stats["backlog_s"]])),
        budget_by_tier={k: dict(ratio_median=q(v["ratio"], .5), over_budget_pct=pct(v["over"]),
                                backlog_median=q(v["backlog"], .5), backlog_p90=q(v["backlog"], .9), n=len(v["backlog"]))
                        for k, v in sorted(by_tier.items())},
        stale_tokens=dict(median=q(stale, .5), p90=q(stale, .9),
                          share_of_model_tokens=round(sum(stale) / max(1, sum(stats["model_tokens"])), 4)),
        kc_data_vs_rule=kc_data,
        hazard={f"{c}/{case}/{tier}": {str(s): round(o / n, 2) for (c2, case2, tier2, s), (o, n) in sorted(hazard.items())
                                        if (c2, case2, tier2) == (c, case, tier) and n >= 5}
                for (c, case, tier, _s) in hazard},
    )
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(sys.argv[1], "audit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
