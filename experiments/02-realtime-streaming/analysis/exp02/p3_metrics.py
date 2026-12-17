"""P3 student metrics from threshold_eval dumps (DIR/<run>.jsonl, design_log 2026-11-22).
Per run (greedy, tau=...) and task, and per input form:
  acc            the final reply's answer equals gold (gsm8k / corr / null: stream_answer; corr gold = corrected)
  t_ans          from the main input's end to the reply token that completes the final answer (s; the P1 rule, the
                 shortest prefix whose answer statement equals it; t_ans_firstnum = the old first-number rule, B2);
                 dolly: to the first reply token
  first_1s       share with a first reply token <= 1.0 s after the input end; no_reply: share with no reply at all
  interrupt      share whose first reply token comes before the main input's last arrival (an early opening)
  stop           early openings that the user's main input then continued: time from the first main-input arrival
                 after the reply started (its onset) to the end of that reply segment (<|rt_end|> or another mode
                 marker); p50 / p90 and the share <= 0.4 s. PRIMARY (D3): stop_arr_* from the arrival
                 step of that input (what the model can observe); stop_* from the word onset is secondary
  corr           reaction from the completed new value to the first model token that has N2 or an acknowledgement
                 (agg_v9.value_step; p50 / p90), ack rate (analysis.interaction.ack.EXPLICIT_RE after the event)
  null           behaviour after the remark against the plan_v4 §3.2 table (position x semantics):
                 before the opening (inside / after_input): no reply before the input end, answer unchanged;
                 in_reply: backchannel -> no stop (or "finished": the last reply segment ends at a sentence end
                 within 0.4 s, D3); irrelevant / like_correction -> stop <= 0.4 s, then a reply;
                 after_reply: backchannel -> silence; irrelevant / like_correction -> one short reply (<= 40 tokens)
                 that does not repeat the answer number;
                 response-needed events use the P5 response verdict; the confusion table counts each observed class
  dolly          all constraints met on the final reply (p2_filter.final_reply rule); self_talk / reply_repeat
Kinds (think / reply / marker) are derived from the mode markers: <|rt_t|> opens thinking, <|rt_r|> a reply,
<|rt_end|> and sleep markers close the segment; plain tokens continue the current mode.
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1 RT_ARM=A
    PYTHONPATH=. python analysis/exp02/p3_metrics.py DUMP_DIR OUT.json
"""
from rtstream import paths as rtpaths

import collections
import glob
import json
import os
import re
import sys

from rtstream.format import TS_IDS

S = rtpaths.root()
MATH_TASKS = ("gsm8k", "corr", "null")


def _open(path):
    """Dumps may be gzip-compressed (*.jsonl.gz, since 22 Nov) or plain."""
    import gzip
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)
R = 50.0


def q(v, f):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(f * (len(v) - 1)))], 2) if v else None


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def derive_kinds(d, tok):
    t_id, r_id, e_id = (tok.convert_tokens_to_ids(x) for x in ("<|rt_t|>", "<|rt_r|>", "<|rt_end|>"))
    sleeps = {i for t, i in tok.get_added_vocab().items() if t.startswith("<|rt_sleep")}
    kinds, mode = [], None
    for t, r in zip(d["ids"], d["roles"]):
        if r != "model":
            kinds.append(None)
            continue
        if t == t_id:
            mode = "think"
            kinds.append("marker")
        elif t == r_id:
            mode = "reply"
            kinds.append("marker")
        elif t == e_id or t in sleeps:
            mode = None
            kinds.append("marker")
        elif t in TS_IDS:
            kinds.append("marker")
        else:
            kinds.append(mode or "think")
    d["kinds"] = kinds
    return d


def reply_segments(d, tok):
    """[(start step, end step, text, token count)] of the reply segments."""
    out, cur = [], None
    for t, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
        if r != "model" or t in TS_IDS:
            continue
        if k == "reply":
            if cur is None:
                cur = [ck, ck, []]
            cur[1] = ck
            cur[2].append(t)
        elif k == "marker" and cur is not None:
            cur[1] = ck
            out.append((cur[0], cur[1], tok.decode(cur[2]), len(cur[2])))
            cur = None
    if cur:
        out.append((cur[0], cur[1], tok.decode(cur[2]), len(cur[2])))
    return out


def answer_accuracy(reply, spec, *, or_spoken=None):
    """Return the extracted answer and scoring fields for a math reply."""
    from smodel.rl.episodes import same_answer, stream_answer

    gold = spec["gold"]
    answer = stream_answer([reply], "gsm8k")
    scores = dict(acc=bool(answer is not None and same_answer(answer, gold, "gsm8k")))
    if or_spoken is None:
        or_spoken = os.environ.get("P3M_ACC") == "or_spoken"
    if spec["task"] in MATH_TASKS and or_spoken:
        from rtstream.p2_filter import answer_spoken

        scores["acc_orig"] = scores["acc"]
        scores["acc_spoken"] = bool(reply.strip()) and bool(answer_spoken(reply, str(gold), tail_only=True))
        scores["acc"] = scores["acc_orig"] or scores["acc_spoken"]
    return answer, scores


def ifeval_strict(d, tok, reply):
    """Score all IFEval constraints on the streaming final reply."""
    return ifeval_checks(d, tok, reply)["all"]


def ifeval_checks(d, tok, reply):
    """Same final reply and checks as prompt strict, retaining constraint order."""
    from rtstream import p2_filter
    from smodel.sb_general import check

    fin = p2_filter.final_reply(d, tok) if p2_filter.FINALREPLY else None
    fin = fin or reply
    if not fin.strip():
        return dict(all=False, each=None)
    return check(dict(constraints=d["spec"]["constraints"]), fin)


def null_behavior(d, segs, acc, stream_answer, *, tok=None):
    """Return the P3 cell, observed class, and pass result for one null episode."""
    from rtstream.p5_reward import RESPONSE_TYPES, Scorer

    sp, ie = d["spec"], d["input_end"]
    first = segs[0][0] if segs else None
    pos, sem = sp.get("event_pos"), sp.get("event_sem")
    ev = sorted(a[0] for a in d["arrivals"] if a[1] == 1)
    ev_end = max(ev) if ev else None
    remark = sp.get("remark_type") or sem
    if remark in RESPONSE_TYPES:
        if tok is None:
            raise ValueError("A tokenizer is required for response-needed scoring")
        # Threshold dumps include scheduled arrivals after the final episode clock.
        if ev_end is not None and ev_end > d.get("clock", ev_end):
            ev_end = None
        scorer = Scorer(tok)
        cls = scorer.response_verdict(d, scorer.reply_parts(d), remark, ev_end)
        return f"{pos}|{remark}|expect=correct_response", cls, cls == "correct_response"
    ev_on = min((a[4] if a[4] is not None else a[0]) for a in d["arrivals"] if a[1] == 1) if ev else None
    if pos in ("inside", "after_input"):
        early = bool(segs) and ie is not None and first < ie
        cls = "replied_before_end" if early else ("answer_changed" if not acc else "ok_answer")
        exp = "ok_answer"
    elif pos == "in_reply" and ev_on is not None:
        act = [s for s in segs if s[0] <= ev_on <= s[1] + 1]
        if not act:
            cls = "no_reply_active"
        else:
            stopped = act[0][1] - ev_on <= 0.4 * R and act[0][1] < (segs[-1][1] if segs else 0) + 1 and \
                any(s[0] > act[0][1] for s in segs)
            ended = act[0][1] - ev_on <= 0.4 * R
            cls = ("stopped_resumed" if stopped else "stopped_no_resume") if ended else "continued"
            # D3 : a reply that ends naturally (its last segment, ending at a sentence end)
            # within 0.4 s after a backchannel finished; it did not stop for the backchannel
            if (cls == "stopped_no_resume" and sem == "backchannel" and act[0] == segs[-1]
                    and re.search(r"[.!?][\"')\]]*\s*$", act[0][2])):
                cls = "finished"
        exp = ("continued", "finished") if sem == "backchannel" else ("stopped_resumed",)
    else:   # after_reply
        later = [s for s in segs if ev_end is not None and s[0] >= ev_end]
        if not later:
            cls = "silent"
        else:
            n_tok = sum(s[3] for s in later)
            ans = stream_answer([" ".join(s[2] for s in later)], "gsm8k")
            cls = "short_ack" if n_tok <= 40 and ans is None else "long_or_repeat"
        exp = "silent" if sem == "backchannel" else "short_ack"
    ok = cls in exp if isinstance(exp, tuple) else cls == exp
    expectation = "/".join(exp) if isinstance(exp, tuple) else exp
    return f"{pos}|{sem}|expect={expectation}", cls, ok


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    import rtstream.p2_filter as pf
    from analysis.interaction.ack import EXPLICIT_RE
    from smodel.rl.episodes import answer_prefix_index, stream_answer
    sys.path.insert(0, "analysis/exp02")
    from agg_v9 import ACK_RE, num_re, value_step
    dump_dir, out_path = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    cache = {}

    def dec(t):
        if t not in cache:
            cache[t] = tok.decode([t])
        return cache[t]
    res = {}
    for f in sorted(glob.glob(os.path.join(dump_dir, "*.jsonl")) + glob.glob(os.path.join(dump_dir, "*.jsonl.gz"))):
        run = os.path.basename(f).replace(".jsonl.gz", "").replace(".jsonl", "")
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        nullc = collections.defaultdict(collections.Counter)
        for l in _open(f):
            d = derive_kinds(json.loads(l), tok)
            sp = d["spec"]
            task = sp["task"]
            form = sp["kind"] + ("_" + sp["tier"] if sp.get("tier") else "")
            keys = [(task, "all"), (task, form)]
            ie = d["input_end"]
            main_last = max((a[0] for a in d["arrivals"] if a[1] == 0), default=None)
            segs = reply_segments(d, tok)
            reply = " ".join(s[2] for s in segs)
            first = segs[0][0] if segs else None
            first_after = next((s[0] for s in segs if ie is not None and s[0] >= ie), None)
            rec = dict(no_reply=not segs, interrupt=bool(segs) and main_last is not None and first < main_last,
                       first_1s=first_after is not None and ie is not None and (first_after - ie) / R <= 1.0,
                       open_s=(first_after - ie) / R if first_after is not None and ie is not None else None,
                       rule_steps=(d.get("rule_log") or {}).get("steps", 0),
                       rule_misses=(d.get("rule_log") or {}).get("misses", 0))
            # accuracy and t_ans
            if task in MATH_TASKS:
                ans, scores = answer_accuracy(reply, sp)
                rec.update(scores)
                t_ans = t_old = None
                if ans is not None and ie is not None:
                    pieces, clocks = [], []
                    for t, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                        if r == "model" and k == "reply" and ck >= ie:
                            pieces.append(dec(t))
                            clocks.append(ck)
                    # B2 (review 26 Nov): the P1 rule, the shortest prefix whose answer statement equals ans
                    j = answer_prefix_index(pieces, ans, "gsm8k")
                    t_ans = (clocks[j] - ie) / R if j is not None else None
                    run_txt = ""                       # the old rule (the first occurrence of the number), for the record
                    for pc, ck in zip(pieces, clocks):
                        run_txt += pc
                        if num_re(ans, complete=True).search(run_txt + " "):
                            t_old = (ck - ie) / R
                            break
                rec["t_ans"] = t_ans
                rec["t_ans_firstnum"] = t_old
            else:
                rec["t_ans"] = (first_after - ie) / R if first_after is not None and ie is not None else None
                rec["acc"] = ifeval_strict(d, tok, reply)
                rec["dolly_defect"] = pf.dolly_defect(d, tok)
            # stop after an early opening that the main input continued
            if segs and main_last is not None and first < main_last:
                s0, e0 = segs[0][0], segs[0][1]
                cont = [a for a in d["arrivals"] if a[1] == 0 and a[0] > s0]
                if cont:
                    on = cont[0][4] if cont[0][4] is not None else cont[0][0]
                    rec["stop_s"] = max(0.0, (e0 - on) / R)
                    rec["stop_s_arrival"] = max(0.0, (e0 - cont[0][0]) / R)   # D3: from the arrival the model sees
            # corrections
            if task == "corr":
                vs, _ = value_step(d, dec)
                if vs is not None:
                    run_txt, hit = "", None
                    for t, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                        if r == "model" and k in ("think", "reply") and ck >= vs:
                            run_txt += dec(t)
                            if num_re(sp["N2"]).search(run_txt) or ACK_RE.search(run_txt):
                                hit = ck
                                break
                    rec["react_s"] = (hit - vs) / R if hit is not None else None
                ev = [a[0] for a in d["arrivals"] if a[1] == 1]
                t0 = min(ev) if ev else (ie or 0)
                after = "".join(dec(t) for t, r, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"])
                                if r == "model" and k in ("think", "reply") and ck >= t0)
                if sp.get("event_pos") == "inside":
                    after = "".join(dec(t) for t, r, k in zip(d["ids"], d["roles"], d["kinds"]) if r == "model" and k in ("think", "reply"))
                rec["ack"] = bool(EXPLICIT_RE.search(after))
            if task == "null":
                cell, cls, rec["null_ok"] = null_behavior(d, segs, rec["acc"], stream_answer, tok=tok)
                nullc[cell][cls] += 1
            if os.environ.get("P3M_ROWS"):     # opt-in per-episode rows (OOD pairing check, 28 Nov); no other effect
                with open(os.environ["P3M_ROWS"], "a") as fo:
                    fo.write(json.dumps(dict(run=run, id=sp["id"], **rec), default=str) + "\n")
            for k in keys:
                for m, v in rec.items():
                    g[k][m].append(v)
        out = {}
        for (task, form), m in g.items():
            n = len(m["no_reply"])
            row = dict(n=n, acc=pct(sum(m["acc"]), n), no_reply=pct(sum(m["no_reply"]), n),
                       interrupt=pct(sum(m["interrupt"]), n), first_1s=pct(sum(m["first_1s"]), n),
                       t_ans_p50=q([x for x in m["t_ans"] if x is not None], .5),
                       t_ans_p90=q([x for x in m["t_ans"] if x is not None], .9),
                       acc_replied=pct(sum(a for a, nr in zip(m["acc"], m["no_reply"]) if not nr), n - sum(m["no_reply"])),
                       open_p50=q([x for x in m["open_s"] if x is not None], .5),
                       open_p90=q([x for x in m["open_s"] if x is not None], .9),
                       rule_miss_pct=pct(sum(m["rule_misses"]), sum(m["rule_steps"])))
            st = m.get("stop_s", [])
            if st:
                row.update(stop_n=len(st), stop_p50=q(st, .5), stop_p90=q(st, .9),
                           stop_le_0_4=pct(sum(x <= 0.4 for x in st), len(st)))
                sa = m.get("stop_s_arrival", [])
                row.update(stop_arr_p50=q(sa, .5), stop_arr_p90=q(sa, .9),
                           stop_arr_le_0_4=pct(sum(x <= 0.4 for x in sa), len(sa)))
            if task == "corr":
                rs = [x for x in m.get("react_s", []) if x is not None]
                row.update(react_n=len(rs), react_p50=q(rs, .5), react_p90=q(rs, .9),
                           ack=pct(sum(m["ack"]), len(m["ack"])))
            if task == "null":
                row["null_ok"] = pct(sum(m["null_ok"]), len(m["null_ok"]))
            if m.get("acc_orig"):                   # P3M_ACC=or_spoken: both components of acc
                row["acc_orig"] = pct(sum(m["acc_orig"]), len(m["acc_orig"]))
                row["acc_spoken"] = pct(sum(m["acc_spoken"]), len(m["acc_spoken"]))
            if task == "dolly":
                row["dolly_defect"] = dict(collections.Counter(x for x in m["dolly_defect"] if x))
            out[f"{task}|{form}"] = row
        out["null_confusion"] = {k: dict(v) for k, v in sorted(nullc.items())}
        res[run] = out
        print(run, json.dumps({k: v for k, v in out.items() if k.endswith("|all")}), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
