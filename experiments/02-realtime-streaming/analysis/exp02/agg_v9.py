"""agg_v9 : the corr rerun (A0 = RT_CORRVAL + RT_HALFSENT at all joins + RT_FILLSPAN; *_corr_clean)
replaces the corr part of agg_v8; gsm8k / null stay as in agg_v8 (kept_*.txt). For 8B and the 1.7B control:
  keep       specs with an accepted episode (p2_filter.accept), against agg_v8 corr (all specs and common specs)
  gold       the round-0 answer is correct (v3_accuracy.correct)
  reaction   per kept episode, from the step where the new value N2 is complete (followed by a space or punctuation, or
             the next arrival) to the first model token whose text since then has N2 or an acknowledgement; split by
             event_pos (inside / after / in_reply) and over all positions
  audit      the sum of the shards' audit.json violations
  halfsent   deletions by join type (episodes with a deletion, all cleaned episodes and kept), whole-thought flags
  C7         kept thinking that refers to an earlier exchange (C7_RE) before any reply exists: the turn does not exist
Writes agg_v9_{8b,1p7b}/kept_{corr,gsm8k,null}.txt, the control selection agg_v9_1p7b/train_select_*.txt (rule as in
agg_v8: all control corr, gsm8k / null at the 8B proportions, seed 20261120) and agg_v9_summary.json.
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_ARM=A PYTHONPATH=. python
    analysis/exp02/agg_v9.py
"""
from rtstream import paths as rtpaths

import collections
import glob

from rtstream.jsonl_io import jsonl_paths, open_jsonl  # noqa: E402
import json
import os
import random
import re
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
ACK_RE = re.compile(r"\b(?:correct(?:ed|ion|ing)?|instead|chang(?:e|ed|es|ing)|updat(?:e|ed|ing)|meant|start over|"
                    r"re-?calculat\w*|re-?do|new (?:number|value|amount)|mistake|replac\w*|typo|adjust\w*)\b", re.I)
C7_RE = re.compile(r"\b(?:earlier,? I (?:calculated|said|computed|found|answered|mentioned|got|gave)|after I (?:provided|gave|"
                   r"answered|calculated)|(?:the user'?s|their|your) (?:previous|earlier|last) (?:question|message|answer|"
                   r"request)|my (?:previous|earlier|last|initial) (?:answer|response|reply|calculation)|I (?:already|"
                   r"previously) (?:calculated|answered|provided|gave|computed|said|told)|in my (?:previous|earlier|last) "
                   r"(?:answer|response|reply|message))\b", re.I)


def q(v, f):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(f * (len(v) - 1)))], 2) if v else None


def nstr(x):
    s = str(x)
    return s[:-2] if s.endswith(".0") else s


def num_re(x, complete=False):
    s = nstr(x)
    alts = {s}
    try:
        if float(s) == int(float(s)):
            alts.add(f"{int(float(s)):,}")
    except ValueError:
        pass
    alt = "|".join(re.escape(a) for a in alts)
    tail = r"(?=[\s,.;:!?)%])" if complete else r"(?![\d]|[.,]\d)"
    return re.compile(r"(?<![\d.,])(?:" + alt + r")" + tail)


def value_step(d, dec):
    """The step at which the correction's new value is complete. Event corrections: the env text after the first event
    arrival; inside corrections: the main text from the correction sentence on (spec text of the event)."""
    sp = d["spec"]
    ids, roles, clock = d["ids"], d["roles"], d["clock_at"]
    ev_steps = [a[0] for a in d["arrivals"] if a[1] != 0]
    ctext = sp["events"][0]["text"] if sp.get("events") else sp.get("event_text", "")
    if ev_steps:
        t0 = min(ev_steps)
        env = [(i, clock[i]) for i in range(len(ids)) if roles[i] != "model" and ids[i] < 151643 and clock[i] >= t0]
        start = 0
    else:
        env = [(i, clock[i]) for i in range(len(ids)) if i >= d["prompt_len"] and roles[i] != "model" and ids[i] < 151643]
        full = "".join(dec(ids[i]) for i, _ in env)
        start = full.find(ctext[:12]) if ctext else -1
        if start < 0:
            return None, "not_located"
    steps = sorted({ck for _, ck in env})
    by_step = collections.defaultdict(str)
    for i, ck in env:
        by_step[ck] += dec(ids[i])
    txt, done = "", 0
    for j, st in enumerate(steps):
        piece = by_step[st]
        done += len(piece)
        txt += piece
        cur = txt[start:] if done > start else ""
        if not cur:
            continue
        if num_re(sp["N2"], complete=True).search(cur):
            return st, "ok"
        if num_re(sp["N2"]).search(cur.rstrip()) and cur.rstrip().endswith(tuple("0123456789")):
            return (steps[j + 1] if j + 1 < len(steps) else st), "ok"
    return None, "value_not_found"


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from rtstream.p2_filter import accept
    sys.path.insert(0, "analysis/exp02")
    from v3_accuracy import correct
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    cache = {}

    def dec(t):
        if t not in cache:
            cache[t] = tok.decode([t])
        return cache[t]

    res = {}
    for set_ in ("8b", "1p7b"):
        A = f"{F}/agg_v9_{set_}"
        os.makedirs(A, exist_ok=True)
        # agg_v8 corr baseline: specs and kept
        v8_specs = set()
        for f in jsonl_paths(f"{F}/agg_v8_relayout_{set_}/{set_}_s*_math_clean/episodes.jsonl"):
            for l in open_jsonl(f):
                sp = json.loads(l)["spec"]
                if sp["task"] == "corr":
                    v8_specs.add(sp["id"])
        v8_kept = {x.strip() for x in open(f"{F}/agg_v8_relayout_{set_}/kept_corr.txt") if x.strip()}
        eps = collections.defaultdict(list)
        audit = collections.Counter()
        for s in range(16):
            D = f"{F}/{set_}_s{s:02d}_corr_clean"
            audit.update(json.load(open(f"{D}/audit.json"))["violations"])
            for l in open_jsonl(f"{D}/episodes.jsonl"):
                d = json.loads(l)
                eps[d["spec"]["id"]].append(d)
        c = collections.Counter()
        hs = collections.Counter()
        lat = collections.defaultdict(list)
        kept = {}
        c7_ex = []
        for sid, ds in eps.items():
            ds.sort(key=lambda d: d["spec"].get("round", 0))
            c["specs"] += 1
            c["gold_round0"] += bool(correct(ds[0], tok)[0])
            for d in ds:
                c["episodes"] += 1
                js = d.get("halfsent_joins") or []
                if js:
                    hs["episodes_with_deletion"] += 1
                for j in js:
                    hs[f"join_{j}"] += 1
                hs["whole_thought_flags"] += d.get("halfsent_whole", 0) or 0
                hs["deletions"] += d.get("deleted_halfsent", 0) or 0
            k = next((d for d in ds if accept(d, tok)), None)
            if k is None:
                continue
            kept[sid] = k
            c["kept"] += 1
            c["kept_wrong"] += not correct(k, tok)[0]
            js = k.get("halfsent_joins") or []
            if js:
                hs["kept_with_deletion"] += 1
            for j in js:
                hs[f"kept_join_{j}"] += 1
            hs["kept_whole_thought_flags"] += k.get("halfsent_whole", 0) or 0
            pos = k["spec"].get("event_pos") or "?"
            vs, why = value_step(k, dec)
            if vs is None:
                c[f"reaction_{why}"] += 1
            else:
                run, hit = "", None
                for tk, ro, kd, ck in zip(k["ids"], k["roles"], k["kinds"], k["clock_at"]):
                    if ro == "model" and kd in ("think", "reply") and ck >= vs:
                        run += dec(tk)
                        if num_re(k["spec"]["N2"]).search(run) or ACK_RE.search(run):
                            hit = ck
                            break
                if hit is None:
                    c["reaction_none"] += 1
                else:
                    lat[pos].append((hit - vs) / 50)
                    lat["all"].append((hit - vs) / 50)
            # C7: a back-reference in thinking before any reply token
            th, seen_reply = "", False
            for tk, ro, kd in zip(k["ids"], k["roles"], k["kinds"]):
                if ro != "model":
                    continue
                if kd == "reply":
                    seen_reply = True
                elif kd == "think" and not seen_reply:
                    th += dec(tk)
            m = C7_RE.search(th)
            if m:
                c["c7"] += 1
                c[f"c7_{pos}"] += 1
                if len(c7_ex) < 8:
                    c7_ex.append(dict(id=sid, pos=pos, hit=th[max(0, m.start() - 80):m.end() + 60]))
        common = v8_specs & set(eps)
        keep = round(100 * c["kept"] / c["specs"], 1)
        keep_v8 = round(100 * len(v8_kept) / len(v8_specs), 1)
        keep_common = round(100 * sum(i in kept for i in common) / len(common), 1)
        keep_v8_common = round(100 * len(v8_kept & common) / len(common), 1)
        res[set_] = dict(
            counts=dict(c), keep_pct=keep, keep_v8_pct=keep_v8, keep_common_pct=keep_common,
            keep_v8_common_pct=keep_v8_common, specs_v8=len(v8_specs), specs_v9=c["specs"], specs_common=len(common),
            gold_round0_pct=round(100 * c["gold_round0"] / c["specs"], 1),
            reaction_s={p: dict(p50=q(v, .5), p90=q(v, .9), n=len(v),
                                le_0_4_pct=round(100 * sum(x <= .4 for x in v) / len(v), 1),
                                gt_1_0_pct=round(100 * sum(x > 1.0 for x in v) / len(v), 1)) for p, v in lat.items()},
            audit={k: v for k, v in audit.items() if v}, halfsent=dict(hs), c7_examples=c7_ex)
        # kept files: corr from the rerun, gsm8k / null from agg_v8
        open(f"{A}/kept_corr.txt", "w").write("\n".join(sorted(kept)) + "\n")
        for t in ("gsm8k", "null"):
            ids = [x.strip() for x in open(f"{F}/agg_v8_relayout_{set_}/kept_{t}.txt") if x.strip()]
            open(f"{A}/kept_{t}.txt", "w").write("\n".join(ids) + "\n")
            res[set_][f"kept_{t}"] = len(ids)
        res[set_]["kept_corr"] = len(kept)
        res[set_]["kept_total"] = len(kept) + res[set_]["kept_gsm8k"] + res[set_]["kept_null"]
        res[set_]["sources"] = dict(corr=f"{set_}_s00..15_corr_clean", gsm8k_null=f"agg_v8_relayout_{set_}")
        print(set_, json.dumps({k: v for k, v in res[set_].items() if k != "c7_examples"}), flush=True)
    # control selection (rule unchanged): all control corr; gsm8k / null at the 8B proportions, seed 20261120
    k8 = res["8b"]
    C = res["1p7b"]["kept_corr"]
    tgt = dict(corr=C, gsm8k=round(k8["kept_gsm8k"] * C / k8["kept_corr"]), null=round(k8["kept_null"] * C / k8["kept_corr"]))
    A = f"{F}/agg_v9_1p7b"
    sel = {}
    for t in ("corr", "gsm8k", "null"):
        ids = sorted(x.strip() for x in open(f"{A}/kept_{t}.txt") if x.strip())
        if t != "corr":
            random.Random(20261120).shuffle(ids)
        sel[t] = ids[:tgt[t]]
        open(f"{A}/train_select_{t}.txt", "w").write("\n".join(sel[t]) + "\n")
    res["control_selection"] = dict(target=tgt, selected={t: len(v) for t, v in sel.items()},
                                    total=sum(len(v) for v in sel.values()),
                                    short={t: tgt[t] - len(sel[t]) for t in sel if len(sel[t]) < tgt[t]})
    print("control selection", res["control_selection"])
    json.dump(res, open(f"{F}/agg_v9_summary.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
