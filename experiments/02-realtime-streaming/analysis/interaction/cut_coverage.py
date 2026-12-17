"""Where operator events land in the answer: training renderings vs eval items (R6c check).

Two quantities, both sides:
  ticks  ticks from the first output content token to the first tick at which the event is fed (negative: the event
         arrived before the model started writing)
  frac   share of the model's own uncorrected answer written before the event:
           training  content tokens placed before the event tick / tokens of the uncut answer (cut traces: the full
                     stage-1 answer; sd2 o3 / null_o3: the pre-event answer, frac 1; sd2 inline: the whole answer)
           eval      (t_corr - first output tick) / (first final-answer tick - first output tick) of the same model
                     on the same item without a correction (commit_p1 records)
Training: trace files rendered as in R4c training (ms_dense, asap, close, event_msg second, no wrapper), (rho, process)
drawn from the training sets, and at constant rho 1 and 0.1 (the eval rates). Eval: T7 records.
Bins of frac: before (< 0), early [0, 1/3), mid [1/3, 2/3), late [2/3, 1), after (>= 1, after the final answer).

Usage: python -m analysis.interaction.cut_coverage --traces $RTSTREAM_ROOT/data/traces/ms_sec5_sd3mix.jsonl \
           --evals r6b r4ccos --out OUT.json
"""

from rtstream import paths as rtpaths

import argparse
import collections
import json
import os
import random

S = rtpaths.root()
D = f"{S}/data/selfdistill"
RHOS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
PROCS = ["constant", "poisson", "speech", "bursty"]
OPS = ("o3", "null_o3", "o1_mid", "o1_endq", "null_mid", "null_endq")
BINS = ("before", "early", "mid", "late", "after")


def fbin(f):
    return "before" if f < 0 else "early" if f < 1 / 3 else "mid" if f < 2 / 3 else "late" if f < 1 else "after"


def event_offset(t, tok, R, arr, seed):
    """(ticks from the first answer content token to the first fed event token, answer content tokens placed before
    that tick); None if not found."""
    user = t.stream("user")
    ev = next(k for k, g in enumerate(user.segments) if g.at or g.text.strip() == t.source["event"].strip())
    r = R.render(t, tok, R.Layout("ms_dense", event_msg="second", strict=False), R.Placement("asap", seed=seed), arr)
    skip = {tok.wait, tok.im_end, tok.im_start}
    head = len(tok.head("assistant"))
    ans = [(i, k) for i, s, k in zip(r.input_ids, r.stream, r.tick) if s == 2][head:]
    first = next((k for i, k in ans if i not in skip), None)
    u = [(i, k) for i, s, k in zip(r.input_ids, r.stream, r.tick) if s == 1]
    if user.segments[ev].at:  # second message: its <|im_start|>
        starts = [k for i, k in u if i == tok.im_start]
        t_ev = starts[1] if len(starts) > 1 else None
    else:  # inline: the first token holding a character of the event text
        ends, text = [], ""
        for i, k in u:
            if i == tok.wait:  # input idle ticks (ms_dense)
                continue
            text += tok.tk.decode([i])
            ends.append((len(text), k))
        c = text.find(user.segments[ev].text.strip())
        t_ev = None if c < 0 else next(k for e, k in ends if e > c)
    if first is None or t_ev is None:
        return None
    return t_ev - first, sum(i not in skip and k < t_ev for i, k in ans)


def summary(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {f"p{p}": round(xs[min(len(xs) - 1, int(p / 100 * len(xs)))], 2) for p in (5, 25, 50, 75, 95)} | {"n": len(xs)}


def bins(fs):
    c = collections.Counter(map(fbin, fs))
    return {b: round(100 * c[b] / len(fs), 1) for b in BINS} if fs else None


def eval_fracs(m, c, rho):
    """Per item: (ticks, frac) for model m, condition c, rate rho; frac None without a no-event final tick."""
    p = f"{S}/data/t7/eval/{m}/{c}_rho{rho}/records.jsonl"
    p1 = f"{S}/data/t7/eval/{m}/commit_p1_rho{rho}/records.jsonl"
    if not os.path.exists(p):
        return None
    dur = {}
    if os.path.exists(p1):
        for l in open(p1):
            r = json.loads(l)
            L = r["latency"]
            if r.get("t_therefore") is not None and L.get("TNFT") is not None:
                dur[r["id"]] = r["t_therefore"] - (L["T_end"] + L["TNFT"])
    out = {}
    for l in open(p):
        r = json.loads(l)
        L = r["latency"]
        if r.get("t_corr") is None or L.get("TNFT") is None:
            continue
        x = r["t_corr"] - (L["T_end"] + L["TNFT"])
        d = dur.get(r["id"])
        out[r["id"]] = (x, x / d if d and d > 0 else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--evals", nargs="+", default=["r6b", "r4ccos"])
    ap.add_argument("--n", type=int, default=300, help="traces per op")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from smodel import render as R
    from smodel.arrival import Arrival
    from smodel.close import close_trace
    from smodel.trace import Trace
    R.SEG_RULE = "content"
    tok = R.Tok(AutoTokenizer.from_pretrained(f"{S}/runs/r4c_close_msg2/final"))
    by = collections.defaultdict(list)
    for l in open(a.traces):
        d = json.loads(l)
        if d["source"].get("op") in OPS:
            by[d["source"]["op"]].append(d)
    rng = random.Random(0)
    full = {}  # (src, row) -> tokens of the uncut stage-1 answer (bare samples: the bare traces of the mix)
    for src in ("t8inline", "t8o1", "t8o3"):
        p = f"{D}/{src}_cut_k4_vllm_bare.jsonl"
        if os.path.exists(p):
            for l in open(p):
                d = json.loads(l)
                if d.get("pre"):
                    full[(src, d["row"])] = d["pre"]["n_tokens"]
    res = {"train": {}, "eval": {}}
    for op in OPS:
        xs = rng.sample(by[op], min(a.n, len(by[op])))
        for cond in ("train_draws", "rho1.0", "rho0.1"):
            ticks, fracs = collections.defaultdict(list), collections.defaultdict(list)
            for d in xs:
                t = close_trace(Trace.from_dict(d))
                if cond == "train_draws":
                    arr = Arrival(rng.choice(PROCS), rng.choice(RHOS), seed=rng.randrange(1 << 30))
                    if arr.kind == "speech":
                        arr.pause_clause, arr.pause_sentence = 3.0 / arr.rho, 8.0 / arr.rho
                else:
                    arr = Arrival("constant", float(cond[3:]))
                cl = d["source"].get("cut_lines")
                kind = "sd2" if cl is None else ("full" if cl[0] == cl[1] else "mid")
                try:
                    o = event_offset(t, tok, R, arr, rng.randrange(1 << 30))
                except ValueError:
                    continue
                if o is None:
                    continue
                x, n_before = o
                src, row = d["id"].split("/")[1].replace("cut", ""), int(d["id"].split("/")[2])
                if kind == "sd2" and op in ("o3", "null_o3"):
                    den = n_before
                elif kind == "sd2":
                    den = len(tok.tk.encode("".join(g["text"] for g in d["streams"][-1]["segments"])))
                else:
                    den = full.get((src, row))
                for k in (kind, "all"):
                    ticks[k].append(x)
                    if den:
                        fracs[k].append(n_before / den if x >= 0 else -1.0)  # -1: event before the first output
            res["train"][f"{op} {cond}"] = {k: dict(ticks=summary(ticks[k]), frac=summary(fracs[k]),
                                                    bins=bins(fracs[k])) for k in ticks}
    for m in a.evals:
        for c in ("o3_d80", "o1_endq_d0", "o1_mid_d0"):
            for rho in ("1.0", "0.1"):
                e = eval_fracs(m, c, rho)
                if e is None:
                    continue
                fs = [f for _, f in e.values() if f is not None]
                res["eval"][f"{m} {c} rho{rho}"] = dict(ticks=summary([x for x, _ in e.values()]), frac=summary(fs),
                                                        bins=bins(fs))
    json.dump(res, open(a.out, "w"), indent=1)
    for side in ("train", "eval"):
        for k, v in res[side].items():
            print(side, k, json.dumps(v))


if __name__ == "__main__":
    main()
