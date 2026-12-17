"""Event handling by position in the answer, reaction latency and restart rate (R6c report).

Per model, condition (o3_d80, o1_endq_d0, o1_mid_d0, null_o3_d80) and rho:
  by position  acc / stale (rescored as r4c_table: eq(last_answer) against gold_new / gold_orig) per bin of
               cut_coverage's eval frac: share of the model's own no-event answer written before the event
               (before / early / mid / late / after the final-answer tick); "finished": the model had emitted its
               <|im_end|> before the correction arrived (decode stops there, so it can never respond)
  reaction     share of items with a reaction (first output number that is N2 or new-only after the correction,
               interaction_eval) and its median latency in ticks
  ack_kind     explicit acknowledgements whose acknowledgement line names the new value (value-naming) or not; also
               as counts split by stale / not stale items
  ack_opener   phrasing diversity of the explicit acknowledgements (ack.ack_opener: first 4 words of the line): the
               most common opener, its share, the number of distinct openers
  ack_v2       analysis.interaction.ack.classify of the output from the moment the correction is visible (dense records;
               the whole output if the correction preceded it), also split by stale / not stale items
  restart      the reply after the event re-derives finished work: it repeats at least half of the equations
               ("a op b = c") written before the event (pre-event part has >= 1 equation), or opens with a re-solve
               phrase ("Let's solve", "We are given", "Step 1", ...) in its first 200 characters.
               Records store text only: the split is the first (t_corr + LAM - first output tick) content tokens of
               the re-tokenized text, used only for records whose content ticks are dense (one content token per tick
               from the first; ρ 1 nearly all, ρ 0.1 few).
New-turn protocol (--new_turn): per mode, the finished items are replaced by their records in <cond>_nt<mode>/
(scripts/run_newturn.sh); "stop" is the original stop-at-<|im_end|> run.
Training reference (--traces): the same restart detector on the operator traces of a mix (pre-event lines vs reply).

Usage: python -m analysis.interaction.event_report --models r6c r6b r4ccos --out OUT.json \
           [--traces $RTSTREAM_ROOT/data/traces/ms_sec5_sd3mix.jsonl]
"""

from rtstream import paths as rtpaths

import argparse
import collections
import json
import os
import re
import statistics

from .cut_coverage import BINS, eval_fracs, fbin
from .rescore_last import eq, last_answer

S = rtpaths.root()
E = f"{S}/data/t7/eval"
LAM = 2
EQ = re.compile(r"\d[\d,.]*(?:\s*[-+*/]\s*\(?\d[\d,.]*\)?)+\s*=\s*\d[\d,.]*")
RESOLVE = re.compile(r"let'?s (?:re-?)?(?:solve|calculate|break|work|go|start|recalculate|redo)|we are (?:given|told)|"
                     r"step 1|let me (?:re-?)?(?:solve|calculate|start)|from the beginning|"
                     r"re-?(?:calculate|solve|do|work)", re.I)


def norm(s):
    for a, b in (("\\times", "*"), ("×", "*"), ("\\cdot", "*"), ("\\div", "/"), ("÷", "/"), (" x ", " * ")):
        s = s.replace(a, b)
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def eqs(text):
    return {re.sub(r"[\s,]", "", m.group(0)) for m in EQ.finditer(norm(text))}


def restart(pre, post):
    pe = eqs(pre)
    rep = len(pe & eqs(post)) / len(pe) if pe else None
    return bool(RESOLVE.search(post[:200])) or (rep is not None and rep >= 0.5)


def stats(rs, items, c, fr, fin, tk):
    """acc / stale by position bin (finished: the model ended before the event in the stop-at-<|im_end|> run),
    reaction, restart."""
    from .ack import ack_kind, ack_opener, classify
    pos = collections.defaultdict(lambda: [0, 0, 0])  # n, acc, stale
    rx, rst, n_split = [], [], 0
    ack, ack_by = collections.Counter(), collections.defaultdict(collections.Counter)  # v2 class of the reply
    kinds = collections.Counter()  # explicit acknowledgements: value-naming / value-free
    kinds_by = collections.defaultdict(collections.Counter)  # the same, split by stale / not stale
    openers = collections.Counter()  # explicit acknowledgements: phrasing (first 4 words of the line)
    for r in rs:
        it = items[r["id"]]
        pred = last_answer(r["text"])
        ok = eq(pred, it["gold_orig"] if c.startswith("null") else it["gold_new"])
        st = (not c.startswith("null")) and eq(pred, it["gold_orig"])
        f = fr.get(r["id"], (None, None))[1]
        for b in ("all", "finished" if r["id"] in fin else fbin(f) if f is not None else "unknown"):
            pos[b][0] += 1
            pos[b][1] += ok
            pos[b][2] += st
        if r.get("reaction") is not None:
            rx.append(r["reaction"])
        L = r["latency"]
        if r.get("t_corr") is None or L.get("TNFT") is None or r["id"] in fin:
            continue
        first = L["T_end"] + L["TNFT"]
        if abs(L["n_content"] - (L["T_done"] - first)) > 3:  # not dense: no tick -> token mapping
            continue
        ids = tk.encode(r["text"], add_special_tokens=False)
        k = r["t_corr"] + LAM - first
        if 0 < k < len(ids):
            n_split += 1
            rst.append(restart(tk.decode(ids[:k]), tk.decode(ids[k:])))
        if not c.startswith("null") and k < len(ids):  # the output from the moment the correction is visible
            reply = tk.decode(ids[max(k, 0):])
            cls = classify(reply, head=10 ** 9)
            ack[cls] += 1
            if cls == "explicit":
                kinds[ack_kind(reply, it["N2"])] += 1
                kinds_by["stale" if st else "not stale"][ack_kind(reply, it["N2"])] += 1
                openers[ack_opener(reply)] += 1
            ack_by["stale" if st else "not stale"][cls] += 1
    order = BINS + ("finished", "unknown", "all")
    return dict(
        n=len(rs),
        by_position={b: dict(n=v[0], acc=round(100 * v[1] / v[0], 1), stale=round(100 * v[2] / v[0], 1))
                     for b, v in sorted(pos.items(), key=lambda kv: order.index(kv[0]))},
        reaction=dict(share=round(100 * len(rx) / len(rs), 1), median=statistics.median(rx) if rx else None),
        restart=dict(n=n_split, share=round(100 * sum(rst) / len(rst), 1) if rst else None),
        ack_v2=dict(n=sum(ack.values()), **{k: round(100 * ack[k] / max(1, sum(ack.values())), 1)
                                            for k in ("explicit", "implicit", "silent")}),
        ack_kind=dict(n=sum(kinds.values()), **{k: round(100 * kinds[k] / max(1, sum(kinds.values())), 1)
                                              for k in ("value-naming", "value-free")}),
        ack_v2_by_stale={g: dict(n=sum(v.values()), **{k: round(100 * v[k] / max(1, sum(v.values())), 1)
                                                       for k in ("explicit", "implicit", "silent")})
                         for g, v in ack_by.items()},
        ack_kind_by_stale={g: dict(n=sum(v.values()), **{k: v[k] for k in ("value-naming", "value-free")})
                           for g, v in kinds_by.items()},
        ack_opener=dict(n=sum(openers.values()), distinct=len(openers),
                        top=openers.most_common(1)[0][0] if openers else None,
                        top_share=round(100 * openers.most_common(1)[0][1] / sum(openers.values()), 1) if openers else None,
                        top5=openers.most_common(5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--new_turn", nargs="*", default=["continue", "message"],  # headline first
                    help="also report with the finished items re-decoded under these modes (scripts/run_newturn.sh)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(f"{S}/runs/r4c_close_msg2/final")
    o1 = {json.loads(l)["id"]: json.loads(l) for l in open(f"{S}/data/t7/o1_items.jsonl")}
    nul = {json.loads(l)["id"]: json.loads(l) for l in open(f"{S}/data/t7/null_items.jsonl")}
    res = {}
    for m in a.models:
        for c in ("o3_d80", "o1_endq_d0", "o1_mid_d0", "null_o3_d80"):
            for rho in ("1.0", "0.1"):
                p = f"{E}/{m}/{c}_rho{rho}/records.jsonl"
                if not os.path.exists(p):
                    continue
                items = nul if c.startswith("null") else o1
                fr = eval_fracs(m, c, rho) or {}
                old = [json.loads(l) for l in open(p)]
                fin = {r["id"] for r in old if r.get("t_corr") is not None and r["latency"].get("T_done") is not None
                       and r["latency"]["T_done"] < r["t_corr"]}
                versions = {"stop": old}
                for mode in a.new_turn:
                    q = f"{E}/{m}/{c}_rho{rho}_nt{mode}/records.jsonl"
                    if fin and os.path.exists(q):
                        nt = {r["id"]: r for r in map(json.loads, open(q))}
                        versions[mode] = [nt.get(r["id"], r) for r in old]
                res[f"{m} {c} rho{rho}"] = {v: stats(rs, items, c, fr, fin, tk) for v, rs in versions.items()}
    if a.traces:
        tr = collections.defaultdict(list)
        for l in open(a.traces):
            d = json.loads(l)
            op = d["source"].get("op")
            if op not in ("o3", "null_o3", "o1_mid", "o1_endq", "null_mid", "null_endq"):
                continue
            segs = d["streams"][-1]["segments"]
            user = next(s for s in d["streams"] if s["name"] == "user")["segments"]
            n_user = len(user)
            cl = d["source"].get("cut_lines")
            kind = "sd2" if cl is None else ("full" if cl[0] == cl[1] else "mid")
            pre = "".join(g["text"] for g in segs if g["dep"]["user"] < n_user)
            post = "".join(g["text"] for g in segs if g["dep"]["user"] >= n_user)
            if pre.strip() and post.strip():
                tr[f"{op} {kind}"].append(restart(pre, post))
        res["train"] = {k: dict(n=len(v), restart=round(100 * sum(v) / len(v), 1)) for k, v in sorted(tr.items())}
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
