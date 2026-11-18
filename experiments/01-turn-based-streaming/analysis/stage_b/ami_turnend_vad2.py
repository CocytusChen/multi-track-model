"""B2 turn-end analysis redone on the VAD-measured AMI meetings (analysis only, CPU).

Same dialogue-act boundaries, labels, features, models and meeting-level 5-fold CV as analysis/stage_b/ami_turnend.py,
restricted to the VAD meetings that have dialogue-act annotation. Each DA boundary is matched to a boundary of
the VAD run (data/stage_b/ami_vad2_silero.jsonl) by meeting, speaker and the last word's start time: a within-turn DA
boundary to a within_sent record, a turn-end DA boundary to an end_turn record. Unmatched boundaries are counted and
left out of the matched set.
Pause measures (ticks of 200 ms, capped at 50):
  old        the aligned gap to the next word of anyone (ami_turnend.py), on both sides
  vad2       within-turn side: the vad2 pause (mean of smoothed energy and Silero, as the vad2 pmf); turn-end side:
             the old aligned gap (vad2 for the within-turn side)
  vad2_both  sensitivity: the turn-end side also by VAD (the end_turn record's mean of energy and Silero)
Reported per measure: AUC / log loss of (a) pause only (isotonic), (b) content only (logistic), (c) both; the old
measure also on all DA boundaries of these meetings. And the assistant-side hazard h_c(k) =
pi_c / (pi_c + (1 - pi_c) S_within,c(k)) for k = 1, 3, 5, 8, 16, classes question / not question.
Setting note: the human turn-end gap is the next speaker's reaction time, not the censored silence an assistant faces;
only h_c(k) uses the assistant's setting (the silence after a real end continues).
Usage: $VLLM_PYTHON -I analysis/stage_b/ami_turnend_vad2.py AMI_DIR VAD2_SILERO.jsonl PLAN.json OUT.json
"""

import collections
import glob
import json
import math
import os
import sys

from turnstream.data.ami.pauses import TAU

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the sibling script (run with -I: no script dir)
from ami_turnend import da_types, load, turn_ends  # noqa: E402

KS = (1, 3, 5, 8, 16)


def tk(g):
    return min(50, int(round(max(0.0, g) / TAU)))


def main():
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    src, vpath, plan, out = sys.argv[1:5]
    vad_meetings = set(json.load(open(plan))["meetings"])
    V = {}
    for l in open(vpath):
        b = json.loads(l)
        V.setdefault((b["kind"], b["meeting"], b["spk"], round(b["w0"], 3)), (b["vad_s"] + b["silero"]) / 2)
    types = da_types(src)
    da_meetings = {os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(src, "dialogueActs", "*.dialog-act.xml"))}
    meetings = sorted(vad_meetings & da_meetings)
    rows, unmatched = [], collections.Counter()
    for m in meetings:
        flat, das = load(src, m, types)
        ends = turn_ends(flat)
        order = {w["id"]: i for i, w in enumerate(flat)}
        for d in das:
            i = order.get(d["last"]["id"])
            if i is None or i + 1 >= len(flat):
                continue
            nxt = next((w for w in flat[i + 1:] if w["s"] >= d["last"]["s"]), None)
            if nxt is None:
                continue
            end = d["last"]["id"] in ends
            g = max(0.0, nxt["s"] - d["last"]["t"])
            kind = "end_turn" if end else "within_sent"
            v = V.get((kind, m, d["spk"], round(d["last"]["s"], 3)))
            if v is None:
                unmatched[kind] += 1
            rows.append(dict(meeting=m, end=end, old=tk(g), vad=None if v is None else tk(v), type=d["type"],
                             punct=d["punct"], n=d["n"], q=d["type"].startswith("el.") or d["punct"] == "?"))
    tlist = sorted({r["type"] for r in rows})
    plist = ["", ".", "?", "!"]

    def content(r):
        v = [0.0] * (len(tlist) + len(plist) + 1)
        v[tlist.index(r["type"])] = 1
        v[len(tlist) + plist.index(r["punct"])] = 1
        v[-1] = math.log(r["n"])
        return v

    def fit(sel, ticks):
        y = np.array([r["end"] for r in sel], dtype=int)
        groups = np.array([r["meeting"] for r in sel])
        Xc = np.array([content(r) for r in sel])
        Xp = np.array(ticks, dtype=float)
        Xb = np.hstack([Xc, np.eye(12)[np.minimum(np.array(ticks), 11)]])
        res = {}
        for name in ("a_pause", "b_content", "c_both"):
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(Xc, y, groups):
                if name == "a_pause":
                    mdl = IsotonicRegression(increasing="auto", out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(Xp[tr], y[tr])
                    pred[te] = mdl.predict(Xp[te])
                else:
                    mdl = LogisticRegression(max_iter=2000).fit(Xc[tr] if name == "b_content" else Xb[tr], y[tr])
                    pred[te] = mdl.predict_proba(Xc[te] if name == "b_content" else Xb[te])[:, 1]
            pred = np.clip(pred, 1e-4, 1 - 1e-4)
            res[name] = dict(auc=round(float(roc_auc_score(y, pred)), 4), log_loss=round(float(log_loss(y, pred)), 4))
        res["base_rate_log_loss"] = round(float(log_loss(y, np.full(len(y), y.mean()))), 4)
        res["a_pause_direction"] = "increasing" if IsotonicRegression(increasing="auto").fit(Xp, y).increasing_ else "decreasing"
        h = {}
        for lab, qq in (("question", True), ("not_question", False)):
            idx = [j for j, r in enumerate(sel) if r["q"] == qq]
            pi = sum(sel[j]["end"] for j in idx) / len(idx)
            within = [ticks[j] for j in idx if not sel[j]["end"]]
            S = {k: sum(t >= k for t in within) / len(within) for k in KS}
            h[lab] = dict(n=len(idx), pi=round(pi, 4), S_within={k: round(S[k], 4) for k in KS},
                          h={k: round(pi / (pi + (1 - pi) * S[k]), 4) for k in KS})
        return dict(n=len(sel), turn_end_rate=round(float(y.mean()), 4), **res, assistant_h=h)

    matched = [r for r in rows if r["vad"] is not None]
    res = dict(meetings=len(meetings), meetings_vad=len(vad_meetings), boundaries=len(rows), matched=len(matched),
               unmatched=dict(unmatched),
               old_all=fit(rows, [r["old"] for r in rows]),
               old_matched=fit(matched, [r["old"] for r in matched]),
               vad2_matched=fit(matched, [r["vad"] if not r["end"] else r["old"] for r in matched]),
               vad2_both_matched=fit(matched, [r["vad"] for r in matched]))
    json.dump(res, open(out, "w"), indent=1)
    print(f"meetings {res['meetings']} of {res['meetings_vad']} VAD meetings have DA annotation; DA boundaries "
          f"{res['boundaries']}, matched to a VAD boundary {res['matched']} (unmatched {res['unmatched']})")
    print("\n| set / measure | n | end rate | (a) pause AUC / LL | (b) content AUC / LL | (c) both AUC / LL | base LL | "
          "content - pause AUC | (a) direction |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in ("old_all", "old_matched", "vad2_matched", "vad2_both_matched"):
        x = res[k]
        print(f"| {k} | {x['n']} | {x['turn_end_rate']:.3f} | " + " | ".join(f"{x[m]['auc']:.3f} / {x[m]['log_loss']:.3f}"
              for m in ("a_pause", "b_content", "c_both")) + f" | {x['base_rate_log_loss']:.3f} | "
              f"{x['b_content']['auc'] - x['a_pause']['auc']:+.3f} | {x['a_pause_direction']} |")
    print("\nassistant-side P(done | class, silent >= k) = pi / (pi + (1 - pi) S_within(k))")
    print("| measure | class | n | pi | " + " | ".join(f"S_w({k})" for k in KS) + " | " + " | ".join(f"h({k})" for k in KS) + " |")
    print("|---|---|---|---|" + "---|" * (2 * len(KS)))
    for k in ("old_all", "old_matched", "vad2_matched"):
        for lab, x in res[k]["assistant_h"].items():
            print(f"| {k} | {lab} | {x['n']} | {x['pi']:.3f} | " + " | ".join(f"{x['S_within'][j]:.3f}" for j in KS) + " | "
                  + " | ".join(f"{x['h'][j]:.3f}" for j in KS) + " |")


if __name__ == "__main__":
    main()
