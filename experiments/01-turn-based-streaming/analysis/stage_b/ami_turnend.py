"""AMI turn-end prediction at dialogue-act boundaries (paper motivation, CPU only).

Data: the AMI manual annotations (see docs/data.md). Only the meetings with dialogue-act annotation are used,
so all three models see the same boundaries. Boundary = the end of a dialogue act inside a speaker's speech. Label =
the boundary ends the speaker's turn: the next word of anyone belongs to another speaker's turn, with the
backchannel rule of ami_pauses.py (runs of <= 2 words / <= 1 s between two runs of the same other speaker do not
take the floor).
Features:
  pause    ticks (200 ms) from the boundary's last word to the next word of anyone (negative = overlap = 0)
  content  dialogue-act type (AMI da-types, 15 + unknown), the DA's ending punctuation (. ? ! or none), log length
           in words
Models, with meeting-level 5-fold cross-validation (GroupKFold): (a) pause only, isotonic regression (direction
learned); (b) content only, logistic regression; (c) both, logistic regression on content plus one-hot pause bins
(0..10, >10). AUC and log loss on the held-out folds.
h(k) curves, split by question (DA type el.* or ending "?"):
  observed   P(turn end | the pause to the next word >= k ticks), human-human
  assistant  h_c(k) = pi_c / (pi_c + (1 - pi_c) S_within,c(k)): the silence after a real end does not stop
             (the user waits), pi_c = P(turn end | boundary of class c), S_within,c from within-turn boundaries
Bias of (a): in AMI the gap after a turn end is cut short by the next speaker (median end-of-turn gap 0 ticks), so
long pauses occur mostly inside turns. The pause model learns "short pause = end", the opposite of what an assistant
sees, and its AUC measures the next speaker's reaction time, not when the speaker stopped.
Usage: $VLLM_PYTHON -I analysis/stage_b/ami_turnend.py AMI_DIR OUT.json
"""

import collections
import glob
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

from turnstream.data.ami.pauses import BC_SEC, BC_WORDS, TAU

NS = "{http://nite.sourceforge.net/}"


def da_types(src):
    out = {}
    for e in ET.parse(os.path.join(src, "ontologies", "da-types.xml")).getroot().iter():
        i = e.get(NS + "id")
        if i and e.get("name"):
            out[i] = e.get("name")
    return out


def load(src, meeting, types):
    words, pos = [], {}
    for f in glob.glob(os.path.join(src, "words", f"{meeting}.*.words.xml")):
        spk = os.path.basename(f).split(".")[1]
        seq = []
        for e in ET.parse(f).getroot():
            if not e.tag.endswith("w"):
                continue
            try:
                s, t = float(e.get("starttime")), float(e.get("endtime"))
            except (TypeError, ValueError):
                continue
            seq.append(dict(id=e.get(NS + "id"), s=s, t=t, spk=spk, txt=(e.text or "").strip(), punc=e.get("punc") == "true"))
        for k, w in enumerate(seq):
            pos[w["id"]] = (spk, k)
        words.append(seq)
    flat = sorted([w for seq in words for w in seq if not w["punc"]], key=lambda w: (w["s"], w["t"]))
    bys = {seq[0]["spk"]: seq for seq in words if seq}
    das = []
    for f in glob.glob(os.path.join(src, "dialogueActs", f"{meeting}.*.dialog-act.xml")):
        for d in ET.parse(f).getroot():
            ty, ch = "unknown", None
            for c in d:
                if c.get("role") == "da-aspect":
                    m = re.search(r"id\((\w+)\)", c.get("href", ""))
                    ty = types.get(m.group(1), "unknown") if m else "unknown"
                elif c.tag == NS + "child":
                    ch = c.get("href")
            if not ch:
                continue
            ids = re.findall(r"id\(([^)]+)\)", ch)
            if not ids or ids[-1] not in pos:
                continue
            spk, k_end = pos[ids[-1]]
            k0 = pos[ids[0]][1] if ids[0] in pos else k_end
            seq = bys[spk]
            span = [w for w in seq[k0:k_end + 1] if not w["punc"]]
            if not span:
                continue
            punct = next((w["txt"] for w in seq[k_end + 1:k_end + 2] if w["punc"]), "")
            if seq[k_end]["punc"]:
                punct = seq[k_end]["txt"]
            das.append(dict(spk=spk, last=span[-1], n=len(span), type=ty, punct=punct if punct in ".?!" else ""))
    return flat, das


def turn_ends(flat):
    runs = []
    for w in flat:
        if runs and runs[-1][0]["spk"] == w["spk"]:
            runs[-1].append(w)
        else:
            runs.append([w])
    keep = [r for i, r in enumerate(runs) if not (len(r) <= BC_WORDS and r[-1]["t"] - r[0]["s"] <= BC_SEC and 0 < i < len(runs) - 1
                                                and runs[i - 1][0]["spk"] == runs[i + 1][0]["spk"] != r[0]["spk"])]
    turns = []
    for r in keep:
        if turns and turns[-1][0]["spk"] == r[0]["spk"]:
            turns[-1].extend(r)
        else:
            turns.append(list(r))
    return {tr[-1]["id"] for tr in turns[:-1]}


def main():
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    src, out = sys.argv[1], sys.argv[2]
    types = da_types(src)
    meetings = sorted({os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(src, "dialogueActs", "*.dialog-act.xml"))})
    rows = []
    for m in meetings:
        flat, das = load(src, m, types)
        if not das:
            continue
        ends = turn_ends(flat)
        order = {w["id"]: i for i, w in enumerate(flat)}
        for d in das:
            i = order.get(d["last"]["id"])
            if i is None or i + 1 >= len(flat):
                continue
            nxt = next((w for w in flat[i + 1:] if w["s"] >= d["last"]["s"]), None)
            if nxt is None:
                continue
            g = max(0.0, nxt["s"] - d["last"]["t"])
            rows.append(dict(meeting=m, end=d["last"]["id"] in ends, ticks=min(50, int(round(g / TAU))), type=d["type"],
                             punct=d["punct"], n=d["n"], q=d["type"].startswith("el.") or d["punct"] == "?"))
    y = np.array([r["end"] for r in rows], dtype=int)
    groups = np.array([r["meeting"] for r in rows])
    tlist = sorted({r["type"] for r in rows})
    plist = ["", ".", "?", "!"]

    def content(r):
        v = [0.0] * (len(tlist) + len(plist) + 1)
        v[tlist.index(r["type"])] = 1
        v[len(tlist) + plist.index(r["punct"])] = 1
        v[-1] = math.log(r["n"])
        return v

    def pbins(r):
        v = [0.0] * 12
        v[min(r["ticks"], 11)] = 1
        return v
    Xc = np.array([content(r) for r in rows])
    Xp = np.array([r["ticks"] for r in rows], dtype=float)
    Xb = np.hstack([Xc, np.array([pbins(r) for r in rows])])
    res = {}
    for name in ("a_pause", "b_content", "c_both"):
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(Xc, y, groups):
            if name == "a_pause":
                m = IsotonicRegression(increasing="auto", out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(Xp[tr], y[tr])
                pred[te] = m.predict(Xp[te])
            else:
                X = Xc if name == "b_content" else Xb
                m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
                pred[te] = m.predict_proba(X[te])[:, 1]
        pred = np.clip(pred, 1e-4, 1 - 1e-4)
        res[name] = dict(auc=round(float(roc_auc_score(y, pred)), 4), log_loss=round(float(log_loss(y, pred)), 4))
    base = y.mean()
    res["base_rate_log_loss"] = round(float(log_loss(y, np.full(len(y), base))), 4)
    iso = IsotonicRegression(increasing="auto").fit(Xp, y)
    res["a_pause_direction"] = "increasing" if iso.increasing_ else "decreasing"
    curves = {}
    for lab, sel in (("question", [r for r in rows if r["q"]]), ("not_question", [r for r in rows if not r["q"]])):
        n = len(sel)
        pi = sum(r["end"] for r in sel) / n
        within = [r["ticks"] for r in sel if not r["end"]]
        obs, asst = [], []
        for k in range(16):
            ge = [r for r in sel if r["ticks"] >= k]
            obs.append(round(sum(r["end"] for r in ge) / len(ge), 4) if ge else None)
            s = sum(t >= k for t in within) / len(within) if within else 0.0
            asst.append(round(pi / (pi + (1 - pi) * s), 4))
        curves[lab] = dict(n=n, pi=round(pi, 4), observed=obs, assistant=asst,
                           kstar_08=next((k for k, x in enumerate(asst) if x >= 0.8), None))
    res.update(boundaries=len(rows), meetings=len(set(groups)), turn_end_rate=round(float(base), 4), h=curves,
               question_share=round(sum(r["q"] for r in rows) / len(rows), 4))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
