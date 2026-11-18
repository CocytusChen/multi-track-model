"""T7 no-reply diagnosis of sa_e_c1dv on vad2. Hypothesis: with k_cc 5, a correction that arrives
within 5 ticks of the completing round (the question) overlaps the answer tick, and the training data has no example of
"answer after the event when the event lands inside the wait".

PART=eval (plain python): per run and prompt, from the T7 records (all 300 items are question-at-end + a real
  correction, i.e. o1_endq in the data's terms). t_c = corr_gap + 1 = ticks from the question round to the correction
  round. Per t_c: n, no-reply share, accuracy. For each no-reply episode: the first round from the question on whose
  think states an answer (relative to the question and to the correction: before / at / after), and whether that
  answer is the corrected gold, the pre-correction answer (the 'none' branch), or other.
PART=data (training venv): the c1dvu mix's event traces rendered as in training (Arrival seed 3, as the pre-training
  audit), per op: the event's tick after the question round t_e, the first answer's tick after the question, the share
  of traces whose event arrives at or before the first answer (event inside the wait), the re-answer tick after the
  event, and '[wait]-after-answer' rounds (from the question on, a [wait] round whose think already states an answer).
Usage: PART=eval python -m analysis.stage_c.t7_wait_diag RUN_DIR [RUN_DIR ...]   (relative to $TURNSTREAM_ROOT/runs)
       PART=data TURNSTREAM_PAUSE_PMF=vad2 $TRAIN_PYTHON -m analysis.stage_c.t7_wait_diag TOKENIZER_DIR MIX
"""

from __future__ import annotations

import collections
import json
import os
import re
import statistics
import sys
from turnstream.paths import ROOT, hf_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
ANS = re.compile(r"(?:answer is|answer:|answer remains|boxed\{)\s*\$?\\?\s*(-?[\d,]*\.?\d+)", re.I)
P = re.compile(r"^\[pause( \d+)?\]$")


def think_answer(t: str):
    m = ANS.findall(t or "")
    return m[-1].replace(",", "").rstrip(".") if m else None


def norm(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def bucket(t):
    return str(t) if t <= 7 else "8+"


def part_eval(runs):
    G = {}
    for l in open(os.path.join(S, "data", "cf", "t7", "groups.jsonl")):
        g = json.loads(l)
        G[g["id"]] = g
    for run in runs:
        for p in ("livemind_tp", "default_p"):
            f = os.path.join(S, "runs", run, f"{p}_t7", "records.jsonl")
            if not os.path.exists(f):
                continue
            rs = [json.loads(l) for l in open(f)]
            by = collections.defaultdict(list)
            nr = []
            for r in rs:
                T, c0, tc = r["turns"], r["complete"], r["corr_gap"] + 1
                ce = c0 + tc
                first = next((i for i, t in enumerate(T) if t["out"].strip()), None)
                none = first is None or first < c0 or first - r["true_end"] > 25
                pre = norm(next(b for b in G[r["group"]]["branches"] if b["src"] == "none")["a_tgt"])
                by[bucket(tc)].append((none, r))
                if first is None:
                    ta = next(((i, think_answer(T[i]["think"])) for i in range(c0, len(T)) if think_answer(T[i]["think"])),
                              (None, None))
                    v = norm(ta[1])
                    nr.append(dict(tc=tc, ta_q=None if ta[0] is None else ta[0] - c0,
                                   ta_c=None if ta[0] is None else ta[0] - ce,
                                   val="none" if v is None else ("gold" if v == norm(r["gold"]) else
                                                                 ("pre-correction" if v == pre else "other"))))
            print(f"\n== {run} {p}: T7 by correction arrival t_c (ticks after the question round)")
            print("| t_c | n | no reply % | first reply after the correction, median tick |")
            print("|---|---|---|---|")
            for k in [str(i) for i in range(1, 8)] + ["8+"]:
                xs = by.get(k, [])
                if not xs:
                    continue
                d = [next(i for i, t in enumerate(r["turns"]) if t["out"].strip()) - (r["complete"] + r["corr_gap"] + 1)
                     for nn, r in xs if not nn]
                print(f"| {k} | {len(xs)} | {100 * sum(nn for nn, _ in xs) / len(xs):.1f} | "
                      f"{statistics.median(d) if d else '-'} |")
            le5 = [nn for k, xs in by.items() for nn, _ in xs if k in ("1", "2", "3", "4", "5")]
            gt5 = [nn for k, xs in by.items() for nn, _ in xs if k not in ("1", "2", "3", "4", "5")]
            print(f"t_c <= 5: n {len(le5)}, no reply {100 * sum(le5) / max(1, len(le5)):.1f}%; "
                  f"t_c > 5: n {len(gt5)}, no reply {100 * sum(gt5) / max(1, len(gt5)):.1f}%")
            if nr:
                n = len(nr)
                rel = collections.Counter("no answer in think" if x["ta_c"] is None else
                                          ("before the correction" if x["ta_c"] < 0 else
                                           ("at the correction round" if x["ta_c"] == 0 else "after the correction"))
                                          for x in nr)
                tq = collections.Counter("-" if x["ta_q"] is None else ("< 5" if x["ta_q"] < 5 else ">= 5") for x in nr)
                print(f"no-reply episodes {n}: think states an answer {dict(rel)}; tick after the question {dict(tq)}; "
                      f"value {dict(collections.Counter(x['val'] for x in nr))}; t_c {dict(sorted(collections.Counter(bucket(x['tc']) for x in nr).items()))}")


def part_data(tokdir, mix):
    from transformers import AutoTokenizer

    from turnstream.arrival import Arrival
    from turnstream.pauses import PMF_NAME
    from turnstream.render.core import Tok
    from turnstream.render.event import render_event
    from turnstream.trace import Trace
    tok = Tok(AutoTokenizer.from_pretrained(tokdir, **hf_kw(tokdir)))
    st = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(os.path.join(S, "data", "sa", f"coldstart_{mix}_mix.jsonl")):
        d = json.loads(l)
        op = (d.get("source") or {}).get("op")
        if op in (None, "plain"):
            continue
        R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=3)).meta["rounds"]
        users = [r["user"].strip() for r in R]
        text = [i for i, u in enumerate(users) if not P.match(u)]
        ans = [i for i, r in enumerate(R) if r["out"].replace("[wait]", "").strip()]
        x = st[op]
        x["n"].append(1)
        if op.endswith("mid"):  # the event is mid-question: answer tick after the last input only
            if ans:
                x["a_last"].append(ans[0] - text[-1])
            continue
        if len(text) < 2 or not ans:
            x["skip"].append(1)
            continue
        qi, ei = text[-2], text[-1]
        a1 = ans[0]
        x["t_e"].append(ei - qi)
        x["a1_q"].append(a1 - qi)
        x["inside"].append(ei <= a1)
        a2 = next((i for i in ans if i > ei), None)
        x["a2_e"].append(None if a2 is None else a2 - ei)
        x["wait_after_think_answer"].append(sum(1 for i in range(qi, len(R)) if R[i]["out"].strip() == "[wait]"
                                                and think_answer(R[i]["think"])))
    print(f"mix {mix}, pmf {PMF_NAME}, Arrival seed 3")
    print("| op | traces | event tick after the question: min / median / share <= 5 | first answer tick after the question "
          "(values) | event at or before the first answer | re-answer tick after the event (values) | [wait] rounds whose "
          "think states an answer (traces with any) |")
    print("|---|---|---|---|---|---|---|")
    for op, x in sorted(st.items()):
        n = len(x["n"])
        if op.endswith("mid"):
            print(f"| {op} | {n} | (mid event) | after the last input: {dict(sorted(collections.Counter(x['a_last']).items()))} | | | |")
            continue
        te, a1, a2 = x["t_e"], x["a1_q"], [v for v in x["a2_e"] if v is not None]
        w = x["wait_after_think_answer"]
        print(f"| {op} | {n} | {min(te)} / {statistics.median(te)} / {100 * sum(t <= 5 for t in te) / len(te):.1f}% | "
              f"{dict(sorted(collections.Counter(a1).items()))} | {sum(x['inside'])} | "
              f"{dict(sorted(collections.Counter(a2).items()))} (none {sum(v is None for v in x['a2_e'])}) | "
              f"{sum(w)} ({sum(v > 0 for v in w)}) |")


if __name__ == "__main__":
    if os.environ.get("PART") == "data":
        part_data(sys.argv[1], sys.argv[2])
    else:
        part_eval(sys.argv[1:])
