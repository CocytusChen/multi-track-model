"""Time-budget statistic for the real-time step (CPU only). How far today's event-driven traces and eval
episodes would fall behind if compute were timed.

Timeline: the user speaks at RATE words/s. A user-text round of w words is complete at the end of its speech, which
takes w / RATE s; a pause round ([pause] / [pause k]) is one tick of 0.2 s. So round i "arrives" at A_i (cumulative).
Compute: the model generates round i's tokens (think + reply, n_tok) at V tokens/s, starting at
S_i = max(A_i, F_{i-1}), F_i = S_i + n_tok_i / V (prefill ignored; one stream, no batching).
Reported per task and V:
  overrun     share of user-text rounds before the last input whose think (n_think / V, started at A_i, no backlog)
              does not finish before the next user-text round arrives; and the same with the backlog (F_i > A_next).
  backlog     the accumulated lag when the user stops: max(0, F_{e-1} - A_e), e = the last input round (true end);
              median and p90, s.
  to_answer   backlog + the answer's think (n_think of rounds e .. the first reply round), i.e. the time from the end
              of speech until the answer's first reply token could start; median and p90, s. Clean episodes only
              (first reply at or after the completing round, within K_max).
PART=eval (vLLM venv, TURNSTREAM_PAUSE_PMF as the run): RUN_DIR [RUN_DIR ...] (relative to $TURNSTREAM_ROOT/runs, e.g.
  sa_e_c1dv/c_pause_vad2); the eval rounds are rebuilt with pause_probe.build_specs (same seed / pmf), n_tok and
  n_think from the records.
PART=data (training venv, TURNSTREAM_PAUSE_PMF=vad2): TOKENIZER_DIR MIX; the mix's pause-rendered traces (Arrival seed 3),
  tokens counted with the tokenizer (think + reply text per round).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys
from turnstream.paths import ROOT, hf_kw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
RATE, TICK, VS = 2.5, 0.2, (30, 50, 100)
P = re.compile(r"^\[pause( \d+)?\]$")
SETS = ("gsm8k", "t7", "squad", "general", "ifeval", "ifeval1", "math500", "qfirst")


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))] if v else float("nan")


def episode(users, n_tok, n_think, e, f, V):
    """users: round user texts; e: the last input round; f: the first reply round (or None)."""
    A, t = [], 0.0
    for u in users:
        t += TICK if P.match(u.strip()) else len(u.split()) / RATE
        A.append(t)
    text = [i for i, u in enumerate(users) if not P.match(u.strip()) and i <= e]
    F, fin = [], 0.0
    for i in range(len(users)):
        fin = max(A[i], fin) + n_tok[i] / V
        F.append(fin)
    over = over_b = 0
    for a, b in zip(text, text[1:]):
        over += n_think[a] / V > A[b] - A[a]
        over_b += F[a] > A[b]
    backlog = max(0.0, (F[e - 1] if e > 0 else 0.0) - A[e])
    ans = None
    if f is not None and f >= e:
        ans = backlog + sum(n_think[e:f + 1]) / V
    return len(text) - 1, over, over_b, backlog, ans


def report(rows):
    print("| task | V tok/s | episodes | text rounds | overrun (no backlog) | overrun (with backlog) | backlog median / p90 s "
          "| to answer median / p90 s (clean n) |")
    print("|---|---|---|---|---|---|---|---|")
    for task in sorted(rows):
        if rows[task].get("skipped"):
            print(f"| {task} | (skipped: {len(rows[task]['skipped'])} overflow episodes ending before the true end) | | | | | | |")
        for V in VS:
            R = rows[task][V]
            nr = sum(x[0] for x in R)
            bl = [x[3] for x in R]
            an = [x[4] for x in R if x[4] is not None]
            print(f"| {task} | {V} | {len(R)} | {nr} | {100 * sum(x[1] for x in R) / max(1, nr):.1f}% | "
                  f"{100 * sum(x[2] for x in R) / max(1, nr):.1f}% | {statistics.median(bl):.1f} / {q(bl, .9):.1f} | "
                  f"{statistics.median(an) if an else float('nan'):.1f} / {q(an, .9):.1f} ({len(an)}) |")


def part_eval(runs):
    from turnstream.eval import pause_probe as pp
    from turnstream.pauses import PMF_NAME
    for run in runs:
        rows = collections.defaultdict(lambda: collections.defaultdict(list))
        for st in SETS:
            f = os.path.join(S, "runs", run, f"livemind_tp_{st}", "records.jsonl")
            if not os.path.exists(f):
                continue
            info = json.load(open(os.path.join(os.path.dirname(f), "run_info.json")))
            specs = {s["eid"]: s for s in pp.build_specs(argparse.Namespace(set=st, sys="livemind_tp", pauses="ami",
                                                                            seed=info.get("seed", 0), limit=0,
                                                                            within=info.get("within", "ami")))}
            for l in open(f):
                r = json.loads(l)
                sp = specs[r["eid"]]
                T = r["turns"]
                users = (list(sp["rounds"]) + ["[pause]"] * len(T))[: len(T)]
                e, c0 = r["true_end"], r.get("complete", r["true_end"])
                if e >= len(T):  # an overflow episode that stopped before its true end: skipped (counted)
                    rows[st]["skipped"].append(1)
                    continue
                first = next((i for i, t in enumerate(T) if t["out"].strip()), None)
                clean = first is not None and first >= c0 and first - r["true_end"] <= 25
                for V in VS:
                    rows[st][V].append(episode(users, [t.get("n_tok", 0) for t in T], [t.get("n_think", 0) for t in T], e,
                                               first if clean else None, V))
        print(f"\n== eval {run} (livemind_tp; pmf {PMF_NAME}; speech {RATE} words/s, tick {TICK} s)")
        report(rows)


def part_data(tokdir, mix):
    from transformers import AutoTokenizer

    from turnstream.arrival import Arrival
    from turnstream.pauses import PMF_NAME
    from turnstream.render.core import Tok
    from turnstream.render.event import render_event
    from turnstream.trace import Trace
    hf = AutoTokenizer.from_pretrained(tokdir, **hf_kw(tokdir))
    tok = Tok(hf)
    ln = lambda s: len(hf(s, add_special_tokens=False)["input_ids"]) if s else 0  # noqa: E731
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(os.path.join(S, "data", "sa", f"coldstart_{mix}_mix.jsonl")):
        d = json.loads(l)
        src = d.get("source") or {}
        if not src.get("pause_render"):
            continue
        R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=3)).meta["rounds"]
        users = [r["user"] for r in R]
        th = [ln(r["think"]) + 4 for r in R]  # + <think> </think> and newlines
        nt = [th[i] + ln(r["out"]) for i, r in enumerate(R)]
        text = [i for i, u in enumerate(users) if not P.match(u.strip())]
        first = next((i for i, r in enumerate(R) if r["out"].replace("[wait]", "").strip()), None)
        e = max([i for i in text if first is None or i <= first] or [text[-1]])
        task = src.get("op") if src.get("op") not in (None, "plain") else (d.get("task") or "plain")
        task = f"{d.get('task', '?')}/{task}" if src.get("op") else (d.get("task") or "?")
        for V in VS:
            rows[task][V].append(episode(users, nt, th, e, first, V))
    print(f"\n== training data {mix} (pmf {PMF_NAME}, Arrival seed 3; speech {RATE} words/s, tick {TICK} s)")
    report(rows)


if __name__ == "__main__":
    if os.environ.get("PART") == "data":
        part_data(sys.argv[1], sys.argv[2])
    else:
        part_eval(sys.argv[1:])
