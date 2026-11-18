"""Two-seed comparison of two RL arms (fixed in advance: the seed replication of the cap
comparison). For each metric and prompt (livemind_tp, default_p): the two-seed mean of arm A and of arm B, the
difference A - B, and the seed-to-seed gap (the larger |s0 - s1| of the two arms). The rule: a difference no larger
than the seed-to-seed gap is not reported as an effect ("within seed noise").
Metrics: qfirst AMI preC / noR / acc_struct; general acc_struct / preC; the ifeval1 first-reply-at-16+
share; MATH500 acc_post. Retention gates vs c1di on the two-seed means (GSM8K 1.4, T7 4.2, MATH500 3.5, IFEval 3.8,
ifeval1 4).
Usage: SETS=... python -m analysis.stage_c.two_seed SUBDIR A_S0 A_S1 B_S0 B_S1 [REF]
       (e.g. c_pause_final sa_c1dirlu sa_c1dirlu_s1 sa_c1dirl sa_c1dirl_s1 sa_e_c1di; REF's rows are under c_pause)
       math500 needs the training venv (math_verify), the rest the vLLM venv (lm-eval).
"""

from __future__ import annotations

import json
import os
import sys

from turnstream.eval import pause_probe as pp
from turnstream.paths import runs

M = {"qfirst": [("acc_struct", "acc"), ("pre_completion_reply", "preC"), ("no_reply", "noR")],
     "general": [("acc_struct", "acc"), ("pre_completion_reply", "preC")],
     "ifeval1": [("acc_post", "acc"), ("late16", "16+ share")],
     "math500": [("acc_post", "acc")],
     "gsm8k": [("acc_struct", "acc")], "t7": [("acc_struct", "acc")], "ifeval": [("acc_post", "acc")]}
GATES = {"gsm8k": 1.4, "t7": 4.2, "math500": 3.5, "ifeval": 3.8, "ifeval1": 4.0}


def late16(d):
    n = h = 0
    for l in open(os.path.join(d, "records.jsonl")):
        r = json.loads(l)
        T, c0 = r["turns"], r.get("complete", r["true_end"])
        n += 1
        f = next((i for i, t in enumerate(T) if t["out"].strip()), None)
        h += f is not None and f >= c0 and 16 <= f - c0 <= 25
    return 100 * h / n


def val(run_dir, p, st, key):
    d = os.path.join(run_dir, f"{p}_{st}")
    if key == "late16":
        return late16(d)
    return pp.score_dir(d)[key]


def main():
    sub, a0, a1, b0, b1 = sys.argv[1:6]
    ref = sys.argv[6] if len(sys.argv) > 6 else None
    R = runs()
    sets = os.environ.get("SETS", "qfirst,general,ifeval1,gsm8k,t7,ifeval").split(",")
    print(f"| set | metric | prompt | {a0} s0 / s1 (mean) | {b0} s0 / s1 (mean) | A - B | seed gap | reading |"
          + (f" A vs {ref} | B vs {ref} |" if ref else ""))
    print("|---|---|---|---|---|---|---|---|" + ("---|---|" if ref else ""))
    for st in sets:
        for key, lab in M[st]:
            for p in ("livemind_tp", "default_p"):
                va = [val(os.path.join(R, x, sub), p, st, key) for x in (a0, a1)]
                vb = [val(os.path.join(R, x, sub), p, st, key) for x in (b0, b1)]
                ma, mb = sum(va) / 2, sum(vb) / 2
                gap = max(abs(va[0] - va[1]), abs(vb[0] - vb[1]))
                diff = ma - mb
                reading = "effect" if abs(diff) > gap else "within seed noise"
                row = (f"| {st} | {lab} | {p} | {va[0]:.1f} / {va[1]:.1f} ({ma:.1f}) | {vb[0]:.1f} / {vb[1]:.1f} "
                       f"({mb:.1f}) | {diff:+.1f} | {gap:.1f} | {reading} |")
                if ref and st in GATES and key in ("acc_struct", "acc_post"):
                    rv = val(os.path.join(R, ref, "c_pause"), p, st, key)
                    g = GATES[st]
                    row += (f" {ma - rv:+.1f} {'pass' if ma - rv >= -g else 'FAIL'} | {mb - rv:+.1f} "
                            f"{'pass' if mb - rv >= -g else 'FAIL'} |")
                elif ref:
                    row += " | |"
                print(row, flush=True)


if __name__ == "__main__":
    main()
