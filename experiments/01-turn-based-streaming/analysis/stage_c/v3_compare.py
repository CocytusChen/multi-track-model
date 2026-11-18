"""sa_c1dirlu_v3 against the sa_c1dirlu two-seed mean (fixed in advance; reward v3 final, docs/method.md).
Per prompt (livemind_tp, default_p), at one checkpoint subdir (c_pause_ck50 / c_pause_final):
  - MATH500: think median (tokens, summed over an item's rounds, as math_diag) >= the reference's; accuracy not lower
    than the reference beyond the 3.5 gate.
  - general / IFEval reply length (tokens of the first reply from the completing round on; median and mean): not
    shorter than the reference by more than 10% (reported).
  - timing: qfirst preC / noR / acc_struct, general preC, ifeval1 first-reply-at-16+ share. "Within the seed spread"
    = |v3 - ref mean| <= |ref s0 - ref s1|; reported either way.
  - retention gates vs c1di (GSM8K 1.4, T7 4.2, MATH500 3.5, IFEval 3.8, ifeval1 4).
  - filler check on the eval's math sets (GSM8K, MATH500): first reply after the end without a final answer, a later
    reply with one.
Usage: PART=a <vllm venv> / PART=b <training venv: math_verify>  python -m analysis.stage_c.v3_compare SUBDIR
       [V3 REF0 REF1 C1DI]   (defaults sa_c1dirlu_v3 sa_c1dirlu sa_c1dirlu_s1 sa_e_c1di)
"""

from __future__ import annotations

import json
import os
import statistics
import sys

from turnstream.eval import pause_probe as pp
from turnstream.paths import hf_kw, lazy, runs

R = lazy("runs")
GATES = {"gsm8k": ("acc_struct", 1.4), "t7": ("acc_struct", 4.2), "math500": ("acc_post", 3.5),
         "ifeval": ("acc_post", 3.8), "ifeval1": ("acc_post", 4.0)}
_tk = None


def tk():
    global _tk
    if _tk is None:
        from transformers import AutoTokenizer

        from turnstream.prompts import BASE
        _tk = AutoTokenizer.from_pretrained(BASE, **hf_kw(BASE))
    return _tk


def recs(d):
    return [json.loads(l) for l in open(os.path.join(d, "records.jsonl"))]


def think_median(d):
    v = sorted(sum(len(tk().encode(t["think"], add_special_tokens=False)) for t in r["turns"] if t["think"].strip())
               for r in recs(d))
    return v[len(v) // 2]


def reply_len(d):
    v = []
    for r in recs(d):
        c = r.get("complete", r["true_end"])
        o = next((t["out"] for t in r["turns"][c:] if t["out"].strip()), None)
        if o is not None:
            v.append(len(tk().encode(o, add_special_tokens=False)))
    v.sort()
    return v[len(v) // 2], statistics.mean(v)


def late16(d):
    n = h = 0
    for r in recs(d):
        T, c0 = r["turns"], r.get("complete", r["true_end"])
        n += 1
        f = next((i for i, t in enumerate(T) if t["out"].strip()), None)
        h += f is not None and f >= c0 and 16 <= f - c0 <= 25
    return 100 * h / n


def filler(d, task):
    from turnstream.episodes import stream_answer
    n = h = 0
    for r in recs(d):
        e = r["true_end"]
        post = [t["out"] for t in r["turns"][e:] if t["out"].strip()]
        if not post:
            continue
        n += 1
        h += stream_answer([post[0]], task) is None and any(stream_answer([o], task) is not None for o in post[1:])
    return 100 * h / max(1, n), n


def main():
    sub = sys.argv[1]
    v3, r0, r1, c1 = (sys.argv[2:6] if len(sys.argv) > 5 else ["sa_c1dirlu_v3", "sa_c1dirlu", "sa_c1dirlu_s1", "sa_e_c1di"])
    part = os.environ.get("PART", "a")
    D = lambda run, p, st, s=sub: os.path.join(R, run, s, f"{p}_{st}")  # noqa: E731
    P = ("livemind_tp", "default_p")
    print(f"| item | prompt | {v3} | {r0} / {r1} (mean) | seed spread | v3 - mean | reading |")
    print("|---|---|---|---|---|---|---|")

    def row(item, p, f, rule):
        a, b0, b1 = f(v3), f(r0), f(r1)
        m, sp = (b0 + b1) / 2, abs(b0 - b1)
        print(f"| {item} | {p} | {a:.1f} | {b0:.1f} / {b1:.1f} ({m:.1f}) | {sp:.1f} | {a - m:+.1f} | {rule(a, m, sp)} |",
              flush=True)

    within = lambda a, m, sp: "within seed spread" if abs(a - m) <= sp else "outside seed spread"  # noqa: E731
    if part == "b":
        for p in P:
            row("MATH500 think median (tokens)", p, lambda run: think_median(D(run, p, "math500")),
                lambda a, m, sp: "pass (>= ref)" if a >= m else "FAIL (< ref)")
            row("MATH500 acc", p, lambda run: pp.score_dir(D(run, p, "math500"))["acc_post"],
                lambda a, m, sp: "pass" if a - m >= -3.5 else "FAIL (beyond the 3.5 gate)")
            ref = pp.score_dir(os.path.join(R, c1, "c_pause", f"{p}_math500"))["acc_post"]
            a = pp.score_dir(D(v3, p, "math500"))["acc_post"]
            print(f"| gate vs c1di: math500 | {p} | {a - ref:+.1f} | | | | {'pass' if a - ref >= -3.5 else 'FAIL'} |")
            for st, task in (("math500", "gsm8k"), ("gsm8k", "gsm8k")):
                fv = filler(D(v3, p, st), task)
                f0, f1 = filler(D(r0, p, st), task), filler(D(r1, p, st), task)
                print(f"| filler {st} (% of episodes with a reply) | {p} | {fv[0]:.1f} (n {fv[1]}) | {f0[0]:.1f} / "
                      f"{f1[0]:.1f} | | | |")
        return
    for p in P:
        for st in ("general", "ifeval"):
            med = lambda run: reply_len(D(run, p, st))[0]  # noqa: E731
            row(f"{st} reply length median (tokens)", p, med,
                lambda a, m, sp: "pass" if a >= 0.9 * m else "shorter by more than 10%")
            row(f"{st} reply length mean (tokens)", p, lambda run: reply_len(D(run, p, st))[1],
                lambda a, m, sp: "pass" if a >= 0.9 * m else "shorter by more than 10%")
        for st, key, lab in (("qfirst", "pre_completion_reply", "qfirst preC"), ("qfirst", "no_reply", "qfirst noR"),
                             ("qfirst", "acc_struct", "qfirst acc_struct"),
                             ("general", "pre_completion_reply", "general preC"), ("general", "acc_struct", "general acc")):
            row(lab, p, lambda run: pp.score_dir(D(run, p, st))[key], within)
        row("ifeval1 16+ share", p, lambda run: late16(D(run, p, "ifeval1")), within)
        for st in ("gsm8k", "t7", "ifeval", "ifeval1"):
            key, g = GATES[st]
            a = pp.score_dir(D(v3, p, st))[key]
            ref = pp.score_dir(os.path.join(R, c1, "c_pause", f"{p}_{st}"))[key]
            print(f"| gate vs c1di: {st} ({key}) | {p} | {a:.1f} vs {ref:.1f}: {a - ref:+.1f} | | | | "
                  f"{'pass' if a - ref >= -g else 'FAIL'} |", flush=True)


if __name__ == "__main__":
    main()
