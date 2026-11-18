"""Decision report for the revised AMI pause re-measurement (criteria fixed before measuring; docs/data.md).

(b) energy method with smoothing (vad_s) vs the aligned word gap at across-segment within_sent boundaries with an
    aligned gap > 0.1 s: pass if median |vad_s - aligned| <= 100 ms AND >= 60% within 150 ms. Silero and the padded
    manual gap are shown as context.
(c) Silero vs vad_s on the same-segment within_sent boundaries: pass if q25 / q50 / q75 each within 100 ms AND S(16)
    (share with round(pause / 0.2) >= 16) within 1 point.
Adoption only if (b) and (c) pass: per boundary the mean of Silero and vad_s; pmf over all within_sent boundaries, as
the original pmf. Then: the pmf in 50 ms bins and ticks, P(>= k), theta 0.8 ticks per class, the qfirst frontier; the
end_turn pmf by the same method. If either fails: report and stop (no pmf written).
Usage: $VLLM_PYTHON -m turnstream.data.ami.vad2_report SILERO.jsonl OUT_PMF.json
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys

TAU, KMAX = 0.2, 50
PI = {"cc": 0.567, "nr": 0.171}
KS = (1, 2, 3, 5, 8, 16)


def ticks(g):
    return min(KMAX, max(0, int(round(g / TAU))))


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def main():
    B = [json.loads(l) for l in open(sys.argv[1])]
    W = [b for b in B if b["kind"] == "within_sent"]
    E = [b for b in B if b["kind"] == "end_turn"]
    print(f"boundaries with both measures: within_sent {len(W)}, end_turn {len(E)}")
    ref = [b for b in W if b["seg"] == "cross" and b["aligned"] > 0.1]
    # compared in integer ms: the pauses are 10 ms multiples stored to 3 decimals, and float differences such as
    # 0.10000000000000009 must not fail "<= 100 ms" (fixed before any decision was taken on the float result)
    d = [round(1000 * abs(b["vad_s"] - b["aligned"])) / 1000 for b in ref]
    med, w150 = statistics.median(d), sum(round(1000 * x) <= 150 for x in d) / len(d)
    pass_b = round(1000 * med) <= 100 and w150 >= 0.6
    print(f"\n(b) across-segment, aligned gap > 0.1 s (n {len(ref)}): energy (smoothed) median |VAD - aligned| "
          f"{1000 * med:.0f} ms (<= 100), within 150 ms {100 * w150:.0f}% (>= 60): {'PASS' if pass_b else 'FAIL'}; "
          f"signed median {1000 * statistics.median(b['vad_s'] - b['aligned'] for b in ref):+.0f} ms")
    ds = [abs(b["silero"] - b["aligned"]) for b in ref]
    print(f"   context: Silero median |diff| {1000 * statistics.median(ds):.0f} ms, within 150 ms "
          f"{100 * sum(x <= 0.15 for x in ds) / len(ds):.0f}%, signed {1000 * statistics.median(b['silero'] - b['aligned'] for b in ref):+.0f};"
          f" unsmoothed energy median |diff| {1000 * statistics.median(abs(b['vad'] - b['aligned']) for b in ref):.0f} ms;"
          f" padded manual gap: energy median |diff| {1000 * statistics.median(abs(b['vad_s'] - b['manual']) for b in ref):.0f} ms")
    same = [b for b in W if b["seg"] == "same"]
    qe = [q([b["vad_s"] for b in same], p) for p in (.25, .5, .75)]
    qs_ = [q([b["silero"] for b in same], p) for p in (.25, .5, .75)]
    s16e = 100 * sum(ticks(b["vad_s"]) >= 16 for b in same) / len(same)
    s16s = 100 * sum(ticks(b["silero"]) >= 16 for b in same) / len(same)
    pass_c = all(round(1000 * abs(a - b)) <= 100 for a, b in zip(qe, qs_)) and abs(s16e - s16s) <= 1.0
    print(f"\n(c) same-segment (n {len(same)}): q25 / q50 / q75 energy {' / '.join(f'{1000 * x:.0f}' for x in qe)} ms vs "
          f"Silero {' / '.join(f'{1000 * x:.0f}' for x in qs_)} ms; S(16) energy {s16e:.1f}% vs Silero {s16s:.1f}%: "
          f"{'PASS' if pass_c else 'FAIL'}")
    if not (pass_b and pass_c):
        print("\nADOPTION: NO (a criterion failed). Stop; no pmf written.")
        for name, key in (("energy (smoothed)", "vad_s"), ("Silero", "silero")):
            xs = [b[key] for b in W]
            print(f"  context, all within_sent, {name}: median {1000 * q(xs, .5):.0f} ms, q25 {1000 * q(xs, .25):.0f}, "
                  f"q75 {1000 * q(xs, .75):.0f}; tick 0 {100 * sum(ticks(x) == 0 for x in xs) / len(xs):.1f}%")
        return
    print("\nADOPTION: YES (both pass); pause = mean of Silero and energy per boundary")
    pm = lambda bs: [(b["vad_s"] + b["silero"]) / 2 for b in bs]  # noqa: E731
    out = {}
    for kind, bs in (("within_sent", W), ("end_turn", E)):
        xs = pm(bs)
        n = len(xs)
        h = collections.Counter(min(60, int(x / 0.05)) for x in xs)
        print(f"\n{kind}: n {n}; 50 ms bins (%): " + " ".join(f"{k * 50}:{100 * h[k] / n:.1f}" for k in range(60))
              + f" >=3000:{100 * h[60] / n:.1f}")
        tk = collections.Counter(ticks(x) for x in xs)
        out[kind] = [tk[k] / n for k in range(KMAX + 1)]
        print(f"  ticks 0-12 (%): " + " ".join(f"{k}:{100 * out[kind][k]:.1f}" for k in range(13)))
    json.dump(dict(source="AMI headset VAD, mean of smoothed energy and Silero (turnstream/data/ami/vad*.py), 40 meetings",
                   tau=TAU, pmf=out), open(sys.argv[2], "w"), indent=1)
    from turnstream.eval import pause_probe as pp
    from turnstream.pauses import AMI_JSON, end_hazard
    cur = json.load(open(AMI_JSON))["pmf"]["within_sent"]
    specs = pp.build_specs(argparse.Namespace(set="qfirst", sys="livemind_tp", pauses="ami", seed=0, limit=0, within="ami"))
    ns = [len([i for i, r in enumerate(sp["rounds"]) if not r.startswith("[pause")]) - 1 for sp in specs]
    print("\n| within_sent pmf | " + " | ".join(f"S({k})" for k in KS) + " | k_cc (0.8) | k_nr (0.8) | "
          + " | ".join(f"frontier preC@{k}" for k in KS) + " | frontier preC@k_nr |")
    print("|---|" + "---|" * (len(KS) * 2 + 3))
    for name, p in (("current (aligned words)", cur), ("adopted (headset VAD)", out["within_sent"])):
        S = lambda k: sum(p[k:]) if k < len(p) else 0.0  # noqa: E731
        kth = {c: next(k for k in range(61) if k == 60 or end_hazard(pi, S(k)) >= 0.8) for c, pi in PI.items()}
        fr = lambda k: 100 * sum(1 - (1 - S(k)) ** m for m in ns) / len(ns)  # noqa: E731
        print(f"| {name} | " + " | ".join(f"{S(k):.3f}" for k in KS) + f" | {kth['cc']} | {kth['nr']} | "
              + " | ".join(f"{fr(k):.1f}" for k in KS) + f" | {fr(kth['nr']):.1f} |")


if __name__ == "__main__":
    main()
