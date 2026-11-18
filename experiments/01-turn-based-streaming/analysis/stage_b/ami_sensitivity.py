"""Sensitivity of the AMI-derived timing numbers to the within_sent zero-mass artefact (CPU, analysis
only; docs/report.md, the AMI audit).

The within_sent pmf's tick-0 mass (76.8%: mostly same-segment sentence boundaries whose aligned gap is exactly 0, the
pause absorbed into the word) is replaced by z * (no pause) + (1 - z) * lognormal(median m, sigma s), binned like the
pmf (ticks = round(gap / 0.2 s)). The tick >= 1 mass (across-segment gaps) is kept as is. Grid: m in {250, 400, 600} ms,
s in {0.5, 0.8}, z in {0, 0.2}; plus the current pmf.
Per variant:
  - S(k) = P(within pause >= k ticks) at k = 1, 2, 3, 5, 8, 16;
  - the theta = 0.8 tick for content-complete (pi_cc 0.567) and question-first / non-recognisable (pi_nr 0.171)
    traces, as for c12di (turnstream.pauses.k_threshold on the uncapped survival);
  - the silence-only qfirst frontier: preC of a deterministic tick k = mean over the eval's qfirst items of
    1 - (1 - S(k))^n, with n = the item's within-material boundaries before completion (pause_probe qfirst, AMI).
    For the current pmf this is checked against the eval's sampled 30.7% at k = 16.
Usage: $VLLM_PYTHON -m analysis.stage_b.ami_sensitivity
"""

from __future__ import annotations

import argparse
import json
import math
import os

TAU = 0.2
PI = {"cc": 0.567, "nr": 0.171}
THETA = 0.8
KS = (1, 2, 3, 5, 8, 16)


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def variant_pmf(base, m, s, z, kmax):
    zero = base[0]
    ln = []
    for k in range(kmax + 1):
        lo = -math.inf if k == 0 else math.log((k - 0.5) * TAU)
        hi = math.inf if k == kmax else math.log((k + 0.5) * TAU)
        F = lambda x: 0.0 if x == -math.inf else 1.0 if x == math.inf else Phi((x - math.log(m)) / s)  # noqa: E731
        ln.append(F(hi) - F(lo))
    return [zero * (z * (k == 0) + (1 - z) * ln[k]) + (base[k] if k > 0 else 0.0) for k in range(kmax + 1)]


def main():
    from turnstream.eval import pause_probe as pp
    from turnstream.pauses import AMI_JSON, end_hazard
    a = json.load(open(AMI_JSON))
    base = a["pmf"]["within_sent"]
    kmax = len(base) - 1
    specs = pp.build_specs(argparse.Namespace(set="qfirst", sys="livemind_tp", pauses="ami", seed=0, limit=0,
                                              within="ami"))
    ns = []
    for sp in specs:
        text = [i for i, r in enumerate(sp["rounds"]) if not r.startswith("[pause")]
        ns.append(len(text) - 1)  # boundaries between consecutive user text rounds before the completing one

    def report(name, pmf):
        S = lambda k: sum(pmf[k:]) if k <= kmax else 0.0  # noqa: E731
        kth = {c: next(k for k in range(61) if k == 60 or end_hazard(pi, S(k)) >= THETA) for c, pi in PI.items()}
        front = lambda k: 100 * sum(1 - (1 - S(k)) ** n for n in ns) / len(ns)  # noqa: E731
        print(f"| {name} | " + " | ".join(f"{S(k):.3f}" for k in KS) + f" | {kth['cc']} | {kth['nr']} | "
              + " | ".join(f"{front(k):.1f}" for k in KS) + f" | {front(kth['nr']):.1f} |", flush=True)

    print(f"qfirst eval items {len(ns)}, within-material boundaries per item: mean {sum(ns) / len(ns):.2f}")
    print("| variant | " + " | ".join(f"S({k})" for k in KS) + " | k_cc (0.8) | k_nr (0.8) | "
          + " | ".join(f"frontier preC@{k}" for k in KS) + " | frontier preC@k_nr |")
    print("|---|" + "---|" * (len(KS) * 2 + 3))
    report("current pmf (P0 0.768)", base)
    for z in (0.0, 0.2):
        for m in (0.25, 0.4, 0.6):
            for s in (0.5, 0.8):
                report(f"lognormal m {int(m * 1000)} ms, s {s}, no-pause {int(z * 100)}%", variant_pmf(base, m, s, z, kmax))


if __name__ == "__main__":
    main()
