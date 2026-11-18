"""RL environment vs eval under the active pmf (Stage C vad2; audit before sa_c1dvrl_v3, as the false-end
audit). The RL specs of all 100 steps are re-drawn with the run's RNG (b3.step_specs; TURNSTREAM_PAUSE_PMF selects
the pmf, UNCAPPED as the run), and compared with pause_probe's eval specs under the same pmf:
  - within-pause survival S(k) over all boundaries between user-text rounds before the completing round (gap 0
    included), per kind;
  - the share of episodes with a 16+ such pause, per kind, split forced false end vs natural;
  - the forced false-end share (math, streamed general).
Usage: TURNSTREAM_PAUSE_PMF=vad2 $VLLM_PYTHON -m analysis.stage_c.rl_env_audit [SEED]
"""

from __future__ import annotations

import argparse
import collections
import sys

from analysis.stage_c.false_end_audit import PAUSE_PREFIX, pause_runs, rl_specs


def gaps(rounds, c0):
    """Pause ticks between consecutive user-text rounds up to the completing round (0 = no pause), as the pmf."""
    text = [i for i, r in enumerate(rounds[: c0 + 1]) if not r.startswith(PAUSE_PREFIX)]
    return [b - a - 1 for a, b in zip(text, text[1:])]

KS = (1, 2, 3, 5, 8, 16)
EVAL = {"math": "gsm8k", "events": "t7", "general": "general", "qfirst": "qfirst"}


def main():
    from turnstream.eval import pause_probe as pp
    from turnstream.pauses import PMF_NAME
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"pmf {PMF_NAME}, RL seed {seed}, uncapped")
    runs, ep = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for step, specs in rl_specs(seed, True):
        for s in specs:
            m = s["meta"]
            k = m["kind"] if not (m["kind"] == "general" and m.get("one_round")) else "general_one_round"
            R = pause_runs(s["rounds"], m["complete"])
            runs[k] += gaps(s["rounds"], m["complete"])
            fe = bool(m.get("false_end") or m.get("general_false_end"))
            l16 = any(L >= 16 for _, L in R)
            ep[k]["n"] += 1
            ep[k]["fe"] += fe
            ep[k]["16"] += l16
            ep[k]["16_fe"] += l16 and fe
    ev_runs, ev_ep = {}, {}
    for k, st in EVAL.items():
        specs = pp.build_specs(argparse.Namespace(set=st, sys="livemind_tp", pauses="ami", seed=0, limit=0, within="ami"))
        rr, n16 = [], 0
        for s in specs:
            text = [i for i, r in enumerate(s["rounds"]) if not r.startswith(PAUSE_PREFIX)]
            R = pause_runs(s["rounds"], text[-1])
            rr += gaps(s["rounds"], text[-1])
            n16 += any(L >= 16 for _, L in R)
        ev_runs[k], ev_ep[k] = rr, (n16, len(specs))
    print("\n| kind | source | pauses | " + " | ".join(f"S({k})" for k in KS) + " | episodes with 16+ (forced FE part) | forced FE share |")
    print("|---|---|---|" + "---|" * len(KS) + "---|---|")
    for k in ("math", "events", "general", "general_one_round", "qfirst"):
        r = runs[k]
        S = lambda k_: sum(x >= k_ for x in r) / max(1, len(r))  # noqa: E731
        e = ep[k]
        print(f"| {k} | RL | {len(r)} | " + " | ".join(f"{S(x):.3f}" for x in KS)
              + f" | {100 * e['16'] / e['n']:.1f}% ({100 * e['16_fe'] / e['n']:.1f}%) | {100 * e['fe'] / e['n']:.1f}% |")
        if k in ev_runs:
            r2 = ev_runs[k]
            S2 = lambda k_: sum(x >= k_ for x in r2) / max(1, len(r2))  # noqa: E731
            n16, n = ev_ep[k]
            print(f"| {k} | eval ({EVAL[k]}) | {len(r2)} | " + " | ".join(f"{S2(x):.3f}" for x in KS)
                  + f" | {100 * n16 / n:.1f}% | 0 (none forced) |")


if __name__ == "__main__":
    main()
