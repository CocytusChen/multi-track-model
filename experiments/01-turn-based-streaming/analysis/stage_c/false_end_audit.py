"""General false ends in RL vs eval (analysis only): does the forced general false end (25% of the
streamed general groups get a long within-turn pause after sentence 1), uncapped, push the policy to answer early?

(1) RL environment: the general specs of all 100 steps, re-drawn with the run's own RNG (grpo seeds random.Random
    with --seed and uses it only in b3.step_specs, so the draw is exact; checked against the step-0 dump). Share of
    streamed general episodes with a within-turn pause of 16+ ticks before completion, split by forced false end vs
    natural, capped vs uncapped.
(2) sa_c1dirlu step-0 rollouts (both seeds; per-episode dumps exist for step 0 only): streamed general preC and the
    first-reply tick, with vs without a forced false end; where the preC reply fell (in the forced gap or elsewhere).
    Per-step aggregates (rl_log general_streamed preC) give the early vs late trend, without the false-end split.
(3) Eval (pause_probe general, AMI): share of episodes with a 16+ within-turn pause before completion; and per arm and
    seed (final, livemind_tp / default_p): preC in episodes with vs without such a pause.
Usage: $VLLM_PYTHON -m analysis.stage_c.false_end_audit
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics
from turnstream.paths import lazy, ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
R = lazy("runs")
PAUSE_PREFIX = "[pause"


def pause_runs(rounds: list[str], upto: int) -> list[tuple[int, int]]:
    """(start index, length) of each run of pause ticks before round `upto` (the completing round)."""
    out, i = [], 0
    while i < upto:
        if rounds[i].startswith(PAUSE_PREFIX):
            j = i
            while j < upto and rounds[j].startswith(PAUSE_PREFIX):
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def rl_specs(seed: int, uncapped: bool):
    from turnstream.train import pause_env as b3
    b3.UNCAPPED = uncapped
    info = json.load(open(f"{R}/sa_c1dirlu/rl_info.json"))["args"]
    pools = b3.load_pools(info["general_excl"], info["b3_qfirst"])
    rng = random.Random(seed)
    mix = tuple(int(x) for x in info["b3_mix"].split(","))
    for step in range(info["steps"]):
        specs, _ = b3.step_specs(pools, info["groups_per_step"], rng, "SYS", info["b3_one_round"], mix,
                                 info["b3_general_false_end"])
        yield step, specs


def main():
    from turnstream.train import pause_env as b3
    print("(1) RL environment, streamed general episodes (one per group; 100 steps x 20 general groups, one-round 33% "
          "excluded)")
    step0 = {}
    for seed in (0, 1):
        for unc in (False, True):
            c = collections.Counter()
            for step, specs in rl_specs(seed, unc):
                if step == 0:
                    step0[(seed, unc)] = {s["eid"]: s for s in specs}
                for s in specs:
                    m = s["meta"]
                    if m["kind"] != "general" or m["one_round"]:
                        continue
                    runs = pause_runs(s["rounds"], m["complete"])
                    fe = m["general_false_end"]
                    long16 = [L for _, L in runs if L >= 16]
                    fe_gap16 = fe and runs and runs[0][1] >= 16 and s["rounds"][0] and not s["rounds"][0].startswith(PAUSE_PREFIX)
                    nat16 = [L for k, (st, L) in enumerate(runs) if L >= 16 and not (fe and k == 0)]
                    c["n"] += 1
                    c["fe"] += fe
                    c["fe16"] += bool(fe_gap16)
                    c["nat16"] += bool(nat16)
                    c["any16"] += bool(long16)
            n = c["n"]
            print(f"  seed {seed} {'uncapped' if unc else 'capped  '}: n {n}; forced false end {100 * c['fe'] / n:.1f}%; "
                  f"16+ pause from the forced false end {100 * c['fe16'] / n:.1f}%; natural 16+ pause "
                  f"{100 * c['nat16'] / n:.1f}%; any 16+ pause {100 * c['any16'] / n:.1f}%")
    # exactness check against the step-0 dumps (uncapped runs)
    for seed, run in ((0, "sa_c1dirlu"), (1, "sa_c1dirlu_s1")):
        D = [json.loads(l) for l in open(f"{R}/{run}/rollouts_0.jsonl")]
        sim = step0[(seed, True)]
        ok = sum(x["eid"] in sim and x["n_rounds"] == len(sim[x["eid"]]["rounds"]) for x in D)
        print(f"  exactness: {run} step-0 rollouts matching the re-drawn specs (eid and round count): {ok} of {len(D)}")

    print("\n(2) sa_c1dirlu step-0 rollouts, streamed general: with vs without a forced false end")
    for seed, run in ((0, "sa_c1dirlu"), (1, "sa_c1dirlu_s1")):
        sim = step0[(seed, True)]
        D = [json.loads(l) for l in open(f"{R}/{run}/rollouts_0.jsonl")]
        for fe in (True, False):
            X = [x for x in D if x["meta"]["kind"] == "general" and not x["meta"]["one_round"]
                 and x["meta"]["general_false_end"] == fe]
            pre, where = 0, collections.Counter()
            for x in X:
                sp = sim[x["eid"]]
                c0 = sp["meta"]["complete"]
                f = next((i for i, t in enumerate(x["turns"]) if b3.reply_text(t)), None)  # [wait] is not a reply
                if f is not None and f < c0:
                    pre += 1
                    runs = pause_runs(sp["rounds"], c0)
                    inrun = next(((k, st, L) for k, (st, L) in enumerate(runs) if st <= f < st + L), None)
                    if inrun is None:
                        where["at a sentence round"] += 1
                    elif fe and inrun[0] == 0:
                        where["in the forced gap"] += 1
                    else:
                        where["in another pause"] += 1
            print(f"  {run} {'forced FE' if fe else 'no FE    '}: n {len(X)}, preC {100 * pre / max(1, len(X)):.0f}%; "
                  f"preC replies: " + ", ".join(f"{k} {v}" for k, v in where.most_common()))
    print("  per-step trend (rl_log general_streamed preC, 10-step means; no false-end split):")
    for run in ("sa_c1dirlu", "sa_c1dirlu_s1", "sa_c1dirl", "sa_c1dirl_s1"):
        L = [json.loads(l) for l in open(f"{R}/{run}/rl_log.jsonl")]
        w = [statistics.mean(x["general_streamed"]["pre_c"] for x in L if a <= x["step"] < a + 10) for a in range(0, 100, 10)]
        print(f"    {run:14s} " + " ".join(f"{100 * v:3.0f}" for v in w))

    print("\n(3) eval (pause_probe general, AMI, seed 0)")
    from turnstream.eval import pause_probe as pp
    specs = pp.build_specs(argparse.Namespace(set="general", sys="livemind_tp", pauses="ami", seed=0, limit=0,
                                              within="ami"))
    by = {(s["eid"], s["group"], s["branch"], s["bidx"]): s for s in specs}
    has16 = {}
    for k, s in by.items():
        # the eval's completing round: the last user text round
        c0 = max(i for i, r in enumerate(s["rounds"]) if not r.startswith(PAUSE_PREFIX))
        has16[k] = any(L >= 16 for _, L in pause_runs(s["rounds"], c0))
    print(f"  episodes with a 16+ within-turn pause before completion: {100 * sum(has16.values()) / len(has16):.1f}% of "
          f"{len(has16)}")
    for run in ("sa_c1dirlu", "sa_c1dirlu_s1", "sa_c1dirl", "sa_c1dirl_s1"):
        cells = []
        for p in ("livemind_tp", "default_p"):
            d = f"{R}/{run}/c_pause_final/{p}_general/records.jsonl"
            g = {True: [0, 0], False: [0, 0]}
            for l in open(d):
                r = json.loads(l)
                k = (r["eid"], r["group"], r["branch"], r["bidx"])
                c = r.get("complete", r["true_end"])
                f = next((i for i, t in enumerate(r["turns"]) if t["out"].strip()), None)
                g[has16[k]][0] += 1
                g[has16[k]][1] += f is not None and f < c
            cells.append(f"{p}: preC with 16+ pause {100 * g[True][1] / max(1, g[True][0]):.0f}% (n {g[True][0]}), "
                         f"without {100 * g[False][1] / max(1, g[False][0]):.0f}% (n {g[False][0]})")
        print(f"  {run:14s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
