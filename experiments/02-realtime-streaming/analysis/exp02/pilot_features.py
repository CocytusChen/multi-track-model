"""Features table of a P2v2 pilot cell, with the expectation check (three silent no-ops of feature flags
in one week). Reads the applied counters (rtstream.feature_stats) that the teacher (RUN/run_info.json "features"),
p2_clean (RUN_clean*/clean_report.json "features") and the filter (RUN_clean*/feature_stats_filter.json) recorded, and
prints per feature: stage, enabled, applied, episodes acted on, other counters.

Check (exit 4 on a failure):
  - every EXPECTED feature (--expect, the per-cell list from scripts/p2v2_pilot.sh) must be enabled, and
  - every expected or enabled feature must have applied > 0 when its stage saw >= --min_episodes (20) episodes,
  except the rare-event features (RARE: they act only on uncommon segments), which only warn.
--pre: before generation, check only that the expected features are enabled in this environment (exit 4 if not).
Usage: python analysis/exp02/pilot_features.py RUN [--clean_suffix _v3] [--expect "f1 f2"] [--out OUT.json]
       python analysis/exp02/pilot_features.py --pre --expect "f1 f2"
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from rtstream.feature_stats import FEATURES, enabled  # noqa: E402

RARE = {"say_noskip", "say_brackets", "clean_utt", "halfsent", "cl_policy"}


def load(run, suf):
    snaps = {}
    p = os.path.join(run, "run_info.json")
    if os.path.exists(p):
        snaps["build"] = json.load(open(p)).get("features")
    p = os.path.join(f"{run}_clean{suf}", "clean_report.json")
    if os.path.exists(p):
        snaps["clean"] = json.load(open(p)).get("features")
    p = os.path.join(f"{run}_clean{suf}", "feature_stats_filter.json")
    if os.path.exists(p):
        snaps["filter"] = json.load(open(p))
    return snaps


def table(snaps, expect, min_eps=20):
    rows, fails, warns = [], [], []
    for f, (var, val, stage) in FEATURES.items():
        sn = snaps.get(stage)
        if sn is None:
            if f in expect:
                fails.append(f"{f}: expected, but the {stage} stage recorded no feature counters (old code?)")
            continue
        c = sn["counts"].get(f, {})
        applied, n = c.get("applied", 0), sn.get("n_episodes") or 0
        # a feature without an env flag (the lmath v2 LaTeX gate: always on for lmath_v2 specs) counts as enabled
        # where the cell expects it or where it acted
        on = bool(sn["enabled"].get(f)) if val is not None else (f in expect or applied > 0)
        if not (on or f in expect):
            continue
        rows.append(dict(feature=f, stage=stage, env=f"{var}={val}" if val else "(always)", enabled=on,
                         expected=f in expect, applied=applied, episodes=c.get("episodes", 0), n_episodes=n,
                         other={k: v for k, v in c.items() if k not in ("applied", "episodes")}))
        if f in expect and not on:
            fails.append(f"{f}: expected by the cell but OFF ({var} != {val})")
        elif on and applied == 0 and n >= min_eps:
            (warns if f in RARE else fails).append(f"{f}: ON but applied 0 times over {n} episodes")
    return rows, fails, warns


def show(name, rows, fails, warns):
    print(f"features of {name}:")
    print(f"  {'feature':22s} {'stage':6s} {'on':3s} {'exp':3s} {'applied':>8s} {'episodes':>8s} {'of':>5s}  other")
    for r in rows:
        print(f"  {r['feature']:22s} {r['stage']:6s} {'y' if r['enabled'] else 'N':3s} {'y' if r['expected'] else '':3s} "
              f"{r['applied']:8d} {r['episodes']:8d} {r['n_episodes']:5d}  {json.dumps(r['other'])[:80]}")
    for w in warns:
        print("  WARN", w)
    for x in fails:
        print("  FAIL", x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--clean_suffix", default="")
    ap.add_argument("--expect", default="")
    ap.add_argument("--min_episodes", type=int, default=20)
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    expect = set(a.expect.split())
    unknown = expect - set(FEATURES)
    if unknown:
        print("FAIL unknown expected features:", sorted(unknown))
        sys.exit(4)
    if a.pre:
        off = sorted(f for f in expect if not enabled(f))
        for f in off:
            print(f"FAIL {f}: expected by the cell but OFF ({FEATURES[f][0]} != {FEATURES[f][1]})")
        sys.exit(4 if off else 0)
    rows, fails, warns = table(load(a.run, a.clean_suffix), expect, a.min_episodes)
    show(os.path.basename(a.run), rows, fails, warns)
    if a.out:
        json.dump(dict(rows=rows, fails=fails, warns=warns), open(a.out, "w"), indent=1)
    sys.exit(4 if fails else 0)


if __name__ == "__main__":
    main()
