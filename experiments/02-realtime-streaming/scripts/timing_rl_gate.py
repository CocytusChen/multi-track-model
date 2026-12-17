"""Step-20 full-read gate. Usage: timing_rl_gate.py READ_DIR [--full] [--detector v2]."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

RULES = dict(null_violation=("<=", 2.8), mid_sentence=("<=", 5.3), too_early=("<=", 16.8),
             punct_too_late=("<=", 33.1), gsm8k=(">=", 71.2))
FULL_RULES = dict(RULES, punct_too_late=("<=", 22.8), punct_no_reply=("<=", 3.0),
                  corr=(">=", 70.5), dolly=(">=", 59.7), absorption_strict=(">=", 49.8))


def punctuated(suite, spec):
    if suite in ("wait_a", "wait_b"):
        return False
    units = [u for u in spec["units"] if not (isinstance(u, list) and len(u) > 2 and u[2])]
    last = (units[-1][1] if isinstance(units[-1], list) else units[-1]) if units else ""
    return bool(re.search(r"""[.?!:)\]"']$""", last.strip()))


def comparison():
    return "rounded_1dp" if os.getenv("KEEP_RULE_ROUNDED") == "1" else "unrounded"


def failures(vals, rules=FULL_RULES, *, rounded=None):
    if rounded is None:
        rounded = comparison() == "rounded_1dp"
    failed = []
    for key, (op, threshold) in rules.items():
        value = round(vals[key], 1) if rounded else vals[key]
        if not (value <= threshold if op == "<=" else value >= threshold):
            failed.append(key)
    return failed


def render(vals, n, rules=FULL_RULES, *, mode=None, historical=False):
    mode = mode or comparison()
    failed = failures(vals, rules, rounded=historical or mode == "rounded_1dp")
    if historical:
        lines = [f"{key:15s} {round(vals[key], 1):5.1f} {op} {limit:5.1f}  {'FAIL' if key in failed else 'pass'}"
                 for key, (op, limit) in rules.items()]
        lines.append(f"(punctuated n {n}, no-reply {vals['punct_no_reply']:.1f}; corr {vals['corr']:.1f}, "
                     f"dolly {vals['dolly']:.1f}, absorption {vals['absorption_strict']:.1f})")
    else:
        lines = [f'rule_comparison: "{mode}"']
        lines.extend(f"{key:15s} {vals[key]:.6f} {op} {limit:5.1f}  {'FAIL' if key in failed else 'pass'}"
                     for key, (op, limit) in rules.items())
        lines.append(f"(punctuated n {n}, no-reply {vals['punct_no_reply']:.6f}; corr {vals['corr']:.6f}, "
                     f"dolly {vals['dolly']:.6f}, absorption {vals['absorption_strict']:.6f})")
    lines.append("GATE FAIL" if failed else "GATE PASS")
    return "\n".join(lines) + "\n"


def matches_receipt(path, vals, n, header=""):
    """Validate archived arithmetic independently of the new report's comparison mode."""
    saved = path.read_text()
    return any(saved == header + render(vals, n, mode=mode, historical=mode is None)
               for mode in ("unrounded", "rounded_1dp", None))


def replay(read, storage, contexts, detector):
    """Reclassify a completed legacy read without changing its scores on disk."""
    from langdetect import DetectorFactory

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from analysis.exp02 import timing_eval as ev
    from rtstream.stub_check import load_tokenizer

    seeds, suites = set(), set()
    for row in saved_scores(read / "vs_timing_w2/candidate.jsonl"):
        seeds.add(row["seed"])
        suites.add(row["suite"])
    labels, _ = ev.label_cache(storage, [storage / "runs/timing/b18/strict.json"], threshold=.5)
    DetectorFactory.seed = 0
    paths = ev.eval_paths(storage)
    data = ev.read_arm(read / "eval", contexts, labels, load_tokenizer(storage), seeds=sorted(seeds),
                       suites={s: paths[s] for s in sorted(suites)}, policy_seed=ev.policy.SEED,
                       threshold=.5, detector=detector)
    return ev.aggregate(list(data.values())), (dict(suite=s, id=sid, **m) for (s, _, sid), m in data.items())


def saved_scores(path):
    with path.open() as f:
        yield from map(json.loads, f)


def read_values(read, storage, detector):
    rep = json.loads((read / "vs_timing_w2/report.json").read_bytes())
    with (storage / "runs/timing/b18/replanned/eval_context.jsonl").open() as f:
        ctx = {(r["dataset"], r["spec"]["id"]): r for r in map(json.loads, f)}
    if rep.get("detector", "v1") != detector:
        candidate, rows = replay(read, storage, ctx, detector)
    else:
        candidate = rep["candidate"]
        scores = "vs_timing_w2" if rep.get("candidate_only") or detector != "v1" else "vs_S"
        rows = saved_scores(read / scores / "candidate.jsonl")
    n = late = nr = 0
    for m in rows:
        if punctuated(m["suite"], ctx[m["suite"], m["id"]]["spec"]):
            n += 1
            late += bool(m["too_late"])
            nr += not m["openings"]
    vals = {k: 100 * candidate[k]["rate"] for k in FULL_RULES if not k.startswith("punct_")}
    vals.update(punct_too_late=100 * late / n, punct_no_reply=100 * nr / n)
    return vals, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("read", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--detector", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rtstream import paths as rtpaths

    storage = Path(rtpaths.root())
    read = args.read
    vals, n = read_values(read, storage, args.detector)
    rules = FULL_RULES if args.full else RULES
    print(render(vals, n, rules), end="")
    return int(bool(failures(vals, rules)))


if __name__ == "__main__":
    sys.exit(main())
