"""Structural respondability labels (option A; no judge).

R = the full main request (R by construction in timing_policy) plus, in specs with constraints, every completed request / constraint
sentence before the last (early_position.boundaries_of) whose arrived text matches the spec exactly, and any
filler-only extensions of it. Every other intermediate prefix is N: it is absent
from the label file, which timing_prepare / timing_eval treat as N with --labels.
Sources: the mix-fixed arm S base episodes (all forms) and the rendered eval specs in runs/timing/eval_context.jsonl.

Residual estimate: dev-set answerable prefixes that are not structural R, from the 204 uniformly sampled dev rows
(the 120 B17 spot checks were sampled from 8B-R prefixes, so they are biased), scaled per task to the training
intermediate prefixes followed by >= 0.6 s of perceived silence.
Usage: PYTHONPATH=. python -m analysis.exp02.timing_structural_labels --out runs/timing/structural
"""
from rtstream import paths as rtpaths

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from analysis.exp02 import timing_policy as policy
from analysis.exp02.early_position import boundaries_of, norm


def target_text(spec):
    """Normalised request + constraints, in the order boundaries_of counts them."""
    cons = [c["text"].strip() for c in spec.get("constraints") or []]
    request = spec["text"]
    for c in cons:
        request = request.replace(c, " ")
    return norm(request) + "".join(norm(c) for c in cons)


def base_request_prefixes(spec):
    """Prefix texts (policy.prefixes form) that complete the base request or a constraint sentence before the last
    one, including trailing filler units. A boundary counts only when the normalised arrived content equals the spec
    text up to it exactly (ASR noise or a boundary inside a unit -> no structural R; conservative)."""
    if not spec.get("constraints"):
        return [], None
    bounds = boundaries_of(spec)[:-1]          # the last boundary is the full request (R anyway)
    target = target_text(spec)
    texts = list(policy.prefixes(spec["units"]))
    content, out, status, open_end = "", [], Counter(), False
    for i, unit in enumerate(spec["units"]):
        text, filler = (unit, False) if isinstance(unit, str) else (unit[1], bool(unit[2]) if len(unit) > 2 else False)
        if filler:
            if open_end:
                out.append(texts[i])
            continue
        content += text
        c = norm(content)
        open_end = False
        if len(c) in bounds:
            if c == target[:len(c)]:
                out.append(texts[i])
                open_end = True
                status["ok"] += 1
            else:
                status["text_mismatch"] += 1
    if out and out[-1] == texts[-1]:
        out.pop()
    status["boundaries"] += len(bounds)
    status["not_reached_exactly"] += len(bounds) - status["ok"] - status["text_mismatch"]
    return out, status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min_gap", type=float, default=0.6)
    a = ap.parse_args()
    from analysis.exp02 import rl_eot_calibration as cal

    S = Path(rtpaths.root())
    labels, status = {}, Counter()
    pool = Counter()          # training intermediate prefixes followed by >= min_gap s, per dev task group
    pool_structural = Counter()
    wanted, tasks, _b, _c = cal.episode_sources(S / "runs/mixfix/fixed2/arm_S/train.jsonl")
    for sid, ep, _ in cal.selected_episodes(wanted):
        sp = ep["spec"]
        task = tasks[sid]
        group = (f"dolly_k{'1plus' if sp.get('constraints') else '0'}" if task == "dolly" else task)
        prefixes, st = base_request_prefixes(sp)
        for k, v in (st or {"no_constraints": 1}).items():
            status[("train", k)] += v
        for t in prefixes:
            labels[t] = 1.0
        main_ = policy.main_arrivals(ep["arrivals"])
        texts = list(policy.prefixes(sp["units"]))
        for i, x in enumerate(main_[:-1]):
            if main_[i + 1][0] - x[0] >= a.min_gap * policy.RATE and x[2] + 1 < len(texts):
                pool[group] += 1
                pool_structural[group] += texts[x[2]] in prefixes
    for line in open(S / "runs/timing/eval_context.jsonl"):
        r = json.loads(line)
        prefixes, st = base_request_prefixes(r["spec"])
        for k, v in (st or {"no_constraints": 1}).items():
            status[(r["dataset"], k)] += v
        for t in prefixes:
            labels[t] = 1.0
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "structural_labels.json").write_text(json.dumps(labels, ensure_ascii=False))

    # residual estimate from the uniformly sampled dev rows
    dev = S / "runs/timing/devset"
    rows = [json.loads(l) for l in open(dev / "dev.jsonl")]
    gold = {json.loads(l)["id"]: json.loads(l)["label"] for l in open(dev / "labels.jsonl")}
    per = defaultdict(Counter)
    for r in rows:
        if r.get("origin") != "sample":
            continue
        g = gold[r["id"]] == "answerable"
        s = r["prefix"] in labels
        per[r["task"]]["n"] += 1
        per[r["task"]]["answerable"] += g
        per[r["task"]]["structural"] += s
        per[r["task"]]["structural_not_answerable"] += s and not g
        per[r["task"]]["answerable_not_structural"] += g and not s
    residual = {t: dict(c, pool=pool[t], pool_structural=pool_structural[t],
                        est_residual=round(c["answerable_not_structural"] / c["n"] * pool[t]))
                for t, c in per.items()}
    spot = Counter((gold[r["id"]], r["prefix"] in labels) for r in rows)
    report = dict(labels=len(labels), status={f"{k[0]}|{k[1]}": v for k, v in sorted(status.items(), key=str)},
                  residual=residual, est_residual_total=sum(v["est_residual"] for v in residual.values()),
                  pool_total=sum(pool.values()), dev_all_gold_vs_structural={f"{g}|{s}": n for (g, s), n in spot.items()})
    (a.out / "structural_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
