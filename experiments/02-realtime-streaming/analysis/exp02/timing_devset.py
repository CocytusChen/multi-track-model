"""Dev set for the stricter "respondable prefix" judgement (validation only, never training data).

Rows = intermediate main-input prefixes of the mix-fixed arm S base episodes followed by a perceived silence of at
least --min_gap s (the states where the label decides whether the policy opens), stratified by task / Dolly k, plus
the 120 B17 spot checks. Each row: id, task, prefix, next unit, current 8B label (True / False / None), gap_s.
Hand labels (answerable / mid_phrase / no_question) are added afterwards in labels.jsonl by id.
Usage: PYTHONPATH=. python -m analysis.exp02.timing_devset sample --out DIR [--per_task 34]
       PYTHONPATH=. python -m analysis.exp02.timing_devset score --dev DIR --pred PRED.jsonl
"""
from rtstream import paths as rtpaths

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from analysis.exp02 import timing_policy as policy

LABELS = ("answerable", "mid_phrase", "no_question")


def sem_cache(S):
    import glob
    sem = {}
    for f in sorted(glob.glob(str(S / "runs/**/sem_labels.json"), recursive=True)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, bool):
                    sem.setdefault(k, v)
    return sem


def spot_checks(path):
    rows = []
    for line in open(path):
        if not line.startswith("| ") or line.startswith("| Task") or line.startswith("| ---"):
            continue
        c = [x.strip() for x in line.rstrip("\n").strip().strip("|").split(" | ")]
        if len(c) == 4:
            rows.append(dict(task=c[0], episode=c[1], prefix=c[2].replace("\\|", "|"), next=c[3].replace("\\|", "|"),
                             origin="b17_spot"))
    return rows


def sample(out, per_task, min_gap, seed):
    from analysis.exp02 import rl_eot_calibration as cal
    S = Path(rtpaths.root())
    sem = sem_cache(S)
    spots = spot_checks(S / "runs/timing/intermediate_R_samples.md")
    seen = {(r["episode"], r["prefix"]) for r in spots}
    wanted, tasks, _b, _c = cal.episode_sources(S / "runs/mixfix/fixed2/arm_S/train.jsonl")
    pool = defaultdict(list)
    for sid, ep, _ in cal.selected_episodes(wanted):
        sp = ep["spec"]
        task = tasks[sid]
        group = (f"dolly_k{'1plus' if sp.get('constraints') else '0'}" if task == "dolly" else task)
        main = policy.main_arrivals(ep["arrivals"])
        texts = list(policy.prefixes(sp["units"]))
        units = [u if isinstance(u, str) else u[1] for u in sp["units"]]
        for i, a in enumerate(main[:-1]):
            gap = main[i + 1][0] - a[0]
            if gap < min_gap * policy.RATE:
                continue
            idx = a[2]
            if idx + 1 >= len(texts) or (sp["id"], texts[idx]) in seen:
                continue
            pool[group].append(dict(task=group, episode=sp["id"], prefix=texts[idx], next=units[idx + 1].strip(),
                                    label8b=sem.get(texts[idx]), gap_s=round(gap / policy.RATE, 2), origin="sample"))
    rng = random.Random(seed)
    rows = []
    for group in sorted(pool):
        cand = pool[group]
        rng.shuffle(cand)
        picked, eps = [], set()
        for r in cand:
            if r["episode"] not in eps:
                picked.append(r)
                eps.add(r["episode"])
            if len(picked) == per_task:
                break
        rows += picked
    for r in spots:
        r["label8b"] = sem.get(r["prefix"])
    rows = spots + rows
    for k, r in enumerate(rows):
        r["id"] = f"dev{k:03d}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dev.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(rows=len(rows), by_task=Counter(r["task"] for r in rows),
               pool={g: len(v) for g, v in pool.items()},
               label8b=Counter(str(r["label8b"]) for r in rows)))


def score(dev, pred, threshold=None):
    """Score legacy binary predictions or threshold strict judge scores."""
    gold = {r["id"]: r["label"] for r in read_rows(dev / "labels.jsonl")}
    rows = {r["id"]: r for r in read_rows(dev / "dev.jsonl")}
    preds = {r["id"]: (r["R"] if threshold is None else r["score"] >= threshold)
             for r in read_rows(pred)}
    out = {}
    groups = defaultdict(list)
    for i, g in gold.items():
        if i in preds:
            groups[rows[i]["task"]].append((g == "answerable", bool(preds[i])))
            groups["all"].append((g == "answerable", bool(preds[i])))
    for name, xs in groups.items():
        tp = sum(g and p for g, p in xs)
        fp = sum(p and not g for g, p in xs)
        fn = sum(g and not p for g, p in xs)
        out[name] = dict(n=len(xs), gold_R=tp + fn, n_pred_R=tp + fp,
                         precision=tp / (tp + fp) if tp + fp else None,
                         recall=tp / (tp + fn) if tp + fn else None)
        if threshold is None:
            out[name]["pred_R"] = out[name].pop("n_pred_R")
            for key in ("precision", "recall"):
                if out[name][key] is not None:
                    out[name][key] = round(out[name][key], 3)
    return out


def read_rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def sweep(dev, pred, thresholds=(.5, .7, .8, .9, .95)):
    scores = list(read_rows(pred))
    ids = {r["id"] for r in scores}
    if len(ids) != len(scores) or any(ids != {r["id"] for r in read_rows(dev / name)}
                                      for name in ("dev.jsonl", "labels.jsonl")):
        raise ValueError("Threshold sweep requires exactly one prediction per hand-labelled dev row")
    fixed = {t: score(dev, pred, t) for t in thresholds}
    smallest = {}
    # With >=, a tied score group drops immediately above its score.
    for t in sorted({0., *(math.nextafter(r["score"], 1.) for r in scores if r["score"] < 1.)}):
        for task, result in score(dev, pred, t).items():
            if result["precision"] is not None and result["precision"] >= .9:
                smallest.setdefault(task, dict(threshold=t, **result))
    return dict(thresholds=fixed, smallest_precision_90={task: smallest.get(task) for task in next(iter(fixed.values()))})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("sample")
    a1.add_argument("--out", type=Path, required=True)
    a1.add_argument("--per_task", type=int, default=34)
    a1.add_argument("--min_gap", type=float, default=0.6)
    a1.add_argument("--seed", type=int, default=20261207)
    a2 = sub.add_parser("score")
    a2.add_argument("--dev", type=Path, required=True)
    a2.add_argument("--pred", type=Path, required=True)
    a2.add_argument("--threshold", type=float)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.out, a.per_task, a.min_gap, a.seed)
    else:
        print(json.dumps(score(a.dev, a.pred, a.threshold), indent=1))


if __name__ == "__main__":
    main()
