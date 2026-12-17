"""Paired item bootstrap for the arm 2 step-10 reply length stop."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from analysis.exp02.loopflag_replylen import distribution, lines

METRICS = ("chars", "seconds")
MDE_FACTOR = NormalDist().inv_cdf(.95) + NormalDist().inv_cdf(.80)


def index_rows(rows):
    items = {}
    for row in rows:
        key = row["task"], row["id"]
        if key in items:
            raise ValueError(f"duplicate item {key}")
        items[key] = [row[k] for k in METRICS]
    return items


def pair(base_rows, now_rows):
    base, now = index_rows(base_rows), index_rows(now_rows)
    if not base or base.keys() != now.keys():
        raise ValueError(f"empty or mismatched keys: {len(base.keys() ^ now.keys())} unmatched")
    keys = sorted(base)
    values = np.array([[look[key] for key in keys] for look in (base, now)], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite length")
    return [task for task, _ in keys], values


def p95(items):
    # Pre-sort in NumPy to speed up the monitor's two Python sorts.
    return np.array([distribution(column.tolist())[1] for column in np.sort(items, axis=0).T])


def reproduce(values, log):
    monitors = [r for r in lines(log) if r["event"] == "monitor"]
    points = []
    for step, items in zip((0, 10), values):
        record, = [r for r in monitors if r["step"] == step]
        expected = [record["p95_" + k] for k in METRICS]
        point = p95(items)
        if not np.array_equal(point, expected):
            raise ValueError(f"step {step} p95 {point} differs from log {expected}")
        points.append(point)
    return np.array(points)


def resamples(tasks, stratified, rng, draws):
    labels = np.asarray(tasks)
    groups = ([np.flatnonzero(labels == task) for task in sorted(set(tasks))]
              if stratified else [np.arange(len(tasks))])
    for _ in range(draws):
        yield np.concatenate([rng.choice(group, size=len(group)) for group in groups])


def bootstrap(tasks, values, points, stratified, rng, draws):
    base, now = values
    delta = np.empty((draws, len(METRICS)))
    null_stop = np.empty_like(delta, dtype=bool)
    samples = resamples(tasks, stratified, rng, 2 * draws)
    for i in range(draws):
        idx = next(samples)
        reference = p95(base[idx])
        delta[i] = p95(now[idx]) - reference
        # The first base sample also serves as one half of the independent null.
        null_stop[i] = p95(base[next(samples)]) > reference

    result = {"false_stop_either": null_stop.any(axis=1).mean()}
    for j, metric in enumerate(METRICS):
        start, end = points[:, j]
        d = delta[:, j]
        se = d.std(ddof=1)
        low, lower, high = np.percentile(d, [2.5, 5, 97.5])
        result[metric] = dict(
            base=start, now=end, delta=end - start, delta_pct=100 * (end - start) / start,
            se=se, ci95=[low, high], lower95=lower, share_le_zero=(d <= 0).mean(),
            mde80=MDE_FACTOR * se, mde80_pct=100 * MDE_FACTOR * se / start,
            false_stop=null_stop[:, j].mean(),
        )
    return result


def branch(primary):
    for metric in METRICS:
        low, high = primary[metric]["ci95"]
        if not low <= 0 <= high:
            return "B"
    return "A"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "now", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("need at least two draws to estimate SE")

    paths = dict(base=args.base / "episodes.jsonl", now=args.now / "episodes.jsonl",
                 log=args.base.parent / "rl_log.jsonl")
    tasks, values = pair(lines(paths["base"]), lines(paths["now"]))
    points = reproduce(values, paths["log"])
    rng = np.random.default_rng(args.seed)
    result = dict(draws=args.draws, seed=args.seed, task_counts=Counter(tasks),
                  inputs={k: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                          for k, p in paths.items()})
    for name, stratified in (("primary", True), ("sensitivity", False)):
        result[name] = bootstrap(tasks, values, points, stratified, rng, args.draws)
    result["branch"] = branch(result["primary"])
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "p95_bootstrap.json").write_text(payload + "\n")
    print(f'branch: "{result["branch"]}"')


if __name__ == "__main__":
    main()
