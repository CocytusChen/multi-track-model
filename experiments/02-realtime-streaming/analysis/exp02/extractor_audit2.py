"""CPU preparation and paired problem bootstrap for the s01 extractor audit."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np

from analysis.exp02 import gsm8k_extractor as first

MODELS = ("W2", *first.RUNS)
BARS = {"gsm8k": 71.2, "corr": 70.5}
SEED = "extractor-audit2/20261213"


def question(spec):
    text = spec["text"]
    if spec["task"] == "corr":
        correction = spec["event_text"]
        if spec["event_pos"] != "inside":
            if [e["text"] for e in spec["events"]] != [correction]:
                raise ValueError("Missing correction event")
            text += "\n" + correction
        if text.count(correction) != 1 or not str(spec["gold"]).isdigit():
            raise ValueError("Unexpected correction or gold")
    return text


def collect(storage, out):
    from analysis.exp02 import p3_metrics, retention_r1_judge, timing_eval
    from analysis.exp02.p3v3_mix_export import load_tokenizer
    from analysis.exp02.rl_eot_calibration import rows
    from rtstream import rl_scorer

    tok = load_tokenizer(storage)
    root = storage / "runs/timing"
    frame, pool = [], []
    prior = {episode(k): k["sha256"] for k in first.load(root / "gsm8k_extractor/key.jsonl")}
    for model in MODELS:
        if model == "W2":
            run = root / "b21/eval/timing_w2"
            scores = root / "b38/N1d160/read/vs_timing_w2/S.jsonl"
        else:
            traces, source = first.RUNS[model]
            run = root / traces / "eval"
            scores = root / source / "vs_timing_w2/candidate.jsonl"
        lookup = {}
        for r in rows(scores):
            if r["task"] in BARS:
                key = r["suite"], r["seed"], r["id"]
                if key in lookup:
                    raise ValueError(key)
                lookup[key] = r
        for seed in (0, 1):
            for suite, folder in first.SUITES.items():
                for trace in rows(run / suite / folder / f"dump/tsample_c0_r1.0_seed{seed}.jsonl.gz"):
                    spec = trace["spec"]
                    task = spec["task"]
                    if task not in BARS:
                        continue
                    score = lookup.pop((suite, seed, spec["id"]))
                    info = dict(model=model, suite=suite, seed=seed, id=spec["id"], task=task,
                                problem_id=spec["src"], timing=score["accuracy"], early=score["too_early"])
                    frame.append(info)
                    reply = retention_r1_judge.final_reply(trace, tok)
                    parts = list(timing_eval.segments(p3_metrics.derive_kinds(dict(trace), tok), tok))
                    end = max((a[0] for a in trace["arrivals"] if a[1] == 0), default=0)
                    content = [(s, t) for s, t in parts if s in score["openings"] and t]
                    final = " ".join(t for s, t in content if s >= end)
                    if not final and len(content) == 1:
                        final = content[0][1]
                    answer, flags = p3_metrics.answer_accuracy(final, spec, or_spoken=True)
                    if flags["acc"] != info["timing"] or task != score["task"]:
                        raise ValueError(info)
                    item = dict(problem=question(spec), gold=spec["gold"], reply=reply,
                                replies=[t for _, t in parts])
                    b = rl_scorer.score_reply(reply, item["gold"], "gsm8k")
                    info.update(b=b, stratum=f"{int(b)}{int(info['timing'])}")
                    if task == "gsm8k" and model != "W2":
                        checksum = prior.pop(episode(info), None)
                        if checksum and checksum != first.digest(item):
                            raise ValueError("Part 1 sample differs from traces")
                        continue
                    pool.append([dict(info, timing_reply=final, timing_answer=answer,
                                      b_answer=rl_scorer.gsm_answer(reply)), item])
        if lookup:
            raise ValueError("Unmatched scores")
        print(model, Counter((r["task"], r.get("stratum")) for r in frame if r["model"] == model), flush=True)
    if prior or len(frame) != 12000:
        raise ValueError("Incomplete frame")
    first.write(out / "frame.jsonl", frame)
    first.write(out / "pool.jsonl", pool)


def draw(pool, out):
    cells = defaultdict(list)
    for k, item in pool:
        cells[k["task"], k["model"], k["stratum"]].append((k, item))
    rng = random.Random(SEED)
    jobs = {"w2": [], "corr": [], "corr2": []}
    reader = []
    for task in BARS:
        for model in (("W2",) if task == "gsm8k" else MODELS):
            groups = [cells.pop((task, model, s)) for s in ("11", "00", "01")]
            agreement = 200 if task == "gsm8k" else 65
            yes = round(agreement * len(groups[0]) / (len(groups[0]) + len(groups[1])))
            for group, n, read in zip(groups, (yes, agreement-yes, agreement),
                                      (4, 3, 7 if model == "W2" else 6)):
                rng.shuffle(group)
                for j, job in enumerate(("w2",) if task == "gsm8k" else ("corr", "corr2")):
                    selected = []
                    for k, item in group[j*n:(j+1)*n]:
                        selected.append((dict(k, population=len(group), sampled=n, weight=len(group)/n,
                                              sha256=first.digest(item), reader_line=None), item))
                    if len(selected) != n:
                        raise ValueError("Insufficient episodes")
                    jobs[job].extend(selected)
                    if job == "corr":
                        for k, item in selected[:read]:
                            k["reader_weight"] = len(group)/read
                            reader.append((k, item))
    if cells:
        raise ValueError("Unexpected strata")
    rng.shuffle(reader)
    for i, (k, _) in enumerate(reader, 1):
        k["reader_line"] = i
    for job, selected in jobs.items():
        rng.shuffle(selected)
        dest = out / job
        dest.mkdir()
        first.write(dest / "sample.jsonl", (item for _, item in selected))
        first.write(dest / "key.jsonl", (dict(k, line=i) for i, (k, _) in enumerate(selected, 1)))
    first.write(out / "corr/reader.jsonl", (item for _, item in reader))


def inputs(dest):
    key, sample = [first.load(dest / f"{name}.jsonl") for name in ("key", "sample")]
    if len(key) != (390 if dest.name in ("corr", "corr2") else 400):
        raise ValueError("Incomplete sample")
    items = []
    for i, (k, r) in enumerate(zip(key, sample, strict=True), 1):
        if k["line"] != i or first.digest(r) != k["sha256"]:
            raise ValueError(f"Bad sample line {i}")
        items.append(dict(r, id=i, no_answer=None if r["reply"] else "empty_reply"))
    return key, items


def judge(dest):
    path = dest / "judge.jsonl"
    if path.exists():
        raise FileExistsError(path)
    from analysis.exp02.retention_r1_judge import evaluate

    _, items = inputs(dest)
    results, summary = evaluate(items)
    first.write(path, results)
    print(json.dumps(summary, indent=2))


def judged(dest):
    from analysis.exp02.retention_r1_judge import parse_verdict

    key, items = inputs(dest)
    for k, item, result in zip(key, items, first.load(dest / "judge.jsonl"), strict=True):
        verdict = result["judge_verdict"]
        valid = (verdict == "NO_ANSWER" and result["raw"] is None if item["no_answer"] else
                 verdict in ("CORRECT", "INCORRECT") and parse_verdict(result["raw"]) == verdict)
        if not valid or any(result[f] != v for f, v in item.items()):
            raise ValueError(f"Bad verdict or alignment at {dest} line {k['line']}")
        k["judge"] = verdict == "CORRECT"
    return key


def agreement(dest, keys):
    subset = sorted((k for k in keys if k["reader_line"]), key=lambda k: k["reader_line"])
    if [k["reader_line"] for k in subset] != list(range(1, 41)):
        raise ValueError("Reader mapping")
    matches, weights = [], []
    for k, item, label in zip(subset, first.load(dest / "reader.jsonl"),
                              first.load(dest / "labels.jsonl"), strict=True):
        first.check_label(item, label)
        if first.digest(item) != k["sha256"]:
            raise ValueError("Reader alignment")
        matches.append(k["judge"] == (label["verdict"] == "CORRECT"))
        weights.append(k["reader_weight"])
    return dict(matches=sum(matches), n=len(subset), weighted_pct=100*np.average(matches, weights=weights))


def episode(r):
    return r["model"], r["suite"], r["seed"], r["id"]


def replicates(frame, keys, draws, index):
    """First row is the census. Refit judge proportions in every resampled cell."""
    lookup = {episode(r): r for r in frame}
    if len(lookup) != len(frame) or len({episode(k) for k in keys}) != len(keys):
        raise ValueError("Duplicate episode")
    cells = defaultdict(list)
    for k in keys:
        r = lookup[episode(k)]
        if any(k[f] != r[f] for f in ("stratum", "b", "timing")) or k.get("problem_id", r["problem_id"]) != r["problem_id"]:
            raise ValueError("Key differs from frame")
        cells[r["stratum"]].append((r, k["judge"]))

    def counts(rows):
        return draws @ np.bincount([index[r["problem_id"]] for r in rows], minlength=len(index))

    tp, fp, tn, fn = np.zeros((4, len(draws)))
    for group in sorted({r["stratum"] for r in frame}):
        population = [r for r in frame if r["stratum"] == group]
        sample = cells[group]
        if not sample or any(k["population"] != len(population) or
                             k["sampled"] != len(sample) or k["weight"] != len(population)/len(sample)
                             for k in keys if k["stratum"] == group):
            raise ValueError("Missing or misweighted cell")
        n = counts(population)
        sampled = counts(r for r, _ in sample)
        positive = n * counts(r for r, yes in sample if yes) / sampled
        if population[0]["timing"]:
            tp += positive
            fp += n-positive
        else:
            fn += positive
            tn += n-positive
    total = tp+fp+tn+fn
    return dict(corrected=100*(tp+fn)/total, fpr=100*fp/(fp+tn), recall=100*tp/(tp+fn),
                offset=100*(fp-fn)/total)


def interval(x):
    return dict(point=x[0], ci95=np.percentile(x[1:], [2.5, 97.5]).tolist())


def analyze(task, frame, keys, models=MODELS, reps=10000):
    frame = [r for r in frame if r["task"] == task and r["model"] in models]
    ids = sorted({r["problem_id"] for r in frame})
    index = {p: i for i, p in enumerate(ids)}
    rng = np.random.default_rng(20261213)
    draws = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=reps)
    draws = np.vstack([np.ones(len(ids)), draws])
    results, series = {}, {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for m in models:
            rows = [r for r in frame if r["model"] == m]
            sample = [k for k in keys if k["model"] == m]
            series[m] = replicates(rows, sample, draws, index)
            raw = 100*np.mean([r["timing"] for r in rows])
            results[m] = dict(raw=raw, old_pass=bool(raw >= BARS[task]), n=len(sample),
                              judge_wrong=sum(not k["judge"] for k in sample),
                              early=100*np.mean([r["early"] for r in rows]))
    valid = np.isfinite([x for s in series.values() for x in s.values()]).all(axis=0)
    if not valid[0] or valid.sum()-1 < .99*reps:
        raise ValueError("Too many undefined replicates")
    tests = []
    for i, m in enumerate(models):
        s = series[m]
        results[m].update({name: interval(x[valid]) for name, x in s.items()})
        if "W2" in series and m != "W2":
            delta = (s["corrected"]-series["W2"]["corrected"])[valid]
            results[m].update(delta=interval(delta), corrected_pass=bool(delta[0] >= -3-1e-12))
        for ref in models[:i]:
            diff = (s["fpr"]-series[ref]["fpr"])[valid]
            tail = np.abs(diff[1:]-diff[0]) >= abs(diff[0])
            p = (1+int(tail.sum()))/len(diff) if np.ptp(diff[1:]) else None
            offset = (s["offset"]-series[ref]["offset"])[valid]
            tests.append(dict(model=m, reference=ref, difference=interval(diff), offset_delta=interval(offset), p=p,
                              bonferroni=None if p is None else min(1, p*3)))
    return dict(task=task, problems=len(ids), replicates=int(valid.sum()-1), models=results,
                old_bar=BARS[task], bar=interval(series["W2"]["corrected"][valid]-3) if "W2" in series else None,
                fpr_tests=tests)


def combined(out, extended):
    keys = judged(out / "corr")
    reader = agreement(out / "corr", keys)
    if extended:
        keys += judged(out / "corr2")
        for k in keys:
            k["sampled"] *= 2
            k["weight"] /= 2
    frame = first.load(out / "frame.jsonl")
    gsm = judged(out.parent / "gsm8k_extractor") + judged(out / "w2")
    return dict(gsm8k=analyze("gsm8k", frame, gsm), corr=analyze("corr", frame, keys), reader=reader)


def render(result):
    def ci(x):
        lo, hi = x["ci95"]
        return f"{x['point']:.2f} [{lo:.2f}, {hi:.2f}]"

    def verdict(ok):
        return "pass" if ok else "fail"

    lines = ["# Paired s0+s1 results", "",
             "Rates in %, differences in points. Brackets give problem-bootstrap 95% intervals."]
    for task in BARS:
        data = result[task]
        lines.extend(["", f"## {task} ({data['problems']} problems, {data['replicates']} draws)", "",
                      f"Corrected W2 minus three gives {ci(data['bar'])}%.", "",
                      "|Model|Timing|Old bar|Old verdict|Corrected|Corrected verdict|Corrected minus W2|",
                      "|---|---:|---:|---|---:|---|---:|"])
        for m, r in data["models"].items():
            old = verdict(r["old_pass"]) if m != "W2" else "ref"
            new = verdict(r["corrected_pass"]) if m != "W2" else "ref"
            diff = ci(r["delta"]) if m != "W2" else "—"
            lines.append(f"|{m}|{r['raw']:.3f}|{data['old_bar']}|{old}|{ci(r['corrected'])}|{new}|{diff}|")
        lines.extend(["", "|Model|Too early|Wrong / sampled|Timing FPR|Recall|Timing minus corrected|",
                      "|---|---:|---:|---:|---:|---:|"])
        for m, r in sorted(data["models"].items(), key=lambda pair: -pair[1]["early"]):
            lines.append(f"|{m}|{r['early']:.2f}|{r['judge_wrong']}/{r['n']}|{ci(r['fpr'])}|"
                         f"{ci(r['recall'])}|{ci(r['offset'])}|")
        lines.append("")
        for test in data["fpr_tests"]:
            p = test["bonferroni"]
            sig = f"adjusted p = {p:.4f}" if p is not None else "test undefined"
            lines.append(f"- FPR for {test['model']} minus {test['reference']} is {ci(test['difference'])}, {sig}. "
                         f"The difference in net inflation is {ci(test['offset_delta'])}.")
    read = result["reader"]
    lines.extend(["", f"Corr judge and reader agreed on {read['matches']}/40 ({read['weighted_pct']:.2f}% weighted).",
                  "", "Point verdicts use unrounded rates. Check whether the paired interval crosses −3. "
                  "A constant bootstrap interval at a boundary cannot exclude unseen errors. "
                  "Opening rates are descriptive. A higher FPR alone does not establish net inflation."])
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sample", "judge", "reader", "analysis", "part1"])
    parser.add_argument("--job", choices=["w2", "corr", "corr2"])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    out = storage / "runs/timing/extractor_audit2"
    if args.action == "sample":
        out.mkdir(exist_ok=True)
        if any((out / name).exists() for name in ("frame.jsonl", "pool.jsonl", "w2", "corr", "corr2")):
            raise FileExistsError(out)
        collect(storage, out)
        draw(first.load(out / "pool.jsonl"), out)
    elif args.action == "judge":
        if not args.job:
            parser.error("judge requires --job")
        judge(out / args.job)
    elif args.action == "reader":
        first.read_blind(out / "corr")
    elif args.action == "part1":
        result = analyze("gsm8k", first.load(out / "frame.jsonl"), judged(out.parent / "gsm8k_extractor"), MODELS[1:])
        print(json.dumps(result, indent=2))
    else:
        result = combined(out, args.extended)
        name = "analysis_extended" if args.extended else "analysis"
        report = render(result)
        with (out / f"{name}.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        with (out / f"{name}.md").open("x") as f:
            f.write(report)
        print(report)


if __name__ == "__main__":
    main()
