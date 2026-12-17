"""Frozen B vs timing on stored s01 GSM8K episodes. Only judge needs a GPU."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

SEED = "gsm8k/extractor/s01/2026-12-13"
RUNS = {
    "N1d160": ("b38/N1d160/read", "b38/N1d160/read"),
    "A_rqb": ("b35/A_rqb/read_restricted", "b35/b36a/rescore/s01"),
}
KEEP = {"N1d160": 72.19, "A_rqb": 72.47}
SUITES = {"wait_a": "specs_wait", "wait_b": "specs_wait_b", "content": "specs"}


def population(storage):
    from analysis.exp02 import p3_metrics, retention_r1_judge, timing_eval
    from analysis.exp02.p3v3_mix_export import load_tokenizer
    from analysis.exp02.rl_eot_calibration import rows
    from rtstream import rl_scorer

    tok = load_tokenizer(storage)
    root = storage / "runs/timing"
    for model, (run, scores) in RUNS.items():
        lookup = {}
        for r in rows(root / scores / "vs_timing_w2/candidate.jsonl"):
            if r["task"] == "gsm8k":
                key = r["suite"], r["seed"], r["id"]
                if key in lookup:
                    raise ValueError(f"Duplicate score {key}")
                lookup[key] = r
        if len(lookup) != 3200:
            raise ValueError(f"Incomplete scores for {model}")
        for seed in (0, 1):
            for suite, folder in SUITES.items():
                path = root / run / f"eval/{suite}/{folder}/dump/tsample_c0_r1.0_seed{seed}.jsonl.gz"
                for trace in rows(path):
                    spec = trace["spec"]
                    if spec["task"] != "gsm8k":
                        continue
                    score = lookup.pop((suite, seed, spec["id"]))
                    reply = retention_r1_judge.final_reply(trace, tok)
                    parts = list(timing_eval.segments(p3_metrics.derive_kinds(dict(trace), tok), tok))
                    # Replay timing_eval.score's content selection using stored openings.
                    end = max((a[0] for a in trace["arrivals"] if a[1] == 0), default=0)
                    content = [(s, t) for s, t in parts if s in score["openings"] and t]
                    final = " ".join(t for s, t in content if s >= end)
                    if not final and len(content) == 1:
                        final = content[0][1]
                    answer, flags = p3_metrics.answer_accuracy(final, spec, or_spoken=True)
                    if flags["acc"] != score["accuracy"]:
                        raise ValueError(f"Timing mismatch {model} {seed} {spec['id']}")
                    b = rl_scorer.correct(trace, tok)
                    timing = score["accuracy"]
                    blind = dict(problem=spec["text"], gold=spec["gold"], reply=reply,
                                 replies=[t for _, t in parts])
                    yield dict(model=model, suite=suite, seed=seed, id=spec["id"], b=b, timing=timing,
                               stratum=f"{int(b)}{int(timing)}", timing_reply=final, timing_answer=answer,
                               flags=flags, b_answer=rl_scorer.gsm_answer(reply)), blind
        if lookup:
            raise ValueError(f"Unmatched scores for {model}")


def load(path):
    with path.open() as f:
        return list(map(json.loads, f))


def write(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def draw(records, out):
    pools = defaultdict(list)
    for k, item in records:
        pools[k["stratum"], k["model"]].append((k, item))
    counts = Counter({cell: len(pool) for cell, pool in pools.items()})
    if counts != {("11", "N1d160"): 1244, ("00", "N1d160"): 890, ("01", "N1d160"): 1066,
                  ("11", "A_rqb"): 1109, ("00", "A_rqb"): 881, ("01", "A_rqb"): 1210}:
        raise ValueError(f"Unexpected s01 population {counts}")
    rng = random.Random(SEED)
    selected = []
    for group, total in [("11", round(200 * 2353 / 4124)), ("00", round(200 * 1771 / 4124)), ("01", 200)]:
        n, a = (counts[group, model] for model in RUNS)
        first = round(total * n / (n + a))
        for model, size in zip(RUNS, (first, total - first)):
            pool = pools[group, model]
            for k, item in rng.sample(pool, size):
                selected.append((dict(k, population=len(pool), sampled=size, weight=len(pool)/size,
                                      sha256=digest(item), reader_line=None), item))
    rng.shuffle(selected)
    # No reverse disagreements exist. Balance the available direction across models.
    reader = []
    for model in RUNS:
        pool = [(k, r) for k, r in selected if k["model"] == model and k["stratum"] == "01"]
        reader.extend(rng.sample(pool, 20))
    rng.shuffle(reader)
    for i, (k, _) in enumerate(reader, 1):
        k.update(reader_line=i, reader_weight=k["population"]/20)
    write(out / "sample.jsonl", (r for _, r in selected))
    write(out / "reader.jsonl", (r for _, r in reader))
    write(out / "key.jsonl", (dict(k, line=i) for i, (k, _) in enumerate(selected, 1)))


def judge(out):
    path = out / "judge.jsonl"
    if path.exists():
        raise FileExistsError(path)
    from analysis.exp02.retention_r1_judge import evaluate

    sample = load(out / "sample.jsonl")
    if len(sample) != 400:
        raise ValueError("Expected 400 episodes")
    items = [dict(r, id=i, no_answer=None if r["reply"] else "empty_reply")
             for i, r in enumerate(sample, 1)]
    results, summary = evaluate(items)
    write(path, results)
    print(json.dumps(summary, indent=2))


def read_blind(out):
    items = load(out / "reader.jsonl")
    labels = out / "labels.jsonl"
    done = load(labels) if labels.exists() else []
    if len(items) != 40 or len(done) > 40:
        raise ValueError("Expected 40 items")
    for item, label in zip(items, done):
        check_label(item, label)
    with labels.open("a") as f:
        for item in items[len(done):]:
            print(json.dumps(item, ensure_ascii=False, indent=2))
            verdict = ""
            while verdict not in ("CORRECT", "INCORRECT"):
                verdict = input("CORRECT or INCORRECT? ").strip().upper()
            print(json.dumps(dict(sha256=digest(item), verdict=verdict)), file=f, flush=True)


def check_label(item, label):
    if digest(item) != label["sha256"] or label["verdict"] not in ("CORRECT", "INCORRECT"):
        raise ValueError("Invalid or misaligned reader verdict")


def estimate(values):
    """Pairs (binary outcome, design weight). Approximate Wilson using Kish n."""
    if not values:
        return dict(n=0, rate=None, ci95=None)
    total = sum(w for _, w in values)
    p = sum(x*w for x, w in values) / total
    n = total**2 / sum(w*w for _, w in values)
    z = 1.959963984540054
    center = (p*n + z*z/2) / (n + z*z)
    half = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return dict(n=len(values), effective_n=n, rate=p, ci95=[max(0, center-half), min(1, center+half)])


def metrics(rows, reference, weight):
    return {name: {metric: estimate([(r[name], r[weight]) for r in rows if r[reference] == truth])
                   for metric, truth in (("fpr", False), ("recall", True))}
            for name in ("b", "timing")}


def correction(rows, keep):
    cells = defaultdict(list)
    for r in rows:
        cells[r["stratum"]].append(r)
    total = sum(cell[0]["population"] for cell in cells.values())
    result = {}
    for name in ("b", "timing"):
        positives = additions = removals = 0
        adjustments = {}
        for group, cell in cells.items():
            n = cell[0]["population"]
            if len(cell) != cell[0]["sampled"]:
                raise ValueError("Incomplete cell")
            q = sum(r["judge"] for r in cell) / len(cell)
            positive = cell[0][name]
            positives += n * positive
            additions += n * q * (not positive)
            removals += n * (1-q) * positive
            adjustments[group] = dict(population=n, sample=len(cell), judge_rate=q,
                                      change_pp=100*n*(q-positive)/total)
        corrected = (positives + additions - removals) / total
        result[name] = dict(raw=positives/total, add_pp=100*additions/total, subtract_pp=100*removals/total,
                            corrected=corrected, keep_pct=keep, delta_keep_pp=100*corrected-keep,
                            delta_bar_pp=100*corrected-71.2, cells=adjustments)
    result["judge"] = estimate([(r["judge"], r["weight"]) for r in rows])
    return result


def pattern(k, item):
    """Observable patterns for inspection, not causal labels."""
    if k["b_answer"] is not None:
        return "B extracted a different answer, possible intermediate match"
    last = re.split(r"(?<=[.!?])\s+|\n+", item["reply"])[-1]
    if not re.search(r"\d", last):
        return "No digits in closing sentence, check spoken form or missing answer"
    if not re.search(r"\banswer\b|\\boxed", last, re.I):
        return "No explicit answer marker in closing sentence"
    return "Answer marker with unsupported or ambiguous format"


def analyze(out):
    from analysis.exp02.retention_r1_judge import parse_verdict

    key, sample, reader, labels, judged = [load(out / f"{name}.jsonl")
                                          for name in ("key", "sample", "reader", "labels", "judge")]
    if list(map(len, (key, sample, reader, labels, judged))) != [400, 400, 40, 40, 400]:
        raise ValueError("Incomplete audit files")
    if sorted(k["reader_line"] for k in key if k["reader_line"]) != list(range(1, 41)):
        raise ValueError("Invalid reader mapping")
    types = defaultdict(list)
    for i, (k, item, row) in enumerate(zip(key, sample, judged, strict=True), 1):
        if (k["line"] != i or row["id"] != i or k["sha256"] != digest(item)
                or any(row[field] != v for field, v in item.items())):
            raise ValueError(f"Misaligned judge or sample line {i}")
        verdict = row["judge_verdict"]
        if verdict not in ("CORRECT", "INCORRECT") or parse_verdict(row["raw"]) != verdict:
            raise ValueError(f"Need explicit R1 verdict on line {i}, got {verdict}")
        k["judge"] = verdict == "CORRECT"
        if k["reader_line"]:
            j = k["reader_line"] - 1
            if reader[j] != item:
                raise ValueError(f"Reader mismatch on line {j+1}")
            check_label(item, labels[j])
            k["human"] = labels[j]["verdict"] == "CORRECT"
        if k["b"] != k["timing"]:
            group = pattern(k, item), verdict
            types[group].append(dict(line=i, gold=item["gold"], tail=item["reply"][-300:],
                                     timing_original=k["flags"]["acc_orig"],
                                     different_text=k["timing_reply"] != item["reply"]))
    subset = [k for k in key if "human" in k]
    disagreements = [k for k in key if k["b"] != k["timing"]]
    results = dict(judge_correct_on_disagreements=estimate([(k["judge"], k["weight"]) for k in disagreements]),
                   reader_correct_on_disagreements=estimate([(k["human"], k["reader_weight"]) for k in subset]),
                   reader_unweighted=metrics([dict(k, unit=1) for k in subset], "human", "unit"),
                   judge_population=metrics(key, "judge", "weight"),
                   reader_disagreements=metrics(subset, "human", "reader_weight"),
                   judge_reader_agreement=estimate([(k["judge"] == k["human"], k["reader_weight"])
                                                    for k in subset]),
                   corrected={m: correction([k for k in key if k["model"] == m], KEEP[m]) for m in RUNS})
    print(json.dumps(results, indent=2))
    results["patterns"] = [dict(pattern=p, judge=v, count=len(ex), examples=ex[:3])
                           for (p, v), ex in sorted(types.items())]
    with (out / "analysis.json").open("x") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sample", "judge", "reader", "analysis"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    out = args.out or storage / "runs/timing/gsm8k_extractor"
    if args.action == "sample":
        out.mkdir(parents=True, exist_ok=True)
        draw(population(storage), out)
    else:
        {"judge": judge, "reader": read_blind, "analysis": analyze}[args.action](out)


if __name__ == "__main__":
    main()
