"""Blind, segment-stratified review of frozen R1 streaming MATH500 judgements."""
import json
import random

from analysis.exp02 import retention_r1_judge as judge, retention_r1_structure as structure
from analysis.exp02.p3_retention import proportion
from analysis.exp02.retention_r1 import write

READER = ("id", "problem", "gold", "reply", "no_answer")
KEY = ("id", "judge_verdict", "raw", "segments")


def read_rows(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return by_id


def population(run, tok):
    """Count every model opening as in R1d. Use the exact saved judge inputs."""
    saved = read_rows(run / "judge/stream_math500.jsonl")
    parser = structure.Segments(tok)
    rows = []
    for row, verdict in structure.model_rows(run):
        spec = row["spec"]
        source = saved[spec["id"]]
        reply = judge.final_reply(row, tok)
        if (source["problem"] != spec["text"] or source["gold"] != spec["gold"]
                or source["reply"] != reply or source["no_answer"] != (None if reply else "empty_reply")
                or verdict != (judge.parse_verdict(source["raw"]) if reply else "NO_ANSWER")):
            raise ValueError(f"Judge inputs or verdict disagree for {spec['id']}")
        rows.append(dict(source, segments=parser.parse(row["ids"], row["roles"])["replies"]))
    return rows


def sample(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct validation items")
    rng = random.Random("r1/judge/validation/N1d160")
    pools = [[r for r in rows if r["judge_verdict"] == v] for v in judge.VERDICTS]
    if sum(map(len, pools)) < 40:
        raise ValueError("Need at least 40 valid judge verdicts")
    positives = max(40 - len(pools[1]), min(20, len(pools[0])))
    selected = []
    for pool, size in zip(pools, (positives, 40 - positives), strict=True):
        pool.sort(key=lambda r: r["id"])
        long = [r for r in pool if r["segments"] >= 4]
        short = [r for r in pool if r["segments"] < 4]
        # Reserve up to ten long replies. Only exceed ten if shorter replies run out.
        n_long = max(size - len(short), min(10, size, len(long)))
        selected.extend(rng.sample(long, n_long))
        selected.extend(rng.sample(short, size - n_long))
    rng.shuffle(selected)
    return selected


def candidates(rows):
    return [r for r in rows if r["judge_verdict"] == "CORRECT" and r["segments"] >= 3]


def reader(rows):
    return [dict({k: r[k] for k in READER}, human_verdict=None) for r in rows]


def key(rows):
    return [{k: r[k] for k in KEY} for r in rows]


def save_once(path, rows):
    if path.exists():
        saved = read_rows(path)
        # Re-running a draw must never erase a reader's work.
        if path.name != "key.jsonl":
            for row in saved.values():
                row["human_verdict"] = None
        if saved != {r["id"]: r for r in rows}:
            raise ValueError(f"Existing file differs, preserving {path}")
    else:
        write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def filled(path, expected):
    saved = read_rows(path)
    if saved.keys() != {r["id"] for r in expected}:
        raise ValueError(f"Unexpected or missing reader IDs in {path}")
    for source in expected:
        row = saved[source["id"]]
        if any(k not in row or row[k] != source[k] for k in READER):
            raise ValueError(f"Changed reader fields for {row['id']}")
        if row.get("human_verdict") not in judge.VERDICTS:
            raise ValueError(f"Need CORRECT or INCORRECT for {row['id']}")
    return saved


def agreement(rows):
    def metrics(group):
        result = judge.agreement(group) if group else dict(n=0, agreement=None, kappa=None, disagreements=[])
        fp = sum(r["judge_verdict"] == "CORRECT" for r in result["disagreements"])
        positives = sum(r["judge_verdict"] == "CORRECT" for r in group)
        return dict(result, false_positive_rate=proportion(fp, positives))

    return dict(note="Stratified sample by verdict with 4+ oversampling. Rates describe the sampled strata. "
                     "False positives use judge CORRECT as denominator.",
                overall=metrics(rows), segments_ge3=metrics([r for r in rows if r["segments"] >= 3]),
                segments_lt3=metrics([r for r in rows if r["segments"] < 3]))


def corrected(rows, reviews):
    selected = candidates(rows)
    if reviews.keys() != {r["id"] for r in selected}:
        raise ValueError("Expected the complete candidate set")
    original = sum(r["judge_verdict"] == "CORRECT" for r in rows)
    # All selected items were positives. Keep every other outcome, including no-answer.
    removed = [r["id"] for r in selected if reviews[r["id"]]["human_verdict"] == "INCORRECT"]
    hits = original - len(removed)
    return dict(reviewed=len(selected), changed_ids=removed, original=proportion(original, len(rows)),
                corrected=dict(proportion(hits, len(rows)), wilson95_pct=structure.wilson(hits, len(rows))))


def validate(storage, run, dest, command):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
    rows = population(run, tok)
    dest.mkdir(parents=True, exist_ok=True)
    full = command in ("judge-candidates", "judge-corrected")
    selected = candidates(rows) if full else sample(rows)
    path = dest / ("candidates.jsonl" if full else "sample.jsonl")
    key_path = dest / "key.jsonl"
    if command in ("judge-sample", "judge-candidates"):
        save_once(path, reader(selected))
        if not full:
            save_once(key_path, key(selected))
        print(path)
        return

    reviews = filled(path, selected)
    if full:
        result = corrected(rows, reviews)
    else:
        saved = read_rows(key_path)
        if saved != {r["id"]: r for r in key(selected)}:
            raise ValueError("Validation key differs from the frozen draw")
        result = agreement([dict(r, **saved[sid]) for sid, r in reviews.items()])
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    write(dest / ("corrected.json" if full else "agreement.json"), text + "\n")
    print(text)
