"""Build the native RL MATH training pool using R1's speech renderer."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


def training_specs(rows, test):
    from .retention_r1_specs import make_spec

    excluded = {x["unique_id"] for x in test} | {f"math500/{i}" for i in range(len(test))}
    problems = {" ".join(x["problem"].split()) for x in test}
    seen = set()
    for row in rows:
        key = row["id"]
        if (row["src"] != "math_train" or not re.fullmatch(r"math_train/[a-z_]+/\d+", key)
                or key in seen or key in excluded or " ".join(row["text"].split()) in problems):
            raise ValueError(f"Duplicate, non-train or MATH500 overlap: {key}")
        seen.add(key)
        if not (row["answer"] or "").strip():
            continue
        spec = make_spec("math_train", key.split("/", 1)[1], dict(problem=row["text"], answer=row["answer"]))
        assert spec["src"] == key and {key, spec["id"]}.isdisjoint(excluded)
        yield dict(spec, pool_id=spec["id"], pool_cell="math_train", level=row["level"])


def build(storage, path):
    from transformers import AutoTokenizer
    from analysis.exp02.p3_retention import math500_docs
    from .retention_r1_specs import render

    arrow, = (rtpaths.datasets_cache(storage) / "HuggingFaceH4___math-500/default").glob(
        "*/*/math-500-test.arrow")
    os.environ["RT_MATH500_ARROW"] = str(arrow)
    test = list(math500_docs())
    if len(test) != 500 or len({x["unique_id"] for x in test}) != 500:
        raise ValueError("Incomplete MATH500 exclusion set")
    source = storage / "data/p2v2/clean_math_train.jsonl"
    specs = list(training_specs(map(json.loads, source.read_text().splitlines()), test))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        for spec in specs:
            print(json.dumps(spec, sort_keys=True), file=f)
    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers")
    info = dict(by_level=Counter(s["level"] for s in specs), render=render(path, tok),
                excluded_test_ids=len(test), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with path.with_suffix(".json").open("x") as f:
        print(json.dumps(info, indent=2), file=f)
    print(info)


if __name__ == "__main__":
    root = Path(rtpaths.root())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "runs/timing/rl_n1d160/math_train.jsonl")
    build(root, parser.parse_args().out)
