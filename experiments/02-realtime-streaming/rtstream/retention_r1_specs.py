"""Build R1's MMLU sample and CPU-render the threshold evaluator's speech specs."""
from rtstream import paths as rtpaths

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from rtstream import p2_build as pb

FORM = ("speech", "mid", "ontime")
MMLU_SEED = "r1/mmlu/subset"


def mmlu_subset(population):
    """Keep IDs in dataset order so lm-eval logs the original doc_id for each example."""
    rng = random.Random(MMLU_SEED)
    return {subject: sorted(rng.sample(range(n), max(1, round(.2 * n))))
            for subject, n in sorted(population.items())}


def mmlu_digest(subjects):
    payload = json.dumps(subjects, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def add_mmlu(storage, out, manifest):
    cache = rtpaths.datasets_cache(storage) / "hails___mmlu_no_train"
    population = {}
    for path in cache.glob("*/*/*/dataset_info.json"):
        subject = path.parents[2].name
        splits = json.loads(path.read_text())["splits"]
        if subject in population or splits["dev"]["num_examples"] != 5:
            raise ValueError(f"Unexpected MMLU cache for {subject}")
        population[subject] = splits["test"]["num_examples"]
    if len(population) != 57 or sum(population.values()) != 14042:
        raise ValueError("Incomplete MMLU cache")
    subjects = mmlu_subset(population)
    data = dict(seed=MMLU_SEED, population=population, subjects=subjects,
                n=sum(map(len, subjects.values())), sha256=mmlu_digest(subjects))
    path = out / "mmlu_subset.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    manifest["sha256"][path.name] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    print("MMLU", data["n"], data["sha256"])


def load_mmlu(out):
    path = out / "mmlu_subset.json"
    digest = json.loads((out / "specs_manifest.json").read_text())["sha256"][path.name]
    raw = path.read_bytes()
    data = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != digest or data["sha256"] != mmlu_digest(data["subjects"])
            or data["subjects"] != mmlu_subset(data["population"]) or data["seed"] != MMLU_SEED
            or len(data["subjects"]) != 57 or sum(data["population"].values()) != 14042
            or sum(map(len, data["subjects"].values())) != data["n"] or data["n"] != 2809):
        raise ValueError("Inconsistent R1 MMLU subset")
    return data


def subset(levels, size=200):
    """Largest remainders with level as tie-breaker, then sample within levels."""
    groups = defaultdict(list)
    for i, level in enumerate(levels):
        groups[level].append(i)
    n = len(levels)
    if not 0 < size <= n:
        raise ValueError("Invalid subset size")
    quotas = {level: divmod(size * len(group), n) for level, group in groups.items()}
    ranked = sorted(groups, key=lambda level: (-quotas[level][1], level))
    extras = set(ranked[:size - sum(q for q, _ in quotas.values())])
    rng = random.Random("r1/math500/subset")
    return sorted(i for level in sorted(groups)
                  for i in rng.sample(groups[level], quotas[level][0] + (level in extras)))


def make_spec(name, i, doc):
    if name == "ifeval":
        constraints = [dict(id=key, kwargs=kw) for key, kw in
                       zip(doc["instruction_id_list"], doc["kwargs"], strict=True)]
        task, src = "dolly", dict(id=f"ifeval/{i}", rounds=[doc["prompt"]], constraints=constraints)
    else:
        task, src = "gsm8k", (i, doc["problem"], doc["answer"])
    # The P2 training arm can prepend a random request for a detailed answer. Keep the original question.
    with patch.object(pb, "input_form", lambda rng: FORM), patch.object(pb, "V2", False):
        spec = pb.make_spec(task, src, random.Random(f"r1/{name}/{i}"), i)
    return dict(spec, id=f"{name}/{i}/speech_mid", src=f"{name}/{i}", set=name, sweep=False)


def render(path, tok):
    from rtstream.eval.threshold_eval import plans_for
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer

    with path.open() as f:
        specs = list(map(json.loads, f))
    plans = plans_for(specs, tok, Ids.of(tok), StableTokenizer(tok))
    steps = [len({a[0] for a in plan.arrivals if a[1]}) for plan in plans]
    if len(plans) != len(specs) or min(steps) < 2:
        raise ValueError(f"{path}: expected multiple token-bearing input steps per item")
    remaining = [p.t_max - p.arrivals[-1][0] for p in plans]
    return dict(n=len(plans), min_arrival_steps=min(steps), max_arrival_steps=max(steps),
                post_input_steps=[min(remaining), max(remaining)])


def speech_specs(storage, out):
    from transformers import AutoTokenizer
    from analysis.exp02.p3_retention import math500_docs
    from smodel.eval.stream_ifeval import load_docs

    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers")
    docs, math = load_docs(), math500_docs()
    if (len(docs), len(math)) != (541, 500):
        raise ValueError("Incomplete R1 datasets")
    levels = list(math["level"])
    indices = subset(levels)
    manifest = dict(sha256={}, render={}, math500_indices=indices, math500_population=Counter(levels),
                    math500_by_level=Counter(levels[i] for i in indices))
    for name, data, selected in (("ifeval", docs, range(len(docs))), ("math500", math, indices)):
        path = out / f"specs_r1_{name}.jsonl"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for i in selected:
                f.write(json.dumps(make_spec(name, i, data[i]), sort_keys=True) + "\n")
        manifest["render"][name] = render(tmp, tok)
        manifest["sha256"][path.name] = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(path)
    return manifest


def main():
    storage = Path(rtpaths.root())
    out = storage / "runs/retention/r1/specs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "specs_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        for name in ("specs_r1_ifeval.jsonl", "specs_r1_math500.jsonl"):
            if hashlib.sha256((out / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Existing R1 spec changed: {name}")
    else:
        manifest = speech_specs(storage, out)
    add_mmlu(storage, out, manifest)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    print(manifest["math500_by_level"], manifest["render"])


if __name__ == "__main__":
    main()
