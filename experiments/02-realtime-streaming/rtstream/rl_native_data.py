"""Training-side pools for native RL. No model or tokenizer needed."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

from analysis.exp02.mix_export_eval import normalize, source_ids
from analysis.exp02.timing_prepare import eval_paths
from .p5_pool import Heldout, Item, clean_spec_question, rows

PANEL_SHA = "64aca7e594a2985d0d9faa7d604f2e5a6fc3b7da0ca4ee5cbc7dc4c5662facfa"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_mix(init, ref):
    if init.resolve() != ref.resolve():
        raise ValueError("--ref must be the same checkpoint as --init")
    files = [p for p in (init / "run_info.json", init.parent / "run_info.json") if p.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one run_info.json for {init}")
    run = files[0].parent
    info = json.loads(files[0].read_text())
    candidates = [run / "mix.jsonl.gz"]
    if info.get("parent_recipe"):
        candidates.append(run.parent / info["parent_recipe"] / "mix.jsonl.gz")
    if info.get("mix"):
        candidates.append(run.parent / (info["mix"] + "_data") / "mix.json")
    for key in ("data", "mix_path"):
        if isinstance(info.get(key), str):
            candidates.append(run / info[key])
    matches = set()
    for path in candidates:
        if path.is_file():
            sha = json.loads(path.read_text())["data_sha256"] if path.name == "mix.json" else digest(path)
            if info.get("data_sha256") == sha:
                matches.add(path.resolve())
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous mix for {init} matching run_info.data_sha256: {matches}")
    mix, = matches
    if info.get("query") == "restricted" or (run / "head_folded_restricted.pt").exists():
        raise ValueError(f"Restricted folded head ({mix}) unsupported: needs folded-head split logprobs, "
                         "query masking, auxiliary targets and a matched parity gate")
    if not mix.name.endswith(".jsonl.gz"):
        raise ValueError("Native survival needs prepared batches with causal positions")
    return mix


def held(sid):
    return int(hashlib.sha256(sid.encode()).hexdigest(), 16) % 10 == 0


def survival_batches(path, excluded):
    with gzip.open(path, "rt") as f:
        for batch in map(json.loads, f):
            keep = [r for r in batch if r["positions"] and r["item"] not in excluded
                    and r["id"].split("#")[0] not in excluded and not held(r["item"])]
            if keep:
                yield keep


def absorption(spec):
    """Use only spoken training tasks followed by their verbatim checkable instructions."""
    if spec["task"] != "dolly" or spec["kind"] != "speech" or not spec.get("constraints"):
        return False
    tail = " ".join(c["text"] for c in spec["constraints"])
    return bool(tail and spec["text"].endswith(" " + tail) and spec["text"][:-len(tail)].strip())


def exclusions(storage):
    import pyarrow.ipc as ipc

    panel = storage / "runs/timing/dolly_panel/panel_specs.jsonl"
    if digest(panel) != PANEL_SHA:
        raise ValueError("Locked Dolly panel hash mismatch")
    arrow, = (rtpaths.datasets_cache(storage) / "HuggingFaceH4___math-500/default").glob(
        "*/*/math-500-test.arrow")
    with ipc.open_stream(str(arrow)) as stream:
        test = stream.read_all().to_pylist()
    suites = {name: list(rows(path)) for name, path in eval_paths(storage).items()}
    suites["panel"] = list(rows(panel))
    suites["ifeval"] = list(rows(storage / "runs/retention/r1/specs/specs_r1_ifeval.jsonl"))
    suites["math500"] = [dict(id=f"math500/{i}", src=x["unique_id"], text=x["problem"]) for i, x in enumerate(test)]
    if (len({x["unique_id"] for x in test}) != 500 or len(suites["ifeval"]) != 541
            or not all(suites.values())):
        raise ValueError("Incomplete exclusion set")
    return Heldout(suites)


def overlap(index, spec):
    # Synthetic timing IDs like dolly/0 are distinct from raw panel source keys dolly/0.
    item = Item(spec["id"], clean_spec_question(spec), "train", aliases=source_ids(spec, training=True))
    matches = index.matches(item)
    if "panel" in matches and spec["id"].startswith("dolly/"):
        item.id = ""
        matches = index.matches(item)
    return matches


def keys(s):
    return {s["id"], *source_ids(s, training=True), "text:" + normalize(clean_spec_question(s))}


def partition(specs, index):
    unique, rejected, excluded = {}, Counter(), set()
    for s in specs:
        if s["id"] in unique:
            raise ValueError(f"Duplicate pool spec {s['id']}")
        bad = overlap(index, s)
        if bad:
            rejected.update(bad)
            excluded.update(keys(s))
            continue
        unique[s["id"]] = s
    validation = [s for s in unique.values() if held(s["id"])]
    reserved = set().union(*(keys(s) for s in validation))
    train = [s for s in unique.values() if keys(s).isdisjoint(reserved)]
    if any(overlap(index, s) for s in train + validation):
        raise ValueError("Evaluation leakage")
    excluded.update(reserved)
    excluded.update(unique.keys() - {s["id"] for s in train})
    return train, validation, excluded, rejected


def gsm8k_train(spec):
    return spec["task"] == "gsm8k" and spec.get("src", "").startswith("gsm8k_train/")


def components(spec):
    if spec.get("set") == "math_train":
        return ["math"]
    result = ["timing"]
    if gsm8k_train(spec):
        result.append("gsm8k")
    if absorption(spec):
        result.append("absorption")
    return result


STREAM = dict(timing="A", gsm8k="B", math="B", absorption="C")


def pools(storage, timing, math, math_mix=(0, 1)):
    def specs():
        yield from rows(timing)
        for s in rows(math):
            if s.get("set") != "math_train" or not s["src"].startswith("math_train/"):
                raise ValueError("Expected MATH train")
            yield s

    train, valid, excluded, rejected = partition(specs(), exclusions(storage))
    active = {"timing", "absorption"}
    active.update(k for k, w in zip(("gsm8k", "math"), math_mix, strict=True) if w)
    buckets = {k: [] for k in STREAM}
    for spec in train:
        for k in components(spec):
            if k in active:
                buckets[k].append(dict(spec, streams=STREAM[k]))
    hold = []
    counts = Counter(dict.fromkeys(STREAM, 0))
    for spec in valid:
        parts = [k for k in components(spec) if k in active]
        if parts:
            hold.append(dict(spec, streams="".join(STREAM[k] for k in parts)))
            counts.update(parts)
    if any(not buckets[k] or not counts[k] for k in active):
        raise ValueError("Empty pool component")
    info = dict(training={k: len(v) for k, v in buckets.items()}, heldout=counts, unique_heldout=len(hold),
                eval_exclusions=rejected, timing_sha=digest(timing), math_sha=digest(math), panel_sha=PANEL_SHA,
                heldout_ids=sorted(s["id"] for s in hold))
    return buckets, hold, excluded, info


def allocate(n, proportions):
    if min(proportions) < 0 or sum(proportions) <= 0:
        raise ValueError("Invalid mixing proportions")
    quotas = [n * p / sum(proportions) for p in proportions]
    result = list(map(int, quotas))
    for i in sorted(range(len(result)), key=lambda j: result[j] - quotas[j])[:n - sum(result)]:
        result[i] += 1
    return result


def monitor_sample(hold, seed):
    """Keep the original proportional draw, then expand only the held-out null stratum."""
    rng = random.Random(f"{seed}/holdout")
    result = []
    for math, cap in ((True, 300), (False, 960)):
        strata = {}
        for spec in hold:
            if (spec.get("set") == "math_train") == math:
                key = (spec["streams"], spec["task"], gsm8k_train(spec))
                strata.setdefault(key, []).append(spec)
        groups = [strata[k] for k in sorted(strata)]
        if groups:
            sizes = list(map(len, groups))
            for group, n in zip(groups, allocate(min(cap, sum(sizes)), sizes), strict=True):
                result.extend(rng.sample(sorted(group, key=lambda s: s["id"]), n))
    # Consume the old quotas above so later strata retain their original draws.
    selected = [s for s in result if s["task"] == "null"]
    seen = {s["id"] for s in selected[:500]}
    result = [s for s in result if s["task"] != "null" or s["id"] in seen]
    remaining = sorted((s for s in hold if s["task"] == "null" and s["id"] not in seen),
                       key=lambda s: s["id"])
    result.extend(rng.sample(remaining, min(len(remaining), 500 - len(seen))))
    return result


def write_panel(out, hold, info, seed):
    panel = monitor_sample(hold, seed)
    greedy = [dict(s, streams="G") for s in hold
              if "A" in s["streams"] and ("B" in s["streams"] or gsm8k_train(s) or s["task"] == "corr")]
    ids = [s["id"] for s in panel]
    split = dict(info, monitor_ids=ids, greedy_ids=[s["id"] for s in greedy])
    subsample = out / "holdout_subsample.json"
    subsample.write_text(json.dumps(ids, indent=2) + "\n")
    (out / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    sha = digest(subsample)
    (out / "holdout_subsample.json.sha256").write_text(f"{sha}  {subsample.name}\n")
    manifest = dict(seed=seed, subsample_sha256=sha, split_sha256=digest(out / "split.json"),
                    timing_sha256=info["timing_sha"], math_sha256=info["math_sha"], panel_sha256=info["panel_sha"])
    (out / "holdout_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return panel, greedy, split, sha


def sample(buckets, args, step):
    rng = random.Random(f"{args.seed}/groups/{step}")
    a, b, c = allocate(args.groups_per_step, args.mix)
    gsm, math = allocate(b, args.math_mix)
    groups = []
    for key, n in zip(STREAM, (a, gsm, math, c), strict=True):
        if n:
            groups.extend(rng.sample(buckets[key], n))
    rng.shuffle(groups)
    return groups


def check_math_mix(math_mix):
    allocate(1, math_mix)
    if math_mix[0]:
        print("WARNING: Nonzero GSM8K share requested for B despite low extractor recall", flush=True)


def pool_args(ap):
    timing = Path(rtpaths.root()) / "runs/timing"
    ap.add_argument("--math_mix", type=float, nargs=2, default=[0, 1], metavar=("GSM8K", "MATH"))
    ap.add_argument("--timing_pool", type=Path, default=timing / "b22/timing_mix/pool.jsonl")
    ap.add_argument("--math_pool", type=Path, default=timing / "rl_n1d160/math_train.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    pool_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=160)
    args = parser.parse_args()
    check_math_mix(args.math_mix)
    buckets, hold, _, info = pools(Path(rtpaths.root()), args.timing_pool, args.math_pool, args.math_mix)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, specs in (("absorption", buckets["absorption"]), ("heldout", hold)):
        with (args.out / (name + ".jsonl")).open("x") as f:
            for s in specs:
                print(json.dumps(s), file=f)
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2))
    print({k: v for k, v in info.items() if k != "heldout_ids"})
    panel, _, _, sha = write_panel(args.out, hold, info, args.seed)
    print("holdout", len(panel), "null", sum(s["task"] == "null" for s in panel), "--holdout_lock", sha)
