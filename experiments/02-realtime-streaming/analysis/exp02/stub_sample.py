"""Build a blind P3v3 stub-check judge sample from evaluation dumps."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random

from analysis.exp02.mix_export import write_json, write_rows
from rtstream.stub_check import MATH_TASKS, VERDICTS, check, fragments, load_tokenizer, read_rows


DUMP_ROOT = Path("runs/rt_p3")
OUT_DIR = Path(os.environ.get("STUB_OUT", "runs/p3v3/stub"))
MODELS = ("4b", "1p7b")
SETS = ("sweep", "specs_null_heldout")
OOD_MODELS = ("p2v2_1p7b", "p2v2_4b", "current_4b")
OOD_PROBES = ("p1", "p2", "p2h", "p3w05", "p3w10")
SCALE_MODELS = {
    "4b": "current_4b",
    "p100": "current_1p7b",
    "p25": "p25_1p7b",
    "p25e12": "p25e12_1p7b",
    "p50": "p50_1p7b",
}
JUDGE_MATH_TASKS = MATH_TASKS - {"lmath"}
MATH_N = DOLLY_N = 200
SAMPLE_SEED = 20261130
POSITIVES_SEED = 2
BLIND_FIELDS = ("id", "task", "heard", "fragment", "later")


@dataclass(frozen=True)
class Source:
    group: str
    model: str
    directory: Path

    @property
    def dataset(self):
        return self.directory.name


def evaluation_sources(root, mode):
    for model in MODELS:
        for dataset in SETS:
            yield Source("gate", model, Path("eval_p2v2") / model / "c0_r1.0" / dataset)
    if mode == "gate":
        return
    for model in MODELS:
        yield Source("baseline", f"current_{model}",
                     Path("eval_p2v2_baseline") / model / "c0_r1.0" / "specs_null_heldout")
    for model in OOD_MODELS:
        for task in ("gsm8k", "null"):
            for probe in OOD_PROBES:
                group = "ood_p3" if probe.startswith("p3") else "ood_p1-p2-p2h"
                yield Source(group, model, Path("ood_probes/eval") / model / f"specs_{task}_{probe}")

    # Reference sweeps run before the gate, plus the OOD arrival-pairing check.
    for scale, model in SCALE_MODELS.items():
        yield Source("baseline", model, Path(f"eval_scale_{scale}/c0_r1.0/sweep"))
    for sweep in sorted(root.glob("eval_p4_temp/*/sweep")):
        yield Source("baseline", "current_1p7b", sweep.relative_to(root))
    yield Source("ood_p1-p2-p2h", "current_4b", Path("ood_probes/pairing_check/out/specs_pairing_check2"))


def proportional_sample(strata, n, rng):
    """Allocate by largest remainder, with a stable tie break by stratum."""
    total = sum(map(len, strata.values()))
    if total < n:
        raise ValueError(f"Need {n} fragments, but only {total} are available")
    if not n:
        return []
    quotas = {key: divmod(n * len(items), total) for key, items in strata.items()}
    remaining = n - sum(quota for quota, _ in quotas.values())
    extra = set(sorted(quotas, key=lambda key: (-quotas[key][1], key))[:remaining])
    return [item for key in sorted(strata)
            for item in rng.sample(strata[key], quotas[key][0] + (key in extra))]


def load_exclusions(paths):
    ids, episode_texts = set(), set()
    for path in paths:
        for row in read_rows(path):
            fragment_id = row["id"]
            ids.add(fragment_id)
            if "fragment" in row:
                model, dataset, _, suffix = fragment_id.split("/", 3)
                spec_id, _ = suffix.rsplit("/", 1)
                episode_texts.add((model, dataset, spec_id, row["fragment"]))
    return ids, episode_texts


def collect(storage, tok, *, sources, exclude, positives_only):
    root = storage / DUMP_ROOT
    excluded_ids, excluded_texts = load_exclusions(exclude)
    strata = defaultdict(list)
    source_counts = []
    seen = set()
    for source in evaluation_sources(root, sources):
        counts = defaultdict(Counter)
        dumps = []
        for path in sorted((root / source.directory / "dump").glob("tsample_*.jsonl.gz")):
            condition, seed = path.name.removesuffix(".jsonl.gz").removeprefix("tsample_").rsplit("_", 1)
            seed_id = seed if condition == "c0_r1.0" else f"{condition}_{seed}"
            dumps.append(str(path.relative_to(root)))
            for record in read_rows(path):
                spec = record["spec"]
                task = spec["task"]
                if spec["kind"] != "speech" or (positives_only and task not in JUDGE_MATH_TASKS):
                    continue
                task_counts = counts[task]
                for i, item in enumerate(fragments(record, tok), 1):
                    spec_id = item["id"]
                    item["id"] = f"{source.model}/{source.dataset}/{seed_id}/{spec_id}/early{i}"
                    if item["id"] in seen:
                        raise ValueError(f"Duplicate early fragment {item['id']}")
                    seen.add(item["id"])
                    text_key = (source.model, source.dataset, spec_id, item["fragment"])
                    if item["id"] in excluded_ids or text_key in excluded_texts:
                        continue
                    verdict = check(item["fragment"], item["heard"], task)
                    task_counts[verdict["verdict"]] += 1
                    if not positives_only or verdict["verdict"] == "content":
                        stratum = source.group if positives_only else source.model
                        strata[stratum, task].append((item, verdict))
        if dumps:
            source_counts.append(dict(group=source.group, model=source.model, dataset=source.dataset,
                                      directory=str(source.directory), dumps=dumps,
                                      available={task: task_counts["content"] for task, task_counts in counts.items()}))
    return strata, source_counts


def run(storage, seed=None, *, exclude=(), math_only=None, sources="gate", positives_only=None):
    out = storage / OUT_DIR
    items_path, key_path, stats_path = (out / name for name in
                                       ("judge_items.jsonl", "judge_key.jsonl", "fragments_all_stats.json"))
    for path in (items_path, key_path, stats_path):
        if path.exists():
            raise FileExistsError(path)
    positive_mode = positives_only is not None
    if seed is None:
        seed = POSITIVES_SEED if positive_mode else SAMPLE_SEED
    strata, source_counts = collect(storage, load_tokenizer(storage), sources=sources, exclude=exclude,
                                    positives_only=positive_mode)
    rng = random.Random(seed)
    if positive_mode:
        available = sum(map(len, strata.values()))
        sample = proportional_sample(strata, min(positives_only, available), rng)
        sampled_ids = {item["id"] for item, _ in sample}
        by_stratum = [
            dict(group=group, task=task, available=len(rows),
                 sampled=sum(item["id"] in sampled_ids for item, _ in rows))
            for (group, task), rows in sorted(strata.items())
        ]
        stats = dict(requested=positives_only, available=available, by_source_task=source_counts,
                     by_stratum=by_stratum)
    else:
        math = {key: rows for key, rows in strata.items() if key[1] in JUDGE_MATH_TASKS}
        dolly = {key: rows for key, rows in strata.items() if key[1] == "dolly"}
        sample = proportional_sample(math, MATH_N if math_only is None else math_only, rng)
        if math_only is None:
            sample += proportional_sample(dolly, DOLLY_N, rng)
        sample_counts = Counter((item["id"].split("/", 1)[0], item["task"]) for item, _ in sample)
        by_model_task = []
        for (model, task), rows in sorted(strata.items()):
            counts = Counter(result["verdict"] for _, result in rows)
            by_model_task.append(dict(model=model, task=task, total=len(rows), sampled=sample_counts[model, task],
                                      **{v: counts[v] for v in VERDICTS}))
        stats = dict(fragments=sum(map(len, strata.values())), by_model_task=by_model_task)

    rng.shuffle(sample)
    double_reads = set(rng.sample(range(len(sample)), len(sample) // 5))
    stats.update(seed=seed, sampled=len(sample), double_read=len(double_reads))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(items_path, (dict({k: item[k] for k in BLIND_FIELDS}, double_read=i in double_reads)
                            for i, (item, _) in enumerate(sample)))
    write_rows(key_path, (dict(id=item["id"], **result) for item, result in sample))
    write_json(stats_path, stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="sample seed (defaults to 2 for positives or 20261130 otherwise)")
    parser.add_argument("--sources", choices=("gate", "all"), default="gate", help="evaluation dumps to scan")
    parser.add_argument("--exclude", action="append", type=Path, default=[], metavar="IDS_FILE",
                        help="prior judge JSONL with IDs and optional fragment text (repeatable)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--math-only", type=int, metavar="N", help="sample N math fragments and no Dolly fragments")
    size.add_argument("--positives-only", type=int, metavar="N", help="sample up to N rule-positive math fragments")
    args = parser.parse_args()
    for flag, count in (("--math-only", args.math_only), ("--positives-only", args.positives_only)):
        if count is not None and count < 1:
            parser.error(f"{flag} requires a positive sample size")
    print(json.dumps(run(Path(rtpaths.root()), args.seed, exclude=args.exclude, math_only=args.math_only,
                         sources=args.sources, positives_only=args.positives_only), indent=2))


if __name__ == "__main__":
    main()
