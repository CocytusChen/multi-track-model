"""Count early-opening verdicts on the frozen P2v2 export and Dolly sweep teacher."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import re

from analysis.exp02.mix_export import write_json, write_rows
from analysis.exp02.stub_sample import OUT_DIR
from rtstream.format import ENV_MARKERS, Ids, MODEL
from rtstream.stub_check import VERDICTS, check, fragments, load_tokenizer, read_rows


EXPORT = Path("runs/p2v2_sft_data/mix_20261128T112144Z")
TEACHER = Path("runs/p2v2_pilot/evt_dolly_sweep_teacher_clean/episodes.jsonl")
TEACHER_SPECS = Path("runs/p2v2_pilot/evt_dolly_sweep_teacher/specs.json")
SPEC_ID_PREFIX = re.compile(rb'^\s*\{"spec":\s*\{"id":\s*"([^"\\]+)"')
HAZARD_NORMALIZE = re.compile(r"[\W_]+")


def source_episodes(export, wanted=None):
    """Recover exact source rows from the export's receipts, validating both tokens and roles."""
    examples = {row["id"]: row for row in read_rows(export / "streaming.jsonl")
                if wanted is None or row["id"] in wanted}
    if wanted is not None and (missing := wanted - examples.keys()):
        raise ValueError(f"Missing frozen export IDs: {sorted(missing)[:10]}")
    sources = defaultdict(dict)
    for receipt in read_rows(export / "selection_ids.jsonl"):
        if receipt["kind"] != "streaming" or (wanted is not None and receipt["id"] not in wanted):
            continue
        example = examples.pop(receipt["id"])
        if receipt["provenance"] != example["provenance"]:
            raise ValueError(f"Receipt provenance mismatch for {example['id']}")
        sources[Path(receipt["input"])][receipt["provenance"]["spec_id"]] = example
    if examples:
        raise ValueError(f"Missing selection receipts for {len(examples)} examples")

    for path, pending in sorted(sources.items()):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as f:
            for line in f:
                # The frozen streams have spec.id first. Avoid decoding unselected episodes in multi-candidate files.
                prefix = SPEC_ID_PREFIX.match(line)
                record = None if prefix else json.loads(line)
                sid = prefix[1].decode() if prefix else record["spec"]["id"]
                example = pending.get(sid)
                if example is None:
                    continue
                record = record if record is not None else json.loads(line)
                spec, prov = record["spec"], example["provenance"]
                if (spec["task"], spec.get("round", 0), spec.get("cand", 0)) != (
                    example["task"], prov["round"], prov["cand"]
                ) or record["ids"] != example["input_ids"]:
                    continue
                if (record["prompt_len"] != example["prompt_len"]
                        or [int(role == MODEL) for role in record["roles"]] != example["model"]):
                    raise ValueError(f"Source role or prompt mismatch for {sid}")
                yield example, record
                del pending[sid]
                if not pending:
                    break
        if pending:
            raise ValueError(f"Missing exact source episodes in {path}: {', '.join(sorted(pending)[:5])}")


def episode_verdict(items):
    """Count an episode once, giving any content fragment precedence over a stub."""
    verdicts = {check(item["fragment"], item["heard"], item["task"])["verdict"] for item in items}
    return next(verdict for verdict in reversed(VERDICTS) if verdict in verdicts)


def historical_main_end(example, text, tok, arrival_ids, env_marker_ids):
    """Reproduce hazard_data.main_end's text match on the time-free exported stream."""
    main = HAZARD_NORMALIZE.sub("", text.lower())
    ids, model = example["input_ids"], example["model"]
    i, matched = example["prompt_len"], 0
    while i < len(ids):
        if ids[i] not in arrival_ids:
            i += 1
            continue
        j = i + 1
        while j < len(ids) and not model[j] and ids[j] not in env_marker_ids:
            j += 1
        block = HAZARD_NORMALIZE.sub("", tok.decode(ids[i + 1:j]).lower())
        if block and main.startswith(block, matched):
            matched += len(block)
            if matched == len(main):
                return j - 1
        i = j
    return None


def training_counts(storage, tok):
    markers = Ids.of(tok)
    arrival_ids = set(markers.in_d.values())
    env_marker_ids = set(tok.convert_tokens_to_ids(ENV_MARKERS))
    totals, verdicts = Counter(), defaultdict(Counter)
    content_ids, historical_ids, clock_ids = set(), set(), set()
    historical_cells, clock_cells = Counter(), Counter()
    for example, record in source_episodes(storage / EXPORT):
        prov, spec = example["provenance"], record["spec"]
        cell = (prov["source"], example["task"], prov["cell"])
        totals[cell] += 1
        items = fragments(record, tok)
        sid = example["id"]
        if items:
            verdict = episode_verdict(items)
            verdicts[cell][verdict] += 1
            if verdict == "content":
                content_ids.add(sid)

        if cell[:2] != ("new_p2v2", "dolly") or spec["constraints"] != []:
            continue
        if items:
            clock_ids.add(sid)
            clock_cells[cell[2]] += 1
        end = historical_main_end(example, spec["text"], tok, arrival_ids, env_marker_ids)
        if end is not None and any(t == markers.r and is_model for t, is_model in
                                   zip(example["input_ids"][:end + 1], example["model"][:end + 1])):
            historical_ids.add(sid)
            historical_cells[cell[2]] += 1

    by_cell = [dict(source=source, task=task, cell=name, examples=totals[source, task, name],
                    early=sum(verdicts[source, task, name].values()),
                    **{v: verdicts[source, task, name][v] for v in VERDICTS})
               for source, task, name in sorted(totals)]
    by_source_task = defaultdict(Counter)
    for row in by_cell:
        by_source_task[row["source"], row["task"]].update({k: row[k] for k in ("examples", "early", *VERDICTS)})
    constraint_free = dict(
        historical=len(historical_ids), historical_by_cell=dict(historical_cells),
        clock_based=len(clock_ids), clock_based_by_cell=dict(clock_cells),
        clock_only_ids=sorted(clock_ids - historical_ids), historical_only_ids=sorted(historical_ids - clock_ids),
        definition="New P2v2 Dolly examples with an empty source spec constraints list. Historical IDs use "
                   "hazard_data's normalized input text match. Clock-based IDs use the recorded input_end.",
    )
    report = dict(examples=sum(totals.values()), early=sum(row["early"] for row in by_cell),
                  **{v: sum(row[v] for row in by_cell) for v in VERDICTS},
                  by_source_task=[dict(source=s, task=t, **counts) for (s, t), counts in sorted(by_source_task.items())],
                  by_cell=by_cell, constraint_free=constraint_free)
    return report, content_ids, historical_ids


def teacher_counts(storage, tok):
    with (storage / TEACHER_SPECS).open() as f:
        specs = {spec["id"] for spec in json.load(f) if spec["kind"] == "speech" and spec["task"] == "dolly"}
    seen = set()
    verdicts = Counter()
    for record in read_rows(storage / TEACHER):
        sid = record["spec"]["id"]
        if sid not in specs or sid in seen:
            raise ValueError(f"Unexpected or repeated teacher episode {sid}")
        seen.add(sid)
        items = fragments(record, tok)
        if items:
            verdicts[episode_verdict(items)] += 1
    return dict(specs=len(specs), episodes=len(seen), missing_spec_ids=sorted(specs - seen),
                early=sum(verdicts.values()), **{v: verdicts[v] for v in VERDICTS})


def run(storage):
    out = storage / OUT_DIR
    content_path, constraint_path, stats_path = (out / name for name in
        ("train_content_ids.jsonl", "constraint_free_early_ids.jsonl", "stub_counts.json"))
    for path in (content_path, constraint_path, stats_path):
        if path.exists():
            raise FileExistsError(path)
    tok = load_tokenizer(storage)
    train, content_ids, constraint_ids = training_counts(storage, tok)
    stats = dict(training=train, teacher=teacher_counts(storage, tok))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(content_path, (dict(id=sid) for sid in sorted(content_ids)))
    write_rows(constraint_path, (dict(id=sid) for sid in sorted(constraint_ids)))
    write_json(stats_path, stats)
    return stats


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(Path(rtpaths.root())), indent=2))


if __name__ == "__main__":
    main()
