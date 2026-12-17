"""Export seeded context corruption over the frozen Option Z turn-state rows."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil

from analysis.exp02 import mix_export as mix
from rtstream.format import TS_IDS, TS_TYPES

CONT, END = TS_IDS
SENTENCE_FINAL = {i for i, name in enumerate(TS_TYPES, 1) if name.endswith("_sentence_final")}
COPY = ("selection_ids.jsonl", "clock_conflicts.jsonl")
TYPES = ("random", "stuck_cont", "false_end")


def positions(row):
    """Eligible flips need a supervised target and a later judgement that can learn from them."""
    ids, mask, tags = (row[k] for k in ("input_ids", "model", "ts_types"))
    judgements = [i for i, tag in enumerate(tags) if tag]
    past = [i for i in judgements[:-1] if mask[i]]
    first_end = next((i for i in judgements if ids[i] == END), None)
    false_starts = [i for i in past if ids[i] == CONT and tags[i] in SENTENCE_FINAL]
    return judgements, past, first_end, false_starts


def corrupt(row, sites, rng, flip_rate, *, stuck=False, false_end=False):
    judgements, past, first_end, false_starts = sites
    ids, mask = row["input_ids"], row["model"]
    next_judgement = dict(zip(judgements, judgements[1:]))
    eligible = set(past)
    structured = {}
    reserved = set()
    for kind, start in (("stuck_cont", first_end if stuck else None),
                        ("false_end", rng.choice(false_starts) if false_end else None)):
        run = []
        if start is not None:
            current = start
            for _ in range(rng.randint(1, 3)):
                if current not in eligible or ids[current] != ids[start]:
                    break
                run.append(current)
                current = next_judgement[current]
            reserved.add(current)
        structured[kind] = run
    structured_sites = set().union(*structured.values())
    random_sites = [i for i in past if i not in structured_sites and i not in reserved]
    flips = [i for i in random_sites if rng.random() < flip_rate]
    fallback = not (flips or structured_sites)
    if fallback:
        # A selected row must expose an erroneous history, even if its Bernoulli draws all missed.
        flips.append(rng.choice(random_sites))
    changed = structured_sites.union(flips)

    new_ids = ids.copy()
    targets = [token if target else -100 for token, target in zip(ids, mask, strict=True)]
    masked = 0
    for i in changed:
        new_ids[i] = CONT if ids[i] == END else END
        stop = next_judgement[i]
        masked += sum(mask[i + 1:stop])
        targets[i + 1:stop] = [-100] * (stop - i - 1)
    types = dict(random=flips, **structured)
    stats = Counter(rows_corrupted=1, corrupted_judgements=len(changed), masked_action_tokens=masked,
                    random_trials=len(random_sites), random_draw_flips=len(flips) - fallback,
                    random_fallback_rows=int(fallback))
    for kind, indices in types.items():
        stats[f"rows_{kind}"] = int(bool(indices))
        stats[f"judgements_{kind}"] = len(indices)
        stats[f"masked_tokens_{kind}"] = sum(sum(mask[i + 1:next_judgement[i]]) for i in indices)
        if kind != "random" and indices:
            stats[f"{kind}_length_{len(indices)}"] = 1
    return dict(row, input_ids=new_ids, label_ids=targets), stats


def select(source, rng, row_rate):
    """Meet each stream's row target and allocate structured runs across eligible selected rows."""
    selected, stuck, false_end = set(), [], []
    for kind in ("streaming", "branch"):
        eligible = {}
        count = 0
        for row in mix.rows(source / mix.KINDS[kind]):
            count += 1
            _, past, first_end, false_starts = positions(row)
            if past:
                eligible[row["id"]] = (first_end in past, bool(false_starts))
        n = min(len(eligible), round(row_rate * count))
        for sid in rng.sample(list(eligible), n):
            key = kind, sid
            selected.add(key)
            if eligible[sid][0]:
                stuck.append(key)
            if eligible[sid][1]:
                false_end.append(key)
    return (selected, set(rng.sample(stuck, min(len(stuck), round(len(selected) / 2)))),
            set(rng.sample(false_end, min(len(false_end), round(len(selected) / 6)))))


def rates(counts):
    summary = {k: counts[k] for k in ("rows", "rows_corrupted", "judgements", "ce_labels",
               "corrupted_judgements", "masked_action_tokens", "random_trials", "random_draw_flips",
               "random_fallback_rows")}
    for kind in TYPES:
        for unit in ("rows", "judgements", "masked_tokens"):
            key = f"{unit}_{kind}"
            summary[key] = counts[key]
    for kind in ("stuck_cont", "false_end"):
        summary[f"{kind}_lengths"] = {length: counts[f"{kind}_length_{length}"] for length in (1, 2, 3)}
    summary.update({f"{key}_share": counts[key] / counts[total] if counts[total] else None
                    for key, total in (("rows_corrupted", "rows"), ("corrupted_judgements", "judgements"),
                                       ("masked_action_tokens", "ce_labels"), ("random_draw_flips", "random_trials"),
                                       *((f"rows_{t}", "rows_corrupted") for t in TYPES))})
    return summary


def export(source, out, seed, row_rate=0.30, flip_rate=0.10):
    if not (0 <= row_rate <= 1 and 0 <= flip_rate <= 1):
        raise ValueError("row and flip rates must be between zero and one")
    rng = random.Random(seed)
    selected, stuck, false_end = select(source, rng, row_rate) if row_rate else (set(), set(), set())
    out.mkdir(parents=True)
    by_kind, by_task = defaultdict(Counter), defaultdict(Counter)
    for kind, name in mix.KINDS.items():
        with (source / name).open("rb") as original, (out / name).open("wb") as target:
            for line in original:
                row = json.loads(line)
                counts = Counter(rows=1, judgements=sum(bool(t) for t in row.get("ts_types", ())),
                                 ce_labels=sum(row["model"][1:]))
                key = kind, row["id"]
                if key in selected:
                    row, changes = corrupt(row, positions(row), rng, flip_rate, stuck=key in stuck,
                                           false_end=key in false_end)
                    counts.update(changes)
                    line = json.dumps(row, separators=(",", ":")).encode() + b"\n"
                target.write(line)
                by_kind[kind].update(counts)
                by_task[row["task"]].update(counts)
    with (out / "train.jsonl").open("wb") as target:
        for name in mix.KINDS.values():
            with (out / name).open("rb") as part:
                shutil.copyfileobj(part, target)
    for name in COPY:
        shutil.copyfile(source / name, out / name)

    report = dict(overall=rates(sum(by_kind.values(), Counter())),
                  by_kind={k: rates(v) for k, v in by_kind.items()},
                  by_task={k: rates(v) for k, v in sorted(by_task.items())})
    mix.write_json(out / "corruption_stats.json", report)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["turnstate_corruption"] = dict(source=str(source.resolve()),
                                          source_manifest_sha256=mix.sha256(source / "manifest.json"),
                                          seed=seed, row_rate=row_rate, flip_rate=flip_rate)
    manifest["outputs"] = {name: mix.sha256(out / name) for name in manifest["outputs"]}
    manifest["outputs"]["corruption_stats.json"] = mix.sha256(out / "corruption_stats.json")
    mix.write_json(out / "manifest.json", manifest)
    return report


def main():
    task = Path(rtpaths.root()) / "runs/turnstate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=task / "export/arm_S_ts_z")
    parser.add_argument("--out", type=Path, default=task / "export/arm_S_ts_c")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--row-rate", type=float, default=0.30)
    parser.add_argument("--flip-rate", type=float, default=0.10)
    args = parser.parse_args()
    report = export(args.source, args.out, args.seed, args.row_rate, args.flip_rate)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
