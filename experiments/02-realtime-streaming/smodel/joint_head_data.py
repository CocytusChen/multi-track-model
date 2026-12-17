"""Reconstruct B35's fixed mix from the B30 export and B34 item split."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch

from analysis.exp02 import decision_head as h0, decision_head_h1b as capped
from analysis.exp02 import timing_export
from analysis.exp02 import timing_dagger as td
from analysis.exp02.decision_head_h1 import MASKED, PROBE, listening_positions
from analysis.exp02.rl_eot_calibration import episode_sources, rows, selected_episodes
from analysis.exp02.timing_boundary import boundary_test, branch_tokens
from analysis.exp02.timing_prepare import label_cache
from rtstream.format import BASE_VOCAB, Ids
from smodel.masks import single_collate
from smodel.train import p2_item

MAX_LEN = 12288
POSITION_FIELDS = ("index", "episode", "target", "window", "r_elapsed")
COHORT_SIZES = {"rollout": 565, "export": 605}


def b34_split(run):
    collection = h0.read_json(run / "collect.json")
    path = run / "positions.jsonl.gz"
    if h0.sha256(path) != collection["manifest_sha256"]:
        raise ValueError("B34 positions differ from collect.json")
    by_item, held, fit_rollouts = {}, defaultdict(set), {}
    seen = set()
    for row in rows(path):
        item, source, split = (row[k] for k in ("item", "source", "split"))
        if (source, item) in seen or by_item.setdefault(item, split) != split:
            raise ValueError(f"Inconsistent B34 split for {source}/{item}")
        seen.add((source, item))
        if split == "heldout":
            held[source].add(item)
        elif split == "fit" and source == "rollout":
            fit_rollouts[item] = row
        elif split != "fit":
            raise ValueError(f"Unknown B34 split {split}")
    counts = {source: len(items) for source, items in held.items()}
    heldout = set().union(*held.values())
    if (counts != COHORT_SIZES or len(heldout) != 1086 or len(fit_rollouts) != 2297
            or held != {k: set(v) for k, v in collection["heldout_items"].items()}):
        raise ValueError("Unexpected B34 held-out cohort or rollout fit split")
    return collection, heldout, fit_rollouts


def teacher_row(example, positions):
    item = example["provenance"]["spec_id"]
    kind = "branch" if "branch" in example else "chat" if example["provenance"]["source"] == "chat" else "streaming"
    return dict(p2_item(example), item=item, id=example["id"], kind=kind, positions=positions)


def rollout_row(trace, positions):
    item = trace["spec"]["id"]
    ids = trace["ids"]
    return dict(input_ids=ids, labels=[-100] * len(ids), item=item, id=item, kind="rollout", positions=positions)


def validate_rows(examples, heldout, *, guard=False):
    for row in examples:
        if (row["item"] in heldout) != guard or (row["id"] in heldout and not guard):
            raise ValueError(f"Unexpected hold-out membership for {row['id']}")
        if guard and (row["kind"] != "streaming" or row["positions"]):
            raise ValueError("The CE guard requires held-out streaming teacher rows with no S targets")
        if row["kind"] == "rollout" and any(t != -100 for t in row["labels"]):
            raise ValueError(f"Rollout {row['id']} has token CE targets")
        if len(row["input_ids"]) > MAX_LEN or len(row["input_ids"]) != len(row["labels"]):
            raise ValueError(f"Invalid training length for {row['id']}")


def reconstruct_parents(source, wanted, tok):
    if not wanted:
        return
    receipts = td.unique_index(r for r in rows(source / "selection_ids.jsonl") if r["kind"] == "streaming")
    examples = td.unique_index(r for r in rows(source / "streaming.jsonl") if r["id"] in wanted)
    if examples.keys() != wanted:
        raise ValueError(f"Missing streaming parents at {source}: {sorted(wanted - examples.keys())[:5]}")
    matches, *_ = episode_sources(source / "streaming.jsonl", only_ids=wanted)
    for sid, raw, _ in selected_episodes(matches, normalize_reply=td.wait_reply_normalizer(receipts, tok)):
        row = examples.pop(sid)
        yield sid, row, receipts[sid], raw
    if examples:
        raise ValueError(f"Missing raw teacher traces: {sorted(examples)[:5]}")


def matches_branch(example, parent, markers):
    point, delay = (example["branch"][key] for key in ("o", "delay_s"))
    late = point + 2 * delay
    ids = example["input_ids"]
    suffix = len(ids) - late
    return (0 < point < len(parent) and parent[point].id == markers.r and suffix > 0
            and [t.id for t in parent[:point]] == ids[:point]
            and [t.id for t in parent[point:point + suffix]] == ids[late:]
            and ids[point:late] == [markers.sleep_k[5], markers.wake_k[5]] * delay)


def branch_trace(example, receipt, spec, parent, arrivals, markers):
    if not matches_branch(example, parent, markers):
        raise ValueError(f"Recovery branch differs from its parent: {example['id']}")
    point, delay = (example["branch"][key] for key in ("o", "delay_s"))
    suffix = len(example["input_ids"]) - point - 2 * delay
    tokens = branch_tokens((example, receipt), parent)
    # The branch export masks the prefix for CE. The survival trace restores its actual model roles.
    roles = [t.model for t in parent[:point]] + [1, 0] * delay + [t.model for t in parent[point:point + suffix]]
    trace = make_trace(spec, example["prompt_len"], tokens,
                       [a for a in arrivals if a[0] <= parent[point].clock], tokens[-1].clock + 1, roles=roles)
    trace["truncated"] = point + suffix < len(parent)
    return trace


def make_trace(spec, prompt, tokens, arrivals, end, *, roles=None):
    if roles is None:
        roles = [t.model for t in tokens]
    return dict(spec=spec, ids=[t.id for t in tokens], clock_at=[t.clock for t in tokens],
                roles=["model" if role else "env" for role in roles], arrivals=arrivals, clock=end, prompt_len=prompt)


def teacher_positions(source, examples, tok, markers, positions_for):
    by_parent = defaultdict(list)
    by_fixed_parent = defaultdict(list)
    for example in examples:
        if "branch" in example:
            groups = by_parent if example["branch"].get("sleeping_listener") else by_fixed_parent
            groups[example["id"].rsplit("#", 1)[0]].append(example)
        elif example["provenance"]["source"] != "chat":
            by_parent[example["id"]].append(example)
    branch_ids = {ex["id"] for ex in examples if "branch" in ex}
    receipts = td.unique_index(r for r in rows(source / "selection_ids.jsonl") if r["id"] in branch_ids)
    provenance = h0.read_json(source / "manifest.json")["timing_policy"]
    fixed = Path(provenance["source"])
    plans = {r["id"]: r for r in rows(Path(provenance["plan"])) if r["id"] in by_parent}
    fixed_receipts = td.unique_index(r for r in rows(fixed / "selection_ids.jsonl")
                                     if r["kind"] == "streaming" and r["id"] in by_parent)
    retimed = defaultdict(list)

    def branch_positions(example, raw, tokens, arrivals):
        trace = branch_trace(example, receipts[example["id"]], raw["spec"], tokens, arrivals, markers)
        if trace["spec"]["id"] != example["provenance"]["spec_id"]:
            raise ValueError(f"Branch source item differs from train.jsonl: {example['id']}")
        return example["id"], positions_for(trace)

    for directory, by_id in ((source, by_parent), (fixed, by_fixed_parent)):
        for sid, row, receipt, raw in reconstruct_parents(directory, set(by_id), tok):
            parent, arrivals, end = td.export_tokens(row, receipt, raw, markers)
            for example in by_id[sid]:
                if "branch" in example:
                    if matches_branch(example, parent, markers):
                        yield branch_positions(example, raw, parent, arrivals)
                        continue
                    if not example["branch"].get("sleeping_listener"):
                        raise ValueError(f"Original branch has no matching fixed parent: {example['id']}")
                    # The B30 boundary overlay can move the main opening after the branch has been exported.
                    timing = td.export_retime(row)
                    if timing.get("treatment") == "retime_later":
                        retimed[sid].append((example, timing))
                        continue
                    if raw.get("resume"):
                        plan = dict(plans[sid], treatment=timing["treatment"])
                        before, before_receipt = timing_export.resume_pair(
                            fixed_receipts[sid], raw, Path(receipt["input"]), plan, tok)
                        parent_before, arrivals_before, _ = td.export_tokens(before, before_receipt, raw, markers)
                    else:
                        parent_before, arrivals_before = td.trace_tokens(raw), raw["arrivals"]
                    yield branch_positions(example, raw, parent_before, arrivals_before)
                else:
                    trace = make_trace(raw["spec"], row["prompt_len"], parent, arrivals, end)
                    if (trace["ids"] != example["input_ids"]
                            or trace["spec"]["id"] != example["provenance"]["spec_id"]):
                        raise ValueError(f"Teacher trace differs from train.jsonl: {example['id']}")
                    yield example["id"], positions_for(trace)
    for sid, row, receipt, raw in reconstruct_parents(fixed, set(retimed), tok):
        for example, timing in retimed[sid]:
            choice = timing["timers"], timing["opening"] - timing["old"]
            before, before_receipt = timing_export.retime_pair(row, receipt, raw, plans[sid], markers,
                                                               splice_choice=choice)
            parent, arrivals, _ = td.export_tokens(before, before_receipt, raw, markers)
            yield branch_positions(example, raw, parent, arrivals)


def source_traces(timing, keys, tok, markers, collection):
    source = timing / "b30/export_bt4/arm_S"
    teachers = {sid: kind for kind, sid in keys if kind != "rollout"}
    examples = [ex for ex in rows(source / "train.jsonl") if ex["id"] in teachers]
    tasks = {ex["id"]: ex["task"] for ex in examples}
    for sid, kind in teachers.items():
        if kind == "chat":
            yield (kind, sid), tasks[sid], None
    for sid, trace in teacher_positions(source, examples, tok, markers, lambda trace: trace):
        yield (teachers[sid], sid), tasks[sid], trace

    for receipt in (collection, h0.read_json(timing / "b35/roll/collect.json")):
        for path, digest in receipt["source_dumps"].items():
            if h0.sha256(Path(path)) != digest:
                raise ValueError(f"Rollout dump changed at {path}")
            for trace in rows(Path(path)):
                key = "rollout", trace["spec"]["id"]
                if key in keys:
                    yield key, trace["spec"]["task"], trace


def mixed_batches(rollouts, teachers, micro_batch, *, seed=0):
    """Shuffle length-matched mixed micro-batches, preserving exactly three copies of each rollout."""
    if len(teachers) != 3 * len(rollouts) or micro_batch < 2 or micro_batch % 2:
        raise ValueError("Expected 1:1 mixture and an even micro-batch size")
    rng = random.Random(seed)
    left, right = list(rollouts) * 3, list(teachers)
    rng.shuffle(left)
    rng.shuffle(right)
    def length(row):
        return len(row["input_ids"])
    left.sort(key=length)
    right.sort(key=length)
    half = micro_batch // 2
    batches = [a + b for a, b in zip(h0.chunks(left, half), h0.chunks(right, half), strict=True)]
    rng.shuffle(batches)
    return batches


def prepare(storage):
    from transformers import AutoTokenizer

    timing = storage / "runs/timing"
    run, out = timing / "b34", timing / "b35"
    out.mkdir(parents=True, exist_ok=True)
    data_file = out / "mix.jsonl.gz"
    if (out / "data.json").exists():
        verify_mix(out)
        return
    collection, heldout, fit_rollouts = b34_split(run)
    base = timing / "b30/sft_bt_s0/final"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers, special = Ids.of(tok), set(tok.all_special_ids)
    is_boundary = boundary_test(tok)
    label_path = timing / "b18/strict.json"
    if h0.sha256(label_path) != collection["labels_sha256"]:
        raise ValueError("B34 strict labels changed")
    labels, _ = label_cache(storage, [label_path], threshold=.5)

    def is_text(token):
        return token < BASE_VOCAB and token not in special

    def positions_for(trace, frozen=None):
        positions = listening_positions(trace, markers, is_boundary, is_text, labels, supervise_probes=True)
        if frozen is not None:
            prefix = trace["ids"][:len(frozen["ids"])]
            for actual, expected in zip(positions, frozen["positions"], strict=True):
                if expected["target"] == PROBE:
                    actual = dict(actual, target=PROBE, episode=-1)
                if actual != expected:
                    raise ValueError(f"Training decisions differ from B34: {frozen['item']}")
            if prefix != frozen["ids"] or trace["clock"] != frozen["end"]:
                raise ValueError(f"Rollout prefix differs from B34: {frozen['item']}")
        return [tuple(p[k] for k in POSITION_FIELDS) for p in positions]

    rollouts = {}
    rollout_root = timing / "b31/roll_bt"
    for path in sorted((rollout_root / "dump").glob("*.jsonl.gz")):
        if h0.sha256(path) != collection["source_dumps"][str(path)]:
            raise ValueError(f"B31 dump changed: {path}")
        for trace in rows(path):
            item = trace["spec"]["id"]
            if item in fit_rollouts:
                if item in rollouts:
                    raise ValueError(f"Duplicate B31 rollout: {item}")
                rollouts[item] = rollout_row(trace, positions_for(trace, fit_rollouts[item]))
    if rollouts.keys() != fit_rollouts.keys():
        raise ValueError("B31 dumps do not cover the B34 fit split")
    rollouts = [rollouts[item] for item in sorted(rollouts)]
    del fit_rollouts
    print(f"Reconstructed {len(rollouts)} rollout rows", flush=True)

    source = timing / "b30/export_bt4/arm_S"
    fit_ids, guard_ids = [], {}
    export_held = set(collection["heldout_items"]["export"])
    train_path = source / "train.jsonl"
    for ex in rows(train_path):
        sid, item = ex["id"], ex["provenance"]["spec_id"]
        if sid not in heldout and item not in heldout:
            fit_ids.append(sid)
        elif item in export_held and "branch" not in ex:
            if item in guard_ids:
                raise ValueError(f"Duplicate CE guard item: {item}")
            guard_ids[item] = sid
    if len(set(fit_ids)) != len(fit_ids) or guard_ids.keys() != export_held:
        raise ValueError("Unexpected BT4 IDs in the training or guard sample")
    selected = set(random.Random(0).sample(fit_ids, 3 * len(rollouts)))
    guard_items = random.Random(0).sample(sorted(guard_ids), 256)
    guard_selected = {guard_ids[item] for item in guard_items}
    teacher_examples, guard = [], []
    for ex in rows(train_path):
        if ex["id"] in selected:
            teacher_examples.append(ex)
        elif ex["id"] in guard_selected:
            guard.append(teacher_row(ex, []))
    pos = dict(teacher_positions(source, teacher_examples, tok, markers, positions_for))
    teachers = []
    for ex in teacher_examples:
        chat = ex["provenance"]["source"] == "chat"
        teachers.append(teacher_row(ex, [] if chat else pos.pop(ex["id"])))
    if pos or len(teachers) != len(selected) or len(guard) != len(guard_selected):
        raise ValueError("BT4 sample or trace reconstruction is incomplete")
    validate_rows(rollouts + teachers, heldout)
    validate_rows(guard, heldout, guard=True)

    batches = mixed_batches(rollouts, teachers, 8)
    counts, tokens, decisions, episodes = (Counter() for _ in range(4))
    for batch in batches:
        for row in batch:
            k = row["kind"]
            counts[k] += 1
            tokens[k] += len(row["input_ids"])
            decisions[k] += len(row["positions"])
            episodes[k] += len({p[1] for p in row["positions"]})
    h0.save_positions_manifest(data_file, (*rollouts, *teachers, *guard))
    stats = dict(rows=counts, tokens=tokens, decisions=decisions, episodes=episodes,
                 padded_tokens=sum(((max(len(r["input_ids"]) for r in b) + 7) // 8) * 8 * len(b) for b in batches),
                 heldout_items=sorted(heldout), guard_items=guard_items, guard_rows=len(guard),
                 manifest_sha256=collection["manifest_sha256"], data_sha256=h0.sha256(data_file))
    h0.save_json(out / "data.json", stats)
    print({k: stats[k] for k in ("rows", "tokens", "decisions", "episodes", "padded_tokens")}, flush=True)


def verify_mix(out):
    stats = h0.read_json(out / "data.json")
    if h0.sha256(out / "mix.jsonl.gz") != stats["data_sha256"]:
        raise ValueError("B35 prepared data differ from data.json")
    if stats["manifest_sha256"] != h0.read_json(out.parent / "b34/collect.json")["manifest_sha256"]:
        raise ValueError("B35 prepared data use a different B34 collection")
    return stats


def load_mix(out):
    stats = verify_mix(out)
    heldout = set(stats["heldout_items"])
    rollouts, teachers, guard = [], [], []
    for row in rows(out / "mix.jsonl.gz"):
        target = guard if row["item"] in heldout else rollouts if row["kind"] == "rollout" else teachers
        target.append(row)
    validate_rows(rollouts + teachers, heldout)
    validate_rows(guard, heldout, guard=True)
    if (len(rollouts), len(teachers), len(guard)) != (2297, 6891, 256) or {
            row["item"] for row in guard} != set(stats["guard_items"]):
        raise ValueError("Unexpected prepared B35 mix or guard sample")
    return rollouts, teachers, guard, stats


@dataclass
class JointBatch:
    tokens: dict
    row_index: torch.Tensor
    token_index: torch.Tensor
    survival: capped.Batch | None


def check_pairs(examples):
    """The frozen sampler moves both members together. Reject a split before computing either loss."""
    pairs = defaultdict(list)
    for row in examples:
        if row.get("part") in ("checkin", "twin") or "pair" in row:
            if not row.get("pair"):
                raise ValueError("Missing check-in pair ID")
            pairs[row["pair"]].append(row)
    for key, members in pairs.items():
        if (len(members) != 2 or {r.get("part") for r in members} != {"checkin", "twin"}
                or len({r["item"] for r in members}) != 1):
            raise ValueError(f"Split or mismatched check-in pair {key}")


def collate(examples, pad, *, survival=True):
    check_pairs(examples)
    tokens = single_collate(examples, pad)
    for row, labels in zip(examples, tokens["labels"], strict=True):
        if row.get("s_only"):
            labels.fill_(-100)
        if row["kind"] == "rollout" and torch.any(labels != -100):
            raise ValueError(f"Rollout {row['id']} has a nonempty CE mask")
    row_indices, positions, episodes = [], [], []
    for row_index, example in enumerate(examples) if survival else ():
        groups = defaultdict(list)
        for index, episode, target, window, elapsed in example["positions"]:
            if not 0 < index <= len(example["input_ids"]) or episode < 0:
                raise ValueError(f"Invalid causal decision position for {example['id']}")
            if target != MASKED:
                groups[episode].append((index - 1, target, window, elapsed))
        for steps in groups.values():
            indices, target, window, elapsed = np.asarray(steps, dtype=np.int64).T
            survive, windows, overdue, weight = capped.capped_targets(target, window, elapsed)
            row_indices.extend([row_index] * len(indices))
            positions.extend(indices)
            episodes.append(capped.Episode(indices, np.flatnonzero(survive), windows, example["kind"],
                                           overdue, weight))
    return JointBatch(tokens, torch.tensor(row_indices, dtype=torch.long), torch.tensor(positions, dtype=torch.long),
                      capped.pack(episodes) if episodes else None)
