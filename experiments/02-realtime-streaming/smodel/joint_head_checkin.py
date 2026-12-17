"""Audit the BT4 wait overlay and freeze the B36 restricted-query epoch."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from analysis.exp02 import decision_head as h0, timing_dagger as td, timing_eval, timing_policy as policy
from analysis.exp02.decision_head_h1 import SURVIVE, TARGETS, WINDOW, query_points
from analysis.exp02.mix_export_eval import grams, normalize, question
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.timing_prepare import eval_paths
from smodel import joint_head_data as data, joint_head_restricted as rq


def nonwait_identity(old, new):
    """Compare raw lines including order, whitespace and final newlines."""
    result = {}
    for name in ("streaming.jsonl", "branches.jsonl", "chat.jsonl", "train.jsonl", "selection_ids.jsonl"):
        digest = hashlib.sha256()
        count = added = 0
        with (old / name).open("rb") as source, (new / name).open("rb") as overlay:
            for line in overlay:
                if b"p3_wait" in line and json.loads(line)["provenance"]["source"] == "p3_wait":
                    added += 1
                    continue
                count += 1
                if line != source.readline():
                    raise ValueError(f"{name}: BT4 row {count} changed")
                digest.update(line)
            if source.read(1):
                raise ValueError(f"{name}: missing BT4 rows")
        result[name] = dict(identical=count, added=added, sha256=digest.hexdigest())
    return result


def exclusions(storage):
    held = h0.read_json(storage / "runs/timing/b34/collect.json")["heldout_items"]
    held = set().union(*held.values())
    if len(held) != 1086:
        raise ValueError("Unexpected B34 held-out split")
    eval_ids, wait_grams, counts = set(), set(), Counter()
    for suite, path in eval_paths(storage).items():
        for spec in rows(path):
            eval_ids.add(spec["id"])
            counts[suite] += 1
            if suite in ("wait_a", "wait_b"):
                wait_grams.update(grams(normalize(question(spec))))
    return held | eval_ids, wait_grams, counts


def no_open_targets(points, labels, wait):
    """Actual listening tokens after an unanswered, sentence-final R prefix.

    Labels predict the next token, hence the -1. Synthetic probes at reply
    end, retired requests and tokens inside the reply are not decisions here.
    """
    for p in points:
        if (p["policy"] == "R" and not p["prefix_mid_sentence"]
                and min(p["silence"], p["r_elapsed"]) >= policy.RATE // 2
                and not wait[0] <= p["clock"] < wait[1]
                and labels[p["index"] - 1] not in (-100, policy.R_ID)):
            yield p


def checkin_alignment(trace, labels, clock):
    spec, arrivals, end = trace["spec"], trace["arrivals"], trace["clock"]
    scored = timing_eval.score_timing(spec, arrivals, labels, [(clock, spec["checkin_text"])], end, threshold=.5)
    due = {a["prefix"] for a in scored["policy"] if a["kind"] == "checkin"}
    state, = (s for s in policy.states(spec, arrivals, labels, end=end, threshold=.5)
              if s.index in due and s.kind == "N" and s.start <= clock < s.stop)
    return policy.wait_window(spec)[0] - state.start, scored["checkin_present"]


def wait_rows(source, timing, checkin_tail, audit):
    tok, markers, labels, positions, _ = rq.position_inputs(timing, checkin_tail=checkin_tail)
    forbidden, wait_grams, counts = exclusions(timing.parents[1])
    audit["eval_specs"] = counts
    manifest = h0.read_json(source / "manifest.json")
    ids = set(manifest["timing_policy"]["added"])
    if not ids or ids & forbidden:
        raise ValueError(f"Missing waits or held-out/eval IDs in export: {sorted(ids & forbidden)}")
    families = defaultdict(Counter)
    delays = defaultdict(list)
    offsets, queries, reused = Counter(), Counter(), Counter()
    examples = {"A": [], "B": []}
    hits = []
    d2_remaining = 0
    active_targets = defaultdict(Counter)
    for sid, ex, receipt, raw in data.reconstruct_parents(source, ids, tok):
        spec = raw["spec"]
        if (spec["id"] != sid or ex["provenance"]["spec_id"] != sid
                or ex["provenance"]["source"] != "p3_wait" or grams(normalize(question(spec))) & wait_grams):
            raise ValueError(f"{sid}: contaminated wait question or inconsistent spec ID")
        tokens, arrivals, end = td.export_tokens(ex, receipt, raw, markers)
        trace = data.make_trace(spec, ex["prompt_len"], tokens, arrivals, end)
        points = positions(trace)
        rule = policy.wait_rule(spec)
        family = "/".join([spec["task"], spec["wait_cat"], rule])
        wait = policy.wait_window(spec)
        plan = ex["timing_policy"]
        row = data.teacher_row(ex, rq.restricted_positions(points))
        row.update(kind=f"wait_{rule}", s_only=rule == "A")
        opens = policy.opening_clocks(trace)
        inside = [step for step in opens if wait[0] <= step < wait[1]]
        expected = [plan["checkin"]] if rule == "B" else []
        if (inside != expected or not any(step >= wait[1] for step in opens)
                or row["labels"].count(markers.r) != len(opens)):
            raise ValueError(f"{sid}: wrong wait opening or missing trained [r]")
        families[family].update(rows=1, tokens=len(trace["ids"]), r=len(opens), checkins=len(inside),
                                boundary_edits=len(ex.get("boundary_edits", ())))
        reused[rule] += int(plan["reused"])
        in_wait = [p for p in points if wait[0] <= p["clock"] < wait[1]]
        restricted = [p for p, keep in zip(in_wait, query_points([p["type"] for p in in_wait]), strict=True) if keep]
        active_targets[rule].update(TARGETS[p["target"]] for p in restricted)
        if rule == "A":
            if any(p["target"] != SURVIVE for p in in_wait):
                raise ValueError(f"{sid}: explicit wait has an opening target")
            row["labels"] = [-100] * len(row["labels"])
        else:
            delay = inside[0] - wait[0]
            if (not 8 * policy.RATE <= delay <= 10 * policy.RATE
                    or not plan["reused"] and delay != spec["timing_checkin_delay"]):
                raise ValueError(f"{sid}: changed check-in delay")
            delays[family].append(delay / policy.RATE)
            offset, detected = checkin_alignment(trace, labels, inside[0])
            offsets[offset] += 1
            families[family]["detected"] += int(detected)
            queries[sum(p["target"] == WINDOW for p in restricted)] += 1
            if not any(p["target"] == WINDOW and p["is_opening"] for p in restricted):
                raise ValueError(f"{sid}: missing check-in query at the opening")
            # Normal BT4 retiming can insert a trained sleep before the final
            # answer even after 0.5 s. Preserve the overlay, every [r], and S.
            for p in no_open_targets(points, row["labels"], wait):
                i = p["index"]
                hits.append(dict(id=sid, family=family, index=i, clock=p["clock"], silence=p["silence"],
                                 token=row["labels"][i - 1], type=p["type"], target=TARGETS[p["target"]],
                                 sleep=markers.sleep_ticks(row["labels"][i - 1]) is not None))
                row["labels"][i - 1] = -100
            d2_remaining += sum(1 for _ in no_open_targets(points, row["labels"], wait))
        examples[rule].append(row)
    for family, values in delays.items():
        families[family]["delay_p10_p50_p90"] = np.percentile(values, [10, 50, 90]).tolist()
    audit.update(families=families, reused=reused, label_minus_eval_steps=offsets,
                 restricted_window_queries=queries, inside_wait=active_targets, d2_export=len(hits), d2_mix=d2_remaining,
                 d2_rows=len({h["id"] for h in hits}), d2_types=Counter(h["type"] for h in hits))
    with (timing / "b36/mix/d2.jsonl").open("w") as stream:
        for hit in hits:
            print(json.dumps(hit), file=stream)
    if sum(map(len, examples.values())) != len(ids):
        raise ValueError("Missing exported wait rows")
    if d2_remaining:
        raise ValueError("D2 targets survived masking")
    return examples


def interleave(base, waits, *, explicit=670):
    """Keep the original micro-batches in order and insert length-matched mixed wait batches."""
    rng = random.Random(0)
    a = rng.sample(sorted(waits["A"], key=lambda r: r["id"]), explicit)
    b = sorted(waits["B"], key=lambda r: r["id"])
    rng.shuffle(b)
    size = len(a) + len(b)
    count = math.ceil(size / rq.MICRO_BATCH)
    if min(len(a), len(b)) < count:
        raise ValueError("Need a CE and an S-only example in each wait micro-batch")
    for group in (a, b):
        group.sort(key=lambda r: len(r["input_ids"]))
    extra = []
    for i in range(count):
        start, stop = i * size // count, (i + 1) * size // count
        lo, hi = i * len(b) // count, (i + 1) * len(b) // count
        extra.append(a[start - lo:stop - hi] + b[lo:hi])
    rng.shuffle(extra)
    slots = set(rng.sample(range(len(base) + count), count))
    original = iter(base)
    return [extra.pop() if i in slots else next(original) for i in range(len(base) + count)]


def accounting(batches):
    stats = {key: Counter() for key in ("rows", "tokens", "decisions", "episodes", "ce_tokens")}
    targets = defaultdict(Counter)
    for batch in batches:
        for row in batch:
            k = row["kind"]
            stats["rows"][k] += 1
            stats["tokens"][k] += len(row["input_ids"])
            stats["decisions"][k] += len(row["positions"])
            stats["episodes"][k] += len({p[1] for p in row["positions"]})
            stats["ce_tokens"][k] += 0 if row.get("s_only") else sum(t != -100 for t in row["labels"])
            targets[k].update(TARGETS[p[2]] for p in row["positions"])
    return dict(stats, targets=targets, padded_tokens=rq.padded_tokens(batches),
                steps=math.ceil(len(batches) / rq.ACCUMULATION), teacher_order_sha256=rq.teacher_order_digest(batches))


def rollout_explicit_survival(timing, batches):
    """Join original dump clocks to repeated rollout slots by spec ID."""
    selected = defaultdict(list)
    for batch in batches:
        for row in batch:
            if row["kind"] == "rollout":
                selected[row["item"]].append(row)
    counts = Counter(items=len(selected), explicit_rows=0, explicit_survive=0)
    for directory in ("b31/roll_bt", "b35/roll/roll_bt"):
        for path in (timing / directory / "dump").glob("*.jsonl.gz"):
            for trace in rows(path):
                spec = trace["spec"]
                rollouts = selected.pop(spec["id"], [])
                if policy.wait_rule(spec) == "A" and rollouts:
                    start, stop = policy.wait_window(spec)
                    counts["explicit_rows"] += len(rollouts)
                    for row in rollouts:
                        counts["explicit_survive"] += sum(
                            p[2] == SURVIVE and start <= trace["clock_at"][p[0]] < stop
                            for p in row["positions"] if p[0] < len(trace["ids"]))
    if selected:
        raise ValueError("Missing rollout source traces")
    return counts


def verify_export(timing):
    original, out = timing / "b30/export_bt4/arm_S", timing / "b36/export_bt4w"
    report = h0.read_json(out / "timing_export_report.json")
    boundary = report["boundary_open"]
    if not (report["gates"]["ok"] and not report["preview"] and boundary["b30"]
            and boundary["per_opening_gate"]["ok"]):
        raise ValueError("BT4 wait export gates failed")
    source = out / "arm_S"
    before, after = (h0.read_json(path / "manifest.json") for path in (original, source))
    for path, fingerprint in before["inputs"].items():
        if path != before["timing_policy"]["rekeys"] and after["inputs"].get(path) != fingerprint:
            raise ValueError(f"Original BT4 input changed: {path}")
    # The rekey list is worktree-local. Compare its fingerprint, not its absolute path.
    for manifest in (before, after):
        config = manifest["timing_policy"]
        config["rekeys"] = manifest["inputs"][config["rekeys"]]
    old, new = before["timing_policy"], after["timing_policy"]
    changes = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    if changes != {"wait", "no_wait", "added"} or new["no_wait"]:
        raise ValueError(f"Unexpected timing policy changes: {changes}")
    wait = new["wait"]
    if (wait["wait"] != str(timing / "b19/wait_ready")
            or wait["generated"] != [str(timing / "b19/wait_gen_clean/episodes.jsonl")]
            or wait["labels"] != [str(timing / "b18/strict.json")]
            or report["gates"]["files"]["streaming"]["wait_policy_ok"] != len(new["added"])):
        raise ValueError("Unexpected wait inputs or incomplete wait provenance gate")
    for key in ("b30", "trim", "cap_s"):
        if before["boundary_open"][key] != after["boundary_open"][key]:
            raise ValueError(f"Boundary option changed: {key}")
    identity = nonwait_identity(original, source)
    for name, result in identity.items():
        if (result["sha256"] != before["outputs"][name] or h0.sha256(source / name) != after["outputs"][name]
                or result["added"] != (0 if name in ("branches.jsonl", "chat.jsonl") else len(new["added"]))):
            raise ValueError(f"{name}: wrong manifest digest or wait count")
    return identity


def build(timing, checkin_tail):
    out = timing / "b36/mix"
    out.mkdir(exist_ok=True)
    source = timing / "b36/export_bt4w/arm_S"
    audit = dict(non_wait=verify_export(timing))
    waits = wait_rows(source, timing, checkin_tail, audit)
    print(audit, flush=True)
    base, guard, old = rq.load_batches(timing / "b35")
    previous = h0.read_json(timing / "b35/A_rqb/run_info.json")
    if any(old[k] != previous[k] for k in ("data_sha256", "teacher_order_sha256", "rows", "tokens",
                                            "decisions", "episodes", "padded_tokens")):
        raise ValueError("Mix differs from A_rqb")
    audit["rollouts"] = rollout_explicit_survival(timing, base)
    h0.save_json(out / "audit.json", audit)
    batches = interleave(base, waits)
    stats = accounting(batches)
    path = out / "mix.jsonl.gz"
    h0.save_positions_manifest(path, batches)
    h0.save_positions_manifest(out / "guard.jsonl.gz", guard)
    stats.update(data_sha256=h0.sha256(path), guard_sha256=h0.sha256(out / "guard.jsonl.gz"),
                 b35_sha256=old["data_sha256"], fresh_manifest_sha256=old["fresh_manifest_sha256"],
                 seed=0, checkin_tail=checkin_tail, base_padded_tokens=old["padded_tokens"],
                 projected_train_seconds=.87 * 3600 * stats["padded_tokens"] / old["padded_tokens"])
    h0.save_json(out / "mix.json", stats)
    print(stats, flush=True)
    load_batches(timing)


def load_batches(timing):
    root = timing / "b36/mix"
    stats = h0.read_json(root / "mix.json")
    if (h0.sha256(root / "mix.jsonl.gz") != stats["data_sha256"]
            or h0.sha256(root / "guard.jsonl.gz") != stats["guard_sha256"]):
        raise ValueError("B36 epoch or CE guard changed")
    batches, guard = list(rows(root / "mix.jsonl.gz")), list(rows(root / "guard.jsonl.gz"))
    held = h0.read_json(timing / "b35/data.json")
    data.validate_rows((r for b in batches for r in b), set(held["heldout_items"]))
    data.validate_rows(guard, set(held["heldout_items"]), guard=True)
    if len(guard) != 256 or {r["item"] for r in guard} != set(held["guard_items"]):
        raise ValueError("B35 CE guard membership changed")
    forbidden, _, _ = exclusions(timing.parents[1])
    for batch in batches:
        for r in batch:
            if r["kind"] in ("wait_A", "wait_B"):
                if (r["id"] in forbidden or r["item"] in forbidden or r["s_only"] != (r["kind"] == "wait_A")
                        or r["s_only"] != all(t == -100 for t in r["labels"])):
                    raise ValueError(f"Invalid B36 wait row {r['id']}")
    if any(stats[k] != v for k, v in accounting(batches).items()):
        raise ValueError("B36 accounting differs from the frozen epoch")
    return batches, guard, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkin-tail", type=int, choices=[12], required=True)
    build(Path(rtpaths.root()) / "runs/timing", parser.parse_args().checkin_tail)
