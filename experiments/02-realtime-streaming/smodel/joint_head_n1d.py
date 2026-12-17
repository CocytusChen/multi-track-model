"""Prepare and verify the N1d epoch and its disjoint teacher evaluation rows."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from analysis.exp02 import decision_head as h0
from analysis.exp02.decision_head_h1 import MASKED, TARGETS
from analysis.exp02.rl_eot_calibration import rows
from smodel import joint_head_data as data, joint_head_native as native, joint_head_restricted as rq

SEED = "n1d/heldout"
PARENT_KEYS = ("data_sha256", "positions", "positions_sha256", "conversions", "teacher_order_sha256")


def problem_ids(source):
    """Original fixed parents also cover branches whose stream was removed by the overlay."""
    fixed = Path(h0.read_json(source / "manifest.json")["timing_policy"]["source"])
    problems = {}
    for directory in (fixed, source):
        for row in rows(directory / "selection_ids.jsonl"):
            if row["task"] == "lmath" and row["kind"] == "streaming":
                problem, = row["source_ids"]
                item = row["provenance"]["spec_id"]
                if not problem or problems.setdefault(item, problem) != problem:
                    raise ValueError(f"Inconsistent source problem for {item}")
    return problems


def heldout_slice(teachers, problems):
    """Rank unique source ids, independent of export order and number of branches."""
    candidates = {r["id"]: (problems[r["item"]], r["kind"]) for r in teachers
                  if r["kind"] in ("streaming", "branch") and r["item"] in problems}
    ranked = sorted({problem for problem, _ in candidates.values()},
                    key=lambda key: hashlib.sha256(f"{SEED}/{key}".encode()).digest())
    chosen = sorted(ranked[:round(.15 * len(ranked))])
    selected = {sid: problem for sid, (problem, _) in sorted(candidates.items()) if problem in chosen}
    counts = Counter(candidates[sid][1] for sid in selected)
    result = dict(seed=SEED, fraction=.15, population=len(ranked), ids=chosen, rows=selected,
                  row_counts=counts, total_rows=len(selected))
    result["sha256"] = slice_digest(result)
    return result


def slice_digest(result):
    fields = {k: v for k, v in result.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exclude_heldout(batches, selected):
    kept = [[r for r in batch if r["kind"] == "rollout" or r["id"] not in selected] for batch in batches]
    if any(not batch for batch in kept) or sum(map(len, batches)) - sum(map(len, kept)) != len(selected):
        raise ValueError("Held-out exclusion changed the step schedule or missed teacher rows")
    return kept


def epoch_stats(batches, stats, conversions):
    from smodel.train_joint_head import batch_order_digest

    counts = {key: Counter() for key in ("rows", "tokens", "decisions", "episodes", "positions")}
    for batch in batches:
        for row in batch:
            k, positions = row["kind"], row["positions"]
            counts["rows"][k] += 1
            counts["tokens"][k] += len(row["input_ids"])
            counts["decisions"][k] += len(positions)
            counts["episodes"][k] += len({p[1] for p in positions if p[2] != MASKED})
            counts["positions"].update(TARGETS[p[2]] for p in positions)
    return dict(stats, **counts, conversions=conversions, positions_sha256=native.position_digest(batches),
                teacher_order_sha256=rq.teacher_order_digest(batches), padded_tokens=rq.padded_tokens(batches),
                first_50_batch_order_sha256=batch_order_digest(batches, rq.ACCUMULATION))


def load_prepared(timing, *, reuse=False):
    out = timing / "b38/N1d"
    labels = h0.read_json(out / "labels_report.json")
    stats = labels["training"]
    path = out / "mix.jsonl.gz"
    held = h0.read_json(out / "heldout_lmath.json")
    if (stats["within_turn"] != "teacher_event" or h0.sha256(path) != stats["data_sha256"]
            or slice_digest(held) != held["sha256"] or held["sha256"] != stats["heldout_sha256"]):
        raise ValueError("N1d mix or held-out slice differs from the labels report")
    _, teachers, guard, _ = data.load_mix(timing / "b35")
    if reuse:
        # Bind the second draw to the trained epoch without deriving a new split.
        original = h0.read_json(out / "run_info.json")
        if (held != labels["heldout"]
                or h0.sha256(out / "heldout_positions.jsonl.gz") != labels["heldout_positions_sha256"]
                or any(stats[k] != original[k] for k in ("data_sha256", "positions_sha256", "heldout_sha256"))):
            raise ValueError("N1d labels or held-out positions differ from the original run")
    else:
        problems = problem_ids(timing / "b30/export_bt4/arm_S")
        if heldout_slice(teachers, problems) != held:
            raise ValueError("N1d source problem split changed")
    del teachers
    batches = list(rows(path))
    if (native.position_digest(batches) != stats["positions_sha256"]
            or rq.teacher_order_digest(batches) != stats["teacher_order_sha256"]
            or len(list(h0.chunks(batches, rq.ACCUMULATION))) != stats["steps"]
            or any(r["id"] in held["rows"] for b in batches for r in b if r["kind"] != "rollout")):
        raise ValueError("Invalid N1d epoch")
    return batches, guard, stats
