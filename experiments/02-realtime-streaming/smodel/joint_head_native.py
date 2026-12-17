"""B38 native opening odds and survival targets on the fixed B35d epoch."""

from rtstream import paths as rtpaths

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from analysis.exp02 import decision_head as h0
from analysis.exp02.decision_head_h1 import MASKED, POSITION_TYPES, PROBE, SURVIVE, TARGETS, WINDOW, query_points
from analysis.exp02.rl_eot_calibration import rows
from smodel import joint_head_data as data, joint_head_restricted as rq
from rtstream.format import BASE_VOCAB, MODEL_MARKERS

R_ID = BASE_VOCAB + MODEL_MARKERS.index("<|rt_r|>")
N1D_CANDIDATES = ("N1d", "N1d160")
RERUNS = {"N1c": ("N1", .5), "N1d": ("N1", .5), "N2c": ("N2", .5), "N1m": ("N1", 1.), "N2m": ("N2", 1.)}
RERUNS["N1d160"] = RERUNS["N1d"]
MASKED_CE = {"N1m", "N2m"}
QUERIES = {"N1": "unrestricted", "N2": "restricted"}
QUERIES.update({arm: QUERIES[parent] for arm, (parent, _) in RERUNS.items()})


def log_odds(logits, reply_id):
    """Keep the other-token normalizer finite even for very confident reply starts."""
    other = logits.to(torch.float32, copy=True)
    other[..., reply_id] = -torch.inf
    return logits[..., reply_id].float() - other.logsumexp(dim=-1)


def native_logits(lm_head, hidden, *, chunk=512):
    """Recompute vocabulary chunks in backward so the autograd tape stays bounded."""
    def project(h):
        return log_odds(lm_head(h.float()), R_ID)

    with torch.autocast(hidden.device.type, enabled=False):
        return torch.cat([checkpoint(project, h, use_reentrant=False) if torch.is_grad_enabled() else project(h)
                          for h in hidden.split(chunk)])


def convert_n1(positions, causal_types):
    """Keep empty-window episodes and their negatives. Only nonempty windows get an event term."""
    result, counts = [], Counter()
    before, after = set(), set()
    for pos, typ in zip(positions, causal_types, strict=True):
        index, episode, target, window, elapsed = pos
        if target == WINDOW:
            before.add((episode, window))
        if target != MASKED and POSITION_TYPES[typ] == "mid_thought":
            counts["mid_from_" + TARGETS[target]] += 1
            pos = (index, episode, SURVIVE, -1, elapsed)
        elif target == WINDOW:
            after.add((episode, window))
        result.append(pos)
    lost = before - after
    counts.update(empty_windows=len(lost), episodes_with_empty_window=len({ep for ep, _ in lost}))
    return result, counts


def native_targets(points, *, within_turn="survive", lookup=None, kind=None, truncated=False, for_scoring=False):
    """Apply the optional episode labels before N1's causal mid-thought conversion."""
    from analysis.exp02.decision_head_h1 import within_turn_targets

    events = []
    if within_turn == "teacher_event":
        events = within_turn_targets(points, lookup, kind=kind, truncated=truncated, for_scoring=for_scoring)
    elif within_turn != "survive":
        raise ValueError(f"Invalid within_turn mode {within_turn}")
    positions = [tuple(p[k] for k in data.POSITION_FIELDS) for p in points]
    converted, counts = convert_n1(positions, (p["position_type"] for p in points))
    return converted, counts, events


def typed_rows(timing, teachers):
    """Recover both B34 type fields, which are absent from packed B35 positions."""
    tok, markers, _, positions, collection = rq.position_inputs(timing)
    frozen = timing / "b34/positions.jsonl.gz"
    if h0.sha256(frozen) != collection["manifest_sha256"]:
        raise ValueError("Frozen B34 positions changed")
    for path in (frozen, timing / "b35/roll/positions.jsonl.gz"):
        for row in rows(path):
            if row["source"] == "rollout" and row["split"] == "fit":
                yield ("rollout", row["item"]), row["positions"]
    source = timing / "b30/export_bt4/arm_S"
    examples = [ex for ex in rows(source / "train.jsonl") if ex["id"] in teachers]
    for sid, points in data.teacher_positions(source, examples, tok, markers, positions):
        yield (teachers[sid], sid), points


def join_types(timing, batches):
    pending = {(r["kind"], r["id"]): r for batch in batches for r in batch if r["kind"] != "chat"}
    teachers = {sid: kind for kind, sid in pending if kind != "rollout"}
    types = {}
    for key, points in typed_rows(timing, teachers):
        row = pending.pop(key)
        for pos, point in zip(row["positions"], points, strict=True):
            if point["target"] == PROBE:
                # The B35 base already attaches the supervised episode to each synthetic probe.
                point = dict(point, target=SURVIVE, episode=point.get("probe_episode", pos[1]))
            if tuple(pos) != tuple(point[k] for k in data.POSITION_FIELDS):
                raise ValueError(f"B35 survival target join failed for {key} at {pos[0]}")
        types[key] = (bytes(p["position_type"] for p in points), query_points([p["type"] for p in points]))
    if pending:
        raise ValueError(f"Missing B35 position types for {len(pending)} rows")
    return types


def position_digest(batches):
    digest = hashlib.sha256()
    for batch in batches:
        values = [[r["kind"], r["id"], r["positions"]] for r in batch]
        digest.update((json.dumps(values, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def checked_mix(timing, reference):
    from smodel.train_joint_head import batch_order_digest

    root = timing / "b35"
    info = h0.read_json(root / reference / "run_info.json")
    batches, guard, stats = rq.load_batches(root, mix="rq", query=info["query"])
    stats["query"] = info["query"]
    stats["first_50_batch_order_sha256"] = batch_order_digest(batches, rq.ACCUMULATION)
    for key in ("first_50_batch_order_sha256", "data_sha256", "teacher_order_sha256", "decisions", "episodes", "rows"):
        if stats[key] != info[key]:
            raise ValueError(f"{key} differs from {reference}")
    return batches, guard, stats


def load_batches(timing, arm):
    if arm in N1D_CANDIDATES:
        from smodel.joint_head_n1d import load_prepared

        return load_prepared(timing, reuse=arm == "N1d160")
    unrestricted = QUERIES[arm] == "unrestricted"
    reference = "A_mixu" if unrestricted else "A_rqb"
    batches, guard, stats = checked_mix(timing, reference)
    rqb = h0.read_json(timing / "b35/A_rqb/run_info.json")
    if stats["query"] != QUERIES[arm] or any(
            stats[k] != rqb[k] for k in ("first_50_batch_order_sha256", "teacher_order_sha256")):
        raise ValueError("Native batch order or schedule changed")
    if unrestricted:
        types = join_types(timing, batches)
        conversions = Counter()
        for batch in batches:
            for i, row in enumerate(batch):
                if row["kind"] == "chat":
                    continue
                positions, counts = convert_n1(row["positions"], types[row["kind"], row["id"]][0])
                conversions.update(counts)
                batch[i] = dict(row, positions=positions)
        stats["conversions"] = conversions
    stats["positions"] = Counter(TARGETS[p[2]] for batch in batches for row in batch for p in row["positions"])
    stats["positions_sha256"] = position_digest(batches)
    return batches, guard, stats


def audit(timing):
    restricted, _, reference = checked_mix(timing, "A_rqb")
    expected = position_digest(restricted)
    del restricted
    batches, _, stats = checked_mix(timing, "A_mixu")
    for key in ("teacher_order_sha256", "first_50_batch_order_sha256"):
        if stats[key] != reference[key]:
            raise ValueError(f"A_mixu and A_rqb differ on {key}")
    types = join_types(timing, batches)
    conversions, n1, n2 = Counter(), Counter(), Counter()
    for batch in batches:
        for i, row in enumerate(batch):
            causal, keep = types[row["kind"], row["id"]] if row["kind"] != "chat" else ((), ())
            converted, counts = convert_n1(row["positions"], causal)
            conversions.update(counts)
            n1.update(TARGETS[p[2]] for p in converted)
            selected = [p for p, q in zip(row["positions"], keep, strict=True) if q]
            n2.update(TARGETS[p[2]] for p in selected)
            batch[i] = dict(row, positions=selected)
    actual = position_digest(batches)
    if actual != expected or n2.total() != sum(reference["decisions"].values()):
        raise ValueError("N2 positions differ from A_rqb")
    return dict(first_50_batch_order_sha256=stats["first_50_batch_order_sha256"],
                teacher_order_sha256=stats["teacher_order_sha256"],
                N1=dict(positions=n1, conversions=conversions, data_sha256=stats["data_sha256"]),
                N2=dict(positions=n2, positions_sha256=actual, data_sha256=reference["data_sha256"]),
                A_rqb=dict(positions_sha256=expected, decisions=reference["decisions"]))


if __name__ == "__main__":
    print(json.dumps(audit(Path(rtpaths.root()) / "runs/timing"), indent=2))
