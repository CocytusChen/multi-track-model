"""N1d native re-opening probes and teacher-forced held-out lmath hazards."""

import os
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from analysis.exp02 import decision_head as h0, decision_head_arrival as arrival, decision_head_joint as joint
from analysis.exp02 import decision_head_h1 as h1
from analysis.exp02.rl_eot_calibration import rows
from smodel.joint_head_n1d import slice_digest
from smodel.joint_head_native import N1D_CANDIDATES

ARMS = ("BT", "N1c", *N1D_CANDIDATES)


def heldout_manifest(out):
    root = out / "N1d"
    path = root / "heldout_positions.jsonl.gz"
    labels = h0.read_json(root / "labels_report.json")
    held = h0.read_json(root / "heldout_lmath.json")
    digest = h0.sha256(path)
    if (digest != labels["heldout_positions_sha256"] or held != labels["heldout"]
            or slice_digest(held) != held["sha256"] or held["sha256"] != labels["training"]["heldout_sha256"]):
        raise ValueError("Held-out lmath manifest differs from the N1d labels")
    records = list(rows(path))
    if (sorted(r["item"] for r in records) != sorted(held["rows"])
            or any(r["split"] != "heldout" or r["source"] not in ("streaming", "branch")
                   or not r["positions"] for r in records)):
        raise ValueError("Incomplete held-out lmath rows")
    features = dict(manifest_sha256=digest, heldout_sha256=held["sha256"], shards=1, shard_rows=len(records),
                    row_counts=held["row_counts"], data_sha256=labels["training"]["data_sha256"])
    return path, features, records


def heldout_directory(out, arm, job):
    # Keep the existing comparator extractions in place. The second run owns its outputs.
    root = out / ("N1d160" if arm == "N1d160" else "N1d")
    return root / "heldout" / (arm + joint.job_suffix(job))


def extract_heldout(args):
    if args.arm not in ARMS:
        raise ValueError(f"extract-heldout supports {', '.join(ARMS)}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Held-out extraction requires one caller-assigned GPU")
    joint.lx.disk_guard(args.out, min_gib=int(os.environ.get("JOINT_EXTRACT_LAUNCH_GIB", 31)))
    path, features, _ = heldout_manifest(args.out)
    job = joint.native_job(args, features, args.arm)
    dest = heldout_directory(args.out, args.arm, job)
    joint.extract_shards(args, job, dest, dest / "extraction.json", native=True, heldout=path)


def cumulative_hazard(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid native probability")
    with np.errstate(divide="ignore"):
        return float(-np.expm1(np.log1p(-p).sum()))


def progress(records, probabilities):
    offset, episodes = 0, []
    for row in records:
        points = row["positions"]
        p = probabilities[offset:offset + len(points)]
        offset += len(points)
        indices = np.array([q["index"] for q in points])
        window = np.array([q["target"] == h1.WINDOW for q in points])
        for event in row["events"]:
            inside = (indices >= event["start"]) & (indices <= event["end"])
            before = (indices >= event["first"]) & (indices < event["start"])
            if inside.sum() != event["length"] or (inside & window).sum() != event["members"]:
                raise ValueError("Teacher window differs from held-out labels")
            episodes.append(dict(item=row["item"], source=row["source"], episode=event["episode"],
                                 hazard=cumulative_hazard(p[inside & window]), early=cumulative_hazard(p[before])))
    if offset != len(probabilities) or not episodes:
        raise ValueError("Expected complete held-out probabilities and teacher events")
    hits = sum(e["hazard"] >= .5 for e in episodes)
    early = sum(e["early"] >= .5 for e in episodes)
    return dict(episodes=episodes, n=len(episodes), hits=hits, early_hits=early,
                r_progress=hits / len(episodes), early_reopen=early / len(episodes))


def progress_gate(results, arm="N1d"):
    base, candidate = results["N1c"], results[arm]
    if candidate["n"] != base["n"] or not candidate["n"]:
        raise ValueError("Progress needs the same nonempty teacher episodes")
    # Integer comparison includes a gain of exactly twenty percentage points.
    return 5 * (candidate["hits"] - base["hits"]) >= candidate["n"]


def heldout_results(out, jobs):
    _, features, records = heldout_manifest(out)
    expected = joint.heldout_identity(records)
    results = {}
    for arm in ARMS:
        if arm in N1D_CANDIDATES:
            if arm not in jobs:
                continue
            info = h0.read_json(out / arm / "run_info.json")
            if any(info[k] != features[k] for k in ("data_sha256", "heldout_sha256")):
                raise ValueError(f"{arm} was trained on a different split")
        dest = heldout_directory(out, arm, jobs[arm])
        job = dict(jobs[arm], features=features, manifest_sha256=features["manifest_sha256"], shards=1)
        if any(h0.read_json(dest / f"{name}.json") != job for name in ("manifest", "complete")):
            raise ValueError(f"{arm} held-out extraction differs from checkpoint or lmath slice")
        z = joint.read_native(dest / "000.npz", expected)
        results[arm] = progress(records, expit(z.astype(np.float64)))
    report = dict(features=features, arms=results, threshold=.5, required_gain=.2)
    if "N1d160" not in results:
        report["passed"] = progress_gate(results)  # Original single-candidate receipt.
    else:
        report["passed_by_arm"] = {arm: progress_gate(results, arm) for arm in N1D_CANDIDATES if arm in results}
    return report


def spurious_probes(lookup):
    """The same numbered episode may continue after an arrival, with a different context."""
    opened = {ep for ctx, _, ep, opening in lookup.values() if ctx == "within" and opening}
    return {i for i, (ctx, probe, ep, _) in lookup.items() if probe and ctx == "within" and ep not in opened}


def spurious_mask(args, rollout):
    from rtstream.format import Ids
    from transformers import AutoTokenizer

    markers = Ids.of(AutoTokenizer.from_pretrained(args.base, local_files_only=True))
    collection = h0.read_json(args.run / "collect.json")
    manifest = args.run / "positions.jsonl.gz"
    if h0.sha256(manifest) != collection["manifest_sha256"]:
        raise ValueError("Changed B34 probe manifest")
    pending = {r["item"]: r for r in rows(manifest) if r["source"] == "rollout" and r["split"] == "heldout"}
    eligible = set()
    for path, digest in collection["source_dumps"].items():
        if h0.sha256(Path(path)) != digest:
            raise ValueError(f"Changed BT rollout dump {path}")
        for trace in rows(Path(path)):
            item = trace["spec"]["id"]
            if item not in pending:
                continue
            row = pending.pop(item)
            if trace["ids"][:len(row["ids"])] != row["ids"]:
                raise ValueError(f"Changed probe prefix at {item}")
            lookup = h1.contexts(trace, markers, row["positions"])
            eligible.update((item, i) for i in spurious_probes(lookup))
    mask = np.zeros(len(rollout["item"]), dtype=bool)
    probes = np.flatnonzero(rollout["immediate_after_reply"] & (rollout["target"] == h1.PROBE))
    for j in probes:
        mask[j] = (rollout["item"][j], rollout["index"][j]) in eligible
    if pending or mask.sum() != len(eligible) or not eligible:
        raise ValueError("Incomplete spurious probe join")
    return mask


def spurious_metrics(rollout, mask, logits, bt_logits, items):
    # Keep B38's full trace denominator and product across eligible probes in each trace.
    data = dict(rollout, immediate_after_reply=mask, p_bt=expit(bt_logits))
    metrics = arrival.reopen_metrics(data, expit(logits), items)
    return {k.removeprefix("reopen_"): v for k, v in metrics.items()}


def spurious_gate(metrics):
    return 0 <= metrics["pct"] <= min(1., 2 * metrics["bt_pct"])
