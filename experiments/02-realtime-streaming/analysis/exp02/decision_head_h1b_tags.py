"""Reconstruct eval tags independently of the frozen feature arrays."""

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from analysis.exp02 import decision_head as h0, p3_metrics, timing_eval as ev, timing_policy as policy
from analysis.exp02 import rl_eot_calibration as cal, timing_dagger as td
from analysis.exp02.decision_head_h1 import PROBE

IDENTITY = ("source", "item", "index", "clock")
TAG_KEYS = ("state_present", "kind", "onset", "checkin")


def identity_digest(data):
    digest = hashlib.sha256()
    for key in IDENTITY:
        a = np.asarray(data[key]).astype("<i8" if key in ("index", "clock") else "<U256")
        digest.update(a.tobytes())
    return digest.hexdigest()


def export_traces(source, ids, tok, markers):
    stream = source / "streaming.jsonl"
    receipts = td.unique_index(r for r in cal.rows(source / "selection_ids.jsonl") if r["kind"] == "streaming")
    examples = td.unique_index(r for r in cal.rows(stream) if r["id"] in ids)
    if examples.keys() != ids:
        raise ValueError(f"Missing original export rows: {sorted(ids - examples.keys())[:5]}")
    wanted, *_ = cal.episode_sources(stream, only_ids=ids)
    for sid, raw, _ in cal.selected_episodes(wanted, normalize_reply=td.wait_reply_normalizer(receipts, tok)):
        row = examples.pop(sid)
        tokens, arrivals, end = td.export_tokens(row, receipts[sid], raw, markers)
        yield dict(spec=raw["spec"], ids=row["input_ids"], roles=["model" if t.model else "env" for t in tokens],
                   clock_at=[t.clock for t in tokens], clock=end, arrivals=arrivals, prompt_len=row["prompt_len"])
    if examples:
        raise ValueError(f"Missing source episodes: {sorted(examples)[:5]}")


def tags_for_trace(row, trace, labels, tok, markers):
    spec, seq, clocks, roles = (trace[k] for k in ("spec", "ids", "clock_at", "roles"))
    if spec["id"] != row["item"] or row["ids"] != seq[:len(row["ids"])]:
        raise ValueError(f"Original tokens or item differ for {row['source']}/{row['item']}")
    if "end" in row and trace["clock"] != row["end"]:
        raise ValueError(f"Original trace end differs for {row['item']}")
    model = [r == "model" for r in roles]
    modes = {i: mode for i, mode, _ in h0.model_steps(seq, model, trace["prompt_len"], markers)}
    opening_indices = [i for i in modes if seq[i] == markers.r]
    if "kinds" not in trace:
        p3_metrics.derive_kinds(trace, tok)
    replies = {}
    for i, (clock, text) in zip(opening_indices, ev.segments(trace, tok), strict=True):
        if clocks[i] != clock:
            raise ValueError(f"Reply clock mismatch for {row['item']}:{i}")
        replies[i] = text
    decisions = []
    previous = -1
    for p in row["positions"]:
        i, clock = p["index"], p["clock"]
        if not (previous < i <= len(seq)):
            raise ValueError(f"Duplicate or invalid decision index for {row['item']}:{i}")
        previous = i
        probe = p.get("target") == PROBE
        actual_clock = clocks[i - 1] + 1 if probe else clocks[i]
        valid = (i - 1 in modes and modes[i - 1] == "reply" and seq[i - 1] == markers.end) if probe else (
            i in modes and modes[i] != "reply" and p["is_opening"] == (seq[i] == markers.r))
        if not valid or clock != actual_clock:
            raise ValueError(f"Original step mismatch for {row['source']}/{row['item']}:{i}")
        decisions.append((clock, replies.get(i, "") if not probe else ""))
    arrivals, end = trace["arrivals"], trace["clock"]
    states = list(policy.states(spec, arrivals, labels, end=end, threshold=.5))
    nulls = ev.null_intervals(spec, arrivals, states, end)
    return list(ev.opening_flags(spec, arrivals, states, nulls, decisions, include_context=True))


def cohort_paths(timing):
    return {
        "b33b": (timing / "b33/h0b/trace_positions.jsonl.gz", timing / "b33/h0b/trace_feats"),
        "b34": (timing / "b34/positions.jsonl.gz", timing / "b34/feats"),
    }


def reconstruct(storage, out, base):
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.format import Ids
    from transformers import AutoTokenizer

    timing = storage / "runs/timing"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers = Ids.of(tok)
    labels_path = timing / "b18/strict.json"
    labels, _ = label_cache(storage, [labels_path], threshold=.5)
    cohorts = cohort_paths(timing)
    feature_meta = {}
    export_ids = set()
    for name, (manifest, root) in cohorts.items():
        job = h0.read_json(root / "complete.json")
        if job != h0.read_json(root / "manifest.json") or job["manifest_sha256"] != h0.sha256(manifest):
            raise ValueError(f"{name} extraction and position manifest disagree")
        feature_meta[name] = job
        export_ids.update(r["item"] for r in cal.rows(manifest) if r["source"] == "export")
    collection = h0.read_json(timing / "b34/collect.json")
    dumps = collection["source_dumps"]
    if collection["labels_sha256"] != h0.sha256(labels_path):
        raise ValueError("The strict eval labels differ from the B34 collection")
    originals = {}
    for raw_path, digest in dumps.items():
        path = Path(raw_path)
        if h0.sha256(path) != digest:
            raise ValueError(f"Changed rollout source {path}")
        for trace in cal.rows(path):
            key = "rollout", trace["spec"]["id"]
            if key in originals:
                raise ValueError(f"Duplicate rollout {key}")
            originals[key] = trace
    print(f"Loaded {len(originals)} original BT rollouts", flush=True)
    for trace in export_traces(timing / "b30/export_bt4/arm_S", export_ids, tok, markers):
        key = "export", trace["spec"]["id"]
        if key in originals:
            raise ValueError(f"Duplicate export {key}")
        originals[key] = trace
    if {item for source, item in originals if source == "export"} != export_ids:
        raise ValueError("Reconstructed export cohort differs from the manifests")
    print(f"Resolved {len(export_ids)} original BT4 export rows", flush=True)
    report = {}
    for name, (manifest, features) in cohorts.items():
        job = feature_meta[name]
        dest = out / "tags" / name
        dest.mkdir(parents=True, exist_ok=True)
        seen = set()
        receipts = []
        counts = Counter()
        batches = h0.chunks((r for r in cal.rows(manifest) if r["positions"]), job["shard_rows"])
        for shard, batch in enumerate(batches):
            columns = {key: [] for key in (*IDENTITY, "split", *TAG_KEYS)}
            for row in batch:
                key = row["source"], row["item"]
                if key in seen:
                    raise ValueError(f"Duplicate manifest trace {key}")
                seen.add(key)
                flags = tags_for_trace(row, originals[key], labels, tok, markers)
                for p, f in zip(row["positions"], flags, strict=True):
                    for tag in ("source", "item", "split"):
                        columns[tag].append(row[tag])
                    for tag in ("index", "clock"):
                        columns[tag].append(p[tag])
                    for tag in TAG_KEYS:
                        columns[tag].append(f[tag])
                    counts["checkins"] += f["checkin"]
                    counts["no_state"] += not f["state_present"]
                    counts[f["kind"]] += 1
            name_npz = f"{shard:03d}.npz"
            with np.load(features / name_npz, allow_pickle=False) as data:
                key_digest = verify_identity(data, columns)
            size = len(columns["index"])
            final = dest / name_npz
            with final.with_suffix(".npz.tmp").open("wb") as stream:
                np.savez(stream, row_index=np.arange(size, dtype=np.int64), **{k: np.asarray(v) for k, v in columns.items()})
            final.with_suffix(".npz.tmp").replace(final)
            receipts.append(dict(shard=shard, rows=size, identity_sha256=key_digest, sha256=h0.sha256(final)))
            print(name, name_npz, size, key_digest, flush=True)
        if len(receipts) != job["shards"]:
            raise ValueError(f"{name} shard count mismatch")
        report[name] = dict(features=job, shards=receipts, counts=dict(counts))
    h0.save_json(out / "tags/manifest.json", report)
    return report


def verify_identity(features, tags):
    for key in (*IDENTITY, "split"):
        if not np.array_equal(features[key], tags[key]):
            raise ValueError(f"One-to-one feature row join failed for {key}")
    digest = identity_digest(features)
    if digest != identity_digest(tags):
        raise ValueError("Feature row digest differs from the side table")
    return digest


def read_tags(out, cohort, shard, data, receipt):
    path = out / "tags" / cohort / f"{shard:03d}.npz"
    if receipt["shard"] != shard or h0.sha256(path) != receipt["sha256"]:
        raise ValueError(f"Side table checksum mismatch for {cohort}/{shard}")
    with np.load(path, allow_pickle=False) as tags:
        if (verify_identity(data, tags) != receipt["identity_sha256"]
                or not np.array_equal(tags["row_index"], np.arange(receipt["rows"]))):
            raise ValueError(f"Side table identity mismatch for {cohort}/{shard}")
        return {key: tags[key] for key in TAG_KEYS}
