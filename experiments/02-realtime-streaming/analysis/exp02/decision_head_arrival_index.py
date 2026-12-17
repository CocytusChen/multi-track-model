"""Index the first model prefix after each delivered input block on B34 traces."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis.exp02 import decision_head as h0, decision_head_h1b_tags as tags
from analysis.exp02 import rl_eot_calibration as cal, timing_dagger as td
from analysis.exp02.decision_head_h1 import PROBE

KEYS = (*tags.IDENTITY, "split")
REFS = ("anchor_index", "existing_row", "extra_row")


def arrival_indices(ids, roles, clocks, prompt, targets, markers):
    """For decision t, return the first model token index after the last visible input block.

    The hidden state is taken at anchor - 1, just before that model token.
    A target at the first model step after input can therefore use its own
    causal prefix. Input delivered during replies can anchor a later
    listening decision even though the anchor itself is inside the reply.
    """
    tokens = [td.Token(token, clock, role == "model")
              for token, role, clock in zip(ids, roles, clocks, strict=True)]
    stops = [stop for start, stop in td.arrival_blocks(tokens, prompt, markers) if stop > start + 1]
    model_steps = [i for i in range(prompt, len(ids)) if roles[i] == "model"]
    result = []
    for target in targets:
        block = bisect_right(stops, target) - 1
        if block < 0:
            result.append(-1)
            continue
        decision = bisect_left(model_steps, stops[block])
        if decision == len(model_steps) or model_steps[decision] > target:
            raise ValueError(f"No causal model anchor for input before target {target}")
        result.append(model_steps[decision])
    return result


def gather_references(indices, anchors, offset=0):
    """Map model-token indices to shard-local stored rows or unique extra rows."""
    positions = {i: offset + row for row, i in enumerate(indices)}
    if len(positions) != len(indices):
        raise ValueError("Duplicate stored decision index")
    missing = {}
    existing, extra = [], []
    for anchor in anchors:
        row = positions.get(anchor, -1)
        existing.append(row)
        extra.append(missing.setdefault(anchor, len(missing)) if anchor >= 0 and row < 0 else -1)
    return existing, extra, list(missing)


def assert_join(expected, actual, keys=KEYS):
    for key in keys:
        if not np.array_equal(expected[key], actual[key]):
            raise ValueError(f"Shard join mismatch for {key}")


def trace_sources(timing, collection, export_ids, tok, markers):
    originals = {}
    for raw_path, digest in collection["source_dumps"].items():
        path = Path(raw_path)
        if h0.sha256(path) != digest:
            raise ValueError(f"Changed rollout source {path}")
        for trace in cal.rows(path):
            key = "rollout", trace["spec"]["id"]
            if key in originals:
                raise ValueError(f"Duplicate rollout {key}")
            originals[key] = trace
    for trace in tags.export_traces(timing / "b30/export_bt4/arm_S", export_ids, tok, markers):
        key = "export", trace["spec"]["id"]
        if key in originals:
            raise ValueError(f"Duplicate teacher trace {key}")
        originals[key] = trace
    return originals


def prepare(storage):
    from rtstream.format import Ids
    from transformers import AutoTokenizer

    timing = storage / "runs/timing"
    run = timing / "b34"
    out = run / "h1b/arrival"
    root = out / "index"
    root.mkdir(parents=True, exist_ok=True)
    job = h0.read_json(run / "feats/complete.json")
    collection = h0.read_json(run / "collect.json")
    manifest = run / "positions.jsonl.gz"
    if (job != h0.read_json(run / "feats/manifest.json") or job["manifest_sha256"] != h0.sha256(manifest)
            or job["manifest_sha256"] != collection["manifest_sha256"]):
        raise ValueError("The frozen H1 positions and features differ")
    base = timing / "b30/sft_bt_s0/final"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    markers = Ids.of(tok)
    export_ids = {row["item"] for row in cal.rows(manifest) if row["source"] == "export"}
    originals = trace_sources(timing, collection, export_ids, tok, markers)

    receipts = []
    coverage = defaultdict(Counter)
    manifest_rows = (r for r in cal.rows(manifest) if r["positions"])
    for shard, batch in enumerate(h0.chunks(manifest_rows, job["shard_rows"])):
        columns = defaultdict(list)
        extra_columns = {key: [] for key in KEYS}
        for row in batch:
            source, item, split = (row[k] for k in ("source", "item", "split"))
            trace = originals.pop((source, item))
            if row["ids"] != trace["ids"][:len(row["ids"])] or trace["clock"] != row["end"]:
                raise ValueError(f"Original tokens or horizon differ for {source}/{item}")
            positions = row["positions"]
            indices = [p["index"] for p in positions]
            anchors = arrival_indices(trace["ids"], trace["roles"], trace["clock_at"], trace["prompt_len"],
                                      indices, markers)
            existing, extra, needed = gather_references(indices, anchors, len(columns["index"]))
            extra_offset = len(extra_columns["index"])
            for index in needed:
                if index > len(row["ids"]):
                    raise ValueError("An arrival anchor uses the future of its recorded prefix")
                for key, value in zip(KEYS, (source, item, index, trace["clock_at"][index], split), strict=True):
                    extra_columns[key].append(value)
            for p, anchor, old_row, new_row in zip(positions, anchors, existing, extra, strict=True):
                i, clock = p["index"], p["clock"]
                probe = p["target"] == PROBE
                original_clock = trace["clock_at"][i - 1] + 1 if probe else trace["clock_at"][i]
                if clock != original_clock or (not probe and trace["roles"][i] != "model"):
                    raise ValueError(f"Original decision differs for {source}/{item}:{i}")
                for key, value in zip(KEYS, (source, item, i, clock, split), strict=True):
                    columns[key].append(value)
                columns["anchor_index"].append(anchor)
                columns["existing_row"].append(old_row)
                columns["extra_row"].append(extra_offset + new_row if new_row >= 0 else -1)
                c = coverage[f"{source}/{split}/{'probe' if probe else 'decision'}"]
                c["rows"] += 1
                c["no_input"] += anchor < 0
                c["has_input"] += anchor >= 0
                c["matched"] += old_row >= 0
                c["missing"] += new_row >= 0
            c = coverage[f"{source}/{split}/anchors"]
            c["needed_unique"] += len({i for i in anchors if i >= 0})
            c["missing_unique"] += len(needed)

        name = f"{shard:03d}.npz"
        with np.load(run / "feats" / name, allow_pickle=False) as frozen:
            assert_join(frozen, columns)
        path = root / name
        tmp = path.with_suffix(".npz.tmp")
        data = {k: np.asarray(v) for k, v in columns.items()}
        extra_data = {f"extra_{k}": np.asarray(v, dtype=np.int64 if k in ("index", "clock") else str)
                      for k, v in extra_columns.items()}
        with tmp.open("wb") as stream:
            np.savez(stream, **data, **extra_data)
        tmp.replace(path)
        receipts.append(dict(shard=shard, rows=len(data["index"]), extra_rows=len(extra_columns["index"]),
                             identity_sha256=tags.identity_digest(data), sha256=h0.sha256(path)))
        print(f"Arrival index shard {shard + 1}/{job['shards']} | {len(data['index'])} decision/probe rows | "
              f"{len(extra_columns['index'])} extra anchors", flush=True)
    if originals or len(receipts) != job["shards"]:
        raise ValueError("The index did not join the entire frozen cohort")
    h0.save_json(root / "manifest.json", dict(features=job, shards=receipts, coverage=coverage))


def read_index(root, receipt, frozen):
    path = root / f"{receipt['shard']:03d}.npz"
    if h0.sha256(path) != receipt["sha256"]:
        raise ValueError(f"Arrival index checksum mismatch in {path}")
    with np.load(path, allow_pickle=False) as data:
        assert_join(frozen, data)
        if tags.identity_digest(data) != receipt["identity_sha256"]:
            raise ValueError(f"Arrival identity digest mismatch in {path}")
        result = {k: data[k] for k in (*KEYS, *REFS, *(f"extra_{k}" for k in KEYS))}
    anchor, existing, extra = (result[k] for k in REFS)
    if not (len(anchor) == receipt["rows"] and len(result["extra_index"]) == receipt["extra_rows"]
            and np.all(anchor <= result["index"])
            and np.array_equal((existing >= 0).astype(np.int8) + (extra >= 0), anchor >= 0)):
        raise ValueError(f"Invalid arrival references in {path}")
    for refs, prefix in ((existing, ""), (extra, "extra_")):
        mask = refs >= 0
        if (not np.array_equal(anchor[mask], result[f"{prefix}index"][refs[mask]])
                or any(not np.array_equal(result[k][mask], result[f"{prefix}{k}"][refs[mask]])
                       for k in ("item", "source", "split"))):
            raise ValueError(f"Arrival reference points to the wrong trace or token in {path}")
    return result
