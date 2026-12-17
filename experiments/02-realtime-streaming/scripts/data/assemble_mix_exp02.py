#!/usr/bin/env python3
"""Assemble the experiment 02 training mix from an offline dataset checkout."""

import argparse
from collections import Counter
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq


PIN = "34cb62fba3a95f42da5597a9835be717277b85a466fdee79da9ae145f18a5144"
MANIFESTS = Path("manifests")
COPY_FIELDS = frozenset(("draw", "pair"))
TOKEN_FIELDS = ("input_ids", "labels", "positions", "silence", "silence_indices")
TOKEN_RECEIPT = "b3_final.token-content.json"


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def gzip_writer(stream):
    return gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=3)


def write_batch(stream, row_strings):
    stream.write(("[" + ",".join(row_strings) + "]\n").encode("utf-8"))


def row_identity(row):
    """Hash the serialized training row, ignoring only k=2 draw and pair metadata."""
    base = {key: value for key, value in row.items() if key not in COPY_FIELDS}
    return hashlib.sha256(compact(base).encode("utf-8")).hexdigest()


def update_token_digest(hasher, row):
    """Hash one ordered row's token arrays, targets, and token-level supervision."""
    content = {key: row[key] for key in TOKEN_FIELDS if key in row}
    hasher.update((compact(content) + "\n").encode("utf-8"))


def restore_copy(row_json, metadata):
    """Reinsert the copy's metadata at its original positions in the JSON object."""
    from itertools import islice

    fields = iter((key, value) for key, value in json.loads(row_json).items() if key not in COPY_FIELDS)
    result = []
    used = set()
    for position, key, value in metadata:
        if key not in COPY_FIELDS or key in used or position < len(result):
            raise ValueError("Invalid copy metadata")
        count = position - len(result)
        result.extend(islice(fields, count))
        if position != len(result):
            raise ValueError("Copy metadata position is out of bounds")
        result.append((key, value))
        used.add(key)
    result.extend(fields)
    return compact(dict(result))


def upload_path(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes upload")
    return path


def load_training_rows(root):
    configs = read_json(root / MANIFESTS / "configs.json")
    rows = {}
    for config, splits in configs.items():
        if not config.endswith("_train_rows"):
            continue
        count, shards = splits["train"]
        seen = 0
        for shard in shards:
            parquet = pq.ParquetFile(upload_path(root, shard))
            for batch in parquet.iter_batches(columns=["id", "kind", "row_json", "copies"]):
                for record in batch.to_pylist():
                    row_json = record["row_json"]
                    row = json.loads(row_json)
                    if any(row[key] != record[key] for key in ("id", "kind")):
                        raise ValueError("Training row columns disagree with row_json")
                    key = (config, row_identity(row))
                    if key in rows or record["copies"] not in (1, 2):
                        raise ValueError("Duplicate training row or invalid copy count")
                    rows[key] = (record["id"], record["kind"], row_json, record["copies"])
                    seen += 1
        if seen != count:
            raise ValueError("Training shard count differs from configs.json")
    return rows


def assemble(root, output, *, pin=PIN):
    root, output = Path(root), Path(output)
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Put the assembled mix outside the upload folder")
    meta = read_json(root / MANIFESTS / "export_meta.json")
    expected = meta["mix_sha256"]
    if re.fullmatch(r"[a-f0-9]{64}", expected) is None or meta["original_mix_sha256"] != pin:
        raise ValueError("Invalid experiment 02 mix digest")
    opaque = meta.get("opaque_wildchat_ids", meta.get("hash_wildchat_ids", False))
    if not (meta["dropped_rows"] or opaque) and expected != pin:
        raise ValueError("Full mix digest differs from the experiment 02 pin")
    if (root / MANIFESTS / "b3_final.sha256").read_text().split() != [expected, "mix.jsonl.gz"]:
        raise ValueError("Mix checksum receipts disagree")
    verify_tokens = "opaque_wildchat_ids" in meta or "token_content_sha256" in meta
    expected_tokens = meta.get("token_content_sha256")
    original_tokens = meta.get("original_kept_token_content_sha256")
    if verify_tokens:
        token_receipt = read_json(root / MANIFESTS / TOKEN_RECEIPT)
        if (not isinstance(expected_tokens, str) or re.fullmatch(r"[a-f0-9]{64}", expected_tokens) is None
                or expected_tokens != original_tokens
                or token_receipt != dict(token_content_sha256=expected_tokens,
                                         original_kept_token_content_sha256=original_tokens)):
            raise ValueError("Token-content checksum receipts disagree")

    rows = load_training_rows(root)
    order = read_jsonl(root / MANIFESTS / "b3_final.order.jsonl")
    used = Counter()
    batch_count = 0
    token_hasher = hashlib.sha256()
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with gzip_writer(stream) as compressed:
                for batch_count, (index, entries) in enumerate(groupby(order, key=lambda x: x["batch"]), 1):
                    if index != batch_count - 1:
                        raise ValueError("Batch indices must be consecutive")
                    serialized = []
                    for slot, entry in enumerate(entries):
                        if entry["slot"] != slot:
                            raise ValueError("Slot indices must be consecutive within each batch")
                        key = (entry["config"], entry["row"])
                        row_id, kind, row_json, copies = rows[key]
                        used[key] += 1
                        if (row_id, kind) != (entry["id"], entry["kind"]) or used[key] > copies:
                            raise ValueError("Order entry disagrees with training row")
                        if "metadata" in entry:
                            row_json = restore_copy(row_json, entry["metadata"])
                        update_token_digest(token_hasher, json.loads(row_json))
                        serialized.append(row_json)
                    write_batch(compressed, serialized)
            stream.flush()
            if any(used[key] != row[3] for key, row in rows.items()):
                raise ValueError("Incorrect number of training row copies")
            if sum(used.values()) != meta["mix_rows"] or batch_count != meta["micro_batches"]:
                raise ValueError("Assembled counts disagree with export metadata")
            actual = digest(temporary)
            if actual != expected:
                raise ValueError(f"Assembled digest {actual} differs from {expected}")
            actual_tokens = token_hasher.hexdigest()
            if verify_tokens and actual_tokens != expected_tokens:
                raise ValueError(f"Assembled token-content digest {actual_tokens} differs from {expected_tokens}")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(sha256=actual, token_content_sha256=actual_tokens, original_kept_token_content_sha256=original_tokens,
                rows=sum(used.values()), micro_batches=batch_count, variant=meta["mix_variant"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upload", type=Path)
    parser.add_argument("output", type=Path, help="output mix.jsonl.gz outside the upload")
    args = parser.parse_args()
    print(compact(assemble(args.upload, args.output)))


if __name__ == "__main__":
    main()
