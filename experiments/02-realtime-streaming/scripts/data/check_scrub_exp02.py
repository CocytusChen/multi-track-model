#!/usr/bin/env python3
"""Scan the offline experiment 02 upload, including JSON and Parquet cells."""

import argparse
from collections import Counter, defaultdict
from fnmatch import fnmatch
import gzip
import json
from pathlib import Path
import re

import pyarrow.parquet as pq


# Shared with experiment 01's check_scrub.py. Local matches are counted without logging their context.
BUILTIN = {
    "hardware": r"\b(A100|H100|H200|V100|A6000|RTX ?\d{4}|80 ?GB|40 ?GB|PCIe|NVLink|NVSwitch|InfiniBand)\b",
    "site path": r"(/mnt/|/nas/|/home/|/Users/|/scratch/|/dev/shm/|~/Projects|_local/)",
    "storage default": r"SM_STORAGE\s*[:=]-?\s*['\"]?/",
    "backup / cluster": r"\b(LRZ|lrz|Kerberos|kinit|NFS home|backup_lrz|restore_final)\b",
    "remote session": r"(Remote Control|claude\.ai/code|session_[0-9A-Za-z]{12,}|Claude-Session)",
    "e-mail": r"[\w.+-]+@[\w-]+(\.[\w-]+)+",
    "coordination": r"(\(Main\b|\bMain,|\bMain's\b|\bMain:|\b(from|by|to|asked|told|via) Main\b"
                    r"|\bMain (said|asked|approved|decided)\b|streaming-model-main|execution agent|\bgpu\d+ session\b)",
    "agent tools": r"\b(?:TaskStop|SubagentHandback|Explore agents|general-purpose agents)\b",
}
RUN_PATH = re.compile(r"(?:^|[^\w./-])runs/[^\s]+")
WILDCHAT_HASH = re.compile(r"(?<=wildchat/)[a-f0-9]{32}(?![a-f0-9])", re.I)
HEX_ID = re.compile(r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])", re.I)
JSON_COLUMNS = frozenset(("row_json", "spec_json", "context_json", "key_json", "sheet_text"))


def strings(value):
    """Walk JSON string values and keys at any depth."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def load_patterns(local):
    result = [(key, re.compile(pattern), True) for key, pattern in BUILTIN.items()]
    if local is not None:
        for index, line in enumerate(local.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    result.append(("personal" if index <= 5 else f"local:{index}", re.compile(line), index > 5))
                except re.error:
                    raise ValueError(f"Invalid regex at local pattern line {index}") from None
    return result


def load_allowlist(path):
    if path is None:
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            fields = line.split("\t")
            pattern, glob, row, expression = fields if len(fields) == 4 else ["*", *fields]
            entries.append((pattern, glob, row, re.compile(expression)))
    return entries


def scan_upload(root, local=None, allow=None, *, old_wildchat_ids=None, personal_file_counts=False):
    patterns, exceptions = load_patterns(local), load_allowlist(allow)
    hits, allowed = Counter(), Counter()
    by_file = defaultdict(Counter)
    files = 0

    def scan(value, row, structured=False):
        if old_wildchat_ids is not None:
            count = sum(match.group().lower() in old_wildchat_ids
                        or value[max(0, match.start() - 9):match.start()].lower() == "wildchat/"
                        for match in HEX_ID.finditer(value))
            if count:
                hits["WildChat conversation hash"] += count
                by_file[relative]["WildChat conversation hash"] += count
        if structured:
            if value.startswith("/"):
                hits["JSON absolute path"] += 1
                by_file[relative]["JSON absolute path"] += 1
            if RUN_PATH.search(value):
                hits["JSON internal run path"] += 1
                by_file[relative]["JSON internal run path"] += 1
        for label, pattern, can_allow in patterns:
            for match in pattern.finditer(value):
                if can_allow and exceptions:
                    start = max(0, match.start() - 60)
                    context = value[start:match.end() + 60].replace("\n", " ")
                    if any(
                        name in ("*", label) and fnmatch(relative, glob) and rid in ("*", row)
                        and any(m.start() <= match.start() - start and m.end() >= match.end() - start
                                for m in exp.finditer(context))
                        for name, glob, rid, exp in exceptions
                    ):
                        allowed[label] += 1
                        continue
                hits[label] += 1
                if can_allow or personal_file_counts:
                    by_file[relative][label] += 1

    def scan_json(value, row):
        for string in strings(value):
            if string:
                scan(string, row, structured=True)

    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            hits["symlinks"] += 1
            continue
        if not path.is_file():
            continue
        files += 1
        scan(relative, "")
        if path.suffix == ".parquet":
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
                for record in batch.to_pylist():
                    row = str(record.get("id", ""))
                    for column, value in record.items():
                        if isinstance(value, str) and column in JSON_COLUMNS and value.startswith(("{", "[")):
                            scan_json(json.loads(value), row)
                        else:
                            for string in strings(value):
                                if string:
                                    scan(string, row)
        elif path.suffix == ".json":
            with path.open(encoding="utf-8") as stream:
                scan_json(json.load(stream), "")
        else:
            compressed = path.suffix == ".gz"
            opener = gzip.open if compressed else open
            suffix = Path(path.stem).suffix if compressed else path.suffix
            with opener(path, "rt", encoding="utf-8") as stream:
                for index, line in enumerate(stream, 1):
                    if suffix == ".jsonl":
                        value = json.loads(line)
                        scan_json(value, str(value.get("id", index)) if isinstance(value, dict) else str(index))
                    else:
                        scan(line, str(index))

    return dict(files=files, hits=sum(hits.values()), counts=dict(hits), allowed=sum(allowed.values()),
                allowed_counts=dict(allowed), files_with_hits=dict(by_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upload", type=Path)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--allow", type=Path,
                        help="PATH_GLOB, ROW_ID, context regex as TSV, optionally preceded by a pattern name")
    parser.add_argument("--id-map", type=Path, help="private original-to-opaque WildChat IDs")
    args = parser.parse_args()
    old_ids = None
    if args.id_map is not None:
        with args.id_map.open(encoding="utf-8") as stream:
            old_ids = set(json.load(stream))
    result = scan_upload(args.upload, args.local, args.allow, old_wildchat_ids=old_ids)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(bool(result["hits"]))


if __name__ == "__main__":
    main()
