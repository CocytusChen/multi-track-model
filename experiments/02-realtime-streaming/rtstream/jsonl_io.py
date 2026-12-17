"""Read a JSONL file that may have been compressed to PATH.gz (storage policy, 24 Nov 2026): open_jsonl(path) opens
path if it exists, else path + ".gz" (text mode); jsonl_paths(pattern) globs a pattern ending in .jsonl and returns
the logical .jsonl paths of the plain and the compressed copies (each once)."""
from __future__ import annotations

import glob
import gzip
import os


def open_jsonl(path: str):
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


def exists_jsonl(path: str) -> bool:
    return os.path.exists(path) or os.path.exists(path + ".gz")


def jsonl_paths(pattern: str) -> list[str]:
    found = set(glob.glob(pattern)) | {p[:-3] for p in glob.glob(pattern + ".gz")}
    return sorted(found)
