"""Shared paths and item handling for the eval-only OOD probes."""
from rtstream import paths as rtpaths

import hashlib
import json
import os
from pathlib import Path


def storage():
    return Path(rtpaths.root())


def probe_root():
    return storage() / "runs/rt_p3/ood_probes"


def probe_path(path):
    path = Path(path)
    root = probe_root().absolute()
    resolved = path.resolve()
    if resolved != path.absolute() or not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"Output must be beneath {root}: {path}")
    return path


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_new(path, data, *, rows=False):
    path = probe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        if rows:
            for row in data:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")


def stable_seed(*parts):
    key = json.dumps(parts, ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def bases():
    root = storage() / "runs/rt_p3"
    null = read_rows(root / "null_remarks_checked/specs_null_heldout.jsonl")
    gd = read_rows(root / "eval_specs/specs.jsonl")
    return {
        "null": null,
        **{task: [s for s in gd if s["task"] == task and s["sweep"] and s["kind"] == "speech"]
           for task in ("gsm8k", "dolly")},
    }


def inline_remark(spec):
    """Return the embedded NULL remark's character span, if present."""
    if spec.get("event_pos") != "inside":
        return None
    start = (spec.get("asr_probe") or {}).get("inline_remark_char", spec["event_char"])
    text, remark = spec["text"], spec["event_text"]
    stop = start + len(remark)
    if text[start:stop] != remark or text[start - 1] != " " or text[stop] != " ":
        raise ValueError(f"Unexpected inline NULL format in {spec['id']}")
    return start, stop


def question(spec):
    """Canonical question shared by all forms, and the inline insertion offset."""
    text = spec["text"]
    span = inline_remark(spec)
    if span is None:
        return text, None
    start, stop = span
    return text[:start] + text[stop + 1:], start
