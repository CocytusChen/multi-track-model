"""Blind R1f span sample and agreement on the frozen IFEval openings."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re

from analysis.exp02 import r1f_premature as r1f
from analysis.exp02.p3_retention import proportion
from analysis.exp02.retention_r1 import write

SEED = "r1f/spotcheck"
GROUPS = {"after": "later", "overlap": "overlap", "before": "earlier"}


def numbered_sentences(text, ends):
    """Slice the original text at schedule()'s non-filler word offsets."""
    words = list(re.finditer(r"\S+", text))
    if not ends or ends[-1] != len(words) or any(a >= b for a, b in zip([0] + ends, ends)):
        raise ValueError("R1f sentence ends disagree with prompt length")
    return [dict(number=i, text=text[words[start].start():words[end - 1].end()])
            for i, (start, end) in enumerate(zip([0] + ends, ends), 1)]


def draw(prompts, models):
    later = set()
    for model in models.values():
        if model["items"].keys() != prompts.keys():
            raise ValueError("Incomplete R1f opening data")
        for sid, item in model["items"].items():
            if item["group"] == "A" and "after" in r1f.exposure(prompts[sid], item):
                later.add(sid)
    rng = random.Random(SEED)
    ids = rng.sample(sorted(later), 40) + rng.sample(sorted(prompts.keys() - later), 20)
    rng.shuffle(ids)  # Do not expose stratum membership through row order.
    return ids, len(later)


def key_row(sid, prompt):
    return dict(id=sid, spans=[f"{c['first']}-{c['last']}" for c in prompt["checks"]])


def sample(root, dest, data):
    specs, labels = r1f.frozen_inputs(root)
    prompts = data["prompts"]
    by_id = {spec["id"]: spec for spec in specs}
    if by_id.keys() != prompts.keys() or len(by_id) != len(specs):
        raise ValueError("R1f prompt IDs disagree with specs")
    for spec, line in zip(specs, labels, strict=True):
        prompt = prompts[spec["id"]]
        if r1f.mapped_checks(spec, line, len(prompt["sentence_end_words"])) != prompt["checks"]:
            raise ValueError(f"R1f checks disagree with TSV for {spec['id']}")
    ids, eligible = draw(prompts, data["models"])
    rows, key = [], []
    for sid in ids:
        spec, prompt = by_id[sid], prompts[sid]
        # Whitelist scorer inputs only. sb_general.check drops null kwargs.
        checks = [dict(instruction_id=c["id"], kwargs={k: v for k, v in (c["kwargs"] or {}).items() if v is not None})
                  for c in spec["constraints"]]
        rows.append(dict(id=sid, sentences=numbered_sentences(spec["text"], prompt["sentence_end_words"]),
                         checks=checks, spans=[]))
        key.append(key_row(sid, prompt))

    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("sample.jsonl", rows), ("key.jsonl", key)):
        path = dest / name
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records)
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Existing spot-check differs, preserving {path}")
        write(path, text)
    digest = hashlib.sha256((dest / "sample.jsonl").read_bytes()).hexdigest()
    write(dest / "sample.sha256", f"{digest}  sample.jsonl\n")
    print(f"{len(rows)} prompts, {sum(len(r['checks']) for r in rows)} checks. "
          f"Class A with a later check 40/{eligible}, other 20/{len(prompts) - eligible}. SHA-256 {digest}")


def read_rows(path):
    rows = {}
    with path.open() as f:
        for row in map(json.loads, f):
            sid = row["id"]
            if sid in rows:
                raise ValueError(f"Duplicate ID {sid} in {path}")
            rows[sid] = row
    return rows


def parse_spans(row, prompt):
    sid, spans = row["id"], row.get("spans")
    if not isinstance(spans, list) or len(spans) != len(prompt["checks"]):
        raise ValueError(f"Expected one span per check for {sid}")
    result = []
    for i, span in enumerate(spans, 1):
        if not isinstance(span, str) or not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", span):
            raise ValueError(f"Expected start-end for {sid} check {i}")
        first, last = map(int, span.split("-"))
        if not 1 <= first <= last <= len(prompt["sentence_end_words"]):
            raise ValueError(f"Out-of-range span for {sid} check {i}")
        result.append(dict(first=first, last=last))
    return result


def kappa(pairs):
    """Unweighted Cohen's kappa on paired check decisions across openings."""
    key = Counter(a for a, _ in pairs)
    reader = Counter(b for _, b in pairs)
    n = len(pairs)
    matches = sum(a == b for a, b in pairs)
    chance = sum(count * reader[g] for g, count in key.items())
    if n * n == chance:
        return None
    return (matches * n - chance) / (n * n - chance)


def agreement(key, filled, data):
    if not key or key.keys() != filled.keys():
        raise ValueError("Filled IDs must match the key exactly")
    disagreements, pairs = [], []
    n = starts = ends = openings = changed = 0
    for sid, row in key.items():
        prompt = data["prompts"][sid]
        expected = parse_spans(row, prompt)
        actual = parse_spans(filled[sid], prompt)
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            n += 1
            starts += a["first"] == b["first"]
            ends += a["last"] == b["last"]
            if a != b:
                disagreements.append(dict(id=sid, check=i + 1, instruction_id=prompt["checks"][i]["id"],
                                          reader_span=filled[sid]["spans"][i], key_span=row["spans"][i]))
        for model in data["models"].values():
            item = model["items"][sid]
            if item["group"] not in r1f.EARLY:
                continue
            left = r1f.exposure(dict(prompt, checks=expected), item)
            right = r1f.exposure(dict(prompt, checks=actual), item)
            pairs.extend(zip(left, right, strict=True))
            openings += 1
            changed += r1f.prompt_exposure(left) != r1f.prompt_exposure(right)
    counts = Counter(pairs)
    return dict(prompts=len(key), exact=proportion(n - len(disagreements), n),
                start=proportion(starts, n), end=proportion(ends, n),
                decisions=len(pairs), kappa=kappa(pairs),
                key_by_reader={GROUPS[a]: {GROUPS[b]: counts[a, b] for b in GROUPS} for a in GROUPS},
                changed_openings=proportion(changed, openings), disagreements=disagreements)


def markdown(result):
    k = result["kappa"]
    value = "undefined" if k is None else f"{k:.6f}"
    lines = ["# R1f blind span agreement", "", f"{result['prompts']} prompts. Each check counts once for span agreement.",
             "", "| Agreement | Matches / checks |", "|---|---:|"]
    for field in ("exact", "start", "end"):
        lines.append(f"| {field.title()} | {r1f.share(result[field])} |")
    lines += ["", f"Cohen’s κ = {value} over {result['decisions']} check decisions across all A, B and C openings. "
              f"The reader’s spans change the prompt-level class for {r1f.share(result['changed_openings'])} openings. "
              "A later check takes precedence over overlap, then earlier.", "",
              "| Key / reader | Later | Overlap | Earlier |", "|---|---:|---:|---:|"]
    for group, row in result["key_by_reader"].items():
        lines.append(f"| {group.title()} | {row['later']} | {row['overlap']} | {row['earlier']} |")
    lines += ["", "## Disagreements", "", "| ID | Check (1-based) | Instruction | Reader | Key |", "|---|---|---|---|---|"]
    for d in result["disagreements"]:
        lines.append("| {id} | {check} | {instruction_id} | {reader_span} | {key_span} |".format(**d))
    return "\n".join(lines) + "\n"


def evaluate(dest, filled_path, data):
    path = dest / "sample.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != (dest / "sample.sha256").read_text().split()[0]:
        raise ValueError("Sample checksum mismatch")
    rows = read_rows(path)
    key = read_rows(dest / "key.jsonl")
    filled = read_rows(filled_path)
    if rows.keys() != key.keys() or rows.keys() != filled.keys():
        raise ValueError("Sample, key and filled IDs must match exactly")
    for sid, row in rows.items():
        if key[sid] != key_row(sid, data["prompts"][sid]):
            raise ValueError(f"Key disagrees with R1f for {sid}")
        for field in ("sentences", "checks"):
            if field in filled[sid] and filled[sid][field] != row[field]:
                raise ValueError(f"Changed {field} for {sid}")
    result = dict(agreement(key, filled, data), sample_sha256=digest)
    write(dest / "agreement.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    report = markdown(result)
    write(dest / "agreement.md", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("r1f-sample")
    commands.add_parser("r1f-agreement").add_argument("filled", type=Path)
    args = parser.parse_args()
    root = Path(rtpaths.root()) / "runs/retention/r1"
    dest = root / "premature/spotcheck"
    data = r1f.load_classification(root)
    if not data["models"]:
        raise ValueError("Run bash scripts/retention_r1.sh premature first")
    if args.command == "r1f-sample":
        sample(root, dest, data)
    else:
        evaluate(dest, args.filled, data)


if __name__ == "__main__":
    main()
