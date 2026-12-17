#!/usr/bin/env python3
"""Screen the original experiment 02 WildChat training rows for private reader review."""

import argparse
from collections import Counter, defaultdict
from ipaddress import IPv6Address
from itertools import batched, zip_longest
import os
from pathlib import Path
import re

from tokenizers import Tokenizer

from assemble_mix_exp02 import PIN, compact, digest, read_jsonl, row_identity
from export_hf_exp02 import TRAIN_COUNTS, load_sources, row_source, write_json


NER_MODEL = {
    "id": "dslim/distilbert-NER",
    "revision": "dfa2838a127384aabb82ed7719e16dab84c42a2a",
    "license": "Apache-2.0",
}
ENTITY_CLASSES = {"PER": "person_name", "LOC": "location"}
TURN_BOUNDARY = re.compile(r"<\|(?:im_(?:start|end)|rt_(?:t|r|end))\|>")
TIMING_MARKER = re.compile(r"<\|rt_(?:(?:in|wake|now)_\d+|sleep(?:_\d+)?|ts_(?:cont|end))\|>")
REGEX_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "url_http": r"https?://[^\s<>\"']+",
    "url_www": r"\bwww\.[^\s<>\"']+",
    "domain_like": r"\b[\w-]+\.(?:com|org|net|edu|gov|io|co|uk)\b",
    "url_user_part": (
        r"\b(?:https?://|www\.)(?:[^\s/@]+@[^\s<>]+"
        r"|[^\s/?#]+/(?:~|@|u/|users?/|profiles?/|in/)[^\s/?#<>]+"
        r"|[^\s<>]*[?&](?:user(?:name|_id)?|account|handle|email|profile)=[^\s&#<>]+)"
    ),
    "phone_nanp": r"(?<!\d)(?:\+1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)",
    "phone_intl": r"(?<!\w)\+(?:\d[ .()-]?){7,14}\d\b",
    "ipv4": r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?!\d|\.\d)",
    "ipv6": r"(?<![\w:])(?:[0-9a-f]{1,4}:){1,7}(?::[0-9a-f]{1,4}){0,7}:?"
            r"[0-9a-f]{0,4}(?![\w:])|(?<![\w:])::[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6}(?![\w:])",
    "at_handle": r"(?<!\w)@[\w_]{2,}",
    "self_name": r"\b(?i:my name is|i am|i['’]m|call me|this is)\s+[A-Z][^\W\d_]+",
    "street_address": r"\b\d{1,6}[ \t]+(?:[\w.'’-]+[ \t]+){1,4}"
                      r"(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|court|ct|boulevard|blvd|way|place|pl)\b",
    "id_number_word": r"\b(?:passport|SSN|social security|ID|licen[cs]e)(?:\s+(?:number|no\.?))?"
                      r"\s*[:#]?\s*(?=[a-z0-9-]{4})(?=[\w-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b",
    "id_number_format": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "windows_user_path": r"\b[a-z]:[\\/](?:users|documents and settings)[\\/][^\\/\s<>\"']+",
    "unix_user_path": r"(?<![\w/])/(?:home|users)/[^/\s<>\"']+",
    "card_like": r"(?<!\d)(?:[0-9][ -]?){12,18}[0-9](?![ -]?\d)",
}
REGEX_PATTERNS = {
    name: re.compile(pattern, 0 if name == "self_name" else re.I)
    for name, pattern in REGEX_PATTERNS.items()
}


def luhn(value):
    numbers = [int(x) for x in reversed(value) if x.isdecimal()]
    return sum((n * 2 - 9 * (n > 4)) if i % 2 else n for i, n in enumerate(numbers)) % 10 == 0


def valid_ipv6(value):
    try:
        IPv6Address(value)
    except ValueError:
        return False
    return True


def regex_matches(text):
    validators = {"card_like": luhn, "ipv6": valid_ipv6}
    for name, pattern in REGEX_PATTERNS.items():
        for match in pattern.finditer(text):
            if name not in validators or validators[name](match.group()):
                yield name, match.start(), match.end()


def text_fields(value, path):
    if isinstance(value, str) and value.strip():
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from text_fields(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from text_fields(child, f"{path}[{index}]")


def decoded_segments(decoder, tokens):
    view = TIMING_MARKER.sub("", decoder.decode(tokens, skip_special_tokens=False))
    for turn in TURN_BOUNDARY.split(view):
        if turn.strip():
            yield turn.strip()


def decode_tracks(tokenizer, inputs, trace):
    """Recover the user and model tracks for the matching part of a source trace."""
    aligned = 0
    if trace and trace.get("roles"):
        ids, roles = trace["ids"], trace["roles"]
        aligned = next((i for i, (x, y) in enumerate(zip(inputs, ids)) if x != y), min(len(inputs), len(ids)))
        for role, name in (("env", "user"), ("model", "model")):
            track = [token for token, side in zip(inputs[:aligned], roles[:aligned], strict=True) if side == role]
            for text in decoded_segments(tokenizer, track):
                yield f"input_ids.{name}", text
    for text in decoded_segments(tokenizer, inputs[aligned:]):
        yield "input_ids.decoded", text


def scan_fields(mix, identities, tokenizer, row_counts, traces):
    for batch in read_jsonl(mix):
        wildchat = []
        for row in batch:
            block, source = row_source(identities, row)
            if source and source[0] == "wildchat":
                row_counts[block] += 1
                wildchat.append(row)
        for row in wildchat:
            trace = traces.get((row["kind"], row["id"])) or traces.get(("streaming", row["item"]))
            yield from row_fields(row, tokenizer, trace)


def row_fields(row, tokenizer, trace=None):
    row_key = row_identity(row)
    inputs = row["input_ids"]
    for field, text in decode_tracks(tokenizer, inputs, trace):
        yield row_key, row["id"], field, text
    # Training labels are shifted one token forward and masked where there is no target.
    labels = row.get("labels", [])
    if any(t >= 0 and t != x for x, t in zip_longest(inputs[1:], labels, fillvalue=-100)):
        for text in decoded_segments(tokenizer, [t for t in labels if t >= 0]):
            yield row_key, row["id"], "labels.decoded", text
    for name, value in row.items():
        if name not in {"id", "item", "kind", "input_ids", "labels"}:
            for field, text in text_fields(value, name):
                yield row_key, row["id"], field, text


def named_entity_pass():
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_num_interop_threads(1)
    options = dict(revision=NER_MODEL["revision"], local_files_only=True, token=False)
    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL["id"], **options, trust_remote_code=False)
    model = AutoModelForTokenClassification.from_pretrained(
        NER_MODEL["id"], **options, trust_remote_code=False, use_safetensors=True,
    )
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return pipeline("token-classification", model=model, tokenizer=tokenizer, device=-1,
                    aggregation_strategy="simple", stride=64, batch_size=8, num_workers=0)


def context_for(text, start, end):
    left = max(0, min((start + end - 200) // 2, len(text) - 200))
    return text[left:left + 200]


def scan_to_review(fields, entities, run_dir, *, pii_key=None, tiered=False):
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    references = defaultdict(dict)
    row_ids = {}
    for row_key, row_id, field, content in fields:
        references[content][row_key, field] = None
        row_ids[row_key] = row_id

    counts = dict.fromkeys((*REGEX_PATTERNS, *ENTITY_CLASSES.values()), 0)
    rows_by_class = defaultdict(set)
    contexts = defaultdict(dict)
    with open(run_dir / "pii_flags.jsonl", "w", encoding="utf-8", opener=private_open) as stream:
        # Group similarly sized segments to limit padding during CPU inference.
        for group in batched(sorted(references, key=len), 64):
            for text, named in zip(group, entities(list(group)), strict=True):
                matches = set(regex_matches(text))
                matches.update((ENTITY_CLASSES[hit["entity_group"]], hit["start"], hit["end"])
                               for hit in named if hit["entity_group"] in ENTITY_CLASSES)
                for name, start, end in sorted(matches, key=lambda match: (match[1], match[2], match[0])):
                    span = text[start:end]
                    context = context_for(text, start, end)
                    for row_key, field in references[text]:
                        flag = {"row_id": row_ids[row_key], "row_key": row_key, "field": field,
                                "class": name, "span": span, "context": context}
                        stream.write(compact(flag) + "\n")
                        counts[name] += 1
                        rows_by_class[name].add(row_key)
                        contexts[row_key][context] = None

    sheet, key = [], []
    with open(run_dir / "pii_sheet.md", "w", encoding="utf-8", opener=private_open) as stream:
        for number, (row_key, snippets) in enumerate(contexts.items(), 1):
            key.append({"number": number, "row_id": row_ids[row_key], "drop_id": f"row:{row_key}"})
            sheet.append({"number": number, "contexts": list(snippets)})
            stream.write(f"## {number}\n\n")
            for context in snippets:
                # Indent source text so inline HTML and links stay literal in Markdown.
                stream.write("".join(f"    {line}\n" for line in context.split("\n")) + "\n")
    key_path = pii_key if pii_key is not None else run_dir / "pii_key.json"
    for path, value in ((run_dir / "pii_sheet.json", sheet), (key_path, key)):
        write_private_json(path, value)
    result = dict(flagged_rows=len(sheet), distinct_rows_scanned=len(row_ids),
                  scanned_row_ids=len(set(row_ids.values())), unique_texts=len(references),
                  matches_by_class=counts, flagged_rows_by_class={name: len(rows_by_class[name]) for name in counts})
    if tiered:
        pattern_rows = set().union(*(rows_by_class[name] for name in REGEX_PATTERNS))
        groups = {"tier1": [], "tier2": []}
        for row_key, entry in zip(contexts, sheet, strict=True):
            groups["tier1" if row_key in pattern_rows else "tier2"].append(entry)
        for tier, entries in groups.items():
            with open(run_dir / f"{tier}.md", "w", encoding="utf-8", opener=private_open) as stream:
                stream.write(f"# Privacy review sheet {tier}\n\n")
                for number, entry in enumerate(entries, 1):
                    stream.write(f"## Item {number}\n")
                    for context in entry["contexts"]:
                        excerpt = " ".join(context.splitlines())
                        stream.write(f"- excerpt: {excerpt}\n")
                    stream.write("\n")
            write_private_json(run_dir / f"{tier}.order.json", [entry["number"] for entry in entries])
        result["tier_rows"] = {tier: len(entries) for tier, entries in groups.items()}
    return result


def private_open(path, flags):
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    return fd


def write_private_json(path, value):
    with open(path, "w", encoding="utf-8", opener=private_open) as stream:
        stream.write(compact(value) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storage", type=Path)
    parser.add_argument("run_dir", type=Path, help="private output directory for the review")
    parser.add_argument("--build-artifacts", type=Path, required=True,
                        help="directory with the pinned training mix and build artifacts")
    parser.add_argument("--pii-key", type=Path, help="private mapping output (default: RUN_DIR/pii_key.json)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="local marker tokenizer.json")
    args = parser.parse_args()
    timing = args.storage / "runs/timing"
    mix = args.build_artifacts / "build_cf/mix.jsonl.gz"
    if digest(mix) != PIN:
        raise ValueError("Original training mix differs from the experiment 02 pin")
    identities = load_sources(timing)
    traces = {(kind, item): trace for (kind, item), trace in
              read_jsonl(timing / "checkin_p2/build/scratch/sources.jsonl.gz")
              if identities.get(item, (None,))[0] == "wildchat"}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    row_counts = Counter()
    fields = scan_fields(mix, identities, tokenizer, row_counts, traces)
    result = scan_to_review(fields, named_entity_pass(), args.run_dir, pii_key=args.pii_key)
    if (sum(row_counts.values()), result["distinct_rows_scanned"]) != TRAIN_COUNTS["wildchat"]:
        raise ValueError("WildChat scan row count differs from the release inventory")
    result.update(rows_scanned=sum(row_counts.values()), rows_by_block=dict(row_counts), ner_model=NER_MODEL,
                  ner_inference="CPU with dynamic int8 linear layers")
    write_json(args.run_dir / "pii_counts.json", result)
    print(compact(result))


if __name__ == "__main__":
    main()
