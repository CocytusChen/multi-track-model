"""Strip thinking boxes from the P2v2 export, preserving user text, targets and branch splices."""

from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil

from analysis.exp02.mix_export import (KINDS, compact_mask, expand_mask, rows, thought_text, write_json, write_rows)
from rtstream.p2_clean import think_box_rewrites, thought_segments


EXPORT = "runs/p2v2_sft_data/mix_20261128T112144Z"


def _replace(example, edits):
    ids, model = [], []
    at = 0
    for start, end, new in edits:
        ids.extend(example["input_ids"][at:start])
        ids.extend(new)
        model.extend(example["model"][at:start])
        model.extend([example["model"][start]] * len(new))
        at = end
    ids.extend(example["input_ids"][at:])
    model.extend(example["model"][at:])
    return dict(example, input_ids=ids, model=model)


def _shift(spans, edits):
    def boundary(p):
        return p + sum(len(new) - (end - start) for start, end, new in edits if end <= p)

    return [[i, j] for start, end in spans if (i := boundary(start)) < (j := boundary(end))]


def _think_positions(example, receipt, markers):
    n = len(example["input_ids"])
    if "think" in receipt:
        return expand_mask(receipt["think"], n)
    reply = expand_mask(receipt["reply"], n)
    return [m and not r and t not in markers for t, m, r in zip(example["input_ids"], example["model"], reply)]


def thinking_edits(example, receipt, tok, markers):
    ids = example["input_ids"]
    think = _think_positions(example, receipt, markers)
    record = dict(ids=ids, prompt_len=example["prompt_len"],
                  roles=["model" if m else "env" for m in example["model"]],
                  kinds=["think" if m else None for m in think])
    segments = thought_segments(record, across_reply=example["task"] == "lmath")
    return [(pos[0], pos[-1] + 1, new) for pos, new, _, _ in think_box_rewrites(ids, segments, tok)]


def apply_stream_edits(example, receipt, edits):
    example = _replace(example, edits)
    receipt = dict(receipt, model=compact_mask(example["model"]))
    for key in ("think", "reply"):
        if key in receipt:
            receipt[key] = _shift(receipt[key], edits)
    return example, receipt


def apply_branch_edits(example, receipt, edits):
    o = example["branch"]["o"]
    edits = [edit for edit in edits if edit[1] <= o]
    if not edits:
        return example, receipt
    example = _replace(example, edits)
    example["branch"] = dict(example["branch"], o=o + sum(len(new) - (end - start) for start, end, new in edits))
    return example, dict(receipt, branch=example["branch"], model=compact_mask(example["model"]),
                         reply=_shift(receipt["reply"], edits))


def reclean_pair(stream, branch, tok):
    from rtstream.format import MODEL_MARKERS

    ex, receipt = stream
    markers = set(tok.convert_tokens_to_ids(MODEL_MARKERS))
    count = thought_text(ex["input_ids"], receipt, len(ex["input_ids"]), tok, markers).count(r"\boxed")
    if count:
        edits = thinking_edits(ex, receipt, tok, markers)
        if edits:
            stream = apply_stream_edits(ex, receipt, edits)
            if branch:
                branch = apply_branch_edits(*branch, edits)
    return stream, branch, count


def run(export, out, tok):
    from rtstream.format import MODEL_MARKERS

    markers = set(tok.convert_tokens_to_ids(list(MODEL_MARKERS)))
    receipts = {(r["kind"], r["id"]): r for r in rows(export / "selection_ids.jsonl")}
    parent_edits, sample = {}, []
    counts = defaultdict(lambda: dict(examples=0, boxes_before=0, boxes_after=0, affected_before=0, affected_after=0))
    branches_changed = 0

    def streams():
        for ex in rows(export / KINDS["streaming"]):
            sid, ids = ex["id"], ex["input_ids"]
            r = receipts["streaming", sid]
            before = thought_text(ids, r, len(ids), tok, markers)
            stat = counts[ex["task"]]
            stat["examples"] += 1
            nb = before.count(r"\boxed")
            if not nb:
                yield ex
                continue
            edits = thinking_edits(ex, r, tok, markers)
            if edits:
                ex, r = apply_stream_edits(ex, r, edits)
                receipts["streaming", sid] = r
                parent_edits[sid] = edits
            new_ids = ex["input_ids"]
            after = thought_text(new_ids, r, len(new_ids), tok, markers)
            na = after.count(r"\boxed")
            stat["boxes_before"] += nb
            stat["affected_before"] += 1
            stat["boxes_after"] += na
            stat["affected_after"] += bool(na)
            if len(sample) < 20 and edits:
                sample.append(dict(id=sid, task=ex["task"], before=before, after=after))
            yield ex

    def branches():
        nonlocal branches_changed
        for ex in rows(export / KINDS["branch"]):
            key = "branch", ex["id"]
            original = ex
            ex, receipts[key] = apply_branch_edits(ex, receipts[key],
                                                   parent_edits.get(ex["id"].removesuffix("#branch"), ()))
            if ex is not original:
                branches_changed += 1
            yield ex

    out.mkdir(parents=True)
    write_rows(out / KINDS["streaming"], streams())
    write_rows(out / KINDS["branch"], branches())
    with (export / KINDS["chat"]).open("rb") as original, (out / KINDS["chat"]).open("xb") as copied:
        shutil.copyfileobj(original, copied)
    with (out / "train.jsonl").open("xb") as combined:
        for name in KINDS.values():
            with (out / name).open("rb") as part:
                shutil.copyfileobj(part, combined)
    write_rows(out / "selection_ids.jsonl", receipts.values())
    write_rows(out / "sample.jsonl", sample)
    totals = {key: sum(c[key] for c in counts.values()) for key in next(iter(counts.values()), {})}
    report = dict(source=str(export), streaming=totals, by_task=dict(counts), branches_changed=branches_changed,
                  sample_items=len(sample))
    write_json(out / "summary.json", report)
    return report


def main():
    storage = Path(rtpaths.root())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=storage / EXPORT)
    parser.add_argument("--out", type=Path, default=storage / "runs/p3v3/regen/think_strip")
    args = parser.parse_args()
    from rtstream.stub_check import load_tokenizer

    print(run(args.export, args.out, load_tokenizer(storage)), flush=True)


if __name__ == "__main__":
    main()
