"""Run the arm S gates plus turn-state alignment and the real SFT loader on CPU."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from analysis.exp02 import mix_export as mix, p3v3_mix_gate as gate
from analysis.exp02.p3v3_mix_export import manual_exclusions
from analysis.exp02.turnstate_corrupt import COPY
from analysis.exp02.turnstate_export import MAX_LEN
from analysis.exp02.turnstate_stats import R_ID, SLEEPS, T_ID, END_ID
from rtstream.format import EMBED_ROWS, TS_IDS, TS_TYPES, Ids


def original_example(row):
    """Project a turn-state row back to the original P2 example, including the branch splice."""
    ids = row["input_ids"]
    original = {k: v for k, v in row.items()
                if k not in ("token_weights", "ts_types", "clock_at", "main_last", "label_ids")}
    original.update(input_ids=[t for t in ids if t not in TS_IDS],
                    model=[m for t, m in zip(ids, row["model"], strict=True) if t not in TS_IDS])
    if "branch" in row:
        o = row["branch"]["o"]
        original["branch"] = dict(row["branch"], o=sum(t not in TS_IDS for t in ids[:o]))
    return original


def check_rows(out, source):
    src = {(r["kind"], r["id"]): r for r in mix.rows(source / "selection_ids.jsonl")}
    dest = {(r["kind"], r["id"]): r for r in mix.rows(out / "selection_ids.jsonl")}
    if src.keys() != dest.keys():
        raise ValueError("the new export changed receipt membership")
    counts, over_limit = Counter(), []
    for kind, file in mix.KINDS.items():
        for before, row in zip(mix.rows(source / file), mix.rows(out / file), strict=True):
            sid, ids, mask = row["id"], row["input_ids"], row["model"]
            key = kind, sid
            if original_example(row) != before:
                raise ValueError(f"{sid}: original P2 tokens, masks or metadata changed")
            receipt = dest[key].copy()
            if "branch" in receipt:
                receipt["branch"] = before["branch"]
            for field in ("model", "think", "reply"):
                if field in receipt:
                    values = mix.expand_mask(receipt[field], len(ids))
                    if field != "model" and any(v and t in TS_IDS for v, t in zip(values, ids, strict=True)):
                        raise ValueError(f"{sid}: a judgement appears in the {field} receipt")
                    receipt[field] = [list(span) for span in mix.compact_mask(
                        [v for t, v in zip(ids, values, strict=True) if t not in TS_IDS])]
            if receipt != src[key]:
                raise ValueError(f"{sid}: original receipt fields changed")
            if max(ids) >= EMBED_ROWS or min(ids) < 0:
                raise ValueError(f"{sid}: out-of-range token")
            if len(ids) > MAX_LEN:
                over_limit.append(dict(id=sid, kind=kind, before=len(before["input_ids"]), after=len(ids)))
            if kind == "chat":
                if row != before:
                    raise ValueError(f"{sid}: changed chat")
                counts[kind] += 1
                continue
            weights, tags, clocks = (row[k] for k in ("token_weights", "ts_types", "clock_at"))
            in_reply, prev, last_clock = False, None, 0
            branch = row.get("branch")
            prefix_mask = branch["o"] if branch else 0
            for i, (token, target, weight, tag, clock) in enumerate(zip(ids, mask, weights, tags, clocks, strict=True)):
                if type(clock) is not int or clock < last_clock:
                    raise ValueError(f"{sid}: invalid clock {clock} at {i} after {last_clock}")
                last_clock = clock
                if token in TS_IDS:
                    if in_reply or not 1 <= tag <= len(TS_TYPES) or weight not in (0.2, 1):
                        raise ValueError(f"{sid}: invalid judgement at {i}")
                    teacher = row["label_ids"][i] if "label_ids" in row and target else token
                    if teacher == TS_IDS[1] and weight != 1:
                        raise ValueError(f"{sid}: post-end weight at {i}")
                    if i < row["prompt_len"] or i + 1 == len(ids) or ids[i + 1] not in {R_ID, T_ID, *SLEEPS}:
                        raise ValueError(f"{sid}: judgement at a non-boundary {i}")
                    if clock != clocks[i + 1]:
                        raise ValueError(f"{sid}: judgement at {i} needs its action's clock")
                    if target != int(i >= prefix_mask):
                        raise ValueError(f"{sid}: wrong judgement target mask at {i}")
                    counts["judgements"] += 1
                elif weight != 1 or tag != 0:
                    raise ValueError(f"{sid}: non-judgement with changed weight or tag at {i}")
                if token == R_ID and not in_reply and prev not in TS_IDS:
                    raise ValueError(f"{sid}: opening without a judgement at {i}")
                if token == R_ID:
                    in_reply = True
                elif token in {T_ID, END_ID, *SLEEPS}:
                    in_reply = False
                prev = token
            counts[kind] += 1
    return dict(counts), over_limit


def check_corruption(out, manifest):
    source = Path(manifest["source"])
    if mix.sha256(source / "manifest.json") != manifest["source_manifest_sha256"]:
        raise ValueError("the Option Z source manifest changed")
    for name in COPY:
        if mix.sha256(source / name) != mix.sha256(out / name):
            raise ValueError(f"{name} changed during corruption")
    counts = Counter(rows_corrupted=0, corrupted_judgements=0, masked_action_tokens=0)
    if manifest["row_rate"] == 0:
        for name in (*mix.KINDS.values(), "train.jsonl"):
            if mix.sha256(source / name) != mix.sha256(out / name):
                raise ValueError(f"{name} differs from Option Z at zero corruption")
        return dict(counts)
    for kind, name in mix.KINDS.items():
        for before, row in zip(mix.rows(source / name), mix.rows(out / name), strict=True):
            if before == row:
                continue
            ids, targets = row["input_ids"], row.get("label_ids")
            correct = before["input_ids"]
            restored = dict(row, input_ids=correct)
            restored.pop("label_ids", None)
            if (kind == "chat" or targets is None or len(ids) != len(correct) or len(targets) != len(correct)
                    or restored != before):
                raise ValueError(f"{before['id']}: corruption changed row structure")
            masking = False
            flips = masked = 0
            for tid, original, label, model, tag in zip(ids, correct, targets, before["model"], before["ts_types"],
                                                       strict=True):
                if tag:
                    masking = tid != original
                    if masking and (not model or tid not in TS_IDS):
                        raise ValueError(f"{before['id']}: invalid judgement flip")
                    flips += masking
                elif tid != original:
                    raise ValueError(f"{before['id']}: non-judgement token changed")
                if label != (original if model and (tag or not masking) else -100):
                    raise ValueError(f"{before['id']}: wrong target or action mask")
                masked += bool(model and not tag and masking)
            if not flips or masking:
                raise ValueError(f"{before['id']}: invalid corruption span")
            counts.update(rows_corrupted=1, corrupted_judgements=flips, masked_action_tokens=masked)
    stats = json.loads((out / "corruption_stats.json").read_text())["overall"]
    if dict(counts) != {key: stats[key] for key in counts}:
        raise ValueError("reported corruption counts differ from the export")
    return dict(counts)


def run(out, report_path, storage):
    import torch

    from smodel.masks import single_collate
    from smodel.train import P2Dataset, check_dataset

    torch.set_num_threads(2)
    manifest = json.loads((out / "manifest.json").read_text())
    corruption = None
    if "turnstate_corruption" in manifest:
        corruption = check_corruption(out, manifest["turnstate_corruption"])
        print(f"Corruption alignment verified for {corruption}", flush=True)
    if manifest["turnstate"]["judgement_clock_steps"] != 0 or (out / "clock_conflicts.jsonl").stat().st_size:
        raise ValueError("the export must have zero-time judgements and no clock conflicts")
    source = Path(manifest["turnstate"]["source"])
    if mix.sha256(source / "manifest.json") != manifest["turnstate"]["source_manifest_sha256"]:
        raise ValueError("source manifest changed")
    base = Path(manifest["tokenizer"]["path"])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if Ids.of(tok).judgements != TS_IDS:
        raise ValueError("turn-state tokenizer mismatch")
    alignment, over = check_rows(out, source)
    print(f"Projection and receipts verified for {alignment}", flush=True)

    frozen = Path(manifest["frozen_export"])
    base_manifest = json.loads((frozen / "manifest.json").read_text())
    frozen_receipts = {(r["kind"], r["id"]): r for r in mix.rows(frozen / "selection_ids.jsonl")}
    manual, _ = manual_exclusions(base_manifest)
    selected = alignment["streaming"] + alignment["branch"] + alignment["chat"]
    with (out / "selection_ids.jsonl").open() as receipts:
        members = {(r["kind"], r["id"]) for r in map(json.loads, receipts)}
    index, _ = gate.build_eval_index(storage)
    gates = gate.audit(out, frozen_receipts, manifest, tok, index, MAX_LEN, dropped=frozen_receipts.keys() - members,
                       manual=manual, approved_pairs=gate.load_response_approvals())
    print(f"Export gates {gates['failures']}", flush=True)

    dataset = P2Dataset(out / "train.jsonl", MAX_LEN)
    check_dataset(len(dataset), dataset.dropped, MAX_LEN)
    if len(dataset) + dataset.dropped != selected or dataset.dropped != len(over):
        raise ValueError("SFT loader membership differs from the transformed export")
    batch = [dataset[0], dataset[-1]]
    padded = single_collate(batch, tok.pad_token_id)
    for i, sample in enumerate(batch):
        for k in ("labels", "token_weights", "ts_types"):
            if k in sample and padded[k][i, :len(sample[k])].tolist() != sample[k]:
                actual = padded[k][i, :len(sample[k])]
                if not torch.equal(actual, torch.tensor(sample[k], dtype=actual.dtype)):
                    raise ValueError(f"collator changed {k}")
    model_config = json.loads((base / "config.json").read_text())
    if not model_config["tie_word_embeddings"] or model_config["vocab_size"] != EMBED_ROWS:
        raise ValueError("base vocabulary or ties changed")
    result = dict(ok=gates["ok"], alignment=alignment, gates=gates,
                  loader=dict(examples=len(dataset), dropped=dataset.dropped, dropped_rows=over,
                              max_length=max(dataset.lengths), max_len=MAX_LEN, tokenizer=str(base)))
    if corruption is not None:
        result["corruption"] = corruption
    mix.write_json(report_path, result)
    print(f"SFT loader {result['loader']}", flush=True)
    return result


def main():
    storage = Path(rtpaths.root())
    task = storage / "runs/turnstate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=task / "export/arm_S_ts_z")
    parser.add_argument("--report", type=Path, default=task / "gates_z.json")
    args = parser.parse_args()
    if not run(args.out, args.report, storage)["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
