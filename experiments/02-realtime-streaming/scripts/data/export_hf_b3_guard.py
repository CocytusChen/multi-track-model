#!/usr/bin/env python3
"""Build a local experiment 02 B3 guard-input add-on from the reported run."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from analysis.exp02.build3_build import B35_DATA_SHA
from smodel import joint_head_b3 as b3

from assemble_mix_exp02 import compact, digest, gzip_writer, read_json, read_jsonl, row_identity
from check_scrub_exp02 import scan_upload
from exp02_release_assets import Receipts
from export_hf_exp02 import ConversationIds, SOURCES, TRAIN_SCHEMA, Upload, drop_ids
from pii_scan_exp02 import (
    NER_MODEL, REGEX_PATTERNS, named_entity_pass, regex_matches, row_fields, scan_to_review,
    write_private_json,
)


HELDOUT = "b35/data.json"
PROGRESS = Path(b3.PROGRESS_REFERENCE)
CONTROL = Path(b3.TRAIN_ROOT) / b3.arm(b3.VARIANT) / "control/train_log.jsonl"
CALIBRATION = CONTROL.parent.parent / "calib.json"
CANDIDATE = CONTROL.parent.parent / "candidate/run_info.json"
SELECTION = "b30/export_bt4/arm_S/selection_ids.jsonl"
TOKENIZER_SHA = "ad98db3a9326cd2ba7a987b87810656b2ffe2423cd302e3a0c090191c72d2691"
CONTROL_LOG_SHA = "618149f6855b4bb300a24b7079bf7fe9b7fcb235ddad84bc1db8e0874b08d495"
PINNED = {
    Path(b3.GUARD): b3.GUARD_SHA256,
    Path(HELDOUT): B35_DATA_SHA,
    PROGRESS: b3.PROGRESS_REFERENCE_SHA256,
    CONTROL: CONTROL_LOG_SHA,
}
RECEIPTS = {
    PROGRESS.with_name("run_info.json"): "60e0777c39062cf2f0573eb86fafec80f26d912522e9b067acddfe6ee56a8c42",
    PROGRESS.with_name("DONE_PARTIAL.json"): "e30dcd167582bea6b4c8eea5dcb999e12a47931cd24d702f54fa56216ec4fc35",
    CONTROL.with_name("run_info.json"): "a8edd1804126c4208c50aa635ea894a3f217910bf2c242495e6ec27877f984d2",
    CONTROL.with_name("DONE_PARTIAL.json"): "89b790ed618d203ee4177ecf233761fb6b017ccf01e781f3e53845359b94ee80",
    CALIBRATION: "e3bf363cc7adfebcac6d87896e9f6c3f5758c3e2ab1d279d347a178a43d940d8",
}
IDENTITY_KEYS = (
    "arm", "native", "tap", "init_sha256", "data_sha256", "positions", "positions_sha256",
    "variant", "teacher_order_sha256", "guard_sha256", "mix", "init", "query",
)
SOURCE_ALIASES = {
    "gsm8k_train": "gsm8k", "general": "dolly", "aqua": "aqua_rat", "math_train": "math",
    "dolly": "dolly", "numina": "numina", "oasst2": "oasst2", "wildchat": "wildchat",
}


class ReleaseConversationIds(ConversationIds):
    def __init__(self, path):
        super().__init__(True, {}, "")
        self.mapping = read_json(path)

    def register(self, old):
        if old.lower() not in self.mapping:
            raise ValueError("WildChat conversation hash missing from the release map")
        return self.mapping[old.lower()]


def check_sha(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def guard_sources(selection, rows):
    wanted = {row["id"]: row["item"] for row in rows}
    sources = {}
    for entry in read_jsonl(selection):
        row_id = entry["id"]
        if row_id in wanted:
            prefixes = {alias.removeprefix("ev/").split("/")[0] for alias in entry["source_ids"]}
            datasets = {SOURCE_ALIASES[prefix] for prefix in prefixes & SOURCE_ALIASES.keys()}
            if len(datasets) != 1 or entry["provenance"]["spec_id"] != wanted[row_id] or row_id in sources:
                raise ValueError("Invalid source attribution for a CE guard row")
            sources[row_id] = datasets.pop()
    if wanted.keys() != sources.keys():
        raise ValueError("Missing source attribution for CE guard rows")
    return sources


def select_guard_rows(rows, sources, removed):
    kept, dropped, matched = [], set(), set()
    for row in rows:
        selectors = removed.intersection((row["id"], f"row:{row_identity(row)}"))
        if selectors:
            if sources[row["id"]] != "wildchat":
                raise ValueError("Drop list includes an ID outside the WildChat subset")
            matched.update(selectors)
            dropped.add(row["id"])
        else:
            kept.append(row)
    if removed != matched:
        raise ValueError(f"Drop list contains {len(removed - matched)} unknown IDs")
    return kept, dropped


def write_timing(upload, timing, heldout, rows, dropped, ids, receipts):
    for relative, pin in PINNED.items():
        target = Path("timing") / relative
        source = timing / relative
        if relative == Path(b3.GUARD):
            values = rows
        elif relative == Path(HELDOUT):
            values = heldout
        else:
            values = list(read_jsonl(source))
        if ids.rewrite(values) != values:
            raise ValueError(f"Raw WildChat conversation hash in pinned file {relative}")
        if dropped and relative == Path(b3.GUARD):
            path = upload.root / target
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream, gzip_writer(stream) as compressed:
                for row in rows:
                    compressed.write((compact(row) + "\n").encode("utf-8"))
            if list(read_jsonl(path)) != rows or digest(path) == pin:
                raise ValueError("Reduced guard failed the row or SHA-256 check")
        elif dropped and relative == Path(HELDOUT):
            guard_items = {row["item"] for row in rows}
            upload.json(target, {**heldout, "guard_rows": len(rows),
                                 "guard_items": [item for item in heldout["guard_items"] if item in guard_items]})
        else:
            upload.copy(source, target)
            check_sha(upload.root / target, pin)
    for relative in RECEIPTS:
        target = Path("timing") / relative
        upload.json(target, receipts.clean(read_json(timing / relative), target))


def verify_references(timing, candidate):
    from smodel.train_joint_head import calibrated_lambda

    identity = {key: candidate[key] for key in IDENTITY_KEYS}
    if (candidate["guard_mode"] != "control" or candidate["guard_reference_sha256"] != CONTROL_LOG_SHA
            or candidate["total_steps"] != 368 or candidate["guard_interval"] != b3.GUARD_INTERVAL):
        raise ValueError("Unexpected reported B3 candidate identity")
    b3.verify_progress_reference(timing)
    b3.verify_control(timing / CONTROL, identity, candidate["total_steps"], candidate["guard_interval"])
    if calibrated_lambda(timing / CALIBRATION, identity, None, None) != candidate["lambda_value"]:
        raise ValueError("Calibration differs from the reported B3 candidate")


def scan_guard(rows, sources, tokenizer, run_dir):
    wildchat = [row for row in rows if sources[row["id"]] == "wildchat"]
    pii = run_dir / "pii"
    fields = (field for row in wildchat for field in row_fields(row, tokenizer))
    result = scan_to_review(fields, named_entity_pass(), pii, tiered=True)
    regex = {}
    for row in rows:
        subset = sources[row["id"]]
        if subset != "wildchat":
            counts = regex.setdefault(subset, Counter(dict.fromkeys(REGEX_PATTERNS, 0)))
            for _, _, _, text in row_fields(row, tokenizer):
                counts.update(name for name, _, _ in regex_matches(text))
    result.update(rows_scanned=len(wildchat), ner_model=NER_MODEL,
                  ner_inference="CPU with dynamic int8 linear layers", other_sources_regex=regex)
    write_private_json(pii / "pii_counts.json", result)
    return result


def write_guard_view(upload, rows, sources, tokenizer, ids):
    records = defaultdict(list)
    texts = tokenizer.decode_batch([row["input_ids"] for row in rows], skip_special_tokens=False)
    for original, decoded in zip(rows, texts, strict=True):
        subset = sources[original["id"]]
        source, license_id = SOURCES[subset]
        row = ids.rewrite(original)
        records[subset].append(dict(id=row["id"], item=row["item"], block=row["kind"], kind=row["kind"],
                                    source=source, license=license_id, copies=1, text_view=ids.rewrite(decoded),
                                    row_json=compact(row)))
    for subset, entries in sorted(records.items()):
        upload.parquet(subset, "guard_rows", "guard", entries, TRAIN_SCHEMA)
    return sorted(records)


def copy_licenses(upload, main_export, subsets):
    # Reuse the published, source-specific notices and licence texts from the main upload.
    overview = (main_export / "LICENSE.md").read_text(encoding="utf-8").splitlines()
    source_rows = [line for line in overview if any(line.startswith(f"| [{subset}](") for subset in subsets)]
    if len(source_rows) != len(subsets):
        raise ValueError("Incomplete source licences in the main upload")
    for subset in subsets:
        for name in ("LICENSE", "ATTRIBUTION.md"):
            relative = Path("subsets") / subset / name
            upload.copy(main_export / relative, relative)
    upload.text("LICENSE.md", "\n".join([*overview[:overview.index("| --- | --- |") + 1], *source_rows]) + "\n")


def export(args):
    timing = args.storage / "runs/timing"
    if args.output.exists() or args.run_dir.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Use a new upload folder with a separate private run directory")
    for relative, pin in (PINNED | RECEIPTS | {
        CANDIDATE: "f1ea1710e06ff58522a09b7104fed80e7e2b3db83a4856f68b99d0c6ad9faea4",
        SELECTION: "423b9fdd187e0d15704d8ab9b17ce529f5baa0e5503698f76088f86472b91994",
    }).items():
        check_sha(timing / relative, pin)
    check_sha(args.tokenizer, TOKENIZER_SHA)
    card = (args.inputs / "hf_addon_card.md").read_text(encoding="utf-8")
    ids = ReleaseConversationIds(args.wildchat_id_map)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    heldout = read_json(timing / HELDOUT)
    guard, _ = b3.load_guard(timing)
    if len(set(heldout["heldout_items"])) != 1086 or len(set(heldout["guard_items"])) != 256:
        raise ValueError("Unexpected CE guard holdout inventory")
    sources = guard_sources(timing / SELECTION, guard)
    rows, dropped = select_guard_rows(guard, sources, drop_ids(args.drop_ids))
    args.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pii = scan_guard(guard, sources, tokenizer, args.run_dir)
    with TemporaryDirectory(dir=args.output.parent, prefix=".b3-guard-") as staged:
        upload = Upload(Path(staged))
        receipts = Receipts(args.storage, timing / "build3", ids.rewrite)
        for relative in PINNED.keys() | RECEIPTS.keys():
            receipts.register(timing / relative, Path("timing") / relative)
        write_timing(upload, timing, heldout, rows, dropped, ids, receipts)
        for relative, count in ((b3.GUARD, len(rows)), (HELDOUT, len(heldout["heldout_items"]))):
            upload.metadata[f"timing/{relative}"] = (None, None, count)
        upload.json("removed_ids.json", sorted(ids.rewrite(list(dropped))), len(dropped))
        subsets = write_guard_view(upload, rows, sources, tokenizer, ids)
        copy_licenses(upload, args.main_export, subsets)
        upload.text("README.md", ids.rewrite(card))
        upload.inventory()
        verify_references(upload.root / "timing", read_json(timing / CANDIDATE))
        scans = {
            label: scan_upload(upload.root, args.scrub_local, allow, old_wildchat_ids=ids.mapping,
                               personal_file_counts=True)
            for label, allow in (("raw", None), ("reviewed", args.reviewed_scrub))
        }
        write_private_json(args.run_dir / "scrub.json", scans)
        if {"personal", "WildChat conversation hash"} & scans["raw"]["counts"].keys():
            raise ValueError("Personal scrub match or raw WildChat conversation hash in the staged add-on")
        summary = dict(guard_rows=len(rows), drops=len(guard) - len(rows),
                       source_counts=Counter(sources[row["id"]] for row in rows),
                       timing_sha256={str(relative): digest(upload.root / "timing" / relative)
                                      for relative in sorted(PINNED.keys() | RECEIPTS.keys())},
                       rewritten_fields={file: sorted(field for target, field in receipts.locations if target == file)
                                         for file in sorted({target for target, _ in receipts.locations})},
                       pii=pii, scrub=scans)
        write_private_json(args.run_dir / "export.json", summary)
        upload.root.chmod(0o755)
        upload.root.rename(args.output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("storage", "output", "run-dir", "inputs", "tokenizer", "main-export",
                 "wildchat-id-map", "scrub-local", "reviewed-scrub"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--drop-ids", type=Path, help="WildChat row IDs or row:<content key> selectors")
    result = export(parser.parse_args())
    print(compact(result))
    raise SystemExit(bool(result["scrub"]["reviewed"]["hits"]))


if __name__ == "__main__":
    main()
