#!/usr/bin/env python3
"""Build a local Hugging Face upload folder for experiment 02."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from assemble_mix_exp02 import (
    COPY_FIELDS, MANIFESTS, PIN, TOKEN_RECEIPT, assemble, compact, digest, gzip_writer, read_json,
    read_jsonl, row_identity, update_token_digest, write_batch,
)
from check_scrub_exp02 import HEX_ID, WILDCHAT_HASH, scan_upload
from exp02_release_assets import Assets, Receipts, write_card


SOURCES = {
    "gsm8k": ("openai/gsm8k", "mit"),
    "dolly": ("databricks/databricks-dolly-15k", "cc-by-sa-3.0"),
    "wildchat": ("allenai/WildChat-1M", "odc-by-1.0"),
    "oasst2": ("OpenAssistant/oasst2", "apache-2.0"),
    "aqua_rat": ("google-deepmind/AQuA", "apache-2.0"),
    "math": ("EleutherAI/hendrycks_math", "mit"),
    "numina": ("AI-MO/NuminaMath-1.5", "apache-2.0"),
}
# Per-source row counts including copies, followed by rows after deduplication.
TRAIN_COUNTS = {
    "gsm8k": (10409, 8803), "dolly": (7538, 6293), "wildchat": (2290, 2074),
    "oasst2": (1351, 1175), "aqua_rat": (1412, 1261), "math": (399, 378),
    "numina": (128, 116),
}
TRAIN_SCHEMA = pa.schema([
    ("id", pa.string()), ("item", pa.string()), ("block", pa.string()), ("kind", pa.string()),
    ("source", pa.string()), ("license", pa.string()), ("copies", pa.int32()),
    ("text_view", pa.string()), ("row_json", pa.string()),
])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Upload:
    def __init__(self, root):
        self.root = root
        self.configs = {}
        self.metadata = {}

    def json(self, relative, value, rows=None):
        write_json(self.root / relative, value)
        self.metadata[str(relative)] = (None, None, rows)

    def jsonl(self, relative, entries):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with path.open("w", encoding="utf-8") as stream:
            for count, value in enumerate(entries, 1):
                stream.write(compact(value) + "\n")
        self.metadata[str(relative)] = (None, None, count)

    def text(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")

    def copy(self, source, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)

    def parquet(self, subset, category, split, rows, schema):
        config = f"{subset}_{category}"
        directory = Path("subsets") / subset / category
        starts = [0]
        size = 0
        for index, row in enumerate(rows):
            item_size = sum(len(v.encode("utf-8")) for v in row.values() if isinstance(v, str))
            if index > starts[-1] and size + item_size > 32_000_000:
                starts.append(index)
                size = 0
            size += item_size
        starts.append(len(rows))
        paths = []
        for shard, (start, end) in enumerate(zip(starts, starts[1:])):
            relative = directory / f"{split}-{shard:05d}-of-{len(starts) - 1:05d}.parquet"
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows[start:end], schema=schema), path,
                           compression="zstd", row_group_size=1024)
            if path.stat().st_size >= 50_000_000 or pq.read_schema(path) != schema:
                raise ValueError(f"Shard size or schema check failed for {relative}")
            paths.append(relative.as_posix())
            self.metadata[relative.as_posix()] = (config, split, end - start)
        self.configs.setdefault(config, {})[split] = [len(rows), paths]

    def inventory(self):
        self.json(MANIFESTS / "configs.json", self.configs)
        files = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                relative = path.relative_to(self.root).as_posix()
                config, split, rows = self.metadata.get(relative, (None, None, None))
                files.append(dict(file=relative, config=config, split=split, rows=rows, sha256=digest(path)))
        self.jsonl(MANIFESTS / "files.jsonl", files)
        files.append(dict(file="manifests/files.jsonl", sha256=digest(self.root / MANIFESTS / "files.jsonl")))
        self.text(MANIFESTS / "SHA256SUMS",
                  "".join(f"{row['sha256']}  {row['file']}\n" for row in sorted(files, key=lambda x: x["file"])))


def dataset_of(spec):
    base = spec.get("base_pool")
    if base:
        return {"math_l13": "math", "math_l45": "math", "numina_olympiads": "numina"}.get(base, base)
    prefix = spec["src"].removeprefix("ev/").split("/")[0]
    return {"gsm8k_train": "gsm8k", "general": "dolly", "dolly": "dolly"}[prefix]


def load_sources(timing):
    identities = {}

    def add(item, subset, conversation=None):
        value = (subset, conversation)
        if subset not in SOURCES or identities.setdefault(item, value) != value:
            raise ValueError("Conflicting or unknown input source")

    scratch = timing / "checkin_p2/build/scratch"
    for (kind, item), trace in read_jsonl(scratch / "sources.jsonl.gz"):
        spec = trace["spec"]
        if kind == "chat":
            _, source, _ = item.split("/", 2)
            subset = {"gsm8k_train": "gsm8k", "dolly": "dolly", "wildchat": "wildchat"}[source]
        else:
            subset = dataset_of(spec)
        match = WILDCHAT_HASH.search(spec.get("src", item))
        conversation = match.group().lower() if match and subset == "wildchat" else None
        add(item, subset, conversation)
        add(spec["id"], subset, conversation)
    for trace, row, _ in read_jsonl(scratch / "wait.jsonl.gz"):
        add(row["item"], dataset_of(trace["spec"]))
    for row in read_jsonl(timing / "collision/fix/export/train.jsonl"):
        add(row["id"], dataset_of(row["provenance"]))
    return identities


def row_source(identities, row):
    item = row["item"]
    kind = row["kind"]
    if item.startswith("b3cp/"):
        return "partner", identities.get(item.split("/", 1)[1].rsplit("/", 1)[0])
    if item.startswith("b3rp/"):
        return "resume", identities.get(item.split("/", 1)[1].rsplit("/", 1)[0])
    block = "bank" if item.startswith("fix/") and kind != "stop_cont" else kind
    return block, identities.get(item)


def drop_ids(path):
    if path is None:
        return set()
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        values = json.loads(text)
        if isinstance(values, dict):
            values = values["removed_ids"]
    else:
        values = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Drop list must contain IDs as strings")
    return set(values)


class ConversationIds:
    def __init__(self, enabled, identities, holdout):
        self.enabled = enabled
        self.mapping = {}
        if enabled:
            # Provenance order stays fixed when a drop list changes. Never sort or hash the old IDs.
            for _, value in identities.values():
                if value is not None:
                    self.register(value)
            self.discover(holdout)

    def register(self, old):
        return self.mapping.setdefault(old.lower(), f"wc-{len(self.mapping) + 1:06d}")

    def discover(self, value):
        for match in WILDCHAT_HASH.finditer(value):
            self.register(match.group())

    def rewrite(self, value):
        if not self.enabled:
            return value
        if isinstance(value, str):
            self.discover(value)
            return HEX_ID.sub(lambda match: self.mapping.get(match.group().lower(), match.group()), value)
        if isinstance(value, list):
            return [self.rewrite(item) for item in value]
        if isinstance(value, dict):
            return {self.rewrite(key): self.rewrite(item) for key, item in value.items()}
        return value


def export_training(upload, mix, identities, decode_batch, *, pin, removed, conversation_ids,
                    report_inputs, counts_expected=None, drop_review_supplied=False):
    """Write all training configs and independently compute the digest of the exported mix."""
    result = defaultdict(dict)
    original, distinct, duplicates = Counter(), defaultdict(dict), Counter()
    unmapped = Counter()
    dropped, matched_drop_ids = set(), set()
    dropped_rows = omitted_batches = rows = batches = 0
    order = upload.root / MANIFESTS / "b3_final.order.jsonl"
    order.parent.mkdir(parents=True, exist_ok=True)
    transformed = bool(removed or conversation_ids.enabled)
    original_token_hasher = hashlib.sha256()
    with ExitStack() as stack:
        manifest = stack.enter_context(order.open("w", encoding="utf-8"))
        if transformed:
            candidate = report_inputs / "mix-for-export.jsonl.gz"
            compressed = stack.enter_context(gzip_writer(stack.enter_context(candidate.open("wb"))))
        stream = stack.enter_context(gzip.open(mix, "rt", encoding="utf-8"))
        for line in stream:
            batch = json.loads(line)
            if compact(batch) + "\n" != line or not batch:
                raise ValueError("Unexpected original mix JSON serialization or empty batch")
            serialized = []
            for row in batch:
                block, source = row_source(identities, row)
                if source is None:
                    unmapped[block] += 1
                    continue
                subset, _ = source
                original[subset] += 1
                raw = compact(row)
                original_key = row_identity(row)
                stats = distinct[subset]
                if original_key in stats:
                    same = stats[original_key] == raw_sha(raw)
                    duplicates[row["kind"], same] += 1
                else:
                    stats[original_key] = raw_sha(raw)
                selectors = removed.intersection((row["id"], f"row:{original_key}")) if removed else ()
                if selectors:
                    if subset != "wildchat":
                        raise ValueError("Drop list includes an ID outside the WildChat subset")
                    matched_drop_ids.update(selectors)
                    dropped.add(row["id"])
                    dropped_rows += 1
                    continue

                update_token_digest(original_token_hasher, row)
                row = conversation_ids.rewrite(row)
                raw = compact(row)
                key = row_identity(row)
                source_name, license_id = SOURCES[subset]
                record = result[subset].setdefault(
                    key, dict(id=row["id"], item=row["item"], block=block, kind=row["kind"],
                              source=source_name, license=license_id, copies=0, row_json=raw))
                record["copies"] += 1
                entry = dict(batch=batches, slot=len(serialized), id=row["id"], kind=row["kind"],
                             config=f"{subset}_train_rows", row=key)
                if record["row_json"] != raw:
                    entry["metadata"] = [[i, k, v] for i, (k, v) in enumerate(row.items()) if k in COPY_FIELDS]
                manifest.write(compact(entry) + "\n")
                serialized.append(raw)
            if serialized:
                if transformed:
                    write_batch(compressed, serialized)
                rows += len(serialized)
                batches += 1
            else:
                omitted_batches += 1

    if unmapped:
        raise ValueError(f"Unmapped training rows by block {dict(unmapped)}")
    if removed != matched_drop_ids:
        raise ValueError(f"Drop list contains {len(removed - matched_drop_ids)} unknown IDs")
    if counts_expected is not None:
        actual = {subset: (count, len(distinct[subset])) for subset, count in original.items()}
        if actual != counts_expected or sum(original.values()) != 23527 or batches + omitted_batches != 2941:
            raise ValueError(f"Training counts disagree with the release inventory {actual}")
        identical = sum(count for (_, same), count in duplicates.items() if same)
        if identical != 1594 or duplicates["rollout", True] != 1594 or sum(duplicates.values()) != 3427:
            raise ValueError("Original copy counts disagree with the release inventory")

    digest_out = digest(candidate) if transformed else pin
    if transformed:
        candidate.unlink()
    upload.metadata[order.relative_to(upload.root).as_posix()] = (None, None, rows)
    # Write the review status before emitting any WildChat shard.
    upload.json("subsets/wildchat/removed_ids.json", sorted(conversation_ids.rewrite(list(dropped))), len(dropped))
    review = "drop-list-supplied" if drop_review_supplied else "pending"
    released = {}
    for subset in sorted(original):
        records = list(result[subset].values())
        for start in range(0, len(records), 128):
            chunk = records[start:start + 128]
            texts = decode_batch([json.loads(r["row_json"])["input_ids"] for r in chunk])
            for record, text in zip(chunk, texts, strict=True):
                record["text_view"] = text
        upload.parquet(subset, "train_rows", "train", records, TRAIN_SCHEMA)
        released[subset] = [len(records), sum(r["copies"] for r in records)]
    tokens = original_token_hasher.hexdigest()
    token_receipt = dict(token_content_sha256=tokens, original_kept_token_content_sha256=tokens)
    upload.json(MANIFESTS / TOKEN_RECEIPT, token_receipt)
    return dict(original_mix_sha256=pin, mix_sha256=digest_out, mix_rows=rows, micro_batches=batches,
                mix_variant=("reduced" if dropped_rows else "full") if not conversation_ids.enabled else (
                    "reduced-reindexed" if dropped_rows else "reindexed"),
                dropped_ids=len(dropped), dropped_rows=dropped_rows, omitted_micro_batches=omitted_batches,
                drop_ids=drop_review_supplied, opaque_wildchat_ids=conversation_ids.enabled,
                wildchat_review=review, training_counts=released, unmapped_rows=0, **token_receipt)


def raw_sha(line):
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def export(args):
    timing = args.storage / "runs/timing"
    build = timing / "build3"
    training = args.build_artifacts / "build_cf"
    mix = training / "mix.jsonl.gz"
    report = read_json(training / "report.json")
    if (digest(mix) != PIN or report["data_sha256"] != PIN
            or (training / "mix.sha256").read_text().split() != [PIN, mix.name]):
        raise ValueError("Original training mix differs from the experiment 02 pin")
    if args.run_dir.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Put private receipts outside the upload folder")
    args.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    # Allow for decoded text and intermediate files before creating the upload.
    if shutil.disk_usage(args.output.parent).free - 6 * mix.stat().st_size < 30 * 1024**3:
        raise ValueError("Export would breach the 30 GiB free-space floor")

    identities = load_sources(timing)
    holdout = build / "reads/final/holdout/holdout"
    conversation_ids = ConversationIds(args.opaque_wildchat_ids, identities,
                                       "\n".join(p.read_text(encoding="utf-8") for p in sorted(holdout.glob("*.json"))
                                               if p.name in ("split.json", "holdout_subsample.json")))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    with TemporaryDirectory(dir=args.output.parent, prefix=".exp02-export-") as staged:
        upload = Upload(Path(staged))
        receipts = Receipts(args.storage, build, conversation_ids.rewrite)
        assets = Assets(upload, receipts, args)
        meta = export_training(upload, mix, identities, lambda ids: tokenizer.decode_batch(ids, skip_special_tokens=False),
                               pin=PIN, removed=drop_ids(args.drop_ids), conversation_ids=conversation_ids,
                               report_inputs=args.run_dir, counts_expected=TRAIN_COUNTS,
                               drop_review_supplied=args.drop_ids is not None)
        meta["with_label_sheets"] = args.with_label_sheets
        meta["tokenizer_sha256"] = digest(args.tokenizer)
        upload.json(MANIFESTS / "export_meta.json", meta)
        upload.text(MANIFESTS / "b3_final.sha256", f"{meta['mix_sha256']}  mix.jsonl.gz\n")
        assets.export_all(report)
        write_card(upload, args.inputs / "hf_dataset_card.md", meta, SOURCES)
        upload.inventory()
        write_json(args.run_dir / "receipt-map.json", receipts.mapping)
        if conversation_ids.enabled:
            write_json(args.run_dir / "wildchat-id-map.json", conversation_ids.mapping)
        with TemporaryDirectory(dir=args.run_dir) as verification:
            checked = assemble(upload.root, Path(verification) / "mix.jsonl.gz")
        scrub = scan_upload(upload.root, args.scrub_local, args.scrub_allow,
                            old_wildchat_ids=conversation_ids.mapping if conversation_ids.enabled else None)
        write_json(args.run_dir / "export-scrub.json", scrub)
        if scrub["hits"]:
            print(compact(scrub))
            raise ValueError("Upload scrub found unresolved matches")
        upload.root.rename(args.output)
    print(compact(dict(mix=checked, scrub=scrub)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storage", type=Path, help="root of the experiment's local data and runs")
    parser.add_argument("output", type=Path, help="new upload folder")
    parser.add_argument("run_dir", type=Path, help="separate directory for private mappings and checks")
    parser.add_argument("--inputs", type=Path, required=True, help="directory with the dataset card and release drafts")
    parser.add_argument("--build-artifacts", type=Path, required=True,
                        help="directory with the pinned training mix and build artifacts")
    parser.add_argument("--scores", type=Path, required=True, help="directory with the final gate scores and labels")
    parser.add_argument("--gate-table", type=Path, help="rebuilt gate table JSON (default: SCORES/table/table.json)")
    parser.add_argument("--tokenizer", type=Path, required=True, help="local marker tokenizer.json")
    parser.add_argument("--apache-license", type=Path, required=True)
    parser.add_argument("--dolly-license", type=Path, required=True, help="local CC BY-SA 3.0 legal code")
    parser.add_argument("--ami-license", type=Path, required=True, help="local CC BY 4.0 legal code")
    parser.add_argument("--scrub-local", type=Path, required=True)
    parser.add_argument("--scrub-allow", type=Path, help="reviewed text exceptions using check_scrub.py TSV conventions")
    parser.add_argument("--drop-ids", type=Path,
                        help="reviewed WildChat row IDs or private row selectors, JSON list or one per line")
    parser.add_argument("--with-label-sheets", action="store_true")
    parser.add_argument("--opaque-wildchat-ids", action="store_true",
                        help="replace WildChat conversation hashes with opaque counters")
    parser.add_argument("--hash-wildchat-ids", action=DeprecatedWildChatFlag, nargs=0, help=argparse.SUPPRESS)
    export(parser.parse_args())


class DeprecatedWildChatFlag(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error("--hash-wildchat-ids is deprecated. Use --opaque-wildchat-ids instead.")


if __name__ == "__main__":
    main()
