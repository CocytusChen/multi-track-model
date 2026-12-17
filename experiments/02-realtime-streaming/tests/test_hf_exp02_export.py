"""Small offline fixtures for the experiment 02 release tools."""

import importlib
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def release_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/data"))
    return [importlib.import_module(name) for name in (
        "assemble_mix_exp02", "export_hf_exp02", "exp02_release_assets", "check_scrub_exp02",
    )]


@pytest.fixture
def training(release_tools, tmp_path):
    codec, exporter, _, _ = release_tools
    same_id = dict(kind="rollout", id="reused-id", item="math-item", input_ids=[1, 2])
    different_content = dict(same_id, input_ids=[9])
    wildchat = dict(kind="chat", id="chat/wildchat/" + "a" * 32,
                    item="chat/wildchat/" + "a" * 32, input_ids=[3, 4], labels=[-100, 4], positions=[1])
    checkin = dict(kind="checkin", id="checkin-id", draw=0, item="math-item", pair="pair0", input_ids=[5])
    second_draw = dict(kind="checkin", id="checkin-id", item="math-item", pair="pair1", input_ids=[5], draw=1)
    batches = [[same_id, wildchat, checkin], [different_content, same_id, second_draw], [wildchat]]
    source = tmp_path / "source.gz"
    with source.open("wb") as stream, codec.gzip_writer(stream) as compressed:
        for batch in batches:
            codec.write_batch(compressed, map(codec.compact, batch))
    identities = {"math-item": ("gsm8k", None), wildchat["item"]: ("wildchat", "a" * 32)}

    def export(*, drop=None, reindex=False):
        root = tmp_path / "upload"
        private = tmp_path / "private"
        private.mkdir()
        upload = exporter.Upload(root)
        args = exporter.ConversationIds(reindex, identities, "")
        meta = exporter.export_training(
            upload, source, identities, lambda ids: ["decoded" for _ in ids], pin=codec.digest(source),
            removed=exporter.drop_ids(drop), conversation_ids=args, report_inputs=private,
            drop_review_supplied=drop is not None,
        )
        upload.json("manifests/export_meta.json", meta)
        upload.text("manifests/b3_final.sha256", f"{meta['mix_sha256']}  mix.jsonl.gz\n")
        upload.inventory()
        target = tmp_path / "assembled.gz"
        codec.assemble(root, target, pin=codec.digest(source))
        return root, target, meta

    return export, source, wildchat, batches


def test_byte_identical_round_trip(training):
    export, source, _, _ = training
    _, assembled, meta = export()
    assert assembled.read_bytes() == source.read_bytes()
    assert meta["training_counts"] == {"gsm8k": [3, 5], "wildchat": [1, 2]}
    assert meta["mix_variant"] == "full"


def test_reduced_mix(training, tmp_path, release_tools):
    codec, _, _, _ = release_tools
    export, source, wildchat, batches = training
    drop = tmp_path / "drop.txt"
    drop.write_text(wildchat["id"] + "\n")
    root, assembled, meta = export(drop=drop)
    assert list(codec.read_jsonl(assembled)) == [
        [row for row in batch if row["id"] != wildchat["id"]] for batch in batches[:2]
    ]
    assert meta["mix_sha256"] != codec.digest(source)
    assert meta["mix_variant"] == "reduced"
    assert (meta["dropped_rows"], meta["omitted_micro_batches"]) == (2, 1)
    assert codec.read_json(root / "subsets/wildchat/removed_ids.json") == [wildchat["id"]]


def test_review_can_drop_only_one_record_with_a_shared_id(tmp_path, release_tools):
    codec, exporter, _, _ = release_tools
    old = "a" * 32
    item = f"chat/wildchat/{old}"
    first = dict(kind="chat", id=item, item=item, input_ids=[1])
    second = first | {"kind": "branch", "input_ids": [2]}
    source = tmp_path / "source.gz"
    with source.open("wb") as stream, codec.gzip_writer(stream) as compressed:
        codec.write_batch(compressed, map(codec.compact, [first, second, first]))
    identities = {item: ("wildchat", old)}
    upload = exporter.Upload(tmp_path / "upload")
    meta = exporter.export_training(
        upload, source, identities, lambda ids: ["decoded" for _ in ids], pin=codec.digest(source),
        removed={f"row:{codec.row_identity(first)}"},
        conversation_ids=exporter.ConversationIds(True, identities, ""), report_inputs=tmp_path,
    )
    assert meta["dropped_rows"] == 2
    assert meta["mix_rows"] == 1
    assert meta["original_kept_token_content_sha256"] == fixture_content_digest([[second]])
    assert codec.read_json(upload.root / "subsets/wildchat/removed_ids.json") == ["chat/wildchat/wc-000001"]


def test_wildchat_reindex(training, release_tools):
    codec, _, _, _ = release_tools
    export, source, _, _ = training
    root, assembled, meta = export(reindex=True)
    parsed = list(codec.read_jsonl(assembled))
    assert parsed[0][1]["id"] == parsed[0][1]["item"] == "chat/wildchat/wc-000001"
    assert parsed[-1][0] == parsed[0][1]
    assert meta["mix_sha256"] != codec.digest(source)
    assert meta["mix_variant"] == "reindexed"
    assert not list(root.rglob("*map.json"))


def fixture_content_digest(batches):
    rows = (row for batch in batches for row in batch)
    content = ({"input_ids": row["input_ids"], **{key: row[key] for key in ("labels", "positions") if key in row}}
               for row in rows)
    return sha256("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in content).encode()).hexdigest()


@pytest.mark.parametrize("drop_rows", [False, True])
def test_original_and_released_token_digests(training, tmp_path, release_tools, drop_rows):
    codec, _, _, _ = release_tools
    export, source, wildchat, batches = training
    drop = None
    if drop_rows:
        drop = tmp_path / "drop.txt"
        drop.write_text(wildchat["id"] + "\n")
        batches = [[row for row in batch if row["id"] != wildchat["id"]] for batch in batches]
    root, assembled, meta = export(drop=drop, reindex=True)
    expected = fixture_content_digest(batches)
    assert fixture_content_digest(codec.read_jsonl(assembled)) == expected
    assert meta["token_content_sha256"] == meta["original_kept_token_content_sha256"] == expected
    receipt = codec.read_json(root / "manifests" / codec.TOKEN_RECEIPT)
    assert receipt["token_content_sha256"] == receipt["original_kept_token_content_sha256"] == expected
    # Even matching declarations must be verified against the assembled rows.
    receipt = dict.fromkeys(receipt, "0" * 64)
    (root / "manifests" / codec.TOKEN_RECEIPT).write_text(codec.compact(receipt))
    (root / "manifests/export_meta.json").write_text(codec.compact(meta | receipt))
    with pytest.raises(ValueError, match="Assembled token-content digest"):
        codec.assemble(root, assembled, pin=codec.digest(source))


def test_opaque_ids_follow_provenance_order_independent_of_hash(release_tools):
    _, exporter, assets, _ = release_tools
    first, second, elsewhere = "f" * 32, "0" * 32, "c" * 32
    identities = {"first": ("wildchat", first), "second": ("wildchat", second)}
    original = exporter.ConversationIds(True, identities, f"wildchat/{elsewhere}")
    swapped = exporter.ConversationIds(True, dict(zip(identities, reversed(list(identities.values())))), "")
    assert original.rewrite(first) == swapped.rewrite(second) == "wc-000001"
    assert original.rewrite(second) == swapped.rewrite(first) == "wc-000002"
    nested = {first.upper(): ["chat/wildchat/" + first, f"ref:{second}/branch", {"id": elsewhere}]}
    expected = {"wc-000001": ["chat/wildchat/wc-000001", "ref:wc-000002/branch", {"id": "wc-000003"}]}
    assert original.rewrite(nested) == expected
    receipts = assets.Receipts(Path.cwd(), Path.cwd(), original.rewrite)
    assert receipts.clean(nested, "labels.json") == expected


def test_deprecated_opaque_alias_errors():
    script = Path(__file__).resolve().parents[1] / "scripts/data/export_hf_exp02.py"
    result = subprocess.run([sys.executable, str(script), "--hash-wildchat-ids"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--hash-wildchat-ids is deprecated. Use --opaque-wildchat-ids instead." in result.stderr


def test_receipt_rewrites_keys_values_and_embedded_paths(tmp_path, release_tools):
    _, _, assets, _ = release_tools
    receipts = assets.Receipts(tmp_path, tmp_path / "runs/timing/build3")
    old = tmp_path / "runs/timing/build3/confirm_pool.json"
    receipts.register(old, "subsets/wordings/pools/confirm_pool.json")
    data = {"inputs": {f"fix/0:{old}": "hash", "b38/N1d/mix.jsonl.gz": "another-hash"},
            "confirm_pool": {"path": str(old)}, "note": f"See {old} for details",
            "model": str(tmp_path / "runs/timing/build3/train/B3/candidate/final")}
    actual = receipts.clean(data, "manifests/b3_final.report.json")
    relative = "subsets/wordings/pools/confirm_pool.json"
    assert actual["inputs"]["fix/0:" + relative] == "hash"
    assert actual["inputs"]["provenance/inputs/input-0001.jsonl.gz"] == "another-hash"
    assert actual["confirm_pool"]["path"] == relative
    assert actual["note"] == f"See {relative} for details"
    assert actual["model"] == "B3_final"
    assert all(not record["source"].startswith("/") for record in receipts.mapping)


def test_export_attributes_each_wording_pool(tmp_path, release_tools, monkeypatch):
    codec, exporter, assets, _ = release_tools
    source = exporter.Upload(tmp_path / "source")
    upload = exporter.Upload(tmp_path / "upload")
    args = SimpleNamespace(storage=source.root, with_label_sheets=False,
                           build_artifacts=source.root / "runs/timing/build3/fix_dev/run3",
                           scores=source.root / "runs/timing/build3/scoresfinal", gate_table=None,
                           apache_license=source.root / "apache", dolly_license=source.root / "dolly",
                           ami_license=source.root / "ami")
    for path, heading in (("apache", "Apache License"), ("dolly", "Attribution-ShareAlike 3.0"),
                          ("ami", "Attribution 4.0"), ("data/p2v2_src/wildchat1m/LICENSE.md", "ODC Attribution License")):
        source.text(path, heading + "\n" + "License text.\n" * 400)
    receipts = assets.Receipts(source.root, source.root / "runs/timing/build3")
    release = assets.Assets(upload, receipts, args)
    holdout_hashes = {}
    for name, filename in (("split", "split.json"), ("subsample", "holdout_subsample.json")):
        path = (release.holdout / filename).relative_to(source.root)
        source.json(path, {})
        holdout_hashes[f"{name}_sha256"] = codec.digest(source.root / path)
    source.json(release.holdout.relative_to(source.root) / "holdout_manifest.json", holdout_hashes)
    source.jsonl((release.run / "eval_suite_r3/diff.jsonl").relative_to(source.root), [])
    read_json = assets.read_json
    monkeypatch.setattr(assets, "read_json", lambda path: read_json(path) if path.is_file() else {})
    monkeypatch.setattr(release, "copy_reindexed", lambda *_: None)
    for method in ("eval_suites", "labels", "reader_artifacts"):
        monkeypatch.setattr(release, method, lambda: None)

    release.export_all({"code": {"snapshot": "snapshot", "git_head": "head"}})

    wordings = upload.root / "subsets/wordings"
    exported = {path.name for path in (wordings / "pools").iterdir()}
    assert exported == {
        "ack_phrases.json", "confirm_pool.json", "heldout_phrases.json", "null_remarks_heldout.json",
        "null_remarks_heldout_receipt.json", "unseen_remarks.json", "wait_cues_eval.json", "wordings_v4.json",
    }
    attribution = (wordings / "ATTRIBUTION.md").read_text(encoding="utf-8")
    rows = [line.split("|")[1:-1] for line in attribution.splitlines() if line.startswith("| [`")]
    by_file = {file.split("`")[1]: (origin, entries, screening, licence, evidence)
               for file, origin, entries, screening, licence, evidence in rows}
    assert len(rows) == len(exported) and by_file.keys() == exported
    assert all(licence.strip() == "Apache-2.0" and "runs/" in evidence
               for _, _, _, licence, evidence in by_file.values())
    origin, entries, *_ = by_file["ack_phrases.json"]
    assert "analysis/exp02/build3_checkin.py:ack_phrases" in origin and "written with Claude" in origin
    assert "`rows` (47 assignments from 184 approved `phrases`" in entries
    origin, entries, *_ = by_file["confirm_pool.json"]
    assert "analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES" in origin and "written with Claude" in origin
    assert "Qwen/Qwen3-8B" in origin and entries.strip() == "`templates` (6)"


def test_scrub_rejects_paths_in_json_and_parquet(tmp_path, release_tools):
    codec, exporter, _, scrub = release_tools
    upload = exporter.Upload(tmp_path)
    upload.json("clean.json", {"values": ["provenance/inputs/input-001.json", "gsm8k/001"]})
    assert scrub.scan_upload(tmp_path)["hits"] == 0
    upload.json("planted.json", {"/private/secret": ["see runs/internal/example for details"]})
    upload.parquet("gsm8k", "train_rows", "train", [{
        "id": "test", "row_json": codec.compact({"nested": {"value": "/private/second"}}),
    }], exporter.TRAIN_SCHEMA)
    result = scrub.scan_upload(tmp_path)
    assert result["counts"] == {"JSON absolute path": 2, "JSON internal run path": 1}


def test_scrub_reports_personal_matches_as_counts_only(tmp_path, release_tools):
    _, _, _, scrub = release_tools
    upload = tmp_path / "upload"
    upload.mkdir()
    local = tmp_path / "local-patterns"
    local.write_text("example-person\n")
    (upload / "sample.txt").write_text("example-person\n")
    result = scrub.scan_upload(upload, local)
    assert result["counts"] == {"personal": 1}
    assert "example-person" not in str(result)
    assert result["files_with_hits"] == {}


def test_scrub_allowlist_is_scoped_to_the_match(tmp_path, release_tools):
    _, _, _, scrub = release_tools
    upload = tmp_path / "upload"
    upload.mkdir()
    local = tmp_path / "local-patterns"
    local.write_text("example-person\n")
    allow = tmp_path / "reviewed.tsv"
    allow.write_text("hardware\tsample.txt\t1\tRTX 3050\n")
    (upload / "sample.txt").write_text("RTX 3050 /home/example/workdir example-person\n")
    result = scrub.scan_upload(upload, local, allow)
    assert result["allowed_counts"] == {"hardware": 1}
    assert result["counts"] == {"site path": 1, "personal": 1}


def test_scrub_rejects_old_wildchat_ids_without_logging_values(tmp_path, release_tools):
    _, exporter, _, scrub = release_tools
    old = "a" * 32
    exporter.Upload(tmp_path).json("ids.json", {"nested": [old, "wildchat/" + "b" * 32]})
    result = scrub.scan_upload(tmp_path, old_wildchat_ids={old})
    assert result["counts"] == {"WildChat conversation hash": 2}
    assert old not in str(result)


PII_EXAMPLES = {
    "email": "writer@example.test",
    "url_http": "https://example.test/page",
    "url_www": "www.example.test",
    "domain_like": "example.org",
    "url_user_part": "https://example.test/users/alex",
    "phone_nanp": "(202) 555-0164",
    "phone_intl": "+44 7700 900123",
    "ipv4": "192.0.2.34",
    "ipv6": "2001:db8::1",
    "at_handle": "@example_user",
    "self_name": "My name is Zandra",
    "street_address": "597 Willow Lane",
    "id_number_word": "passport NM123456",
    "id_number_format": "000-00-0000",
    "windows_user_path": r"C:\Users\example\Downloads",
    "unix_user_path": "/home/example/downloads",
    "card_like": "4111 1111 1111 1111",
}


@pytest.mark.parametrize(("name", "example"), PII_EXAMPLES.items())
def test_pii_regex_examples(release_tools, name, example):
    scanner = importlib.import_module("pii_scan_exp02")
    assert set(PII_EXAMPLES) == set(scanner.REGEX_PATTERNS)
    assert any(hit == name and example[start:end] for hit, start, end in scanner.regex_matches(example))


def test_pii_reader_sheet_groups_fields_and_entity_types(tmp_path, release_tools):
    codec, _, _, _ = release_tools
    scanner = importlib.import_module("pii_scan_exp02")
    person = "Zandra Example"
    location = "Greenwich"
    fields = [("branch-key", "shared-id", "reply", person + " " + "x" * 220),
              ("branch-key", "shared-id", "prompt", location),
              ("branch-key", "shared-id", "prompt", location),
              ("continuation-key", "shared-id", "reply", "user@example.test")]

    def entities(texts):
        labels = {person + " " + "x" * 220: ("PER", person), location: ("LOC", location)}
        return [[dict(entity_group=labels[text][0], start=0, end=len(labels[text][1]))]
                if text in labels else [] for text in texts]

    result = scanner.scan_to_review(fields, entities, tmp_path)
    assert result["flagged_rows"] == 2
    assert result["scanned_row_ids"] == 1
    assert result["matches_by_class"]["person_name"] == result["matches_by_class"]["location"] == 1
    sheet = codec.read_json(tmp_path / "pii_sheet.json")
    assert sheet[0] == {"number": 1, "contexts": [location, fields[0][3][:200]]}
    assert sheet[1] == {"number": 2, "contexts": ["user@example.test"]}
    assert codec.read_json(tmp_path / "pii_key.json")[0] == {
        "row_id": "shared-id", "number": 1, "drop_id": "row:branch-key",
    }
    assert "shared-id" not in (tmp_path / "pii_sheet.md").read_text()
    assert (tmp_path / "pii_flags.jsonl").stat().st_mode & 0o077 == 0


def test_pii_scan_reconstructs_both_tracks_and_unmatched_continuation(release_tools):
    scanner = importlib.import_module("pii_scan_exp02")

    class FragmentDecoder:
        def decode(self, tokens, skip_special_tokens):
            assert not skip_special_tokens
            return "".join(tokens)

    prefix = ["jane", "<|rt_t|>", "Try", "<|rt_in_1|>", "@example.test", " Greenwich."]
    trace = {"ids": prefix, "roles": ["env", "model", "model", "env", "env", "model"]}
    inputs = prefix + ["<|rt_r|>", "Another turn."]
    assert list(scanner.decode_tracks(FragmentDecoder(), inputs, trace)) == [
        ("input_ids.user", "jane@example.test"),
        ("input_ids.model", "Try Greenwich."),
        ("input_ids.decoded", "Another turn."),
    ]


def test_receipt_points_to_frozen_preregistration(tmp_path, release_tools):
    _, _, assets, _ = release_tools
    receipts = assets.Receipts(tmp_path, tmp_path / "build")
    old_path = "docs/exp02/build3_preregistration.md"
    public_path = "frozen/build3_preregistration.md"
    assert receipts.clean({"rules": f"See {old_path}."}, "table.json") == {"rules": f"See {public_path}."}
    assert (Path(__file__).resolve().parents[1] / public_path).is_file()
