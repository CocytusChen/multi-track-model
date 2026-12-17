"""Offline fixtures for the B3 guard release."""

from collections import Counter
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def addon(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/data"))
    return importlib.import_module("export_hf_b3_guard")


@pytest.fixture
def guard_fixture(addon, tmp_path, monkeypatch):
    timing = tmp_path / "source"
    rows = [
        dict(id="wildchat/wc_1", item="wildchat/wc_1", kind="streaming", input_ids=[1], labels=[-100], positions=[]),
        dict(id="dolly/2", item="dolly/2", kind="streaming", input_ids=[2], labels=[-100], positions=[]),
    ]
    track = timing / addon.b3.GUARD
    track.parent.mkdir(parents=True)
    with track.open("wb") as stream, addon.gzip_writer(stream) as compressed:
        for row in rows:
            compressed.write((addon.compact(row) + "\n").encode())
    heldout = dict(guard_items=[r["item"] for r in rows], heldout_items=[r["item"] for r in rows], guard_rows=2)
    src = addon.Upload(timing)
    src.json(addon.HELDOUT, heldout)
    for path in (addon.CONTROL, addon.PROGRESS):
        src.jsonl(path, [{"step": 0, "heldout_ce": 1.0}, {"step": 10, "heldout_ce": 0.9}])
    control_info = dict(arm="B3", mix="build3_k2", tag="control", lambda_value=0, no_save=True, guard_interval=10,
                        lambda_source=str(timing / addon.CALIBRATION))
    for relative in addon.RECEIPTS:
        src.json(relative, control_info if relative == addon.CONTROL.with_name("run_info.json") else {"stopped": False})
    pin = {path: addon.digest(timing / path) for path in addon.PINNED}
    monkeypatch.setattr(addon, "PINNED", pin)
    mapping = tmp_path / "private-map.json"
    addon.Upload(tmp_path).json(mapping.name, {"a" * 32: "wc-001712"})
    ids = addon.ReleaseConversationIds(mapping)
    upload = addon.Upload(tmp_path / "public")
    receipts = addon.Receipts(tmp_path, timing / "build3", ids.rewrite)
    receipts.register(timing / addon.CALIBRATION, Path("timing") / addon.CALIBRATION)
    return timing, rows, heldout, ids, upload, receipts


def test_pinned_files_byte_identical_and_control_verifies(addon, guard_fixture):
    timing, rows, heldout, ids, upload, receipts = guard_fixture
    addon.write_timing(upload, timing, heldout, rows, set(), ids, receipts)
    for relative in addon.PINNED:
        assert (upload.root / "timing" / relative).read_bytes() == (timing / relative).read_bytes()
    path = upload.root / "timing" / addon.CONTROL
    info = addon.read_json(path.with_name("run_info.json"))
    assert info["lambda_source"] == str(Path("timing") / addon.CALIBRATION)
    assert addon.b3.verify_control(path, {"arm": "B3", "mix": "build3_k2"}, 10) == {0: 1.0, 10: 0.9}


def test_drop_updates_guard_and_checksum_inventory(addon, guard_fixture, tmp_path):
    timing, rows, heldout, ids, upload, receipts = guard_fixture
    sources = {rows[0]["id"]: "wildchat", rows[1]["id"]: "dolly"}
    path = tmp_path / "drop.json"
    path.write_text(addon.compact({"removed_ids": [f"row:{addon.row_identity(rows[0])}"]}), encoding="utf-8")
    kept, dropped = addon.select_guard_rows(rows, sources, addon.drop_ids(path))
    assert dropped == {rows[0]["id"]}
    addon.write_timing(upload, timing, heldout, kept, dropped, ids, receipts)
    upload.inventory()
    relative = f"timing/{addon.b3.GUARD}"
    reduced = upload.root / relative
    assert list(addon.read_jsonl(reduced)) == rows[1:]
    actual = addon.digest(reduced)
    assert actual != addon.digest(timing / addon.b3.GUARD)
    checksums = (upload.root / "manifests/SHA256SUMS").read_text().splitlines()
    assert f"{actual}  {relative}" in checksums
    result = addon.read_json(upload.root / "timing" / addon.HELDOUT)
    assert result["guard_items"] == [rows[1]["item"]]
    assert result["guard_rows"] == 1
    assert result["heldout_items"] == heldout["heldout_items"]
    with pytest.raises(ValueError, match="1 unknown"):
        addon.select_guard_rows(rows, sources, {"missing"})
    with pytest.raises(ValueError, match="outside the WildChat subset"):
        addon.select_guard_rows(rows, sources, {rows[1]["id"]})


def test_opaque_ids_reuse_the_map_and_reject_unknown_hashes(addon, guard_fixture):
    _, _, _, ids, _, _ = guard_fixture
    known = "A" * 32
    assert ids.rewrite({f"chat/wildchat/{known}": [known]}) == {"chat/wildchat/wc-001712": ["wc-001712"]}
    with pytest.raises(ValueError, match="missing from the release map"):
        ids.rewrite("wildchat/" + "b" * 32)
    assert len(ids.mapping) == 1


def test_tiered_review_and_gzip_scrub(addon, tmp_path):
    run_dir = tmp_path / "pii"
    fields = [("k1", "r1", "input_ids.decoded", "mail@example.test"), ("k2", "r2", "input_ids.decoded", "A Name")]

    def entities(texts):
        return [[dict(entity_group="PER", start=0, end=6)] if text == "A Name" else [] for text in texts]

    result = addon.scan_to_review(fields, entities, run_dir, tiered=True)
    assert result["tier_rows"] == {"tier1": 1, "tier2": 1}
    key = {record["number"]: record["row_id"] for record in addon.read_json(run_dir / "pii_key.json")}
    assert [key[n] for n in addon.read_json(run_dir / "tier1.order.json")] == ["r1"]
    assert [key[n] for n in addon.read_json(run_dir / "tier2.order.json")] == ["r2"]
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in run_dir.iterdir())
    root = tmp_path / "upload"
    root.mkdir()
    with (root / "guard.jsonl.gz").open("wb") as stream, addon.gzip_writer(stream) as compressed:
        compressed.write(b'{"id":"fixture","text":"mail@example.test"}\n')
    assert addon.scan_upload(root)["files_with_hits"] == {"guard.jsonl.gz": Counter({"e-mail": 1})}
