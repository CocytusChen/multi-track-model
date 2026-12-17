"""Opt-in CPU checks against the immutable B35 and BT4 files."""
import json
import os
from pathlib import Path

import pytest

from analysis.exp02.rl_eot_calibration import rows
from smodel import joint_head_data as data, joint_head_restricted as rq
from smodel import joint_head_checkin as ci


pytestmark = pytest.mark.skipif(os.getenv("B36_REAL") != "1", reason="requires the B35 runs")


def test_default_labels_byte_identical():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    root = timing / "b35"
    tok, markers, _, positions, _ = rq.position_inputs(timing)
    base, _ = rq.read_base(root)
    expected = {(row["kind"], row["id"]): row["positions"] for row in rows(base)}

    def check(kind, sid, points):
        def encode(values):
            return json.dumps(values, separators=(",", ":")).encode()

        assert encode(rq.restricted_positions(points)) == encode(expected.pop((kind, sid))), sid

    for path in (timing / "b31/roll_bt/dump").glob("*.jsonl.gz"):
        for trace in rows(path):
            sid = trace["spec"]["id"]
            if ("rollout", sid) in expected:
                check("rollout", sid, positions(trace))
    source = timing / "b30/export_bt4/arm_S"
    wanted = {sid: kind for kind, sid in expected if kind != "chat"}
    examples = [row for row in rows(source / "train.jsonl") if row["id"] in wanted]
    for sid, points in data.teacher_positions(source, examples, tok, markers, positions):
        check(wanted[sid], sid, points)
    assert len(expected) == 889 and all(k == "chat" and not v for (k, _), v in expected.items())

    fresh = {row["item"]: rq.from_collected(row)["positions"] for row in rows(root / "roll/positions.jsonl.gz")}
    assert len(fresh) == 3000
    expected = {("rollout", sid): points for sid, points in fresh.items()}
    for path in (root / "roll/roll_bt/dump").glob("*.jsonl.gz"):
        for trace in rows(path):
            check("rollout", trace["spec"]["id"], positions(trace))
    assert not expected


def test_export_and_frozen_epoch():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    counts = ci.verify_export(timing)
    assert counts["train.jsonl"]["identical"] == 31806
    expected, old_guard, original = rq.load_batches(timing / "b35")
    batches, guard, stats = ci.load_batches(timing)
    assert guard == old_guard and stats["b35_sha256"] == original["data_sha256"]
    # Fresh rollout positions are tuples in memory and JSON arrays on disk.
    remaining = [batch for batch in batches if not batch[0]["kind"].startswith("wait_")]
    for now, old in zip(remaining, expected, strict=True):
        assert json.dumps(now) == json.dumps(old)
    manifest = json.loads((timing / "b36/export_bt4w/arm_S/manifest.json").read_text())
    added = set(manifest["timing_policy"]["added"])
    waits = [row for b in batches for row in b if row["kind"].startswith("wait_")]
    assert len({row["id"] for row in waits}) == len(waits)
    assert {row["id"] for row in waits} <= added
    assert stats["rows"]["wait_A"] == 670 and stats["ce_tokens"]["wait_A"] == 0
    masks = {}
    for hit in rows(timing / "b36/mix/d2.jsonl"):
        masks.setdefault(hit["id"], {})[hit["index"] - 1] = hit["token"]
    checkins = {r["id"]: r for r in waits if r["kind"] == "wait_B"}
    for ex in rows(timing / "b36/export_bt4w/arm_S/streaming.jsonl"):
        if ex["id"] in added and ex["timing_policy"]["treatment"] == "checkin":
            trained = checkins.pop(ex["id"])
            labels = data.teacher_row(ex, [])["labels"]
            for index, token in masks.pop(ex["id"], {}).items():
                assert labels[index] == token and token != ci.policy.R_ID
                labels[index] = -100
            assert labels == trained["labels"] and labels.count(ci.policy.R_ID) == 2
    assert not checkins and not masks
    for batch in batches:
        if batch[0]["kind"].startswith("wait_"):
            packed = data.collate(batch, 0)
            assert packed.survival is not None
            assert (packed.tokens["labels"] != -100).any()
