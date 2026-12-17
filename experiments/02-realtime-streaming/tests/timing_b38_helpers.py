"""Synthetic extraction, schedules and traces for B38 tests."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head_joint as offline, timing_b38_gates as gates
from analysis.exp02.decision_head_h1 import SURVIVE
from rtstream.format import Ids
from smodel import joint_head_data as data, joint_head_native as native, train_joint_head as joint
from tests.test_joint_head import examples, tiny_model


@pytest.fixture
def extracted_bt(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    timing = tmp_path / "runs/timing"
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    args = SimpleNamespace(out=timing / "b38", arm="BT", run=timing / "b34", base=timing / "b30/sft_bt_s0/final")
    assert gates.extraction_arm(args, args.base) == "BT"
    args.base.mkdir(parents=True)
    for name in ("model.safetensors", "DONE", "config.json"):
        (args.base / name).write_text('{"hidden_size":16}')
    (args.run / "feats").mkdir(parents=True)
    row = dict(ids=[1, 2, 3], item="test", source="rollout", split="heldout",
               positions=[dict(index=i, clock=i, target=SURVIVE) for i in [1, 3]])
    identity = offline.heldout_identity([row])
    path = args.run / "positions.jsonl.gz"
    joint.h0.save_positions_manifest(path, [row])
    np.savez_compressed(args.run / "feats/000.npz", **identity)
    job = dict(manifest_sha256=joint.h0.sha256(path), shards=1, shard_rows=600)
    monkeypatch.setattr(offline.h1_fit, "feature_manifest", lambda *a: job)
    monkeypatch.setattr(offline, "COHORT_SIZES", {"rollout": 1})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    guards = []
    monkeypatch.setattr(offline.lx, "disk_guard", lambda path, min_gib: guards.append(min_gib))
    monkeypatch.setenv("JOINT_EXTRACT_LAUNCH_GIB", "30")
    monkeypatch.setenv("JOINT_EXTRACT_SHARD_GIB", "25")
    model = tiny_model(28).eval()
    monkeypatch.setattr(native, "R_ID", 3)
    monkeypatch.setattr(model, "to", lambda device: model)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    offline.extract(args, native=True)
    assert guards == [30, 25] and not (args.base / "native_feats").exists()
    assert offline.completed_extraction(args, job, "BT", native=True)["native"] == "BT"
    shard = args.out / "BT/native_feats/000.npz"
    with np.load(shard, allow_pickle=False) as data:
        assert set(data.files) == {*offline.EXTRACTION_KEYS, "z_native"}
    z = offline.read_native(shard, identity)
    assert z.dtype == np.float32
    ref = model(torch.tensor([row["ids"]])).logits[0, [0, 2]]
    torch.testing.assert_close(torch.from_numpy(z), native.log_odds(ref, 3))
    return args, job, shard, z, identity


class Tokenizer:
    all_special_ids = [99, *range(101, 107)]

    def decode(self, ids, **kwargs):
        return {6: ".", 8: "a\nb"}.get(ids[0], "word")


def fake_schedules(monkeypatch, job):
    monkeypatch.setattr(gates.arrival, "Features", lambda args: SimpleNamespace(job=job))
    monkeypatch.setattr(gates.check, "query_cohorts", lambda *args: (
        {"rollout": (slice(None), {}, np.array([True, False]))}, {"rollout": ["test"]}, {}))

    def score(data, logits, items, bias, *, query):
        candidate = logits[0] == 1
        # The candidate crosses at +0.5 and BT at -0.5. Only bias zero improves both measures.
        values = dict(auc=.98 if candidate else .96, post_r_wake=.8 if bias >= (.5 if candidate else -.5) else .6,
                      too_early=10. if candidate and bias == 0 and query is None else 13.,
                      mid_uncorrected=5., too_late=1., reopen_pct=.2)
        return dict(bias=bias, metrics=values, gates={"post_r_wake": values["post_r_wake"] >= .7})

    monkeypatch.setattr(gates.arrival, "score", score)
    ref = dict.fromkeys(gates.FIELDS, 1.)
    crossing = dict(ref, bias=1., post_r_wake=.75)
    monkeypatch.setattr(gates, "reference", lambda *a: dict(first_post_r_bias=crossing,
                        selected_bias=crossing, operating_points=[dict(ref, bias=0., post_r_wake=.5), crossing]))


M = Ids(t=10, r=13, sleep=14, end=15, sleep_k={5: 16}, in_d={0: 17}, wake_k={5: 18}, now_s={0: 19})


def trace():
    ex = dict(id="trace", provenance=dict(spec_id="trace", source="fixture"),
              input_ids=[1, 10, 4, 13, 5, 17, 13, 10, 10, 14, 16, 13, 15, 18, 19, 13, 16, 14],
              model=    [0,  1, 1,  1, 1,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1])
    return data.teacher_row(ex, examples()[1]["positions"])
