"""CPU checks for in-training snapshots and the matched trajectory report."""

import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rtstream.checkpoint import load_hf
from analysis.exp02 import decision_head_joint as offline, timing_b38_gates as gates
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE
from rtstream.format import Ids
from smodel import joint_head_ce as ce, joint_head_native as native, joint_head_trajectory as trajectory
from smodel import train_joint_head as trainer
from tests.test_joint_head import CPU, examples, tiny_model
from tests.timing_b38_helpers import M, trace


@pytest.mark.parametrize("args", [["--arm", "A"], ["--native", "N1", "--calibrate"],
                                  ["--native", "N1", "--trajectory-every", "15"],
                                  ["--native", "N2", "--trajectory-every", "0"]])
def test_trajectory_cli_constraints(monkeypatch, args, capsys):
    monkeypatch.setattr(sys, "argv", ["joint", "--trajectory-every", "10", *args])
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2 and "--trajectory-every" in capsys.readouterr().err.split("error:")[-1]


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Two rollout items, one frozen shard and the same join as extract-native."""
    timing = tmp_path / "runs/timing"
    args = SimpleNamespace(arm="BT", run=timing / "b34", out=timing / "b38", base=timing / "b30/sft_bt_s0/final")
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setattr(native, "R_ID", M.r)
    monkeypatch.setattr(Ids, "of", lambda tok: M)
    monkeypatch.setattr(offline, "COHORT_SIZES", {"rollout": 2})
    monkeypatch.setattr(offline, "SOURCES", ("rollout",))
    monkeypatch.setattr(trajectory.shutil, "disk_usage", lambda path: SimpleNamespace(free=trajectory.MIN_FREE))
    args.base.mkdir(parents=True)
    model = tiny_model()
    model.save_pretrained(args.base)
    (args.base / "DONE").touch()
    decoder = load_hf(type(model), args.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    for directory in ("feats", "h1b/arrival/index", "h1b/tags"):
        (args.run / directory).mkdir(parents=True)
    rows = []
    for item, clocks, types in [("n", [20, 21], ["wake", "mid_thought"]), ("r", [55, 100], ["wake", "after_reply_end"])]:
        positions = [dict(index=i, clock=c, target=PROBE if c == 100 else SURVIVE, type=t, position_type=1)
                     for i, (c, t) in enumerate(zip(clocks, types), 1)]
        rows.append(dict(ids=[1, 2, 3] if item == "n" else [4, 5, 6], item=item, source="rollout",
                         split="heldout", positions=positions))
    path = args.run / "positions.jsonl.gz"
    offline.h0.save_positions_manifest(path, rows)
    identity = offline.heldout_identity(rows)
    np.savez_compressed(args.run / "feats/000.npz", **identity, policy=["N", "N", "R", "N"],
                        type=["wake", "mid_thought", "wake", "after_reply_end"],
                        silence=[30, 31, 55, 100], t_open=[-1, -1, 25, -1], r_start=[-1, -1, 0, -1],
                        mid_sentence=[True, True, False, False], at_wake=[True, False, True, False],
                        before_first_open=[True] * 4, before_post_r_open=[True] * 4,
                        gate_step=[True, True, True, False], immediate_after_reply=[False] * 3 + [True],
                        p_bt=[.1] * 4, is_opening=[False] * 4, end=[150] * 4)
    tags = dict(kind=["N", "N", "R", "N"], onset=[0] * 4, state_present=[True] * 4, checkin=[False] * 4)
    monkeypatch.setattr(offline.tags, "read_tags", lambda *a: {k: np.array(v) for k, v in tags.items()})
    job = dict(manifest_sha256=offline.h0.sha256(path), shards=1, shard_rows=600)
    monkeypatch.setattr(offline.h1_fit, "feature_manifest", lambda *a: job)
    plan = dict(features=job, shards=[{}])
    offline.h0.save_json(args.run / "h1b/arrival/index/manifest.json", plan)
    offline.h0.save_json(args.run / "h1b/tags/manifest.json", dict(b34=plan))
    offline.h0.save_json(args.run / "collect.json", dict(heldout_items=dict(rollout=["n", "r"], export=[])))
    bt = args.out / "BT"
    offline.extract_shards(args, offline.native_job(args, job, "BT"), bt / "native_feats", bt / "native_extraction.json",
                           native=True, model=decoder.eval(), before_write=lambda: 26)
    return args, identity


def epoch(out, *, steps=3, stop=None, masked=False, guard_interval=1, **kwargs):
    out.mkdir()
    model = tiny_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    guard = trace()
    guard["token_weights"] = [2.] + [1.] * (len(guard["labels"]) - 1)
    reference = out.parent / "reference.jsonl"
    reference.write_text("".join(json.dumps(dict(step=i, heldout_ce=1 if i == stop else 5)) + "\n"
                                 for i in range(steps + 1)))
    random.seed(42)
    np.random.seed(42)
    trainer.train_epoch(model, None, None, [list(examples())] * steps, [guard], out, CPU, "last", .1,
                        micro_batch=2, global_batch=2, grad_cap=True, guard_interval=guard_interval, guard_reference=reference,
                        content_markers=M if masked else None, no_save=True, **kwargs)
    assert model.training and model.lm_head.weight is model.get_input_embeddings().weight
    state = random.random(), np.random.rand(), torch.rand(1).item()
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    return model, state, log, guard


def test_default_and_explicit_off_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "R_ID", M.r)
    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=lambda: 10.))
    left, right = tmp_path / "default", tmp_path / "off"
    a, *_ = epoch(left)
    b, *_ = epoch(right, trajectory_every=None)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    files = {p.name: p.read_bytes() for p in left.iterdir()}
    assert files.keys() == {"train_log.jsonl", "DONE_PARTIAL.json"}
    assert files == {p.name: p.read_bytes() for p in right.iterdir()}
    assert b"trajectory" not in files["train_log.jsonl"]


@pytest.mark.parametrize("masked", [False, True])
def test_shared_extraction_split_rng_and_final(frozen, monkeypatch, masked):
    args, identity = frozen
    control, state, plain, _ = epoch(args.out / "control", masked=masked)
    extract = offline.extract_shards
    seeds = []

    def spy(*a, **kw):
        assert not kw["model"].training
        seeds.append((random.random(), np.random.rand(), torch.rand(1).item()))
        return extract(*a, **kw)

    monkeypatch.setattr(offline, "extract_shards", spy)
    out = args.out / ("N1m" if masked else "N1c")
    model, after, log, guard = epoch(out, masked=masked, trajectory_every=2)
    assert len(seeds) == 3 and len(set(seeds)) == 1 and state == after
    assert all(torch.equal(p, q) for p, q in zip(control.parameters(), model.parameters(), strict=True))
    assert [r["heldout_ce"] for r in plain] == [r["heldout_ce"] for r in log]
    assert [r["step"] for r in log if "trajectory_features" in r] == [0, 2, 3]
    scores = ce.heldout_split(model, ce.guard_batches([guard], 2), 0, CPU, M)
    info = offline.h0.read_json(out / "run_info.json")
    assert info["heldout_ce_counts"] == {k: scores[k]["count"] for k in ce.CLASSES}
    for k in (*ce.CLASSES, "total"):
        assert log[-1]["heldout_ce_" + k] == scores[k]["mean_ce"]
    if masked:
        assert log[-1]["heldout_ce"] == scores["nondecision"]["mean_ce"] != log[-1]["heldout_ce_content"]
    step = out / "trajectory/step000"
    check = offline.h0.read_json(step / "check.json")
    assert check["matched"] and check["max_abs_diff"] == check["auc_diff"] == 0
    z = offline.read_native(step / "native_feats/000.npz", identity)
    assert np.array_equal(z, offline.read_native(args.out / "BT/native_feats/000.npz", identity))


def test_checkpoint_matches_same_step_trajectory(frozen, monkeypatch):
    from transformers import AutoModelForCausalLM

    args, identity = frozen
    out = args.out / "N1c"
    monkeypatch.setenv("SAVE_AT_STEP_MIN_GIB", "0")
    epoch(out, trajectory_every=2, save_at_step=[2])
    info = offline.h0.read_json(out / "run_info.json")
    assert info["trajectory_every"] == 2 and info["saved_steps"] == [2]
    decoder = load_hf(AutoModelForCausalLM, out / "ckpt_step2", dtype="auto")
    features = offline.h1_fit.feature_manifest(args.run, args.base)
    job = trajectory.trajectory_job(features, out.name, 2)
    offline.extract_shards(args, job, out / "replay", out / "extraction.json", native=True,
                           model=decoder.eval(), before_write=lambda: 26)
    assert np.array_equal(offline.read_native(out / "replay/000.npz", identity),
                          offline.read_native(out / "trajectory/step002/native_feats/000.npz", identity))


def test_disk_skip_before_and_during_writes(frozen, monkeypatch):
    args, _ = frozen
    # Step zero runs out of space after the manifest. The next check skips immediately.
    free = iter([trajectory.MIN_FREE, trajectory.MIN_FREE])
    monkeypatch.setattr(trajectory.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=next(free, trajectory.MIN_FREE - 1)))
    out = args.out / "N1c"
    _, _, log, _ = epoch(out, steps=1, trajectory_every=1)
    assert all(r["trajectory_features"] == "skipped_low_disk" and r["heldout_ce_content"] > 0 for r in log)
    assert not list(out.rglob("*.npz")) and not (out / "trajectory").exists()
    gates.trajectory_gates(args, "N1c")
    assert "skipped (low disk)" in (out / "trajectory/trajectory.md").read_text()


def test_final_between_guard_checks(frozen):
    args, _ = frozen
    _, _, log, _ = epoch(args.out / "N1c", steps=3, stop=3, trajectory_every=2, guard_interval=2)
    assert [r["step"] for r in log if "trajectory_features" in r] == [0, 2, 3]
    assert log[-1]["guard_reference_ce"] is None and "stopped_ce" not in log[-1]
    assert (args.out / "N1c/trajectory/step003/native_feats/complete.json").is_file()


def test_n1d_shared_trajectory_steps_and_differences(frozen, monkeypatch):
    args, identity = frozen
    for arm, steps in (("N1d", 3), ("N1d160", 2)):
        epoch(args.out / arm, steps=steps, trajectory_every=2)
    original = args.out / "N1d/trajectory"
    repeat = args.out / "N1d160/trajectory"
    gates.trajectory_gates(args, "N1d")
    prior = (original / "trajectory.json").read_bytes()
    np.savez_compressed(repeat / "step002/native_feats/000.npz", **identity,
                        z_native=np.array([-3, -1, 0, -3], dtype=np.float32))
    monkeypatch.setattr(sys, "argv", ["joint", "gates-native", "--trajectory", "N1d160", "--threads", "1"])
    offline.main()
    assert (original / "trajectory.json").read_bytes() == prior
    result = offline.h0.read_json(repeat / "trajectory.json")
    assert result["arm"] == "N1d160" and result["diagnostic"]
    for mode in gates.check.MODES:
        first, second = result["comparison"][mode]
        assert [first["step"], second["step"]] == [0, 2]
        assert all(v == 0 for v in first["delta"].values())
        assert second["N1d160"]["post_r_wake"] == .5 and second["delta"]["post_r_wake"] != 0
        for key in ("post_r_wake", "mid_uncorrected", "matched_too_early", "matched_mid_uncorrected"):
            assert second["delta"][key] == second["N1d160"][key] - second["N1d"][key]
    assert "Δ is N1d160 minus N1d" in (repeat / "trajectory.md").read_text()
    assert not list(args.out.glob("b38gates.*"))


def test_stopping_snapshot_matched_gates_and_mismatch(frozen, monkeypatch):
    args, identity = frozen
    arm = "N2c"
    out = args.out / arm
    np.savez_compressed(args.out / "BT/native_feats/000.npz", **identity,
                        z_native=np.array([-2, -3, 1, -2], dtype=np.float32))
    _, _, log, _ = epoch(out, steps=4, stop=3, trajectory_every=2)
    root = out / "trajectory"
    assert log[-1]["stopped_ce"] and (root / "step003/native_feats/complete.json").exists()
    np.savez_compressed(root / "step002/native_feats/000.npz", **identity,
                        z_native=np.array([-3, -1, 0, -3], dtype=np.float32))
    monkeypatch.setattr(sys, "argv", ["joint", "gates-native", "--trajectory", arm, "--threads", "1",
                                     "--bias-grid", "-2", "2", "0.5"])
    offline.main()
    result = offline.h0.read_json(root / "trajectory.json")
    assert result["first_stopped_step"] == 3 and not result["step_zero_check"]["matched"]
    assert [r["step"] for r in result["steps"]] == [0, 2, 3]
    first, second, last = result["steps"]
    assert last["heldout_ce_content"] == log[-1]["heldout_ce_content"] and last["guard_reference_ce"] == 1
    for mode in gates.check.MODES:
        assert first["schedules"][mode]["at_0_7"]["unreachable"] == [arm]
        pair = second["schedules"][mode]
        assert pair["highest_common"]["target"] == pytest.approx(1 / (1 + np.exp(-2)))
        assert pair["at_0_7"]["rows"][arm]["bias"] - pair["at_0_7"]["rows"]["BT"]["bias"] == pytest.approx(1)
        assert pair["bias_zero"][arm]["post_r_wake"] == .5
    assert second["schedules"]["restricted"]["bias_zero"][arm]["mid_uncorrected"] < (
        second["schedules"]["unrestricted"]["bias_zero"][arm]["mid_uncorrected"])
    text = (root / "trajectory.md").read_text()
    assert "not reachable" in text and "MISMATCH" in text and "First CE guard trip — step 3" in text
    assert not list(args.out.glob("b38gates.*"))
