"""CPU checks for the fixed N1d160 endpoint and pre-registered final selection."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.exp02 import decision_head as h0, decision_head_joint as joint, timing_b38_gates as gates
from analysis.exp02 import timing_b38_read as read, timing_b38_reopen as reopen
from smodel import joint_head_n1d as n1d, joint_head_native as native, train_joint_head as trainer
from tests.test_joint_head import CPU, examples, tiny_model
from tests.timing_b38_helpers import fake_schedules


@pytest.mark.parametrize("limit", [0, 159, 161, 216])
def test_n1d160_fixed_limit(tmp_path, monkeypatch, capsys, limit):
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["trainer", "--native", "N1d160", "--max-steps", str(limit)])
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2 and "--max-steps 160" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_reuse_verified_epoch_without_rebuilding(tmp_path, monkeypatch):
    root = tmp_path / "b38/N1d"
    root.mkdir(parents=True)
    mix = root / "mix.jsonl.gz"
    held_positions = root / "heldout_positions.jsonl.gz"
    batches = [list(examples())]
    h0.save_positions_manifest(mix, batches)
    h0.save_positions_manifest(held_positions, [])
    held = dict(rows={"held": "problem"})
    held["sha256"] = n1d.slice_digest(held)
    h0.save_json(root / "heldout_lmath.json", held)
    stats = dict(within_turn="teacher_event", data_sha256=h0.sha256(mix), heldout_sha256=held["sha256"],
                 positions_sha256=native.position_digest(batches), steps=1,
                 teacher_order_sha256=n1d.rq.teacher_order_digest(batches))
    h0.save_json(root / "run_info.json", stats)
    report = dict(heldout=held, heldout_positions_sha256=h0.sha256(held_positions), training=stats)
    h0.save_json(root / "labels_report.json", report)
    monkeypatch.setattr(n1d.data, "load_mix", lambda path: ([], [], ["guard"], {}))
    monkeypatch.setattr(n1d, "heldout_slice", lambda *a: pytest.fail("Redrew the split"))
    before = {p: p.read_bytes() for p in root.iterdir()}
    loaded, guard, actual = native.load_batches(tmp_path, "N1d160")
    assert native.position_digest(loaded) == stats["positions_sha256"]
    assert guard == ["guard"] and actual == stats
    assert before == {p: p.read_bytes() for p in root.iterdir()}
    for path in (mix, held_positions, root / "heldout_lmath.json"):
        if path.suffix == ".json":
            h0.save_json(path, dict(held, rows={}))
        else:
            path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="differs|differ"):
            native.load_batches(tmp_path, "N1d160")
        path.write_bytes(before[path])
    stats["positions_sha256"] = "stale"
    h0.save_json(root / "labels_report.json", report)
    h0.save_json(root / "run_info.json", stats)
    with pytest.raises(ValueError, match="Invalid N1d epoch"):
        native.load_batches(tmp_path, "N1d160")


def run_epoch(out, *, steps=216, **kwargs):
    out.mkdir(parents=True)
    model = tiny_model(1)
    trainer.train_epoch(model, None, None, [list(examples())] * steps, [examples()[1]], out, CPU, "last",
                        .0625, micro_batch=2, global_batch=2, guard_interval=10, grad_cap=True, s_cap_ratio=.5,
                        **kwargs)
    return [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]


def test_n1d160_full_schedule_done_and_n1d_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "R_ID", 13)
    monkeypatch.setattr(trainer, "time", SimpleNamespace(monotonic=lambda: 10.))
    original = tmp_path / "N1d"
    repeat = tmp_path / "N1d160"
    control = tmp_path / "default"
    full = run_epoch(original, native="N1d")
    short = run_epoch(repeat, native="N1d160", max_steps=160)
    assert len(full) == 217 and len(short) == 161
    assert short == full[:161] and short[-1]["body_lr"] > full[-1]["body_lr"]
    receipt = h0.read_json(repeat / "DONE")
    assert receipt == h0.read_json(repeat / "final/DONE")
    assert receipt["step"] == receipt["max_steps"] == 160
    assert receipt["schedule_steps"] == receipt["total_steps"] == 216
    assert receipt["parent_recipe"] == "N1d" and not receipt["stopped"]
    assert not (repeat / "DONE_PARTIAL.json").exists()
    h0.save_json(repeat / "run_info.json", dict(native="N1d160"))
    job = joint.native_job(SimpleNamespace(out=tmp_path), dict(manifest_sha256="x", shards=1), "N1d160")
    assert job["model_sha256"] == h0.sha256(repeat / "final/model.safetensors")

    def files(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    run_epoch(control)
    assert files(original) == files(control)
    truncated = tmp_path / "truncated"
    run_epoch(truncated, steps=3, native="N1d", max_steps=2)
    assert (truncated / "DONE_PARTIAL.json").is_file() and not (truncated / "DONE").exists()


def test_n1d160_guard_precedes_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "R_ID", 13)
    out = tmp_path / "N1d160"
    reference = tmp_path / "guard.jsonl"
    reference.write_text(json.dumps(dict(step=10, heldout_ce=1.)) + "\n")
    log = run_epoch(out, native="N1d160", max_steps=160, guard_reference=reference)
    assert log[-1]["step"] == 10 and log[-1]["stopped_ce"]
    assert h0.read_json(out / "STOPPED_CE.json")["stopped"]
    assert not any((out / name).exists() for name in ("DONE", "final/DONE", "DONE_PARTIAL.json"))
    with pytest.raises(ValueError, match="216-step"):
        run_epoch(tmp_path / "wrong", native="N1d160", max_steps=160, steps=160)


@pytest.mark.parametrize("hits,spurious,low_mid,selected", [
    (5, .02, 1., "N1d160"),   # Worse at bias zero, better at matched post-R.
    (4, .02, 1., "N1d"),      # Only N1d clears R_progress.
    (5, .03, 1., "N1d160"),   # Only N1d160 clears R_spurious.
    (4, .03, 1., None),
    (5, .02, 2., "N1d160"),   # Raw mid tie, lower matched too early wins.
    (5, .02, 3., "N1d"),
])
def test_candidate_gates_and_selection(tmp_path, monkeypatch, hits, spurious, low_mid, selected):
    args = SimpleNamespace(timing=tmp_path, run=tmp_path / "b34", out=tmp_path / "b38",
                           base=tmp_path / "bt", bias_grid=(-1., 0.))
    original = dict(manifest_sha256="manifest", shards=1)
    fake_schedules(monkeypatch, original)
    monkeypatch.setattr(joint.h1_fit, "feature_manifest", lambda *a: original)
    arms = ("BT", "N1c", "N2c", "N1d", "N1d160")
    for arm in arms:
        root = args.out / arm
        base = args.base if arm == "BT" else root / "final"
        base.mkdir(parents=True)
        (base / "model.safetensors").write_text(arm)
        (base / "DONE").touch()
        (root / "native_feats").mkdir(parents=True)
        (root / "DONE").touch()
        h0.save_json(root / "run_info.json", dict(native=arm))
        job = joint.native_job(args, original, arm)
        for receipt in ("complete", "manifest"):
            h0.save_json(root / f"native_feats/{receipt}.json", job)
    for arm in ("N1", "N1m", "N2", "N2m"):
        # Decoy completions must never trigger native_job or a weight hash.
        directory = args.out / arm / "native_feats"
        directory.mkdir(parents=True)
        (directory / "complete.json").touch()
    codes = {arm: i * 10 for i, arm in enumerate(arms)}
    monkeypatch.setattr(joint, "score_logits", lambda *a, **k: (
        {}, {arm: np.full(2, code, dtype=float) for arm, code in codes.items()}, {}))

    def score(data, logits, items, bias, *, query):
        repeat = logits[0] == codes["N1d160"]
        mid, early = ((low_mid, 2.) if repeat else (4., 6.)) if bias else ((7., 12.) if repeat else (5., 10.))
        metrics = dict(auc=.95, post_r_wake=.6 if bias else .8, too_early=early, mid_uncorrected=mid,
                       mid=12., too_late=10., reopen_pct=90.)
        if query is not None and repeat:
            metrics["auc"] = .9
        return dict(bias=bias, metrics=metrics, gates=gates.arrival.gate_flags(metrics))

    monkeypatch.setattr(gates.arrival, "score", score)
    monkeypatch.setattr(reopen, "spurious_mask", lambda *a: np.ones(2, dtype=bool))
    monkeypatch.setattr(reopen, "spurious_metrics", lambda data, mask, z, bt, items:
                        dict(pct=spurious if z[0] == codes["N1d"] else .01, bt_pct=.01, n_probes=2, n_traces=1, ratio=1))
    progress = {arm: dict(n=10, hits=count, early_hits=1, r_progress=count / 10, early_reopen=.1)
                for arm, count in zip(reopen.ARMS, (1, 3, 5, hits), strict=True)}
    monkeypatch.setattr(reopen, "heldout_results", lambda *a: dict(features=dict(heldout_sha256="x"), arms=progress))
    gates.gates(args)
    table = h0.read_json(args.out / "b38gates.json")
    assert tuple(table["jobs"]) == arms
    result = table["n1d_selection"]
    assert result["selected"] == selected
    a, b = (result["candidates"][arm] for arm in native.N1D_CANDIDATES)
    assert a["failed_gates"] == ([] if spurious == .02 else ["r_spurious"])
    assert b["failed_gates"] == ([] if hits == 5 else ["r_progress"])
    assert a["eligible"] == (spurious == .02) and b["eligible"] == (hits == 5)
    assert b["bias_zero"]["r_progress"] == hits / 10 and b["bias_zero"]["mid_uncorrected"] == 7.
    assert b["matched_post_r_0_7"]["mid_uncorrected"] == (7. + low_mid) / 2
    assert b["matched_post_r_0_7"]["too_early"] == 7.
    assert a["matched_post_r_0_7"]["mid_uncorrected"] == 4.5
    assert a["matched_post_r_0_7"]["too_early"] == 8.
    assert "N1d160 vs N1c" in (args.out / "b38gates.md").read_text()
    for arm in native.N1D_CANDIDATES:
        with pytest.raises(ValueError, match="no amendment"):
            read.prediction(args.out / arm, ("ignored", "ignored"))
        if arm == selected:
            assert read.prediction(args.out / arm)["schedule"] == "unrestricted"
        else:
            with pytest.raises(ValueError, match="DOES NOT QUALIFY|not selected"):
                read.prediction(args.out / arm)


@pytest.mark.parametrize("selected", ["N1d", "N1d160", None])
def test_n1d_select_stdout(tmp_path, selected):
    python = tmp_path / "venvs/vllm/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    root = tmp_path / "runs/timing/b38"
    root.mkdir(parents=True)
    h0.save_json(root / "b38gates.json", dict(n1d_selection=dict(selected=selected)))
    process = subprocess.run(["bash", "scripts/timing_b38.sh", "n1d-select"], check=True, text=True,
                             env=dict(os.environ, RTSTREAM_ROOT=str(tmp_path), VLLM_PYTHON=str(python)), capture_output=True)
    assert process.stdout == (selected or "NONE") + "\n" and not process.stderr
