"""CPU checks for the amended length stop and the v2 step-five proof."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from analysis.exp02 import rl_p95_bootstrap as boot
from rtstream import rl_native as rl, rl_native_v2 as arm, rl_v2_monitor as monitor, rl_v2_resume as resume


def options(root, *extra):
    return arm.options(root, ["--out", str(root), "--approved_wait_sha", arm.PROPOSAL, *extra])


@pytest.mark.parametrize("shift,tail,reasons", [
    (0, 0, []), (10, 0, ["p95_chars", "p95_seconds"]),
    (20, 0, ["p95_chars", "p95_seconds", "p95_seconds_cap"]),
    (0, 20, ["p95_seconds_cap"])])
def test_length(tmp_path, shift, tail, reasons):
    def look(step, delta, extra):
        rows = [dict(task="a", id=i, chars=100 + delta, seconds=100 + delta + (extra if i < 2 else 0))
                for i in range(20)]
        directory = tmp_path / f"monitor_{step}"
        directory.mkdir()
        (directory / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return dict(heavy=0, median_answer_s=1, horizon=1, p95_chars=100 + delta,
                    p95_seconds=100 + delta + extra, parity=dict(failures=[]), greedy_delta_pp=0)

    args = options(tmp_path, "--length_amend", "20261213")
    run = NS(args=args, step=20, out=tmp_path, base=look(0, 0, 0), previous_gap=None, previous_delta=0.)
    now = look(20, shift, tail)
    now.update(heavy=1, median_answer_s=2, horizon=2)
    assert monitor.full_stops(run, now) == ["heavy repetition", "median_answer_s", "horizon", *reasons]
    if tail:
        assert now["length_amend"]["primary"]["seconds"]["lower95"] == 0
        assert now["original_length_reasons"] == ["p95_seconds"]
    json.dumps(now, allow_nan=False)


def test_recorded_length():
    root = Path(os.environ.get("RTSTREAM_ROOT", "")) / "runs/timing/rl_n1d160/main_v2_amend"
    if not root.is_dir():
        pytest.skip("Archived arm 2 run unavailable")
    records = {r["step"]: r for r in rl.data.rows(root / "rl_log.jsonl") if r["event"] == "monitor"}
    base, now = records[0], records[10]
    run = NS(args=options(root), out=root, step=10, base=base, previous_gap=base["gap"],
             previous_delta=base["greedy_delta_pp"])
    assert run.args.length_growth == 0
    before = json.dumps(now)
    assert monitor.full_stops(run, now) == now["stops"] == ["p95_chars", "p95_seconds"]
    assert json.dumps(now) == before
    run.args = options(root, "--length_amend", "20261213")
    assert monitor.full_stops(run, now) == []
    assert now["original_length_reasons"] == now["stops"]
    result = now["length_amend"]
    assert (result["seed"], result["draws"], result["stratified_by"]) == (20261213, 10000, "task")
    assert boot.branch(result["primary"]) == "A"
    assert result["primary"]["chars"]["lower95"] == -111
    assert result["primary"]["seconds"]["lower95"] == pytest.approx(-11.6)
    report = root.parent / "p95boot/p95_bootstrap.json"
    if report.exists():
        assert result["primary"] == json.loads(report.read_bytes())["primary"]


def test_config_locked(tmp_path):
    original = options(tmp_path)
    original.parity_amend = "20261213"
    original.parity_locate = "reviewed"
    rl.write(tmp_path / "run_info.json", dict(args=vars(original)))
    original.resume_from, original.out = tmp_path, tmp_path / "other"
    for key in vars(original).keys() - set(resume.ALLOWED):
        args = NS(**vars(original))
        setattr(args, key, "changed")
        with pytest.raises(ValueError, match="config mismatch"):
            rl.resume_manifest(args, None, None, None, allowed=resume.ALLOWED)


def test_input_copy(tmp_path, monkeypatch):
    root, out = tmp_path / "source", tmp_path / "out"
    files = set(resume.REQUIRED_HASHES) | set(resume.PANEL)
    files.update(("monitor_0/episodes.jsonl", "monitor_0/greedy.jsonl", "rl_log.jsonl"))
    for name in files:
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        (root / name).write_text(name)
    hashes = {k: rl.data.digest(root / k) for k in resume.REQUIRED_HASHES}
    rl.write(root / "resume_5/manifest.json", dict(step=5, stops=[], hashes=hashes))
    copies = resume.copy_inputs(root, out)["copies"]
    assert copies["prereg_limits.json"] == hashes["prereg_limits.json"]
    assert all(rl.data.digest(root / k) == rl.data.digest(out / k) == h for k, h in copies.items())
    monkeypatch.setattr(resume.shutil, "copyfile", lambda src, dst: dst.write_text("bad"))
    with pytest.raises(ValueError, match="Copied input"):
        resume.copy_inputs(root, tmp_path / "corrupt")
    (root / "monitor_0/draws.json").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        resume.copy_inputs(root, tmp_path / "bad")


def test_projection_and_deadline(tmp_path):
    projection = arm.projection(12, [dict(elapsed_s=200, startup_s=20, calibration_s=0)] * 2, 3000, 500)
    events = [dict(event="projection", step=2, **projection),
              dict(event="monitor", step=5, wall_s=7000, stops=[]),
              dict(event="monitor", step=10, wall_s=20000, stops=["p95_chars"])]
    (tmp_path / "rl_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    source = resume.timing(tmp_path)
    assert source["source_s"] == 7012
    result = resume.projection(source, 100, 5, [], 8.)
    assert result["trainer_s"] == 15 * 180 + 3 * 20
    assert result["projected_gpu_h"] == (7012 + 100 + result["trainer_s"] + 8500 + 60) / 3600
    assert not result["gpu_stop"]
    assert resume.projection(source, 2000, 7, [dict(elapsed_s=1000, startup_s=10)] * 2, 8.)["gpu_stop"]
    args = options(tmp_path, "--resume_from", str(tmp_path), "--max_wall_s", "7011")
    assert arm.execute(args, lambda *_: pytest.fail("over budget"), rl.Engine(args)) == rl.TIMEOUT
    assert json.loads((tmp_path / "STOP").read_text())["reasons"] == ["max_wall_s"]


def test_resume10_skip(tmp_path, monkeypatch):
    run = object.__new__(arm.Run)
    run.args = options(tmp_path, "--save_resume_10")
    run.out, run.step = tmp_path, 10
    run.disk_budget = lambda: dict(free_before=50 * 2**30, floor=30 * 2**30)
    run.checkpoint_bytes = lambda: 5 * 2**30
    run.resume_bytes = lambda: 10 * 2**30
    assert run.disk_plan()["branch_save"]
    run.resume_bytes = lambda: 10 * 2**30 + 1
    monkeypatch.setattr(monitor, "look", lambda _: ["failed"])
    assert run.monitor(True) == ["failed"]
    assert not (tmp_path / "save_log.jsonl").exists()
    monkeypatch.setattr(monitor, "look", lambda _: [])
    assert run.monitor(True) == []
    log = json.loads((tmp_path / "save_log.jsonl").read_text())
    assert log["kind"] == "resume_10" and log["action"] == "skip"
    assert log["free_end_with_resume"] == 30 * 2**30 - 1
    assert not (tmp_path / "resume_10").exists()


def test_help(tmp_path):
    result = subprocess.run([sys.executable, "-m", "rtstream.rl_native_v2", "--help"], check=True,
                            env=dict(os.environ, RTSTREAM_ROOT=str(tmp_path)), capture_output=True, text=True)
    for name in ("--save_resume_10", "--length_amend", "--resume_from"):
        assert name in result.stdout
