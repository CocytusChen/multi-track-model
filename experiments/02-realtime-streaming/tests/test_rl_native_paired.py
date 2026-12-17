"""CPU checks for the step-five recheck and independent continuation."""
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch

from rtstream import rl_native as rl, rl_native_data as data, rl_native_paired as paired
from tests.rl_native_helpers import Fake, Tokens, arm, prepared, spec


def toy(n):
    return [dict(id=i, task="null", kind="typing", null_eligible=True, null_violation=False,
                 too_early=False, mid_sentence=False, too_late=False, no_reply=False, heavy=False)
            for i in range(n)]


@pytest.mark.parametrize("n,hits,decision,positive", [(50, 1, "resume", False), (49, 1, "stop", False),
                                                      (400, 6, "stop", True)])
def test_decision(n, hits, decision, positive):
    base = toy(n)
    now = [dict(r, too_early=i < hits) for i, r in enumerate(base)]
    result = paired.compare(base, now[::-1], base)
    assert result == paired.compare(base, now, base)
    assert result["decision"] == decision
    metric = result["metrics"]["too_early"]
    assert metric["delta_pp"] == 100 * hits / n
    assert (metric["ci95_pp"][0] > 0) == positive
    assert result["families"]["too_early"]["null/typing"] == metric
    assert result["bootstrap"]["draws"] == 10000


def test_reject_mismatch():
    base = toy(5)
    for wrong in (toy(4), toy(6), base + base[:1], [dict(base[0], task="corr"), *base[1:]],
                  [dict(base[0], null_eligible=False), *base[1:]]):
        for a, b in ((wrong, base), (base, wrong)):
            with pytest.raises(ValueError):
                paired.compare(a, b, base)


def test_decode_identity(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "COMMIT").write_text("frozen")
    old, new = snapshot / "driver", tmp_path / "driver"
    old.write_text("before")
    new.write_text("after")
    monkeypatch.setattr(paired, "__file__", str(tmp_path / "paired.py"))
    path = tmp_path / "rl_native_decode.json"
    manifest = dict(commit="frozen", files=dict(driver=data.digest(old)), exceptions={})
    rl.write(path, manifest)
    with pytest.raises(ValueError, match="driver"):
        paired.identity(snapshot, tmp_path)
    manifest["exceptions"]["driver"] = dict(sha256=data.digest(new), reason="reviewed")
    rl.write(path, manifest)
    assert paired.identity(snapshot, tmp_path)["driver"]["reason"] == "reviewed"
    old.write_text("changed")
    with pytest.raises(ValueError, match="driver"):
        paired.identity(snapshot, tmp_path)


def test_holdout_only(prepared):
    run = prepared
    run.args.eval_batch = 2
    assert not run.monitor(False)
    expected = [r for r in run.engine.requests if r["tag"] in ("judge", "holdout")]
    run.engine.requests.clear()
    rows = list(paired.sample(run.args, run.engine, run.tok, Path("ckpt_5"), run.panel))
    assert rows == run.baseline_items
    assert run.engine.requests == [dict(r, weights="ckpt_5") for r in expected]
    assert [r["seed"] for r in expected] == [100160, 100160, 100162]


@pytest.mark.parametrize("omit,branch", [(False, False), (True, False), (True, True)])
def test_resume(prepared, monkeypatch, omit, branch):
    original = prepared
    arm(original)
    a = original.args
    hold = original.hold + [spec("null", "A", "null")]
    info = dict(timing_sha=data.digest(a.timing_pool), math_sha=data.digest(a.math_pool), panel_sha="panel")
    a.holdout_lock = data.write_panel(a.out, hold, info, a.seed)[-1]
    pools = (original.buckets, hold, set(), info)

    def build(args):
        policy = copy.deepcopy(original.ref)
        return rl.Run(args, Fake(policy, original.tok), policy, original.ref, original.tok, pools,
                      original.mix, original.limits, rl.locked_panel(args, hold, info))

    run = build(a)
    a.final_resume = True
    monkeypatch.setattr(rl.monitor, "early_z", lambda *_: {"too_early": a.early_z + 1})
    assert rl.execute(a, lambda *_: run, run.engine) == 0
    assert run.step == 5
    root = run.out
    state = torch.load(root / "resume.pt", weights_only=True)

    def snapshot():
        return {p: (p.stat().st_mtime_ns, data.digest(p)) for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    args = copy.copy(a)
    args.resume_from, args.out = root, root.parent / "resume"
    args.no_branch_save, args.final_resume, args.paired_stop = omit, False, True
    if branch:
        # Draw once on the ordinary continuation from this exact state.
        main_args = copy.copy(args)
        main_args.out = root.parent / "main_continue"
        paired.fresh_output(main_args.out, root)
        main = build(main_args)
        main_update = main.update

        def first_only():
            assert main_update() == []
            return ["test complete"]

        main.update = first_only
        assert rl.execute(main_args, lambda *_: main, main.engine) == 0
        assert main.step == 6
        args.resume_from, args.branch_from, args.ablation_branch = None, root, True
        args.paired_stop = args.no_branch_save = False
        args.paired_step5 = root.parent / "paired.json"
        with pytest.raises(ValueError, match="resume"):
            rl.stage(args)
        result = dict(step=5, holdout_lock=a.holdout_lock, failed=[], checkpoint=str(root / "ckpt_5"),
                      baseline=str(root / "monitor_0/episodes.jsonl"))
        rl.write(args.paired_step5, dict(result, decision="stop"))
        with pytest.raises(ValueError, match="resume"):
            rl.stage(args)
        rl.write(args.paired_step5, dict(result, decision="resume"))
        rl.stage(args)
        assert args.paired_stop and args.no_branch_save and args.aux_s_keep
        monkeypatch.setattr(rl.step5, "PINS", root.parent / "pins.json")
        pins = rl.step5.hashes(root)
    with pytest.raises(ValueError):
        paired.fresh_output(root / "nested", root)
    paired.fresh_output(args.out, root)
    with pytest.raises(FileExistsError):
        paired.fresh_output(args.out, root)
    resumed = build(args)
    args.lr *= 2
    with pytest.raises(ValueError, match="config"):
        resumed.resume()
    args.lr = a.lr
    if branch:
        for name in ("resume.pt", "ckpt_5/DONE"):
            rl.write(rl.step5.PINS, {**pins, name: "wrong"})
            with pytest.raises(ValueError, match="hash mismatch"):
                resumed.resume()
        rl.write(rl.step5.PINS, pins)
        with monkeypatch.context() as m:
            m.setattr(torch, "load", lambda *a, **kw: dict(state, step=6))
            with pytest.raises(ValueError, match="requires step 5"):
                resumed.resume()
        assert not resumed.engine.requests
        with monkeypatch.context() as m:
            m.setattr(rl.step5.data, "rows", lambda _: iter([]))
            with pytest.raises(ValueError, match="monitor"):
                rl.step5.proof(args)
        limited_args = copy.copy(args)
        limited_args.out = root.parent / "limited"
        paired.fresh_output(limited_args.out, root)
        limited = build(limited_args)
        with monkeypatch.context() as m:
            m.setattr(rl.step5, "projection", lambda *_: dict(gpu_stop=True, projected_gpu_h=100.))
            assert rl.execute(limited_args, lambda *_: limited, limited.engine) == rl.PROJECTION
        assert limited.step == 5 and not limited.engine.requests
    resume = resumed.resume

    def verify():
        resume()
        assert resumed.step == 5
        assert resumed.base == state["baseline"]
        for k in ("calibration", "history", "baseline_items", "baseline_greedy", "aux_used",
                  "previous_delta", "previous_gap", "candidates"):
            assert getattr(resumed, k) == state[k]
        torch.testing.assert_close(resumed.policy.state_dict(), state["policy"], rtol=0, atol=0)
        torch.testing.assert_close(resumed.opt.state_dict(), state["opt"], rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), state["torch_rng"])
        assert random.getstate() == state["python_rng"]

    update = resumed.update

    def projected_update():
        if resumed.step != 5:
            return update()
        plan = json.loads((args.out / "projection.json").read_text())
        if branch:
            manifest = json.loads((args.out / "branch_manifest.json").read_text())
            assert manifest["hashes"] == pins and manifest["stops"] == ["W2b too_early"]
            assert manifest["lambda_s"] == state["lambda_initial"] * .6
            assert plan["steps"] == 15 and plan["projected_gpu_h"] > 0
            assert not plan["branch_save"] and not plan["final_resume"]
        assert plan["step"] == 5 and plan["checkpoints"] == [10, 15, 20]
        assert plan["required_save_bytes"] == 3 * resumed.checkpoint_bytes() + (0 if omit else resumed.resume_bytes())

        return update()

    resumed.update = projected_update
    resumed.resume = verify
    assert rl.execute(args, lambda *_: resumed, resumed.engine) == 0
    assert snapshot() == before
    assert not (args.out / "resume.pt").exists()
    assert (args.out / "resume_10/resume.pt").exists() != omit
    if branch:
        assert resumed.engine.requests[0] == main.engine.requests[0]
    assert resumed.engine.requests[0]["weights"] == str(root / "ckpt_5")
    assert resumed.engine.requests[0]["seed"] == args.seed + 5
    logs = list(data.rows(args.out / "rl_log.jsonl"))
    assert [r["step"] for r in logs if r["event"] == "update"] == list(range(6, 21))
    initial = state["lambda_initial"]
    assert initial > 0
    updates = [r for r in logs if r["event"] == "update"]
    assert [r["lambda_initial"] for r in updates] == [initial] * 15
    assert [r["lambda_s"] for r in updates] == [
        initial * (.6 if branch else max(0., 1 - t / 10)) for t in range(5, 20)]
    checks = [r for r in logs if r["event"] == "monitor"]
    assert [r["step"] for r in checks] == [10, 15, 20]
    assert [r["paired_stop"]["n"] for r in checks] == [5, 4, 5]
    assert all(r["paired_stop"]["decision"] == "resume" and r["gap"] == 0 for r in checks)
    assert set(checks[1]["paired_stop"]["metrics"]) == paired.LIMITS.keys()
    assert "rates" not in checks[1]
    assert [r["id"] for r in data.rows(args.out / "monitor_15/timing.jsonl")] == [
        s["id"] for s in resumed.panel if "A" in s["streams"]]


@pytest.mark.parametrize("step", [10, 15, 20])
def test_paired_failure_stops(prepared, step):
    run = prepared
    arm(run)
    run.panel.append(spec("null", "A", "null"))
    assert not run.monitor(False)
    run.args.paired_stop = True
    run.step = step
    sample = run.sample

    def deteriorate(specs, tag):
        for row in sample(specs, tag):
            if row["task"] == "null":
                row["null_violation"] = True
            yield row

    run.sample = deteriorate
    assert run.monitor(True) == ["paired null_violation"]


@pytest.mark.parametrize("wall,extra", [(0, []), (1801, []), (2341, ["--cap_gpu_h", "0.65"])])
def test_holdout_wall_limit(tmp_path, monkeypatch, wall, extra, capsys):
    out = tmp_path / "check"
    monkeypatch.setattr("sys.argv", ["paired", "--checkpoint", "ckpt", "--out", str(out),
                                     "--max_wall_s", str(wall), *extra])
    with pytest.raises(SystemExit) as exc:
        paired.main()
    assert exc.value.code == 2
    assert "--max_wall_s" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("extra,wall,cap", [
    ([], 1770, 0.5),
    (["--cap_gpu_h", "0.65", "--max_wall_s", "2340"], 2340, 0.65),
])
def test_holdout_cli(prepared, monkeypatch, extra, wall, cap):
    run = prepared
    run.panel.append(spec("null", "A", "null"))
    assert not run.monitor(False)
    out = run.out.parent / "check"
    run.args.eval_batch = len(run.baseline_items)
    run.engine.startup_s = 0.
    checkpoint = run.out / "ckpt_5"
    checkpoint.mkdir()
    rl.write(checkpoint / "DONE", dict(step=5))
    monkeypatch.setattr(paired, "inputs", lambda *_: (copy.copy(run.args), run.panel, run.baseline_items))
    monkeypatch.setattr(paired, "diagnostic", lambda *_: {})
    monkeypatch.setattr(paired, "identity", lambda *_: {})
    monkeypatch.setattr(rl, "Engine", lambda *_: run.engine)
    monkeypatch.setattr(rl.p4_grpo, "load_tokenizer", lambda *_: run.tok)
    monkeypatch.setenv("RT_EXACT_R", "1")
    monkeypatch.setattr("sys.argv", ["paired", "--checkpoint", str(checkpoint), "--out", str(out), *extra])
    run.engine.requests.clear()
    assert paired.main() == 0
    result = json.loads((out / "paired.json").read_text())
    projection = json.loads((out / "projection.json").read_text())
    assert result["decision"] == "resume"
    assert projection["limit_s"] == wall
    for record in (projection, result):
        assert record["max_wall_s"] == wall
        assert record["cap_gpu_h"] == cap
    assert [r["tag"] for r in run.engine.requests] == ["judge", "holdout"]
    assert list(data.rows(out / "episodes.jsonl")) == run.baseline_items


def test_snapshot_requests_and_clustered_scores(monkeypatch):
    storage = Path(os.environ.get("RTSTREAM_ROOT", "."))
    runs = storage / "runs/timing/rl_n1d160"
    root = runs / "main_ab28365/main"
    if not (root / "worker_1/res_4.json").exists():
        pytest.skip("Requires archived main worker files")
    paired.identity(storage / "code/ab28365")
    args, panel, base = paired.inputs(root, runs / "train_code4/lock", paired.LOCK)
    paths = sorted((root / "worker_0").glob("req_*.json"), key=lambda p: int(p.stem[4:]))
    requests = [json.loads(p.read_bytes()) for p in paths]
    expected = [r for r in requests if r["tag"] in ("judge", "holdout")]

    class Replay:
        def draw(self, request):
            assert dict(request, retain_request=True) == expected.pop(0)
            return [dict(spec=s, gid=i, exact_r=True, content_draw="full")
                    for i, s in enumerate(request["specs"])]

    monkeypatch.setattr(rl.monitor, "episode", lambda row, *a, **kw: row)
    assert len(expected) == 13
    assert len(list(paired.sample(args, Replay(), Tokens(), args.init, panel))) == 1459
    assert not expected
    result = paired.diagnostic(root, base, args)
    assert [result["clustered"][k]["clusters"] for k in paired.LIMITS] == [175, 175, 20]
    assert [result["clustered"][k]["z"] for k in paired.LIMITS] == pytest.approx(
        [1.21812726, 1.31552017, .83019431])


@pytest.mark.parametrize("module", ["rl_math_pool", "rl_native_data", "rl_native_paired", "rl_native", "rl_gate"])
def test_launcher_module_help(module, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", f"rtstream.{module}", "--help"],
        env=dict(os.environ, RTSTREAM_ROOT=str(tmp_path), CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_holdout_paired_requires_arguments(tmp_path):
    # Exercise shell dispatch without querying a GPU or exposing one to Python.
    bin_dir = tmp_path / "venvs/streaming-model/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "nvidia-smi").symlink_to("/bin/true")
    python = bin_dir / "python"
    python.write_text('#!/bin/sh\nexport CUDA_VISIBLE_DEVICES=""\nexec "$TEST_PYTHON" "$@"\n')
    python.chmod(0o700)
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), TEST_PYTHON=sys.executable,
               PATH=f"{bin_dir}:{os.environ['PATH']}", GPUS="0", CUDA_VISIBLE_DEVICES="0", TRAIN_PYTHON=str(python))
    result = subprocess.run(["bash", "scripts/rl_n1d160.sh", "holdout-paired"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert "required" in result.stderr and "--checkpoint" in result.stderr and "--out" in result.stderr
