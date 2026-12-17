"""Build-3 training arm B3 (CPU only): options, save arithmetic, guard reference modes, trip save, launcher."""

from rtstream import paths as rtpaths

import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from smodel import joint_head_b3 as b3, joint_head_native as native, train_joint_head as trainer
from tests.test_joint_head import CPU, examples, tiny_model

REPO = Path(__file__).resolve().parents[1]
STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"
REAL_MIX = TIMING / b3.MIXES["k2"]["path"] / "mix.jsonl.gz"
PY = Path(rtpaths.vllm_python())


# ---------------------------------------------------------------- options

def b3_args(**changes):
    args = SimpleNamespace(native="B3", arm=None, prepare=False, init=None, init_from=None, mix=None,
                           trajectory_every=None, max_steps=None, guard_reference=None, query=None,
                           guard_interval=None, ce_log_interval=0, s_cap_ratio=None, lambda_value=None,
                           calibrate=False, tag=None, no_save=False, save_at_step=None, b3_variant=None,
                           b3_guard=None, grad_cap=False, b3_control_save=False)
    vars(args).update(changes)
    return args


def options(tmp_path, **changes):
    args = b3_args(**changes)
    recipe, out, calib, init = trainer.native_options(args, tmp_path)
    assert init is None and args.grad_cap is True and args.s_cap_ratio == .5
    assert args.guard_interval == args.ce_log_interval == 10
    assert recipe.init == "BT" and recipe.query == "unrestricted"
    return args, recipe, out, calib


def test_b3_phases_and_paths(tmp_path):
    root = tmp_path / "build3/train/B3"
    args, recipe, out, calib = options(tmp_path, calibrate=True)
    assert (out, calib, args.arm, recipe.mix, args.b3_guard) == (root, root / "calib.json", "B3", "build3_k2", None)
    args, _, out, calib = options(tmp_path, lambda_value=0., tag="control", no_save=True, max_steps=120)
    assert out == root / "control" and calib == root / "calib.json" and args.b3_guard is None
    assert args.max_steps == 120 and args.guard_reference is None
    args, _, out, _ = options(tmp_path)
    assert out == root / "candidate" and args.b3_guard == "progress" and args.guard_reference is None
    args, _, _, _ = options(tmp_path, b3_guard="control")
    assert args.guard_reference == root / "control/train_log.jsonl"
    args, _, _, _ = options(tmp_path, b3_guard="static")
    assert args.guard_reference is None and args.b3_guard == "static"


def test_k1_changes_only_mix_and_output(tmp_path):
    a2, r2, o2, c2 = options(tmp_path)
    a1, r1, o1, c1 = options(tmp_path, b3_variant="k1")
    assert (r1.mix, o1, c1, a1.arm) == ("build3_k1", tmp_path / "build3/train/B3k1/candidate",
                                        tmp_path / "build3/train/B3k1/calib.json", "B3k1")
    same = {k: v for k, v in vars(a1).items() if k not in ("arm", "b3_variant")}
    assert same == {k: v for k, v in vars(a2).items() if k not in ("arm", "b3_variant")}
    assert (r1.init, r1.query) == (r2.init, r2.query)


@pytest.mark.parametrize("changes", [
    dict(mix="rq"), dict(mix="build_b2"), dict(init="default"), dict(init_from=Path("/x")), dict(arm="A"),
    dict(guard_reference=Path("/ref.jsonl")), dict(s_cap_ratio=1.), dict(lambda_value=.5),
    dict(tag="x"), dict(lambda_value=0., tag="control"), dict(lambda_value=0., no_save=True),
    dict(tag="control", no_save=True), dict(max_steps=100), dict(no_save=True), dict(trajectory_every=20),
    dict(lambda_value=0., tag="control", no_save=True, save_at_step=[290]), dict(calibrate=True, b3_guard="static"),
    dict(lambda_value=0., tag="control", no_save=True, b3_guard="progress"), dict(guard_interval=20),
    dict(ce_log_interval=5), dict(query="restricted"), dict(b3_variant="k3"), dict(b3_guard="other"),
    dict(prepare=True), dict(b3_control_save=True), dict(calibrate=True, b3_control_save=True)])
def test_b3_refuses_overrides(tmp_path, changes):
    with pytest.raises(ValueError):
        trainer.native_options(b3_args(**changes), tmp_path)


@pytest.mark.parametrize("argv", [["--arm", "A", "--b3-variant", "k1"], ["--native", "N1d", "--b3-guard", "static"],
                                  ["--native", "B3", "--b3-variant", "k3"], ["--native", "B3", "--b3-guard", "x"],
                                  ["--native", "N1d", "--b3-control-save"]])
def test_b3_flags_need_b3(monkeypatch, argv, capsys):
    monkeypatch.setattr(sys, "argv", ["joint", *argv])
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2 and "b3" in capsys.readouterr().err


def test_presets_unchanged(tmp_path):
    """N1d and checkin_p2 still refuse the B3 switches and keep their own recipes."""
    args = b3_args(native="checkin_p2", calibrate=True)
    recipe, _, calib, _ = trainer.native_options(args, tmp_path)
    assert recipe.mix == "build_b" and calib == tmp_path / "checkin_p2/calib.json" and args.s_cap_ratio is None


# ---------------------------------------------------------------- save arithmetic

@pytest.mark.parametrize("total, mid", [(387, 290), (372, 279), (386, 290), (385, 289), (4, 3), (3, 2), (216, 162)])
def test_mid_save_step(total, mid):
    assert b3.mid_save_step(total) == mid == int(.75 * total + .5)
    trainer.validate_save_steps([mid], total)


def test_step_counts_and_bounds():
    assert (b3.steps_for(3091), b3.steps_for(2975)) == (387, 372)
    for bad in (1, 0, 2.5):
        with pytest.raises(ValueError):
            b3.mid_save_step(bad)


# ---------------------------------------------------------------- mix pins

def write_mix(root, batches, **report):
    root.mkdir(parents=True)
    path = root / "mix.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        for batch in batches:
            print(json.dumps(batch), file=stream)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    from smodel.joint_head_checkin import accounting

    full = dict(data_sha256=sha, micro_batches=len(batches), positions_sha256=native.position_digest(batches),
                accounting=b3.json_normal(accounting(batches)))
    full.update(report)
    (root / "report.json").write_text(json.dumps(full))
    (root / "mix.sha256").write_text(f"{sha}  mix.jsonl.gz\n")
    return sha


@pytest.fixture
def fake_mix(tmp_path, monkeypatch):
    roll, teacher = examples()
    batches = [[roll, teacher], [dict(roll, id="r2"), dict(teacher, id="t2")], [dict(teacher, id="t3")]]
    sha = write_mix(tmp_path / "mix", batches)
    monkeypatch.setattr(b3, "MIXES", {"k2": dict(arm="B3", path="mix", sha256=sha)})
    monkeypatch.setattr(b3, "load_guard", lambda timing: ([], set()))
    return tmp_path, batches, sha


def test_load_pinned_mix(fake_mix):
    timing, batches, sha = fake_mix
    loaded, guard, stats = b3.load_batches(timing, "k2")
    assert loaded == b3.json_normal(batches) and stats["data_sha256"] == sha and stats["steps"] == 1
    assert stats["micro_batches"] == 3 and stats["variant"] == "k2"


@pytest.mark.parametrize("damage", ["pin", "report", "sha_file", "file", "accounting", "count"])
def test_mix_pin_refusals(fake_mix, monkeypatch, damage):
    timing, _, sha = fake_mix
    root = timing / "mix"
    report = json.loads((root / "report.json").read_text())
    if damage == "pin":
        monkeypatch.setattr(b3, "MIXES", {"k2": dict(arm="B3", path="mix", sha256="0" * 64)})
    elif damage == "report":
        (root / "report.json").write_text(json.dumps(dict(report, data_sha256="1" * 64)))
    elif damage == "sha_file":
        (root / "mix.sha256").write_text(f"{'2' * 64}  mix.jsonl.gz\n")
    elif damage == "file":
        with gzip.open(root / "mix.jsonl.gz", "at") as stream:
            stream.write("[]\n")
    elif damage == "accounting":
        report["accounting"]["rows"]["rollout"] += 1
        (root / "report.json").write_text(json.dumps(report))
    else:
        (root / "report.json").write_text(json.dumps(dict(report, micro_batches=4)))
    with pytest.raises(ValueError):
        b3.load_batches(timing, "k2")


@pytest.fixture
def release_upload(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.data import assemble_mix_exp02 as codec

    upload = tmp_path / "upload"
    manifests = upload / "manifests"
    manifests.mkdir(parents=True)
    roll, teacher = examples()
    batches = [[roll, teacher], [dict(roll, id="r2")]]
    config = "fixture_train_rows"
    records, order = [], []
    with (tmp_path / "expected.gz").open("wb") as stream, codec.gzip_writer(stream) as compressed:
        for index, batch in enumerate(batches):
            codec.write_batch(compressed, map(codec.compact, batch))
            for slot, row in enumerate(batch):
                records.append(dict(id=row["id"], kind=row["kind"], row_json=codec.compact(row), copies=1))
                order.append(dict(batch=index, slot=slot, config=config, row=codec.row_identity(row),
                                  id=row["id"], kind=row["kind"]))
    pq.write_table(pa.Table.from_pylist(records), upload / "rows.parquet")
    (manifests / "configs.json").write_text(json.dumps({config: {"train": [len(records), ["rows.parquet"]]}}))
    (manifests / "b3_final.order.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in order))
    meta = dict(original_mix_sha256=codec.PIN, mix_sha256=codec.digest(tmp_path / "expected.gz"),
                mix_rows=len(records), micro_batches=len(batches), dropped_rows=2, mix_variant="reduced")
    (manifests / "export_meta.json").write_text(json.dumps(meta))
    (manifests / "b3_final.sha256").write_text(f"{meta['mix_sha256']}  mix.jsonl.gz\n")
    report = dict(data_sha256=codec.PIN, micro_batches=3, positions_sha256="stale",
                  accounting={"rows": {"rollout": 4}}, stage="preserved")
    (manifests / "b3_final.report.json").write_text(json.dumps(report))
    return upload, batches, meta


def test_released_upload_loads(release_upload, tmp_path, monkeypatch):
    from scripts.data import b3_released_mix

    upload, batches, meta = release_upload
    variant = "k2_released"
    mix = b3.MIXES[variant]
    monkeypatch.setitem(b3.MIXES, variant, dict(mix, sha256=meta["mix_sha256"]))
    monkeypatch.setattr(b3, "load_guard", lambda timing: ([], set()))
    out = tmp_path / mix["path"]
    b3_released_mix.build_released_mix(upload, out)
    path, report = b3.mix_report(tmp_path, variant)
    assert path == out and report["stage"] == "preserved"
    assert report["released_from"] == dict(original_mix_sha256=meta["original_mix_sha256"],
                                           reduced_mix_sha256=meta["mix_sha256"], dropped_rows=2)
    loaded, _, stats = b3.load_batches(tmp_path, variant)
    assert loaded == b3.json_normal(batches)
    assert (stats["micro_batches"], stats["steps"], stats["variant"]) == (2, 1, variant)


def test_released_upload_rejects_wrong_digest(release_upload, tmp_path):
    from scripts.data import b3_released_mix

    upload, _, meta = release_upload
    manifests = upload / "manifests"
    wrong = "0" * 64
    (manifests / "export_meta.json").write_text(json.dumps(dict(meta, mix_sha256=wrong)))
    (manifests / "b3_final.sha256").write_text(f"{wrong}  mix.jsonl.gz\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Assembled digest .* differs from"):
        b3_released_mix.build_released_mix(upload, out)
    assert not list(out.iterdir())


# ---------------------------------------------------------------- guard reference modes

def reference_log():
    """A_lam0full's shape: held-out CE at 0, 10, ..., 210 of a 216-step epoch (no entry at 216)."""
    return {s: 1. + .001 * s + (.01 if s % 20 else 0.) for s in range(0, 211, 10)}


def test_progress_mapping_and_ends():
    ref = reference_log()
    assert b3.progress_reference_ce(ref, 0, 387) == ref[0]
    # Past the last logged step the value is held (380 -> 212.1, 387 -> 216).
    assert b3.progress_reference_ce(ref, 380, 387) == ref[210] == b3.progress_reference_ce(ref, 387, 387)
    x = 10 * 216 / 387
    assert b3.progress_reference_ce(ref, 10, 387) == pytest.approx(ref[0] + (ref[10] - ref[0]) * x / 10)
    x = 290 * 216 / 387
    left = int(x // 10 * 10)
    assert b3.progress_reference_ce(ref, 290, 387) == pytest.approx(
        ref[left] + (ref[left + 10] - ref[left]) * (x - left) / 10)
    # A 216-step epoch maps onto itself exactly; 432 steps hit the logged steps at every second guard.
    assert all(b3.progress_reference_ce(ref, s, 216) == ref[s] for s in ref)
    assert b3.progress_reference_ce(ref, 20, 432) == ref[10]
    with pytest.raises(ValueError):
        b3.progress_reference_ce({}, 10, 387)


def write_control(root, identity, steps, *, lam=0., stopped=False, tag="control"):
    root.mkdir(parents=True)
    trainer.h0.save_json(root / "run_info.json", dict(identity, lambda_value=lam, no_save=True, tag=tag,
                                                     guard_interval=10))
    trainer.h0.save_json(root / "DONE_PARTIAL.json", dict(step=steps, total_steps=steps, stopped=stopped))
    with (root / "train_log.jsonl").open("w") as log:
        for s in range(steps + 1):
            row = dict(step=s)
            if s % 10 == 0:
                row["heldout_ce"] = 1. + s / 1000
            print(json.dumps(row), file=log)
    return root / "train_log.jsonl"


IDENTITY = dict(arm="B3", native="B3", data_sha256="d", positions_sha256="p", init_sha256="i", variant="k2")


def test_control_reference_exact(tmp_path):
    path = write_control(tmp_path / "control", IDENTITY, 120)
    reference = b3.verify_control(path, IDENTITY, 120)
    assert trainer.guard_reference_ce(reference, 50) == pytest.approx(1.05)
    with pytest.raises(ValueError, match="missing"):
        trainer.guard_reference_ce(reference, 55)
    with pytest.raises(ValueError, match="missing"):
        b3.verify_control(path, IDENTITY, 130)


@pytest.mark.parametrize("bad", [dict(lam=.1), dict(stopped=True), dict(tag="other"), dict(identity="variant")])
def test_control_reference_refusals(tmp_path, bad):
    identity = dict(IDENTITY, variant="k1") if bad.pop("identity", None) else IDENTITY
    path = write_control(tmp_path / "control", identity, 120, **bad)
    with pytest.raises(ValueError):
        b3.verify_control(path, IDENTITY, 120)


# ---------------------------------------------------------------- train_epoch: modes, trip save, log-only control

@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(native, "R_ID", 13)
    monkeypatch.setenv("SAVE_AT_STEP_MIN_GIB", "0")


def train(out, ce_values=None, monkeypatch=None, **kwargs):
    out.mkdir()
    if ce_values is not None:
        values = iter(ce_values)
        monkeypatch.setattr(trainer, "heldout_ce", lambda *args: next(values))
    model = tiny_model()
    tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda p: (p / "tokenizer.json").write_text("{}"))
    trainer.h0.save_json(out / "run_info.json", dict(data_sha256="data", positions_sha256="positions"))
    details = trainer.train_epoch(model, None, tokenizer, [list(examples())] * 10, [examples()[1]], out, CPU,
                                  "last", .125, micro_batch=2, global_batch=4, grad_cap=True, s_cap_ratio=.5,
                                  native="B3", **kwargs)
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    return details, log


def test_progress_mode_logs_mapped_reference(tmp_path, tiny):
    ref = reference_log()
    details, log = train(tmp_path / "run", reference_ce=lambda s: b3.progress_reference_ce(ref, s, 5) + 10,
                         guard_interval=1, no_save=True)
    assert not details["stopped"] and details["step"] == 5
    assert [r["guard_reference_ce"] for r in log[1:]] == [b3.progress_reference_ce(ref, s, 5) + 10
                                                         for s in range(1, 6)]


def test_static_mode_uses_baseline(tmp_path, tiny, monkeypatch):
    details, log = train(tmp_path / "run", [1., 1.02, 1.031], monkeypatch, guard_interval=1, no_save=True)
    assert details["stopped"] and details["step"] == 2 and "guard_reference_ce" not in log[2]


def test_trip_saves_stopped_at_step(tmp_path, tiny, monkeypatch):
    out = tmp_path / "run"
    details, log = train(out, [1., 1., 1.1], monkeypatch, reference_ce=lambda s: 1.05, guard_interval=1,
                         stop_dir=b3.STOP_DIR, save_at_step=[4], required_saves=True)
    assert details["stopped"] and details["step"] == 2 and details["saved"] == "stopped_at_2"
    assert log[-1]["stopped_ce"] and log[-1]["guard_reference_ce"] == 1.05
    assert (out / "stopped_at_2/model.safetensors").is_file() and (out / "stopped_at_2/tokenizer.json").is_file()
    assert not (out / "final").exists() and not (out / "DONE").exists() and not list(out.glob("ckpt_step*"))
    stop = trainer.h0.read_json(out / "STOPPED_CE.json")
    assert stop == trainer.h0.read_json(out / "stopped_at_2/STOPPED_CE.json")
    assert (stop["step"], stop["heldout_ce"], stop["guard_reference_ce"], stop["relative_rise_limit"]) == (
        2, 1.1, 1.05, .03)
    info = trainer.h0.read_json(out / "run_info.json")
    assert info["ce_stop"] == dict(step=2, heldout_ce=1.1, guard_reference_ce=1.05, relative_rise_limit=.03,
                                   saved="stopped_at_2")
    assert info["not_reached_ce_stop"] == [4] and info["saved_steps"] == []


def test_completed_run_keeps_final_and_mid(tmp_path, tiny):
    out = tmp_path / "run"
    details, _ = train(out, reference_ce=lambda s: 100., guard_interval=1, stop_dir=b3.STOP_DIR,
                       save_at_step=[b3.mid_save_step(5)], required_saves=True)
    assert not details["stopped"] and b3.mid_save_step(5) == 4
    assert (out / "final/DONE").is_file() and (out / "ckpt_step4/DONE").is_file()
    assert not list(out.glob("stopped_at_*")) and "ce_stop" not in trainer.h0.read_json(out / "run_info.json")


def test_required_mid_save(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(trainer, "save_intermediate", lambda *args: False)
    with pytest.raises(RuntimeError, match="step-4"):
        train(tmp_path / "run", reference_ce=lambda s: 100., guard_interval=1, save_at_step=[4],
              required_saves=True)


def test_control_logs_but_never_stops(tmp_path, tiny, monkeypatch):
    details, log = train(tmp_path / "run", [1., 1., 1.1, 1.2, 1.3, 1.4], monkeypatch,
                         reference_ce=lambda s: 1., guard_interval=1, no_save=True, ce_stop=False, max_steps=5)
    assert not details["stopped"] and details["step"] == 5
    assert [r["guard_exceeded"] for r in log[1:]] == [False, True, True, True, True]
    assert not any(r["stopped_ce"] for r in log[1:])
    assert not (tmp_path / "run/STOPPED_CE.json").exists()


def test_control_save_keeps_no_save_identity(tmp_path, tiny, monkeypatch):
    """the full control saves its end weights; the run is still a no-save, log-only control."""
    out = tmp_path / "run"
    details, _ = train(out, [1.] * 6, monkeypatch, reference_ce=lambda s: 1., guard_interval=1, no_save=True,
                       ce_stop=False, control_save=True)
    assert not details["stopped"] and details["step"] == 5
    assert (out / "final/model.safetensors").is_file() and (out / "final/DONE_PARTIAL.json").is_file()
    assert trainer.h0.read_json(out / "DONE_PARTIAL.json")["step"] == 5
    assert not (out / "DONE").exists() and not list(out.glob("ckpt_step*")) and not (out / "final.tmp").exists()
    # Accepted as the candidate's control reference (no_save identity unchanged).
    trainer.h0.save_json(out / "run_info.json", dict(IDENTITY, lambda_value=0, tag="control", no_save=True,
                                                     guard_interval=1))
    b3.verify_control(out / "train_log.jsonl", IDENTITY, 5, interval=1)


def test_control_without_save_writes_no_weights(tmp_path, tiny, monkeypatch):
    out = tmp_path / "run"
    train(out, [1.] * 6, monkeypatch, reference_ce=lambda s: 1., guard_interval=1, no_save=True, ce_stop=False)
    assert not (out / "final").exists()


def test_reference_function_excludes_other_guards(tmp_path, tiny):
    (tmp_path / "x.jsonl").write_text("")
    with pytest.raises(ValueError, match="reference function"):
        train(tmp_path / "run", reference_ce=lambda s: 1., guard_reference=tmp_path / "x.jsonl", no_save=True)


# ---------------------------------------------------------------- trainguard

def test_trainguard_stall_on_progress_file(tmp_path, monkeypatch):
    from analysis.exp02 import build3_regen as b
    monkeypatch.setattr(b, "SLOW_POLL_S", 0)
    monkeypatch.setattr(b, "mem_avail_gb", lambda: 500.)
    dest, log = tmp_path / "logs", tmp_path / "train_log.jsonl"
    dest.mkdir()
    # Other files under dest (the job log) are not progress: only the training log counts.
    with pytest.raises(TimeoutError):
        b.guard(None, str(dest), [sys.executable, "-c", "import time\nwhile 1: print(1, flush=True); time.sleep(.2)"],
                gpu_check=False, stall_s=3, progress=log)
    code = f"import time,pathlib\nfor _ in range(15): pathlib.Path({str(log)!r}).touch(); time.sleep(.4)"
    b.guard(None, str(dest), [sys.executable, "-c", code], gpu_check=False, stall_s=3, progress=log)


def test_train_check_floor(tmp_path, monkeypatch):
    from analysis.exp02 import build3_regen as b
    outputs = {"df": "Avail\n  24G\n", "nvidia-smi": ""}
    monkeypatch.setattr(b.subprocess, "check_output", lambda cmd, text: outputs[cmd[0]])
    with pytest.raises(RuntimeError, match="25 GiB"):
        b.train_check("0", tmp_path, 1)
    outputs["df"] = "Avail\n  25G\n"
    b.train_check("0", tmp_path, 1)
    outputs["nvidia-smi"] = "1\n"
    with pytest.raises(RuntimeError, match="Foreign"):
        b.train_check("0", tmp_path, os.getpid())


# ---------------------------------------------------------------- entry points and launcher

@pytest.mark.parametrize("module", ["smodel.train_joint_head", "smodel.joint_head_b3"])
def test_help(module):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    text = subprocess.run([sys.executable, "-m", module, "--help"], check=True, capture_output=True, text=True,
                          cwd=REPO, env=env).stdout
    assert "--b3-variant" in text if module.endswith("train_joint_head") else "preflight" in text


def test_constants_cli():
    text = subprocess.run([sys.executable, "-m", "smodel.joint_head_b3", "constants"], check=True,
                          capture_output=True, text=True, cwd=REPO).stdout
    values = json.loads(text)
    assert values["GUARD_MODE"] == "progress" and values["S_CAP_RATIO"] == .5 and values["CONTROL_STOPS"] is False
    assert set(values["MIXES"]) == {"k1", "k2", "k2_released"}
    assert values["VARIANT"] == "k2"
    assert values["MIXES"]["k2"] == dict(arm="B3", path="build3/fix_dev/run3/build_cf",
                                       sha256="34cb62fba3a95f42da5597a9835be717277b85a466fdee79da9ae145f18a5144")


def launcher(*args, env=None, check=True):
    full = dict(os.environ, **(env or {}))
    for key in ("B3_GUARD", "B3_CONTROL_MAX_STEPS", "B3_TRAIN_ROOT", "B3_STUB_TRIP", "B3_CONTROL_SAVE"):
        if key not in (env or {}):
            full.pop(key, None)
    return subprocess.run(["bash", "scripts/build3_train.sh", *args], capture_output=True, text=True, cwd=REPO,
                          env=full, check=check)


@pytest.mark.parametrize("args, env", [(("x", "k2", "0"), {}), (("train", "k3", "0"), {}),
                                       (("train", "k2", "a"), {}), (("control", "k2", "0"), {"B3_GUARD": "static"}),
                                       (("train", "k2", "0"), {"B3_CONTROL_MAX_STEPS": "5"}),
                                       (("train", "k2", "0"), {"B3_TRAIN_ROOT": "/tmp/x"}),
                                       (("train", "k2", "0"), {"B3_GUARD": "x"}), (("train", "k2"), {}),
                                       (("train", "k2", "0"), {"B3_CONTROL_SAVE": "1"}),
                                       (("control", "k2", "0"), {"B3_CONTROL_SAVE": "yes"})])
def test_launcher_usage_errors(args, env):
    assert launcher("--dry-run", *args, env=env, check=False).returncode == 2


def test_launcher_help():
    assert "PHASE" in launcher("--help").stdout


needs_real = pytest.mark.skipif(not REAL_MIX.is_file() or not PY.is_file(), reason="needs the real step-5 mix")


@needs_real
@pytest.mark.parametrize("variant, arm, steps, mid", [("k2", "B3", 368, 276)])
def test_launcher_dry_run(variant, arm, steps, mid):
    root = TIMING / "build3/train" / arm
    if (root / "candidate").exists():
        pytest.skip("the real run exists")
    before = root.exists()
    text = launcher("--dry-run", "train", variant, "3").stdout
    assert f"{steps} optimizer steps, mid save at step {mid}" in text
    assert (f"bash scripts/gpujob3.sh b3train_train_{arm} 3 timeout --kill-after=60s 14400 env B3_CONTROL_MAX_STEPS= "
            f"B3_GUARD= B3_CONTROL_SAVE= B3_RESUME= bash scripts/build3_train.sh train {variant} 3 --allocated") in text
    assert f"build3_regen trainguard 3 {root}/logs/train {root}/candidate/train_log.jsonl" in text
    assert f"smodel.train_joint_head --native B3 --b3-variant {variant}\n" in text
    assert f"check_outputs {root}/candidate train_log.jsonl run_info.json DONE final/DONE" in text
    assert f"ckpt_step{mid}/DONE ckpt_step{mid}/model.safetensors" in text
    if not (root / "calib.json").exists():      # the real calibration refuses a second run
        text = launcher("--dry-run", "calibrate", variant, "3").stdout
        assert "timeout --kill-after=60s 1800 " in text and f"trainguard 3 {root}/logs/calibrate -" in text
        assert f"--b3-variant {variant} --calibrate" in text
    if not (root / "control").exists():         # the real control refuses a second run
        text = launcher("--dry-run", "control", variant, "3", env={"B3_CONTROL_MAX_STEPS": "120"}).stdout
        assert "--lambda-value 0 --tag control --no-save --max-steps 120" in text
        text = launcher("--dry-run", "control", variant, "3", env={"B3_CONTROL_SAVE": "1"}).stdout
        assert "--lambda-value 0 --tag control --no-save --b3-control-save\n" in text and "B3_CONTROL_SAVE=1" in text
        assert f"check_outputs {root}/control final/model.safetensors final/DONE_PARTIAL.json" in text
    text = launcher("--dry-run", "train", variant, "3", env={"B3_GUARD": "static"}).stdout
    assert "--b3-guard static" in text and "B3_GUARD=static" in text
    assert root.exists() == before


@needs_real
def test_launcher_stub_path(tmp_path):
    root = tmp_path / "B3"
    env = {"B3_TRAIN_ROOT": str(root)}
    assert "calib.json" in launcher("--stub", "train", "k2", "0", env=env, check=False).stderr  # needs calibrate
    launcher("--stub", "calibrate", "k2", "0", env=env)
    assert json.loads((root / "calib.json").read_text())["stub"]
    launcher("--stub", "control", "k2", "0", env=dict(env, B3_CONTROL_MAX_STEPS="40"))
    assert (root / "control/DONE_PARTIAL.json").is_file() and not (root / "control/final").exists()
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "calib.json").write_text("{}")
    launcher("--stub", "control", "k2", "0", env={"B3_TRAIN_ROOT": str(saved), "B3_CONTROL_SAVE": "1"})
    assert (saved / "control/final/model.safetensors").is_file() and (saved / "control/DONE_PARTIAL.json").is_file()
    text = launcher("--stub", "train", "k2", "0", env=env).stdout
    assert "B3 train done" in text and (root / "candidate/ckpt_step276/DONE").is_file()
    assert (root / "candidate/final/DONE").is_file() and (root / "logs/train/job_0.log").is_file()
    again = launcher("--stub", "train", "k2", "0", env=env, check=False)
    assert again.returncode == 1 and "already exists" in again.stderr
    # A trip: exit 3, the trip save and its record, no final/.
    trip = tmp_path / "trip"
    trip.mkdir()
    (trip / "calib.json").write_text("{}")
    result = launcher("--stub", "train", "k2", "0", env={"B3_TRAIN_ROOT": str(trip), "B3_STUB_TRIP": "120"},
                      check=False)
    assert result.returncode == 3 and "CE guard trip at step 120" in result.stderr
    assert (trip / "candidate/stopped_at_120/model.safetensors").is_file()
    assert not (trip / "candidate/final").exists()


# ---------------------------------------------------------------- real data (opt in: B3_TRAIN_REAL=1)

@pytest.mark.skipif(os.getenv("B3_TRAIN_REAL") != "1", reason="loads the real 24.7k-row mix (CPU, ~2 GB)")
@pytest.mark.parametrize("variant, steps", [("k2", 368)])
def test_real_mix(variant, steps):
    batches, guard, stats = b3.load_batches(TIMING, variant)
    assert stats["steps"] == steps and len(guard) == 256
    assert stats["data_sha256"] == b3.MIXES[variant]["sha256"]
    path, reference = b3.verify_progress_reference(TIMING)
    assert b3.progress_reference_ce(reference, 0, steps) == reference[0]
    assert b3.progress_reference_ce(reference, steps, steps) == reference[210]


# ---------------------------------------------------------------- main(): calibrate -> control -> candidate, CPU fakes

class FakeModel:
    """Enough of a tied causal LM for main() up to train_epoch; never on a device."""

    def __init__(self):
        import torch

        self.weight = torch.nn.Parameter(torch.zeros(2, 2))
        self.lm_head = SimpleNamespace(weight=self.weight)
        self.config = SimpleNamespace(use_cache=True)

    def get_input_embeddings(self):
        return SimpleNamespace(weight=self.weight)

    def to(self, *args, **kwargs):
        return self

    def train(self, *args):
        return self

    def tie_weights(self):
        pass

    def gradient_checkpointing_enable(self, **kwargs):
        pass


@pytest.fixture
def fake_main(tmp_path, monkeypatch):
    import torch
    from rtstream import format as rt_format

    timing = tmp_path / "runs/timing"
    base = timing / "b30/sft_bt_s0/final"
    base.mkdir(parents=True)
    (base / "model.safetensors").write_text("bt")
    reference = timing / b3.PROGRESS_REFERENCE
    reference.parent.mkdir(parents=True)
    reference.write_text("".join(json.dumps(dict(step=s, heldout_ce=1. + s / 1000)) + "\n" for s in range(0, 211, 10)))
    roll, teacher = examples()
    batches = [[dict(roll, id=f"r{i}"), dict(teacher, id=f"t{i}")] for i in range(36)]
    stats = dict(steps=5, data_sha256="d" * 64, positions={"survive": 1}, positions_sha256="p" * 64,
                 teacher_order_sha256="t" * 64, guard_sha256=b3.GUARD_SHA256, rows={"rollout": 36},
                 tokens={"rollout": 1}, decisions={"rollout": 2}, episodes={"rollout": 1}, padded_tokens=8,
                 mix="/mix.jsonl.gz", report_sha256="r" * 64, micro_batches=36)
    loads = []
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(b3, "load_batches", lambda t, v: (loads.append(v), batches, [], dict(stats))[1:])
    monkeypatch.setattr(b3, "verify_progress_reference",
                        lambda t: (reference, trainer.read_guard_reference(reference)))
    monkeypatch.setattr(trainer.AutoTokenizer, "from_pretrained", lambda *a, **k: SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(rt_format.Ids, "of", lambda tok: SimpleNamespace(r=native.R_ID))
    monkeypatch.setattr(trainer, "load_single_model", lambda path: FakeModel())
    monkeypatch.setattr(trainer, "calibrate", lambda *a: dict(**{"lambda": .25}, ce=1., s=1., lambda_s_over_ce=.25))
    calls = []

    def fake_epoch(model, head, tk, batches, guard, out, device, tap, coefficient, **kwargs):
        calls.append(dict(kwargs, out=out, coefficient=coefficient))
        if kwargs["no_save"]:
            write = out / "train_log.jsonl"
            write.write_text("".join(json.dumps(dict(step=s, heldout_ce=1.)) + "\n" for s in range(0, 6)))
            trainer.h0.save_json(out / "DONE_PARTIAL.json", dict(step=5, total_steps=5, stopped=False))
        reference_ce = kwargs.get("reference_ce")
        return dict(stopped=False, reference=[reference_ce(s) for s in (0, 5)] if reference_ce else None)

    monkeypatch.setattr(trainer, "train_epoch", fake_epoch)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["joint", "--native", "B3", *argv])
        trainer.main()
        return calls[-1] if calls else None

    return timing, run, calls, loads


def test_main_phases(fake_main):
    timing, run, calls, loads = fake_main
    root = timing / "build3/train/B3"
    run("--calibrate")
    calib = trainer.h0.read_json(root / "calib.json")
    assert calib["lambda"] == .25 and calib["arm"] == "B3" and calib["mix"] == "build3_k2" and calib["init"] == "BT"
    assert calib["variant"] == "k2" and calib["data_sha256"] == "d" * 64 and not calls

    control = run("--lambda-value", "0", "--tag", "control", "--no-save", "--max-steps", "3")
    assert control["coefficient"] == 0 and control["ce_stop"] is False and control["max_steps"] == 3
    assert control["save_at_step"] is None and control["guard_reference"] is None and control["s_cap_ratio"] == .5
    assert control["reference_ce"] is not None and control["out"] == root / "control"
    info = trainer.h0.read_json(root / "control/run_info.json")
    assert info["guard_mode"] == "progress (log only, lambda-zero control)" and info["guard_stops"] is False
    assert info["lambda_value"] == 0 and info["tag"] == "control" and info["no_save"] is True

    candidate = run()
    assert candidate["coefficient"] == .25 and candidate["ce_stop"] is True and candidate["save_at_step"] == [4]
    assert candidate["stop_dir"] == "stopped_at_{step}" and candidate["required_saves"] is True
    assert candidate["grad_cap"] is True and candidate["guard_interval"] == candidate["ce_log_interval"] == 10
    info = trainer.h0.read_json(root / "candidate/run_info.json")
    assert (info["guard_mode"], info["mid_save_step"], info["end_save_step"], info["total_steps"]) == (
        "progress", 4, 5, 5)
    assert info["guard_reference"] == str(timing / b3.PROGRESS_REFERENCE)
    assert info["guard_reference_sha256"] == hashlib.sha256(
        (timing / b3.PROGRESS_REFERENCE).read_bytes()).hexdigest()
    assert info["s_cap_ratio"] == .5 and info["lambda_value"] == .25 and info["git_commit"]
    assert info["progress_mapping"].startswith("s x 216 / 5")
    # 0 -> reference step 0; 5 -> 216, held at 210.
    assert [candidate["reference_ce"](s) for s in (0, 1, 5)] == pytest.approx([1., 1. + 43.2 / 1000, 1.21])


def test_main_control_save(fake_main):
    timing, run, calls, loads = fake_main
    run("--calibrate")
    control = run("--lambda-value", "0", "--tag", "control", "--no-save", "--b3-control-save")
    assert control["control_save"] is True and control["no_save"] is True and control["save_at_step"] is None
    info = trainer.h0.read_json(timing / "build3/train/B3/control/run_info.json")
    assert info["control_save"] is True and info["no_save"] is True
    assert run("--b3-guard", "control")["guard_reference"] == timing / "build3/train/B3/control/train_log.jsonl"
    assert "control_save" not in calls[-1]


@pytest.mark.parametrize("variant, arm", [("k1", "B3k1"), ("k2_released", "B3released")])
def test_main_guard_modes_and_variant(fake_main, variant, arm):
    timing, run, calls, loads = fake_main
    root = timing / "build3/train/B3"
    run("--calibrate")
    with pytest.raises(FileNotFoundError):
        run("--b3-guard", "control")             # no control run yet
    run("--lambda-value", "0", "--tag", "control", "--no-save")
    set_aside(root / "candidate")
    mode = run("--b3-guard", "control")
    assert mode["guard_reference"] == root / "control/train_log.jsonl" and mode["reference_ce"] is None
    info = trainer.h0.read_json(root / "candidate/run_info.json")
    assert info["guard_mode"] == "control" and info["guard_reference_sha256"] == hashlib.sha256(
        (root / "control/train_log.jsonl").read_bytes()).hexdigest()
    set_aside(root / "candidate")
    mode = run("--b3-guard", "static")
    assert mode["guard_reference"] is None and mode["reference_ce"] is None
    assert trainer.h0.read_json(root / "candidate/run_info.json")["guard_reference_sha256"] is None
    with pytest.raises(FileNotFoundError):
        run("--b3-variant", variant)                # its own calibration is required
    run("--b3-variant", variant, "--calibrate")
    candidate = run("--b3-variant", variant)
    assert loads[-1] == variant and candidate["out"] == timing / "build3/train" / arm / "candidate"
    # calls[-2] is the k2 static-mode run: only the guard-mode keys differ besides the output.
    mode_keys = ("out", "reference_ce", "baseline_reference", "baseline_rel_tol")
    assert {k: v for k, v in candidate.items() if k not in mode_keys} == {
        k: v for k, v in calls[-2].items() if k not in mode_keys}
    assert candidate["baseline_reference"] == 1. and "baseline_reference" not in calls[-2]


@pytest.mark.parametrize("argv", [["--save-at-step", "3"], ["--max-steps", "4"],
                                  ["--lambda-value", "0", "--tag", "control", "--no-save", "--max-steps", "6"]])
def test_main_refuses_save_and_step_overrides(fake_main, argv, capsys):
    timing, run, calls, loads = fake_main
    run("--calibrate")
    with pytest.raises(SystemExit) as exc:
        run(*argv)
    assert exc.value.code == 2


def set_aside(path):
    """Rename a finished scratch run aside (nothing is deleted)."""
    n = 0
    while path.with_name(f"{path.name}.aside{n}").exists():
        n += 1
    path.rename(path.with_name(f"{path.name}.aside{n}"))


# ---------------------------------------------------------------- step-0 check against the progress reference

def test_step0_check_passes_and_is_recorded(tmp_path, tiny, monkeypatch):
    out = tmp_path / "run"
    details, log = train(out, [1.0009] + [1.] * 5, monkeypatch, reference_ce=lambda s: 1., guard_interval=1,
                         no_save=True, baseline_reference=1., baseline_rel_tol=b3.STEP0_REL_TOL)
    assert details["step"] == 5 and not details["stopped"]
    check = trainer.h0.read_json(out / "run_info.json")["step0_check"]
    assert check["passed"] and check["heldout_ce"] == 1.0009 and check["reference_ce"] == 1.
    assert check["relative_difference"] == pytest.approx(9e-4) and check["tolerance"] == 1e-3


@pytest.mark.parametrize("measured", [1.0011, .9989])
def test_step0_check_refuses_before_step_one(tmp_path, tiny, monkeypatch, measured):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Stopped before step 1") as exc:
        train(out, [measured, 1.], monkeypatch, reference_ce=lambda s: 1., guard_interval=1,
              stop_dir=b3.STOP_DIR, save_at_step=[4], required_saves=True, baseline_reference=1.,
              baseline_rel_tol=b3.STEP0_REL_TOL)
    assert f"{measured:.6f}" in str(exc.value) and "1.000000" in str(exc.value)
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [0]
    info = trainer.h0.read_json(out / "run_info.json")
    assert info["step0_check"]["passed"] is False and info["step0_check"]["heldout_ce"] == measured
    assert info["step0_check"]["reference_ce"] == 1. and info["saved_steps"] == []
    assert not any(p.is_dir() for p in out.iterdir()) and not (out / "STOPPED_CE.json").exists()


def test_main_passes_step0_reference_in_progress_mode_only(fake_main):
    timing, run, calls, loads = fake_main
    root = timing / "build3/train/B3"
    run("--calibrate")
    control = run("--lambda-value", "0", "--tag", "control", "--no-save")
    candidate = run()
    for call in (control, candidate):
        assert call["baseline_reference"] == 1. and call["baseline_rel_tol"] == 1e-3
    for mode in ("static", "control"):
        set_aside(root / "candidate")
        assert "baseline_reference" not in run("--b3-guard", mode)


@needs_real
def test_obsolete_k1_refuses():
    """the step-5 k1 mix is obsolete; the k1 variant refuses until a k=1 build of the current mix."""
    assert b3.MIXES["k1"].get("obsolete")
    with pytest.raises(ValueError, match="obsolete"):
        b3.mix_report(TIMING, "k1")
    assert launcher("--dry-run", "train", "k1", "3", check=False).returncode != 0


# ---------------------------------------------------------------- resume (robustness only)

def resumable(out, monkeypatch, *, fail_at=None, resume=False, n=16, resume_every=3):
    """8 optimizer steps (16 micro-batches of 2, accumulation 2), guard every 2, mid save at 6, state every 3."""
    if not resume:
        out.mkdir()
        trainer.h0.save_json(out / "run_info.json", dict(data_sha256="data"))
    calls = [0]
    real = trainer.forward_losses

    def counting(*args, **kwargs):
        calls[0] += 1
        if fail_at is not None and calls[0] == fail_at:
            raise RuntimeError("simulated memory stop")
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer, "forward_losses", counting)
    tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda p: (p / "tokenizer.json").write_text("{}"))
    return trainer.train_epoch(tiny_model(), None, tokenizer, [list(examples())] * n, [examples()[1]], out, CPU,
                               "last", .125, micro_batch=2, global_batch=4, grad_cap=True, s_cap_ratio=.5,
                               native="B3", guard_interval=2, reference_ce=lambda s: 100., stop_dir=b3.STOP_DIR,
                               save_at_step=[6], required_saves=True, resume_every=resume_every, resume=resume)


def log_rows(out, drop=("wall", "step_wall")):
    return [{k: v for k, v in json.loads(line).items() if k not in drop}
            for line in (out / "train_log.jsonl").read_text().splitlines()]


@pytest.fixture
def resume_env(tiny, monkeypatch):
    monkeypatch.setattr(trainer, "RESUME_MIN_GIB", 0)


def test_resume_matches_uninterrupted(tmp_path, resume_env, monkeypatch):
    from safetensors.torch import load_file

    whole, cut = tmp_path / "whole", tmp_path / "cut"
    resumable(whole, monkeypatch)
    # Forward calls: 1 for the step-0 baseline, 2 per step, 1 per guard evaluation (steps 2, 4, ...): call 12
    # is inside step 5. The last state is step 3; step 4 is logged and must be redone.
    with pytest.raises(RuntimeError, match="simulated"):
        resumable(cut, monkeypatch, fail_at=12)
    assert [r["step"] for r in log_rows(cut)] == [0, 1, 2, 3, 4]
    assert json.loads((cut / "resume/log.jsonl").read_text().splitlines()[-1])["step"] == 3
    details = resumable(cut, monkeypatch, resume=True)
    assert not details["stopped"] and details["step"] == 8
    assert log_rows(cut) == log_rows(whole)          # CPU: bit-identical losses, norms, LR, guard CE
    for name in ("final/model.safetensors", "ckpt_step6/model.safetensors"):
        a, b = load_file(whole / name), load_file(cut / name)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    info = trainer.h0.read_json(cut / "run_info.json")
    assert info["saved_steps"] == [6] and info["resumes"][0]["from_step"] == 3
    assert info["resumes"][0]["dropped_log_lines"] == 1
    check = info["resumes"][0]["first_guard_check"]
    assert check["step"] == 4 and check["passed"] is True and check["relative_difference"] == 0
    states = [json.loads(line) for line in (cut / "resume/log.jsonl").read_text().splitlines()]
    assert [s["step"] for s in states] == [3, 6] and all(s["saved"] for s in states)
    assert (cut / "resume/state.pt").is_file() and not (cut / "resume/state.pt.tmp").exists()


def test_resume_after_the_mid_save(tmp_path, resume_env, monkeypatch):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError):
        resumable(out, monkeypatch, fail_at=19)      # inside step 8; states at 3 and 6, mid save at 6 done
    resumable(out, monkeypatch, resume=True)
    info = trainer.h0.read_json(out / "run_info.json")
    assert info["saved_steps"] == [6] and info["resumes"][0]["from_step"] == 6
    assert (out / "final/DONE").is_file() and [r["step"] for r in log_rows(out)] == list(range(9))


def test_resume_check_stops_on_mismatch(tmp_path, resume_env, monkeypatch):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="simulated"):
        resumable(out, monkeypatch, fail_at=12)
    rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    rows[4]["heldout_ce"] *= 1.002                      # the stopped run's step-4 guard CE, off by 0.2%
    (out / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(RuntimeError, match="Resume check failed at step 4"):
        resumable(out, monkeypatch, resume=True)
    check = trainer.h0.read_json(out / "run_info.json")["resumes"][0]["first_guard_check"]
    assert check["passed"] is False and check["relative_difference"] == pytest.approx(.002 / 1.002, rel=1e-6)


def test_resume_check_without_a_stopped_value(tmp_path, resume_env, monkeypatch):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError):
        resumable(out, monkeypatch, fail_at=11)        # inside the step-4 guard: step 4 never logged
    resumable(out, monkeypatch, resume=True)
    check = trainer.h0.read_json(out / "run_info.json")["resumes"][0]["first_guard_check"]
    assert check["step"] == 4 and check["passed"] is None and check["stopped_run_heldout_ce"] is None


def test_resume_state_reserves_the_next_save(tmp_path, tiny, monkeypatch):
    model = tiny_model()
    estimate = trainer.resume_estimate(model)
    save = sum(p.numel() * 2 for p in model.parameters())
    monkeypatch.setattr(trainer, "RESUME_MIN_GIB", 0)
    for free, saved in ((estimate + save - 1, False), (estimate + save + 1, True)):
        monkeypatch.setattr(trainer.shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
        out = tmp_path / f"r{saved}"
        out.mkdir()
        optimizer = torch.optim.AdamW(model.parameters())
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.)
        entry = trainer.save_resume(out, model, optimizer, schedule, CPU, step=3, capped_steps=0, wall=1.)
        assert entry["saved"] is saved and (out / "resume/state.pt").exists() is saved


def test_resume_state_skipped_when_disk_low(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(trainer, "RESUME_MIN_GIB", 10 ** 9)
    out = tmp_path / "run"
    details = resumable(out, monkeypatch)
    assert not details["stopped"] and not (out / "resume/state.pt").exists()
    states = [json.loads(line) for line in (out / "resume/log.jsonl").read_text().splitlines()]
    assert [s["saved"] for s in states] == [False, False] and "free disk" in states[0]["reason"]


def test_resume_refusals(tmp_path, resume_env, monkeypatch):
    out = tmp_path / "run"
    with pytest.raises(RuntimeError):
        resumable(out, monkeypatch, fail_at=11)
    info = trainer.h0.read_json(out / "run_info.json")
    trainer.h0.save_json(out / "run_info.json", dict(info, git_commit="other"))
    with pytest.raises(ValueError, match="code commit"):
        resumable(out, monkeypatch, resume=True)
    trainer.h0.save_json(out / "run_info.json", info)
    log = (out / "train_log.jsonl").read_text().splitlines()
    (out / "train_log.jsonl").write_text("\n".join(log[:2] + log[3:]) + "\n")     # step 2 missing
    with pytest.raises(ValueError, match="not all logged"):
        resumable(out, monkeypatch, resume=True)


def test_main_resume(fake_main):
    timing, run, calls, loads = fake_main
    root = timing / "build3/train/B3"
    run("--calibrate")
    candidate = run()
    assert candidate["resume_every"] == b3.RESUME_EVERY == 40 and candidate["resume"] is False
    assert trainer.h0.read_json(root / "candidate/run_info.json")["resume_every"] == 40
    with pytest.raises(ValueError, match="state.pt"):
        run("--b3-resume")
    (root / "candidate/resume").mkdir()
    (root / "candidate/resume/state.pt").write_text("x")
    info = trainer.h0.read_json(root / "candidate/run_info.json")
    trainer.h0.save_json(root / "candidate/run_info.json", dict(info, saved_steps=[4], resumes=[]))
    resumed = run("--b3-resume")
    assert resumed["resume"] is True and resumed["save_at_step"] == [4] and resumed["ce_stop"] is True
    kept = trainer.h0.read_json(root / "candidate/run_info.json")
    assert kept["saved_steps"] == [4] and kept["resumes"] == []        # train_epoch (faked here) appends
    trainer.h0.save_json(root / "candidate/run_info.json", dict(info, lambda_value=.5))
    with pytest.raises(ValueError, match="lambda_value"):
        run("--b3-resume")
    with pytest.raises(SystemExit):
        run("--lambda-value", "0", "--tag", "control", "--no-save", "--b3-resume")
    (root / "candidate/STOPPED_CE.json").write_text("{}")
    trainer.h0.save_json(root / "candidate/run_info.json", info)
    with pytest.raises(ValueError, match="nothing to resume"):
        run("--b3-resume")


@needs_real
def test_launcher_resume(tmp_path):
    root = tmp_path / "B3"
    env = {"B3_TRAIN_ROOT": str(root)}
    launcher("--stub", "calibrate", "k2", "0", env=env)
    assert launcher("--stub", "train", "k2", "0", env=dict(env, B3_RESUME="1"), check=False).returncode == 1
    out = root / "candidate"
    (out / "resume").mkdir(parents=True)
    (out / "train_log.jsonl").write_text("".join(json.dumps(dict(step=s)) + "\n" for s in range(81)))
    (out / "resume/state.pt").write_text(json.dumps(dict(step=80)))
    assert "already exists" in launcher("--stub", "train", "k2", "0", env=env, check=False).stderr
    launcher("--stub", "train", "k2", "0", env=dict(env, B3_RESUME="1"))
    steps = [json.loads(line)["step"] for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert steps == list(range(369)) and (out / "final/DONE").is_file()
    again = launcher("--stub", "train", "k2", "0", env=dict(env, B3_RESUME="1"), check=False)
    assert again.returncode == 1 and "Nothing to resume" in again.stderr
    text = launcher("--dry-run", "train", "k2", "3", env={"B3_RESUME": "1", "B3_GUARD": "control"}).stdout
    assert "--b3-resume" in text and "B3_RESUME=1" in text
    assert launcher("--dry-run", "control", "k2", "3", env={"B3_RESUME": "1"}, check=False).returncode == 2


# ---------------------------------------------------------------- host start rule and the auto-resume loop

def test_host_rule_slope():
    sys.path.insert(0, str(REPO / "scripts"))
    import build3_host_rule as rule

    samples = [(0., 300e9), (300., 290e9), (600., 270e9)]
    assert rule.slope_gb_per_min(samples, 600) == pytest.approx(3.)       # 30 GB in 10 min
    assert rule.slope_gb_per_min(samples, 900) is None                    # window not yet full
    assert rule.slope_gb_per_min([(0., 300e9), (600., 301e9)], 600) < 0   # rising
    assert rule.memwatch_ok(Path("/nonexistent"), 100.) is False


def test_host_rule_cli(tmp_path):
    watch = tmp_path / "status.json"
    watch.write_text(json.dumps({"can_start": True, "unix": 4e9}))
    fast = ["--memwatch", str(watch), "--min-gib", "0", "--window", "0.3", "--hold", "0.2", "--poll", "0.05"]
    rule = [sys.executable, str(REPO / "scripts/build3_host_rule.py")]
    done = subprocess.run(rule + fast + ["--max-wait", "10", "--drop-gb-per-min", "1e9"], capture_output=True,
                          text=True)
    assert done.returncode == 0 and "host rule ok" in done.stdout
    watch.write_text(json.dumps({"can_start": False, "unix": 4e9}))
    late = subprocess.run(rule + fast + ["--max-wait", "0.5"], capture_output=True, text=True)
    assert late.returncode == 1 and "memwatch" in late.stdout


def auto_tree(tmp_path, codes, *, arm="B3"):
    """A copy of the auto script with a fake launcher that exits with `codes` in turn (writing a state on 75)."""
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    for name in ("build3_train_auto.sh", "build3_host_rule.py", "lib.sh"):
        (tree / "scripts" / name).write_text((REPO / "scripts" / name).read_text())
    (tree / "COMMIT").write_text("x\n")
    storage = tmp_path / "storage"
    out = storage / "runs/timing/build3/train" / arm / "candidate"
    (tree / "scripts/build3_train.sh").write_text(f"""#!/usr/bin/env bash
n=$(cat {tmp_path}/n 2>/dev/null || echo 0); echo $((n + 1)) > {tmp_path}/n
codes=({' '.join(map(str, codes))}); rc=${{codes[$n]}}
echo "$n resume=${{B3_RESUME:-}} guard=${{B3_GUARD:-}}" >> {tmp_path}/calls
mkdir -p {out}/resume
[[ $rc == 75 && $n -gt 0 ]] && echo state > {out}/resume/state.pt
exit $rc
""")
    watch = tmp_path / "status.json"
    watch.write_text(json.dumps({"can_start": True, "unix": 4e9}))
    env = dict(os.environ, RTSTREAM_ROOT=str(storage), B3_GUARD="control",
               B3_HOST_RULE_ARGS=f"--memwatch {watch} --min-gib 0 --window 0.1 --hold 0 --poll 0.05 "
                                 "--drop-gb-per-min 1e9")
    env.pop("B3_RESUME", None)
    return tree, env, out


@pytest.mark.parametrize("variant, arm", [("k2", "B3"), ("k2_released", "B3released")])
def test_auto_resumes_after_memory_stops(tmp_path, variant, arm):
    tree, env, out = auto_tree(tmp_path, [75, 75, 75, 0], arm=arm)
    result = subprocess.run(["bash", str(tree / "scripts/build3_train_auto.sh"), variant, "3"], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    # 1st stop before any state: moved aside, fresh start; then two resumes.
    assert calls == ["0 resume= guard=control", "1 resume= guard=control", "2 resume=1 guard=control",
                     "3 resume=1 guard=control"]
    assert (out.parent / "candidate_memstop_1").is_dir()
    log = (out.parent / "logs/auto.log").read_text()
    assert "fresh start 1 of 5" in log and "resume 3 of 5" in log and "DONE" in log


def test_auto_gives_up_and_stops_on_trip(tmp_path):
    tree, env, out = auto_tree(tmp_path / "a", [3])
    assert subprocess.run(["bash", str(tree / "scripts/build3_train_auto.sh"), "k2", "3"], env=env,
                          capture_output=True, text=True).returncode == 3
    tree, env, out = auto_tree(tmp_path / "b", [75] * 8)
    result = subprocess.run(["bash", str(tree / "scripts/build3_train_auto.sh"), "k2", "3"], env=dict(
        env, B3_RESUME_MAX="2"), capture_output=True, text=True)
    assert result.returncode == 75 and "GIVE_UP" in result.stdout
    assert len((tmp_path / "b/calls").read_text().splitlines()) == 3
