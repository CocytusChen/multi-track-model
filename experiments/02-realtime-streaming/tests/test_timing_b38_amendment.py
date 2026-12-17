"""CPU checks for the one registered B38 qualification exception."""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from analysis.exp02 import timing_b38_read as native, timing_b38_report as report

AMENDMENT = (native.rtpaths.EXPERIMENT_DIR / native.AMENDMENT_PATH,
             "943eba8a75a71f4b00bca4645a0cbbdb67a6d0f645c4795fadeb0ac6a5613ac9")
HEADER = f"AMENDED-QUALIFICATION READ (decided after seeing gates; see {native.AMENDMENT_PATH})\n"


@pytest.mark.parametrize("arm,digest", [
    ("N1c", "0806bf28b3786b91977085d91f7053f0787cf9ecf76f041eed9a14d3a162f2cf"),
    ("N1d160", "34cac7749241c0545a90a8643aaf66a336591e9708414105b0415966f572f29e"),
])
def test_original_waiver_header(arm, digest, tmp_path, monkeypatch):
    acceptance = Path(__file__).parent / f"data/{arm.lower()}_smoke_acceptance.json"
    if not acceptance.is_file():
        pytest.skip(f"requires the unreleased, byte-exact {arm} smoke acceptance fixture")
    record = native.h0.read_json(acceptance)
    assert ("limit_disclosure" in record) == (arm == "N1d160")
    assert native.check_waiver(record["diagnosis_conditions"], record) == record["failed_conditions"]
    monkeypatch.setattr(native, "verify_smoke", lambda *args: record)
    registration = {}
    if arm == "N1c":
        registration["qualification_header"] = HEADER.replace(str(native.AMENDMENT_PATH),
                                                              str(native.AMENDMENT_ARCHIVE_PATH)).rstrip()
    registered, _ = native.verified_read(tmp_path, registration)
    assert hashlib.sha256((registered["qualification_header"] + "\n").encode()).hexdigest() == digest


@pytest.mark.parametrize("arm", ["N1c", "N1d160"])
@pytest.mark.skipif(os.getenv("N1D_REAL") != "1", reason="requires the historical smoke and diagnosis")
def test_original_receipts(arm, tmp_path):
    source = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing/b38" / arm / "read"
    fixture = Path(__file__).parent / f"data/{arm.lower()}_smoke_acceptance.json"
    if not fixture.is_file():
        pytest.skip(f"requires the unreleased, byte-exact {arm} smoke acceptance fixture")
    for name in ("smoke.json", "smoke_diagnosis.json"):
        shutil.copyfile(source / name, tmp_path / name)
    shutil.copyfile(fixture, tmp_path / "smoke_acceptance.json")
    smoke = native.h0.read_json(tmp_path / "smoke.json")
    registration = {k: v for k, v in smoke.items() if k not in ("passed", "absolute_tolerance", "traces")}
    registered, record = native.verified_read(tmp_path, registration)
    assert record == native.h0.read_json(fixture)
    original = native.h0.read_json(tmp_path / "smoke_diagnosis.json")
    report, diagnosis = native.summarize(original["steps"], registration, rule="v1")
    native.write_once(tmp_path / "recreated_smoke.json", report)
    native.write_once(tmp_path / "recreated_diagnosis.json", dict(diagnosis, smoke_sha256=record["smoke_sha256"]))
    assert native.h0.sha256(tmp_path / "recreated_smoke.json") == record["smoke_sha256"]
    assert native.h0.sha256(tmp_path / "recreated_diagnosis.json") == record["diagnosis_sha256"]
    native.write_once(tmp_path / "prediction.json", registered)
    for name in ("smoke.json", "smoke_diagnosis.json", "smoke_acceptance.json", "prediction.json"):
        assert (tmp_path / name).read_bytes() == (source / name).read_bytes()
    if arm == "N1c":
        shutil.copyfile(source / "keep_rule.txt", tmp_path / "keep_rule.txt")
        native.verify_primary(tmp_path, registered)


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "runs/timing/b38/N1c"
    root.mkdir(parents=True)
    record = native.h0.read_json(AMENDMENT[0])
    job = {key: record[key] for key in ("model_sha256", "manifest_sha256")}
    monkeypatch.setattr(native.joint.h1_fit, "feature_manifest", lambda *a: {})
    monkeypatch.setattr(native.joint, "completed_extraction", lambda *a, **kw: job)
    metrics = record["bias_zero_metrics"]
    point = dict(metrics=metrics, gates=native.gates.arrival.gate_flags(metrics), bias=0.)
    sweep = dict(operating_points=[point], bias_zero=point, qualifies=False)
    native.h0.save_json(root.parent / "b38gates.json", dict(
        schedules={"unrestricted": {"N1c": sweep}}, jobs={"N1c": job}, manifest_sha256=job["manifest_sha256"]))
    return root


def test_explicit_amendment_only(root, monkeypatch):
    path, digest = AMENDMENT
    monkeypatch.setenv("B38_AMENDMENT", str(path))
    monkeypatch.setenv("B38_AMENDMENT_SHA256", digest)
    with pytest.raises(ValueError, match="N1c DOES NOT QUALIFY at bias zero"):
        native.prediction(root)
    with pytest.raises(ValueError, match="sha256"):
        native.prediction(root, (path, "0" * 64))
    copy = root / path.name
    copy.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen N1c digest"):
        native.prediction(root, (copy, native.h0.sha256(copy)))
    assert native.prediction(root, native.amendment_from_env())["qualification"] == "amended"


@pytest.mark.parametrize("key,value", [
    ("arm", "N2c"), ("schedule", "restricted"), ("bias", 1), ("bias", False),
    ("model_sha256", "0" * 64), ("manifest_sha256", "0" * 64),
    ("decided_after_gates", False), ("decided_after_gates", None), ("decided_after_gates", 1),
    ("label", "pre-registered"), ("bias_zero_metrics", "ulp"),
])
def test_amendment_field_mismatch(root, monkeypatch, key, value):
    data = native.h0.read_json(AMENDMENT[0])
    if value == "ulp":
        metrics = data[key]
        metrics["post_r_wake"] = math.nextafter(metrics["post_r_wake"], math.inf)
    elif value is None:
        del data[key]
    else:
        data[key] = value
    path = root / "amendment.json"
    native.h0.save_json(path, data)
    digest = native.h0.sha256(path)
    monkeypatch.setattr(native, "AMENDMENT_SHA256", digest)
    with pytest.raises(ValueError, match=key):
        native.prediction(root, (path, digest))


def test_pre_registered_unchanged(root):
    path = root.parent / "b38gates.json"
    table = native.h0.read_json(path)
    sweep = table["schedules"]["unrestricted"]["N1c"]
    point = sweep["bias_zero"]
    point["metrics"].update(post_r_wake=.7, mid_uncorrected=7.5)
    sweep.update(qualifies=True, operating_points=[point])
    native.h0.save_json(path, table)
    job = table["jobs"]["N1c"]
    assert native.prediction(root) == native.prediction(root, AMENDMENT) == dict(
        arm="N1c", schedule="unrestricted", bias=0, features=job, model_sha256=job["model_sha256"],
        keep_rule=native.read.KEEP_RULE, predicted=native.gates.display(point), qualification="pre-registered")


def failed_v1_smoke(out, registration, steps):
    """Reconstruct a historical receipt without giving the launcher a v1 switch."""
    smoke, diagnosis = native.summarize(steps, registration, rule="v1")
    assert not smoke["passed"] and "smoke_rule" not in smoke
    out.mkdir()
    native.write_once(out / "smoke.json", smoke)
    native.write_once(out / "smoke_diagnosis.json", dict(diagnosis, smoke_sha256=native.h0.sha256(out / "smoke.json")))


def test_amended_receipts_and_acceptance(root, monkeypatch, capsys):
    pytest.importorskip("vllm")
    registration = native.prediction(root, AMENDMENT)
    out = root / "read"
    steps = [dict(item=str(item), index=i, masked=False, offline_p=.12, online_p=.12, abs_error=0.)
             for item in range(5) for i in range(16)]
    steps[3].update(online_p=.16, abs_error=.04)
    failed_v1_smoke(out, registration, steps)
    monkeypatch.setenv("RTSTREAM_ROOT", str(root.parents[3]))
    monkeypatch.setenv("B38_AMENDMENT", str(AMENDMENT[0]))
    monkeypatch.setenv("B38_AMENDMENT_SHA256", AMENDMENT[1])
    monkeypatch.setattr(sys, "argv", ["timing_b38_read", "smoke-diagnose", "N1c"])
    capsys.readouterr()
    native.main()
    diagnosis = json.loads(capsys.readouterr().out)
    assert diagnosis["label"] == registration["label"] and diagnosis["conditions"]["auto_accept"]
    assert "steps" not in diagnosis and not (out / "smoke_acceptance.json").exists()
    approval = SimpleNamespace(approved_by="test", reason="one exception", max_error_limit=.046,
                               diagnosis=out / "smoke_diagnosis.json")
    native.verify_smoke(out, registration, approval=approval)
    native.prepare_read(root, registration, False)
    record = native.h0.read_json(AMENDMENT[0])
    for name in ("smoke", "smoke_diagnosis", "smoke_acceptance", "prediction"):
        receipt = native.h0.read_json(out / f"{name}.json")
        assert receipt["label"] == record["label"] and receipt["amendment_sha256"] == AMENDMENT[1]
    assert receipt == registration and receipt["qualification"] == "amended"
    assert receipt["failed_gates"] == ["post_r_wake", "mid_uncorrected"]
    for key in ("original_rule", "amended_rule", "decided_after_gates", "decided_by", "rationale"):
        assert receipt[key] == record[key]
    monkeypatch.setattr(sys, "argv", ["timing_b38_read", "checks", "N1c"])
    (out / "keep_rule.txt").write_text(HEADER + "GATE PASS\n")
    native.main()
    assert record["label"] in capsys.readouterr().err
    (out / "keep_rule.txt").write_text("GATE PASS\n")
    with pytest.raises(ValueError, match="header"):
        native.main()
    with pytest.raises(ValueError, match="header"):
        native.prepare_read(root, registration, True)
    path = out / "smoke_acceptance.json"
    native.h0.save_json(path, dict(native.h0.read_json(path), label="wrong"))
    with pytest.raises(ValueError, match="acceptance"):
        native.verify_smoke(out, registration)


@pytest.mark.parametrize("missing", ["B38_AMENDMENT", "B38_AMENDMENT_SHA256"])
def test_launcher_requires_pair(tmp_path, missing):
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), B38_AMENDMENT=str(AMENDMENT[0]), B38_AMENDMENT_SHA256=AMENDMENT[1])
    del env[missing]
    result = subprocess.run(["bash", "scripts/timing_b38.sh", "smoke", "N1c"], env=env, capture_output=True, text=True)
    assert result.returncode == 2 and missing in result.stderr and not list(tmp_path.iterdir())


def accept_waiver(root, registration, monkeypatch, *, raised=False):
    out = root / "read"
    pytest.importorskip("vllm")
    steps = [dict(item=str(item), index=i, masked=False, offline_p=.12, online_p=.12, abs_error=0.)
             for item in range(5) for i in range(32)]
    for i in (3, 35):
        steps[i].update(online_p=.16, abs_error=.04)
    if raised:
        steps[3].update(online_p=.17, abs_error=.05)
    failed_v1_smoke(out, registration, steps)
    monkeypatch.setenv("RTSTREAM_ROOT", str(root.parents[3]))
    monkeypatch.setenv("B38_AMENDMENT", str(AMENDMENT[0]))
    monkeypatch.setenv("B38_AMENDMENT_SHA256", AMENDMENT[1])
    diagnosis = out / "smoke_diagnosis.json"
    args = ["timing_b38_read", "accept-smoke", "N1c", "--approved-by", "reviewer",
            "--reason", "reviewed", "--diagnosis", str(diagnosis), "--waive-reason", "low trace means"]
    if raised:
        args += ["--max-error-limit", ".06", "--waive", "threshold_side,single_isolated,within_limit",
                 "--limit-disclosure", "Raised after review."]
    else:
        args += ["--max-error-limit", ".046", "--waive", "threshold_side,single_isolated"]
    monkeypatch.setattr(sys, "argv", args)
    native.main()


def test_waiver_receipt_and_tampering(root, monkeypatch):
    registration = native.prediction(root, AMENDMENT)
    out = root / "read"
    accept_waiver(root, registration, monkeypatch)
    path = out / "smoke_acceptance.json"
    record = native.h0.read_json(path)
    assert record["waived"] == record["failed_conditions"] == ["single_isolated", "threshold_side"]
    assert record["waive_reason"] == "low trace means" and record["approved_by"] == "reviewer"
    assert record["reason"] == "reviewed" and record["max_error_limit"] == .046
    assert record["diagnosis_sha256"] == native.h0.sha256(out / "smoke_diagnosis.json")
    native.prepare_read(root, registration, False)
    header = native.h0.read_json(out / "prediction.json")["qualification_header"]
    (out / "keep_rule.txt").write_text(header + "\nGATE PASS\n")
    monkeypatch.setattr(sys, "argv", ["timing_b38_read", "checks", "N1c"])
    native.main()
    (out / "full.DONE").write_text(registration["model_sha256"])
    native.prepare_read(root, registration, True)
    assert (root / "read_s23/prediction.json").read_bytes() == (out / "prediction.json").read_bytes()
    (out / "keep_rule.txt").write_text(HEADER + "GATE PASS\n")
    with pytest.raises(ValueError, match="header"):
        native.main()
    for edit in (dict(waived=["single_isolated"]), dict(waived=list(reversed(record["waived"]))),
                 dict(waive_reason=" "), dict(failed_conditions=[])):
        native.h0.save_json(path, dict(record, **edit))
        with pytest.raises(ValueError, match="waiver|acceptance"):
            native.prepare_read(root, registration, False)
        with pytest.raises(ValueError, match="waiver|acceptance"):
            native.main()


@pytest.mark.parametrize("waiver", [False, True, "raised"])
def test_amended_keep_rule_and_report(tmp_path, root, monkeypatch, waiver):
    registration = native.prediction(root, AMENDMENT)
    out = root / "read"
    header = HEADER
    if waiver:
        raised = waiver == "raised"
        accept_waiver(root, registration, monkeypatch, raised=raised)
        header += "SMOKE ACCEPTED WITH WAIVED CONDITIONS: single_isolated, threshold_side"
        if raised:
            header += ", within_limit"
        header += " (approved by reviewer; reason: low trace means)\n"
        if raised:
            header += "MAX-ERROR LIMIT RAISED AFTER SEEING THE RESULT: Raised after review.\n"
    else:
        monkeypatch.setattr(native, "verify_smoke", lambda *args: None)
    native.prepare_read(root, registration, False)
    # Exercise the actual launcher with a fake worker, GPU query and read driver.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("timing_b38.sh", "lib.sh"):
        shutil.copyfile(Path("scripts") / name, scripts / name)
    (scripts / "timing_rl_readck.sh").write_text('[[ "$READ_SEEDS" == "0 1" ]]\n')
    worker = tmp_path / "venvs/vllm/bin/python"
    worker.parent.mkdir(parents=True)
    worker.write_text("""#!/bin/bash
set -euo pipefail
[[ -n "$B38_AMENDMENT" && -n "$B38_AMENDMENT_SHA256" ]]
case "$1" in
    -c) exec "$TEST_PYTHON" "$@" ;;
    -m) if [[ "$3" == misses ]]; then echo "Native [r] misses / steps = 1 / 4 (miss rate 25.00000000%)."
        else [[ "$*" == "-m analysis.exp02.timing_b38_read verify N1c" ]]; fi ;;
    scripts/timing_rl_gate.py) printf '%s' "$BODY"; exit 1 ;;
    *) exit 2 ;;
esac
""")
    query = worker.with_name("nvidia-smi")
    query.write_text('#!/bin/bash\n[[ "$*" == "-i 99" ]]\n')
    for exe in (worker, query):
        exe.chmod(0o700)
    contexts = {("v2", "id"): dict(dataset="v2", spec=dict(id="id", units=["Question?"]))}
    scores = [dict(suite="v2", id="id", seed=i, too_late=False, openings=[1]) for i in (0, 1)]
    candidate = {key: {"rate": .5} for key in (*report.gate.FULL_RULES, "too_late")}
    body = report.metrics(candidate, scores, contexts)["keep_rule"]
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), PATH=f"{worker.parent}:{os.environ['PATH']}", GPUS="99",
               B38_AMENDMENT=str(AMENDMENT[0]), B38_AMENDMENT_SHA256=AMENDMENT[1], TEST_PYTHON=sys.executable,
               BODY=body, READ_SEEDS="0 1", VLLM_PYTHON=str(worker))
    subprocess.run(["bash", str(scripts / "timing_b38.sh"), "read", "N1c"], env=env, check=True)
    monkeypatch.setattr(native, "read_misses", lambda *args: dict(misses=1, steps=4, miss_rate=.25))
    header += "Native [r] misses / steps = 1 / 4 (miss rate 25.00000000%).\n"
    assert (out / "keep_rule.txt").read_text() == (out / "keep_rule_v1.txt").read_text() == header + body

    timing = root.parent.parent
    reference = timing / "b35/b36a/rescore/s01"
    for directory in (reference, out):
        source = directory / "vs_timing_w2"
        source.mkdir(parents=True)
        native.h0.save_json(source / "report.json", dict(detector="v2"))
        (source / "candidate.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    (reference / "keep_rule.txt").write_text(body)
    monkeypatch.setattr(report.pool, "eval_paths", lambda storage: ["v2"])
    monkeypatch.setattr(report.pool, "rows", lambda path: contexts.values())
    monkeypatch.setattr(report.pool.ev, "aggregate", lambda rows: candidate)
    monkeypatch.setattr(report.gate, "replay", lambda *args: (candidate, scores))
    report.report(timing, "N1c", AMENDMENT)
    assert (out / "b38report.md").read_text().startswith(header.replace("Native [r]", "s01 Native [r]") + "# N1c bias-zero read\n")
    assert native.h0.read_json(out / "b38report.json")["label"] == registration["label"]
    (out / "keep_rule.txt").write_text(body)
    with pytest.raises(ValueError, match="keep rule differs"):
        report.report(timing, "N1c", AMENDMENT)
