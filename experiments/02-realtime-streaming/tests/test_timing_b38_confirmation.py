"""CPU checks for shared step scoring and the pre-registered N1d160 confirmation."""

import gzip
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from analysis.exp02 import timing_b38_read as native, timing_b38_report as report, timing_b38_precision as replay
from tests.test_timing_b38_precision import tiny_smoke
from tests.driver_helpers import completion


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    for name in ("RT_EXACT_R", "RT_NATIVE_RESTRICTED", "RT_R_BIAS", "RT_DECISION_HEAD",
                 "B38_CONFIRM_ACROSS_DECODE", "B38_CKPT", "RTSTREAM_N1D160_PREREGISTRATION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RT_STEP_TOPK", "20")
    monkeypatch.setenv("RT_CONTENT_T", "0")


@pytest.mark.parametrize("key,offline,online", [
    ("hazard_max_abs", 20 / 64, 21 / 64),
    ("small_hazard_max_abs", 50 / 2048, 57 / 2048),
    ("logit_max", .1571, .26894814914107196),
])
def test_new_smoke_boundaries(key, offline, online):
    steps = [dict(item=str(i), online_p=online, offline_p=offline, masked=False) for i in range(5)]
    result = native.evaluate_v2(steps)
    assert result["observed"][key] == result["thresholds"][key]
    assert result["conditions"][key]
    steps[0]["online_p"] = math.nextafter(online, 1)
    assert not native.evaluate_v2(steps)["conditions"][key]


def test_empty_small_group_recorded():
    steps = [dict(item=str(i), online_p=.05, offline_p=.05, masked=False) for i in range(5)]
    result = native.evaluate_v2(steps)
    assert result["passed"] and result["observed"]["small_hazard_max_abs"] is None
    assert all(t["small_evaluated"] is False for t in result["small_p"]["traces"].values())
    steps[0].update(online_p=.01, offline_p=.02)
    assert not native.evaluate_v2(steps)["conditions"]["small_hazard_max_abs"]


@pytest.mark.parametrize("exact", [False, True])
def test_teacher_forced_step_request(tmp_path, monkeypatch, exact):
    vllm = pytest.importorskip("vllm")
    from transformers import AutoTokenizer

    if exact:
        monkeypatch.setenv("RT_EXACT_R", "1")
    root = tmp_path / "N1d160"
    root.mkdir()
    wanted = {str(i): dict(ids=[5, 6, 7], positions=[dict(index=j, position_type=2) for j in (1, 2)])
              for i in range(5)}
    monkeypatch.setattr(native, "smoke_inputs", lambda *a: (None, wanted, [.2, .0005] * 5))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: object())
    ids = SimpleNamespace(r=native.R_ID, stop=[91], judgements=())
    monkeypatch.setattr(native.Ids, "of", lambda tok: ids)
    monkeypatch.setattr(native, "banned_ids", lambda tok: [92])
    monkeypatch.setattr(vllm, "SamplingParams", SimpleNamespace)

    def engine(*a, **kw):
        assert kw["logprobs_mode"] == "raw_logprobs" and kw["max_logprobs"] == 20

        def generate(prompts, params, **kwargs):
            assert [p["prompt_token_ids"] for p in prompts] == [[5], [5, 6]]
            assert params.temperature == 0 and params.max_tokens == 1 and params.logit_bias == {92: -100.}
            if exact:
                assert params.logprob_token_ids == [ids.r] and not hasattr(params, "logprobs")
            else:
                assert params.logprobs == 20 and not hasattr(params, "logprob_token_ids")
            last = {i: math.log(.049) for i in range(20)}
            if exact:
                last[ids.r] = math.log(.0005)
            return [completion([1], [{ids.r: math.log(.2)}]), completion([1], [last])]
        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(vllm, "LLM", engine)
    reg = dict(arm=root.name, features={}, schedule="unrestricted", model_sha256="model")
    if exact:
        native.smoke(root, reg)
    else:
        with pytest.raises(SystemExit, match="No waivers"):
            native.smoke(root, reg)
    out = root / ("read_exact" if exact else "read")
    receipt, diag = native.smoke_receipts(out, reg)
    assert receipt["decode_settings"]["exact_r"] is exact
    assert receipt["decode_settings"]["topk"] == 20
    assert receipt["truncated_steps"] == diag["truncated_steps"] == (0 if exact else 5)
    assert diag["steps"][1]["online_p"] == pytest.approx(.0005 if exact else 0)
    assert receipt["conditions"]["logit_max"] is exact
    for name, value in (("RT_STEP_TOPK", "50"), ("RT_CONTENT_T", "0.3"), ("RT_NATIVE_RESTRICTED", "1"),
                        ("RT_R_BIAS", "0.5"), ("RT_DECISION_HEAD", "head"), ("RT_EXACT_R", str(int(not exact)))):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            with pytest.raises(ValueError, match="decode settings"):
                native.verified_read(out, reg)


def dump(directory, suite, seed, traces):
    path = directory / "eval" / suite / "specs" / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        for sid, log in traces:
            stream.write(json.dumps(dict(spec=dict(id=sid), rule_log=log)) + "\n")


def test_read_miss_guard(tmp_path):
    source = tmp_path / "vs_timing_w2"
    source.mkdir()
    (source / "candidate.jsonl").write_text("".join(
        json.dumps(dict(suite="v2", seed=i, id="a")) + "\n" for i in (0, 1)))
    for i in (0, 1):
        dump(tmp_path, "v2", i, [("a", dict(steps=1 + i * 8, misses=i))])
    totals = native.read_misses(tmp_path, False)
    assert totals == dict(misses=1, steps=10, episodes=2, miss_rate=.1)
    assert "1 / 10" in native.miss_header(totals)
    for i in (0, 1):
        dump(tmp_path, "v2", i, [("a", dict(steps=10, misses=i, exact_r=True))])
    with pytest.raises(ValueError, match="rule_log misses"):
        native.read_misses(tmp_path, True)
    dump(tmp_path, "v2", 1, [])
    with pytest.raises(ValueError, match="Missing"):
        native.read_misses(tmp_path, True)


@pytest.mark.parametrize("fresh,pooled,other,expected", [
    (5.3, 5.3, False, "CONFIRMED"),
    (5.3, 5.30001, False, "NOT CONFIRMED"),
    (5.4999, 5.4, False, "AT THE BAR (not a pass)"),
    (5.5, 5.2, False, "NOT CONFIRMED"),
    (5.6, 5.2, False, "NOT CONFIRMED"),
    (5.4, 5.2, True, "NOT CONFIRMED"),
    (5., 5., True, "NOT CONFIRMED"),
])
def test_confirmation_verdict(fresh, pooled, other, expected):
    values = {k: v for k, (_, v) in report.gate.FULL_RULES.items()}
    values["mid_sentence"] = fresh
    if other:
        values["corr"] = 60
    mid = dict(s23=dict(value=fresh, ci=[5.1, 5.5]), pooled=dict(value=pooled, ci=[1., 9.]))
    assert report.confirmation_verdict(values, mid) == expected


def test_cluster_bootstrap_and_count_pooling():
    def pair(values):
        return {(suite, "shared"): dict(episodes=[dict(mid_sentence=x) for x in flags])
                for suite, flags in zip(("v2", "content"), values)}
    old = pair([[True, True], [False, False]])
    fresh = pair([[False, None], [True, False]])
    result = report.confirmation_mid(old, fresh)
    assert result == report.confirmation_mid(dict(reversed(list(old.items()))), fresh)
    assert result["s23"]["ci"] == [0, 50]
    assert result["pooled"]["ci"] == pytest.approx([25, 200 / 3])
    assert result["pooled"]["value"] == pytest.approx(300 / 7)
    assert result["pooled"]["flagged"] == 3 and result["pooled"]["eligible"] == 7


def exports(directory, contexts, seeds, header, exact):
    source = directory / "vs_timing_w2"
    source.mkdir()
    native.h0.save_json(source / "report.json", dict(detector="v2"))
    scores = []
    for seed in seeds:
        for suite, sid in contexts:
            scores.append(dict(suite=suite, id=sid, seed=seed, task=suite, too_early=False, too_late=False,
                               k0=True, k0_too_late=False, k0_no_reply=False, mid_sentence=False, null_eligible=True,
                               null_violation=False, checkin_eligible=True, checkin_present=True, early_checkin=False,
                               blind=False, openings=[1], absorbed=True, absorption_strict=True, accuracy=True, strict=True))
            if exact:
                dump(directory, suite, seed, [(sid, dict(steps=10, misses=0, exact_r=True))])
    (source / "candidate.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores))
    body = report.metrics(report.pool.ev.aggregate(scores), scores, contexts)["keep_rule"]
    if exact:
        header += native.miss_header(native.read_misses(directory, True)) + "\n"
    (directory / "keep_rule.txt").write_text(header + body)


def test_frozen_preregistration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RTSTREAM_ROOT", raising=False)
    raw, blob = native.preregistration()
    assert hashlib.sha256(raw).hexdigest() == "8a83d30bee85dc2b58fd749e46b379b17c345c80aef7984dcaba0fe7a6f9a165"
    assert blob == "d869d2f4077d211a0b58cc2d0181791a5dab6a04"
    source = tmp_path / native.PREREG_PATH.name
    source.write_bytes(raw + b"\n")
    monkeypatch.setenv("RTSTREAM_N1D160_PREREGISTRATION", str(source))
    with pytest.raises(ValueError, match="pre-registration sha256"):
        native.preregistration()


def test_exact_after_legacy(tiny_smoke, monkeypatch):
    pytest.importorskip("vllm")
    prereg, blob = native.preregistration()
    root = tiny_smoke("N1d160", passing=True)
    legacy, dest = root / "read", root / "read_exact_s23"
    reg = native.h0.read_json(legacy / "smoke.json")
    native.write_once(legacy / "prediction.json", reg)
    contexts = {(suite, "same"): dict(spec=dict(id="same", units=["Question?"]))
                for suite in ("gsm8k", "corr", "dolly")}
    exports(legacy, contexts, [0, 1], "", False)
    (legacy / "full.DONE").write_text("wrong")
    with pytest.raises(ValueError, match="passing primary"):
        native.confirmation_metadata(root, reg)
    (legacy / "full.DONE").write_text(reg["model_sha256"])
    gate = legacy / "keep_rule.txt"
    passed = gate.read_text()
    gate.write_text(passed + "GATE FAIL\n")
    with pytest.raises(ValueError, match="passing primary"):
        native.confirmation_metadata(root, reg)
    gate.write_text(passed)
    previous = {p: p.read_bytes() for p in legacy.rglob("*") if p.is_file()}
    monkeypatch.setenv("RT_EXACT_R", "1")
    with pytest.raises(ValueError, match="own passing v2 smoke"):
        native.prepare_read(root, reg, True)
    monkeypatch.setenv("B38_CONFIRM_ACROSS_DECODE", "1")
    with pytest.raises(ValueError, match="READ_SEEDS"):
        native.prepare_read(root, reg, False)
    dest.mkdir()
    native.write_once(dest / "smoke.json", reg)
    with pytest.raises(ValueError, match="own passing v2 smoke"):
        native.prepare_read(root, reg, True)
    (dest / "smoke.json").unlink()
    fake = native.h0.read_json(legacy / "smoke_diagnosis.json")["steps"]
    monkeypatch.setattr(native, "smoke_steps", lambda *args: fake)
    native.smoke(root, reg)
    receipt = native.h0.read_json(dest / "smoke.json")
    assert receipt["confirmation"]["preregistration_blob_sha"] == blob
    with pytest.raises(ValueError, match="smoke-precision"):
        native.prepare_read(root, reg, True)
    replay.precision(root, device="cpu")
    with monkeypatch.context() as patch:
        patch.setenv("RT_CONTENT_T", ".7")
        with pytest.raises(ValueError, match="decode settings"):
            native.prepare_read(root, reg, True)
    native.prepare_read(root, reg, True)
    registered = native.h0.read_json(dest / "prediction.json")
    assert registered["confirmation"]["preregistration_blob_sha"] == blob
    assert str(native.PREREG_PATH) in registered["qualification_header"]
    assert blob in registered["qualification_header"]
    assert registered["decode_settings"]["exact_r"]
    exports(dest, contexts, [2, 3], registered["qualification_header"] + "\n", True)
    (dest / "full.DONE").write_text(reg["model_sha256"])
    result = report.confirmation_report(root, reg, contexts)
    text = (dest / "b38report.md").read_text()
    assert result["decision"] == "CONFIRMED" and "\nCONFIRMED\n" in text
    assert result["mid"]["pooled"]["eligible"] == 12
    assert result["bootstrap"]["seed"] == "n1d160/confirm" and result["bootstrap"]["replicates"] == 10_000
    assert "+0.036 pt" in text and "top-20 decode (s0, s1) with exact decode (s2, s3)" in text
    assert prereg.decode().strip().splitlines()[-1] in text
    assert {p: p.read_bytes() for p in legacy.rglob("*") if p.is_file()} == previous
    assert not (root / "read_s23").exists() and not (root / "read_exact").exists()
