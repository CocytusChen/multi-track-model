"""CPU replay of native extraction, both HF dtypes and the descriptive comparison."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head as h0, decision_head_joint as joint, timing_b38_precision as precision
from analysis.exp02 import timing_b38_read as native
from analysis.exp02.decision_head_h1 import POSITION_TYPES, PROBE, SURVIVE
from smodel import joint_head_native
from tests.test_joint_head import tiny_model


@pytest.fixture
def tiny_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(joint_head_native, "R_ID", 3)
    timing = tmp_path / "runs/timing"
    manifest = timing / "b34/positions.jsonl.gz"
    manifest.parent.mkdir(parents=True)
    records = [dict(ids=[1, 2, i + 3, 5, 6], item=f"trace/{i}", source="rollout", split="heldout",
                    positions=[dict(index=j, target=PROBE if j == 2 else SURVIVE, position_type=j, clock=j)
                               for j in (1, 2, 4)]) for i in range(6)]
    h0.save_positions_manifest(manifest, records)
    frozen = dict(manifest_sha256=h0.sha256(manifest), shards=1, shard_rows=6, row_counts={"rollout": 6})

    def build(arm, *, v2=False, passing=False):
        root = timing / "b38" / arm
        suffix = joint.b38_suffix()
        base = root / joint.checkpoint_name(suffix)
        out = root / ("read" + suffix)
        out.mkdir(parents=True)
        tiny_model().to(torch.bfloat16).save_pretrained(base)
        for directory in (root, base):
            (directory / "DONE").write_text("complete")
        info = dict(native=arm)
        if suffix:
            step = int(suffix.removeprefix("_step"))
            info.update(saved_steps=[step], data_sha256="data", positions_sha256="positions")
            h0.save_json(base / "DONE", dict(info, step=step, model_sha256=h0.sha256(base / "model.safetensors")))
        h0.save_json(root / "run_info.json", info)
        args = SimpleNamespace(arm=arm, out=root.parent, base=base)
        job = joint.native_job(args, frozen, arm)
        joint.extract_shards(args, job, root / ("native_feats" + suffix), root / f"native_extraction{suffix}.json",
                             native=True, model=joint.extraction_model(base, torch.bfloat16, "cpu"),
                             heldout=manifest, before_write=lambda: 99)
        _, wanted, extracted = native.smoke_inputs(root, job)
        smoke = dict(arm=arm, model_sha256=job["model_sha256"], features=job, schedule="unrestricted", bias=0)
        steps = []
        for item, row in wanted.items():
            for p in row["positions"]:
                prob = float(extracted[len(steps)])
                online = prob + (.05 if not passing and len(steps) == 1 else .0001)
                steps.append(dict(item=item, index=p["index"], position_type=POSITION_TYPES[p["position_type"]],
                                  masked=False, offline_p=prob, online_p=online, abs_error=abs(online - prob)))
        if v2:
            with monkeypatch.context() as patch:
                patch.setattr(native, "smoke_steps", lambda *args: steps)
                if passing:
                    native.smoke(root, smoke)
                else:
                    with pytest.raises(SystemExit, match="No waivers"):
                        native.smoke(root, smoke)
            return root, smoke
        h0.save_json(out / "smoke.json", smoke)
        sha = h0.sha256(out / "smoke.json")
        h0.save_json(out / "smoke_diagnosis.json", dict(smoke, steps=steps, smoke_sha256=sha))
        h0.save_json(out / "smoke_acceptance.json", dict(smoke_sha256=sha, model_sha256=job["model_sha256"],
                     diagnosis_sha256=h0.sha256(out / "smoke_diagnosis.json")))
        return root
    return build


def test_full_trace_replay_and_summary(tiny_smoke, monkeypatch, capsys):
    load = joint.extraction_model
    calls = []

    def track(base, dtype, device):
        model = load(base, dtype, device)
        assert model.config._attn_implementation == "sdpa"
        assert model.dtype == dtype
        model.model.register_forward_pre_hook(
            lambda module, args, kwargs: calls.append((dtype, kwargs["input_ids"].tolist(), kwargs["use_cache"])),
            with_kwargs=True)
        return model

    for arm in precision.ARMS:
        root = tiny_smoke(arm)
        with monkeypatch.context() as patch:
            patch.setattr(joint, "extraction_model", track)
            record = precision.precision(root, device="cpu")
        assert calls == [(dtype, [[1, 2, i + 3, 5, 6]], False)
                         for dtype in (torch.bfloat16, torch.float32) for i in range(5)]
        calls.clear()
        assert record == h0.read_json(root / "read/smoke_precision.json")
        assert record["model_sha256"] == h0.sha256(root / "final/model.safetensors")
        assert record["dtypes"] == ["bfloat16", "float32"] and record["attention_implementation"] == "sdpa"
        assert record["torch_version"] == torch.__version__
        assert not record["extraction_mismatch"]
        assert record["overall"]["extracted-hf_bf16"]["max"] < 1e-6
        assert record["overall"]["bf16-fp32"]["max"] > 0
        assert len(record["traces"]) == 5
        assert record["traces"]["trace/0"]["online-fp32"]["n"] == 2
        assert [s["index"] for s in record["steps"]] == [1, 4] * 5
        assert record["outliers"] == [record["steps"][1]]
        assert all(k in record["outliers"][0] for k in ("online_p", "hf_fp32_p", "hf_bf16_p", "extracted_p"))
        with pytest.raises(FileExistsError):
            precision.precision(root, device="cpu")
    precision.precision_summary(root.parent, precision.ARMS)
    text = (root.parent / "smoke_precision_summary.md").read_text()
    assert "| " + " | ".join(precision.ARMS) + " |" in text
    assert "EXTRACTION_MISMATCH" not in text + capsys.readouterr().out
    assert text.count("| trace/0 | 4 | mid_thought |") == len(precision.ARMS)
    data = h0.read_json(root.parent / "smoke_precision_summary.json")
    for result in data["arms"].values():
        assert result["classification_counts"] == {"online_offline": 1, "precision": 0}
        assert result["outliers"][0]["classification"] == "online_offline"
        assert result["overall"] == record["overall"]


def test_replay_warns_but_writes(tiny_smoke, monkeypatch, capsys):
    root = tiny_smoke("N1d160")
    monkeypatch.setattr(precision, "hf_probabilities", lambda *args: np.full(10, .7))
    precision.precision(root, device="cpu")
    assert h0.read_json(root / "read/smoke_precision.json")["extraction_mismatch"]
    assert "EXTRACTION_MISMATCH" in capsys.readouterr().out


def test_diagnosis_digest_must_be_pinned(tiny_smoke):
    root = tiny_smoke("N1c")
    out = root / "read"
    (out / "smoke_acceptance.json").unlink()
    with pytest.raises(ValueError, match="diagnosis_sha256"):
        precision.precision_inputs(root)
    # A forward digest in the smoke can also bind the diagnosis, without a circular hash.
    path = out / "smoke_diagnosis.json"
    diagnosis = h0.read_json(path)
    del diagnosis["smoke_sha256"]
    h0.save_json(path, diagnosis)
    smoke = out / "smoke.json"
    h0.save_json(smoke, dict(h0.read_json(smoke), diagnosis_sha256=h0.sha256(path)))
    assert precision.precision_inputs(root)[0]["diagnosis_sha256"] == h0.sha256(path)


@pytest.mark.parametrize("change", ["diagnosis_sha256", "item", "index", "position_type", "offline_p", "model"])
def test_replay_verifies_inputs(tiny_smoke, change):
    root = tiny_smoke("N1c")
    out = root / "read"
    if change == "model":
        (root / "final/model.safetensors").write_bytes(b"changed")
    elif change == "diagnosis_sha256":
        with (out / "smoke_diagnosis.json").open("a") as f:
            f.write("\n")
    else:
        path = out / "smoke_diagnosis.json"
        diagnosis = h0.read_json(path)
        diagnosis["steps"][0][change] = "changed"
        h0.save_json(path, diagnosis)
        receipt = out / "smoke_acceptance.json"
        h0.save_json(receipt, dict(h0.read_json(receipt), diagnosis_sha256=h0.sha256(path)))
    with pytest.raises(ValueError, match="diagnosis_sha256|step differs|checkpoint"):
        precision.precision(root, device="cpu")
    assert not (out / "smoke_precision.json").exists()


def test_pair_stats_absolute_differences_and_strict_thresholds():
    steps = [dict(hf_bf16_p=0., hf_fp32_p=e, online_p=.5, extracted_p=.49) for e in (.01, .03, .046, .5)]
    stats = precision.pair_stats(steps)
    pair = stats["bf16-fp32"]
    assert pair["above"] == {"0.01": dict(count=3, share=.75), "0.03": dict(count=2, share=.5),
                             "0.046": dict(count=1, share=.25)}
    assert pair["crossings"] == 1 and stats["online-fp32"]["crossings"] == 3
    assert stats["online-bf16"]["crossings"] == 4 and stats["extracted-hf_bf16"]["crossings"] == 0
    assert [pair[k] for k in ("mean", "p50", "p90", "p99", "p99.9", "max")] == pytest.approx(
        [.1465, .038, .3638, .48638, .498638, .5])


@pytest.mark.parametrize("online,fp32,bf16,label", [
    (.125, .125, .125, "precision"), (.125, .0, .0625, "precision"), (.125, .0, .25, "precision"),
    (.125, .0, .251, "online_offline"), (.125, .0, .062, "online_offline"), (.0, .03, .03, "precision"),
])
def test_classification(online, fp32, bf16, label):
    extracted = .125 if online == 0 else 0
    result = precision.classify(dict(extracted_p=extracted, hf_bf16_p=bf16, hf_fp32_p=fp32, online_p=online))
    assert result["classification"] == label
    assert result["abs_bf16_fp32"] == abs(bf16 - fp32)
    assert result["abs_online_fp32"] == abs(online - fp32)
    assert result["abs_extracted_fp32"] == abs(extracted - fp32)
