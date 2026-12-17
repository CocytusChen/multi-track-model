"""CPU checks for interrupted ASR runs and Kokoro's GPU submission logic."""
import argparse
from contextlib import nullcontext
import json
import sys
from threading import get_ident
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from analysis.exp02 import asr_pipe
from analysis.exp02.asr_backends import Kokoro
from analysis.exp02.asr_pipe import MODELS, MockASR, MockTTS, add_backend_arguments, main, read_rows


class InterruptBatch(Exception):
    pass


@pytest.fixture
def interrupted_run(tmp_path, monkeypatch):
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    root = tmp_path / "runs/p3v3/asr"
    source, calibration = tmp_path / "items.jsonl", tmp_path / "calibration.json"
    items = [dict(id=str(i), text=f"Say {i} and keep ninety nine coins.", level="medium") for i in range(9)]
    items[0]["text"] = "The bagel costs $0.95 each."
    items[1]["text"] = "中文"
    source.write_text("".join(json.dumps(row) + "\n" for row in items))
    calibration.write_text(json.dumps(dict(mock=True, seed=7, profiles={"fastconformer": {
        "medium": {str(look): dict(snr_db=17, estimated_wer=0.08) for look in MODELS["fastconformer"]},
    }}, clean_measurements={"fastconformer": [dict(snr_db=None, lookahead_ms=80, corpus_wer=0.05)]})))
    args = ["asr", "--mock", "--seed", "7", "--batch-size", "4", "--items", str(source),
            "--calibration", str(calibration)]
    full, cut = root / "full", root / "cut"
    original_align, original_decode = asr_pipe.align, MockASR.decode
    calls = {}
    interrupt = False

    def track_decode(self, audio, **kwargs):
        item_id = kwargs["item"]["id"]
        if interrupt and item_id == "8":
            raise InterruptBatch
        calls[item_id] = audio.copy()
        hyp = original_decode(self, audio, **kwargs)
        if item_id == "0":
            hyp["text"] = "the bagel costs ninety five cents each"
        return hyp

    def old_align(*args, **kwargs):
        score = original_align(*args, **kwargs)
        if args[0] == items[0]["text"]:
            score["key_changed"] = True
        return score

    monkeypatch.setattr(MockASR, "decode", track_decode)
    main([*args, "--out", str(full)])
    clean_audio = calls.copy()
    interrupt = True
    monkeypatch.setattr(asr_pipe, "align", old_align)
    with pytest.raises(InterruptBatch):
        main([*args, "--out", str(cut)])
    interrupt = False
    calls.clear()
    monkeypatch.setattr(asr_pipe, "align", original_align)
    return SimpleNamespace(root=root, full=full, cut=cut, args=args, calls=calls, clean_audio=clean_audio,
                           source=source, calibration=calibration)


def test_resume_identical_output_and_audio(interrupted_run, monkeypatch):
    run = interrupted_run
    names = ("transcripts", "answer_noise", "key_rejected", "cant_tell_candidates", "excluded")
    assert len(read_rows(run.cut / "transcripts.jsonl")) == 8
    assert "0" in {row["id"] for row in read_rows(run.cut / "key_rejected.jsonl")}
    assert "0" in {row["id"] for row in read_rows(run.full / "answer_noise.jsonl")}
    # Simulate a writer interrupted partway through the next UTF-8 record.
    with (run.cut / "transcripts.jsonl").open("ab") as file:
        file.write(b'{"id":"\xe2')
    source_bytes = {p.name: p.read_bytes() for p in run.cut.iterdir()}
    synthesised = []
    original_batch = MockTTS.batch

    def track_tts(self, inputs, *, item_ids):
        synthesised.append(item_ids)
        return original_batch(self, inputs, item_ids=item_ids)

    monkeypatch.setattr(MockTTS, "batch", track_tts)
    out = run.root / "resumed"
    main([*run.args, "--tts_workers", "1", "--resume", str(run.cut), "--out", str(out)])
    assert list(run.calls) == ["8"]
    assert np.array_equal(run.calls["8"], run.clean_audio["8"])
    assert synthesised == [["8"], ["7"]]
    for name in names:
        assert (out / f"{name}.jsonl").read_bytes() == (run.full / f"{name}.jsonl").read_bytes()
    assert {p.name: p.read_bytes() for p in run.cut.iterdir()} == source_bytes
    report = json.loads((out / "run.json").read_text())
    full_report = json.loads((run.full / "run.json").read_text())
    assert (report["carried"], report["decoded"], report["excluded_items"]) == (8, 1, 1)
    assert report["levels"] == full_report["levels"]
    assert report["tts_workers"] == 1
    assert full_report["tts_workers"] == 4

    def no_models(*args):
        pytest.fail("Rescoring must use the stored hypotheses")

    monkeypatch.setattr(asr_pipe, "backend", no_models)
    rescored = run.root / "rescored"
    main(["asr", "rescore-keys", "--dir", str(run.cut), "--out", str(rescored)])
    stats = json.loads((rescored / "rescore_keys.json").read_text())
    assert stats["before"]["medium"]["key_rejected"] == stats["after"]["medium"]["key_rejected"] + 1
    assert stats["before"]["medium"]["answer_eligible"] + 1 == stats["after"]["medium"]["answer_eligible"]
    assert len(read_rows(rescored / "transcripts.jsonl")) == 8


@pytest.mark.parametrize("mismatch", ["items", "calibration", "seed", "light_clean", "models", "batch_size"])
def test_resume_rejects_mismatched_inputs(interrupted_run, mismatch):
    run = interrupted_run
    args = run.args.copy()
    if mismatch in {"items", "calibration"}:
        # Keep the path unchanged and change its contents.
        path = getattr(run, "source" if mismatch == "items" else mismatch)
        with path.open("a") as file:
            file.write("\n")
    elif mismatch == "seed":
        args += ["--seed", "9"]
    elif mismatch == "light_clean":
        args += ["--light_clean"]
    elif mismatch == "models":
        args += ["--models", str(run.source.parent / "other-models")]
    else:
        args += ["--batch-size", "2"]
    out = run.root / "mismatched"
    with pytest.raises(ValueError, match=f"Resume inputs mismatch: .*{mismatch}"):
        main([*args, "--resume", str(run.cut), "--out", str(out)])
    assert not out.exists()


def test_resume_rejects_a_partial_batch(interrupted_run):
    run = interrupted_run
    for p in run.cut.glob("*.jsonl"):
        rows = [r for r in read_rows(p) if r["id"] != "7"]
        p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=r"index 7.*original batch boundary"):
        main([*run.args, "--resume", str(run.cut), "--out", str(run.root / "non_boundary")])


@pytest.mark.parametrize("failed, persistent", [(False, False), (True, False), (True, True)])
def test_kokoro_worker_modes_and_retry(monkeypatch, caplog, failed, persistent):
    import torch

    parser = argparse.ArgumentParser()
    add_backend_arguments(parser)
    assert parser.parse_args([]).tts_workers == 4
    args = parser.parse_args(["--tts_workers", "1"])
    cuda_calls = []
    caller = get_ident()

    class FakeCUDA:
        def device(self, _):
            return nullcontext()

        def stream(self, _):
            return nullcontext()

        def Stream(self, **_):
            cuda_calls.append(("new", get_ident()))
            return object()

        def default_stream(self, _):
            cuda_calls.append(("default", get_ident()))
            return object()

        def synchronize(self, _):
            cuda_calls.append(("sync", get_ident()))

    class FakeTorch:
        cuda = FakeCUDA()

        def Generator(self, device):
            assert device == "cuda"
            return torch.Generator(device="cpu")

        def __getattr__(self, attr):
            return getattr(torch, attr)

    functional = ModuleType("torchaudio.functional")
    functional.resample = lambda audio, before, after: audio
    monkeypatch.setitem(sys.modules, "torchaudio.functional", functional)

    calls = []

    def model(phonemes, voice, speed):
        calls.append(get_ident())
        audio = torch.rand(3) + torch.randn_like(torch.ones(3)) + voice
        if failed and phonemes == "a" and (persistent or get_ident() != caller):
            raise RuntimeError("CUDA error: invalid argument")
        return audio

    kokoro = Kokoro.__new__(Kokoro)
    kokoro.torch, kokoro.device = FakeTorch(), "cuda"
    kokoro.frontends = {"a": lambda text: [SimpleNamespace(phonemes=text, graphemes=text)]}
    kokoro.voices = {"af_voice": torch.ones(3)}
    kokoro.model = model
    inputs, ids = [("a", "af_voice"), ("b", "af_voice")], ["item-a", "item-b"]
    rng = torch.get_rng_state().clone()
    kokoro.workers = parser.parse_args([]).tts_workers
    if persistent:
        with pytest.raises(RuntimeError, match="CUDA error"):
            kokoro.batch(inputs, item_ids=ids)
        assert [c[0] for c in cuda_calls].count("default") == 1
        assert calls.count(caller) == 1
        return
    results = kokoro.batch(inputs, item_ids=ids)
    assert [c[0] for c in cuda_calls].count("new") == 2
    if failed:
        assert [c[0] for c in cuda_calls].count("sync") == 2
        assert cuda_calls[-1] == ("default", caller)
        assert "item-a" in caplog.text and "item-b" in caplog.text and "invalid argument" in caplog.text
    calls.clear()
    cuda_calls.clear()
    kokoro.workers = args.tts_workers
    serial = kokoro.batch(inputs, item_ids=ids)
    assert cuda_calls == [("default", caller)]
    assert calls == [caller, caller]
    assert all(np.array_equal(a["audio"], b["audio"]) for a, b in zip(results, serial, strict=True))
    assert torch.equal(torch.get_rng_state(), rng)
