"""CPU checks for the pre-registered N1d160 horizon experiment."""
import gzip
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from analysis.exp02 import retention_r1_horizon as h


def source():
    return b"".join((json.dumps(dict(id=f"item{i:03}", set="math500", text="π", gold="f",
                                     events=[], seed=i), separators=(",", ":")) + "\n").encode()
                    for i in range(200))


def test_only_budget_changes():
    original = source()
    derived = h.derive(original)
    assert derived.replace(b', "horizon_s": 270}', b"}") == original
    for a, b in zip(original.splitlines(), derived.splitlines(), strict=True):
        assert json.loads(b) == dict(json.loads(a), horizon_s=270)
    assert [h.limit(s) for s in h.CUTS] == [4499, 8999, 13499]
    with pytest.raises(ValueError):
        h.derive(derived)


VOCAB = {"<|rt_r|>": 1, "<|rt_end|>": 2, "<|rt_t|>": 3}
TOK = SimpleNamespace(get_added_vocab=lambda: VOCAB, convert_tokens_to_ids=VOCAB.__getitem__,
                      decode=lambda ids: "".join(chr(i + 96) for i in ids))
PARSER = h.structure.Segments(TOK)


def episode(spec):
    ids = [1, 4, 2, 1, 2, 5, 1, 6, 7, 3, 8, 1, 2]
    return dict(spec=spec, ids=ids, roles=["model"] * len(ids), input_end=100, clock=9200,
                clock_at=[110, 111, 112, 113, 114, 4000, 4597, 4598, 4599, 4600, 5000, 9100, 9101],
                done=True, arrivals=[[100]], rule_log=dict(exact_r=True))


def test_open_reply_and_empty_fallback():
    row = episode({})
    assert [h.reply(h.prefix(row, s), PARSER, TOK) for s in h.CUTS] == ["f", "fg", "fg"]
    assert h.windows(row, PARSER, TOK) == dict(window_60_90="e", window_90_180="h")
    row["roles"][7] = "env"
    assert h.reply(h.prefix(row, 90), PARSER, TOK) == "d"
    row["roles"][1] = "env"
    assert h.reply(h.prefix(row, 90), PARSER, TOK) == ""


def test_decision_boundary():
    assert "Do not extend" in h.decision(4.5)
    assert "≥ 5" in h.decision(h.paired([1] * 10 + [0] * 190)["delta_pp"])


def test_pipeline(tmp_path, monkeypatch, capsys):
    import transformers
    root = tmp_path / "runs/retention/r1"
    run = root / "N1d160/exact_h270"
    (root / "specs").mkdir(parents=True)
    (root / h.SPEC).write_bytes(source())
    (root / "specs/specs_manifest.json").write_text(json.dumps({"sha256": {h.DERIVED: h.digest(source())}}))
    calls = []

    def stream(args, check):
        assert check and args[args.index("--specs") + 1] == str(run / h.DERIVED)
        specs = (run / h.DERIVED).read_text().splitlines()
        with gzip.open(run / h.structure.DUMP, "wt") as f:
            for i, line in enumerate(specs):
                row = episode(json.loads(line))
                if i >= 47:
                    row["roles"][7] = "env"
                print(json.dumps(row), file=f)
        summary = dict(model="model", seed=0)
        summary["runs"] = {"tsample_c0_r1.0_seed0": {"gsm8k": {"n": 200}}}
        (run / h.SUMMARY).write_text(json.dumps(summary))

    def generate(items, **kwargs):
        calls.append(len(items))
        return ["CORRECT" if x["reply"] == "fg" else "INCORRECT" for x in items]

    monkeypatch.setattr(subprocess, "run", stream)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: TOK)
    monkeypatch.setattr(h.judge, "generate", generate)
    for stage in h.STAGES:
        h.execute(stage, tmp_path, "model")
    assert calls == [400]
    assert len((run / h.VERDICTS).read_text().splitlines()) == 600
    report = json.loads((run / "horizon_report.json").read_text())
    assert report["decision"] in capsys.readouterr().out
    assert report["cutoffs"]["90"]["active"]["count"] == 47
    assert report["cutoffs"]["270"]["tail_loop_active"]["pct"] is None
    assert report["paired"]["270-90"] == dict(delta_pp=23.5, bootstrap95_pp=[18.0, 29.5])
    readers = list(map(json.loads, (run / "reader_sample.jsonl").read_text().splitlines()))
    keys = list(map(json.loads, (run / "reader_key.jsonl").read_text().splitlines()))
    assert [r["id"] for r in readers] == [f"item{i:03}" for i in range(0, 40, 2)] == [k["id"] for k in keys]
    assert set(readers[0]) == {"id", "problem", "gold", "window_60_90", "window_90_180", "replies"}
    assert keys[0]["end_classes"]["180"] == "horizon"
    assert keys[0]["end_classes"]["270"] != "horizon"
    for stage in h.STAGES:
        h.execute(stage, tmp_path, "model")
    assert calls == [400]
    for name in ("stream/decode_mode", "stream/math500/DONE", h.VERDICTS, "reader_key.jsonl"):
        path = run / name
        original = path.read_bytes()
        path.write_bytes(original.replace(b'270', b'180') if name.endswith("DONE") else b"legacy")
        with pytest.raises(ValueError):
            h.execute("stream", tmp_path, "model")
        path.unlink()
        with pytest.raises(ValueError):
            h.execute("judge", tmp_path, "model")
        path.write_bytes(original)
    (run / "linked").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        h.execute("stream", tmp_path, "model")


@pytest.mark.parametrize("phase,key,exact,horizon", [
    ("stream", "N1c", "1", "270"), ("judge", "N1d160", "0", "270"),
    ("stream", "N1d160", "1", "180"), ("stream-score", "N1d160", "1", "270")])
def test_launcher_refuses(tmp_path, phase, key, exact, horizon):
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), RT_EXACT_R=exact, R1_HORIZON_S=horizon)
    result = subprocess.run(["bash", "scripts/retention_r1.sh", phase, key], env=env, capture_output=True)
    assert result.returncode == 2 and b"R1_HORIZON_S" in result.stderr
    assert not list(tmp_path.iterdir())
