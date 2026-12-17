"""R1g pre-end timing, blind sampling and agreement."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.exp02 import r1f_premature as diag, r1f_spotcheck as spot
from analysis.exp02 import retention_r1 as r1, retention_r1_structure as structure


def test_pre_end_alias():
    result = structure.summarize([dict(delay=d, before=1, replies=1, after=0, correct=True)
                                  for d in (-1, 0, 1)])
    assert result["opening"]["pre_end"] == result["opening"]["premature"] == r1.proportion(1, 3)
    assert result["accuracy"]["pre_end"] == result["accuracy"]["premature"]
    assert result["accuracy"]["pre_end"]["n"] == 1
    assert structure.latency_bucket(-.02) == "pre_end"


def test_table_redirect_reuses_input_classification(tmp_path):
    root = tmp_path / "input"
    output = tmp_path / "report"
    dump = root / "BT" / diag.DUMP
    dump.parent.mkdir(parents=True)
    dump.touch()
    reference = root / "premature/premature.json"
    reference.parent.mkdir()
    data = dict(models=dict(BT=dict(pre_end=r1.proportion(2, 6), short_or_mid=r1.proportion(1, 6))))
    reference.write_text(json.dumps(data))
    r1.table(root, output)
    report = output / "report.json"
    scores = json.loads(report.read_text())["models"]["BT"]["stream"]["ifeval"]
    assert scores["pre_end"]["count"] == 2
    assert scores["timing_defects"]["count"] == 1
    assert not (root / "report.json").exists()
    assert not (output / "premature").exists()

    # A classification deliberately written to the output root takes precedence.
    override = output / "premature/premature.json"
    override.parent.mkdir()
    data["models"]["BT"]["short_or_mid"] = r1.proportion(2, 6)
    override.write_text(json.dumps(data))
    r1.table(root, output)
    scores = json.loads(report.read_text())["models"]["BT"]["stream"]["ifeval"]
    assert scores["timing_defects"]["count"] == 2


def test_table_old_and_new_scores_and_defects(tmp_path):
    models = {}
    for model, field, groups in (("S", "premature", "ABCC"), ("BT", "pre_end", "AABC")):
        dest = tmp_path / model / "stream/ifeval"
        dest.mkdir(parents=True)
        (dest / "DONE").touch()
        (dest / "score.json").write_text(json.dumps({field: r1.proportion(4, 6)}))
        items = [dict(group=g, delay_s=-1, correct=True, words_left=1, sentences_left=1,
                      silence_s=.5, next_word_started=False, exposure="after", failed_positions=[])
                 for g in groups]
        items += [dict(group="on_time", delay_s=0, correct=True), dict(group="empty", delay_s=None, correct=False)]
        models[model] = diag.summarize(dict(enumerate(items)))
        assert models[model]["pre_end"] == models[model]["premature"]
    del models["S"]["pre_end"]  # Original R1f JSON.
    (tmp_path / "premature").mkdir()
    (tmp_path / "premature/premature.json").write_text(json.dumps(dict(models=models)))
    r1.table(tmp_path)
    md = (tmp_path / "report.md").read_text()
    assert "premature" not in md.lower()
    assert "IFEval pre-end openings" in md and "MATH500 pre-end openings" in md
    assert "MATH500 timing defects" not in md and "no sentence structure model for MATH500" in md
    row, = [line for line in md.splitlines() if line.startswith("| Stream · IFEval timing defects (B + C) |")]
    for model, count in (("S", 3), ("BT", 2)):
        scores = json.loads((tmp_path / "report.json").read_text())["models"][model]["stream"]["ifeval"]
        assert scores["pre_end"] == scores["premature"]
        defects = scores["timing_defects"]
        assert (defects["count"], defects["n"]) == (count, 6)
        assert defects["wilson95_pct"] == r1.wilson(count, 6)
        assert defects["delta_pp"] == pytest.approx((count - 3) * 100 / 6)
        assert r1.cell(defects) in row


def test_blind_sample_and_launcher(tmp_path, monkeypatch):
    root = tmp_path / "runs/retention/r1"
    dest = root / "premature/spotcheck"
    specs, labels, prompts, items = [], [], {}, {}
    for i in range(90):
        sid = str(i)
        constraints = [dict(id="repeat", kwargs=dict(n=2, ignored=None)), dict(id="repeat", kwargs=dict(n=1))]
        specs.append(dict(id=sid, text='Done?" A\nrequest. Tail', constraints=constraints, output="secret"))
        labels.append(f"{sid}\trepeat@1-2\trepeat@3")
        prompts[sid] = dict(words=4, sentence_end_words=[1, 3, 4],
                            checks=[dict(constraints[0], first=1, last=2), dict(constraints[1], first=3, last=3)])
        items[sid] = dict(group="A" if i < 50 else "B", words_left=3, step=42, reply="secret")
    data = dict(prompts=prompts, models=dict(S=dict(items=items)))
    monkeypatch.setattr(diag, "frozen_inputs", lambda root: (specs, labels))
    spot.sample(root, dest, data)
    path = dest / "sample.jsonl"
    original = path.read_bytes()
    spot.sample(root, dest, data)
    assert path.read_bytes() == original
    assert (dest / "sample.sha256").read_text().split()[0] == hashlib.sha256(original).hexdigest()
    rows, key = spot.read_rows(path), spot.read_rows(dest / "key.jsonl")
    assert len(rows) == 60 and rows.keys() == key.keys()
    assert sum(int(sid) < 50 for sid in rows) == 40
    for sid, row in rows.items():
        assert row == dict(id=sid, spans=[], sentences=[dict(number=1, text='Done?"'),
                           dict(number=2, text="A\nrequest."), dict(number=3, text="Tail")],
                           checks=[dict(instruction_id="repeat", kwargs=dict(n=n)) for n in (2, 1)])
        assert key[sid] == dict(id=sid, spans=["1-2", "3-3"])

    # Run the actual agreement CLI on a copy, including a relative path with spaces.
    (dest.parent / "premature.json").write_text(json.dumps(data))
    filled = tmp_path / "reader copy.jsonl"
    filled.write_text("".join(json.dumps(dict(rows[sid], spans=key[sid]["spans"])) + "\n" for sid in reversed(rows)))
    worker = tmp_path / "venvs/vllm/bin/python"
    worker.parent.mkdir(parents=True)
    worker.write_text(f'#!/bin/bash\nset -euo pipefail\nexec "{sys.executable}" "$@"\n')
    worker.chmod(0o700)
    script = Path("scripts/retention_r1.sh").resolve()
    subprocess.run(["bash", str(script), "r1f-agreement", filled.name], cwd=tmp_path, check=True,
                   env=dict(os.environ, RTSTREAM_ROOT=str(tmp_path), VLLM_PYTHON=str(worker)))
    result = json.loads((dest / "agreement.json").read_text())
    assert result["exact"] == r1.proportion(120, 120)
    assert result["kappa"] == 1 and result["changed_openings"] == r1.proportion(0, 60)
    assert "κ = 1.000000" in (dest / "agreement.md").read_text()
    filled.write_text(json.dumps(rows[sid]) + "\n")
    with pytest.raises(ValueError, match="IDs"):
        spot.evaluate(dest, filled, data)
    filled.write_text(filled.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        spot.evaluate(dest, filled, data)


def test_toy_agreement():
    prompt = dict(words=6, sentence_end_words=[2, 4, 6], checks=[dict(id="same")] * 3)
    models = {g: dict(items={"x": dict(group=g, words_left=w)}) for g, w in
              [("A", 4), ("B", 2), ("C", 3), ("empty", None), ("on_time", None)]}
    result = spot.agreement({"x": dict(id="x", spans=["1-1", "2-2", "3-3"])},
                            {"x": dict(id="x", spans=["1-1", "1-2", "2-2"])},
                            dict(prompts={"x": prompt}, models=models))
    assert result["exact"] == result["start"] == r1.proportion(1, 3)
    assert result["end"] == r1.proportion(2, 3)
    assert result["decisions"] == 9
    # Six matches. Chance agreement = (4*5 + 4*1 + 1*3) / 81.
    assert result["kappa"] == pytest.approx(.5)
    assert result["key_by_reader"]["later"] == {"later": 1, "overlap": 2, "earlier": 1}
    assert result["changed_openings"] == r1.proportion(2, 3)
    assert result["disagreements"] == [dict(id="x", check=2, instruction_id="same", reader_span="1-2", key_span="2-2"),
                                       dict(id="x", check=3, instruction_id="same", reader_span="2-2", key_span="3-3")]
    assert spot.kappa([]) is None and spot.kappa([("after", "after")]) is None


@pytest.mark.parametrize("spans", [[], ["2"], ["2-1"], ["1-3"], ["0-1"], ["1-1", "1-2"]])
def test_invalid_spans(spans):
    with pytest.raises(ValueError):
        spot.parse_spans(dict(id="x", spans=spans), dict(checks=[{}], sentence_end_words=[2, 4]))
