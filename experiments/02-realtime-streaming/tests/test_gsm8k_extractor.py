import json
import runpy
from pathlib import Path

import pytest

from analysis.exp02 import gsm8k_extractor as audit


def test_timing_adversarial():
    from analysis.exp02.p3_metrics import answer_accuracy

    cases = runpy.run_path(str(Path(__file__).with_name("test_rl_scorer.py")))["GSM"]
    assert len(cases) == 36
    errors, spoken_only = [], []
    for i, (reply, gold, label) in enumerate(cases, 1):
        _, flags = answer_accuracy(reply, dict(task="gsm8k", gold=gold), or_spoken=True)
        if flags["acc"] != label:
            assert not label
            errors.append(i)
            if not flags["acc_orig"]:
                spoken_only.append(i)
    assert errors == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 25, 26, 27, 28, 29, 30, 34]
    assert spoken_only == [18, 19, 20, 27]


def test_weighted_denominators():
    rows = [dict(b=False, timing=True, judge=y, weight=3) for y in (True, False)]
    rows += [dict(b=True, timing=True, judge=True, weight=1), dict(b=False, timing=False, judge=False, weight=1)]
    m = audit.metrics(rows, "judge", "weight")
    assert m["b"]["recall"]["rate"] == .25
    assert m["timing"]["fpr"]["rate"] == .75
    assert m["timing"]["fpr"]["effective_n"] == 1.6
    assert m["b"]["fpr"]["ci95"][1] > 0
    assert audit.estimate([])["rate"] is None


def fake_population():
    for model, counts in zip(audit.RUNS, [(1244, 890, 1066), (1109, 881, 1210)]):
        for group, n in zip(("11", "00", "01"), counts):
            for i in range(n):
                yield (dict(model=model, stratum=group, b=group[0] == "1", timing=group[1] == "1",
                            b_answer=None, timing_reply="4", flags=dict(acc_orig=False)),
                       dict(problem=f"{model}/{group}/{i}", gold="4", reply="4", replies=["4"]))


def test_pipeline(tmp_path, monkeypatch):
    from analysis.exp02 import retention_r1_judge as r1

    audit.draw(fake_population(), tmp_path)
    other = tmp_path / "second"
    other.mkdir()
    audit.draw(fake_population(), other)
    for name in ("sample", "reader", "key"):
        path = tmp_path / f"{name}.jsonl"
        assert path.read_bytes() == (other / path.name).read_bytes()
        if name != "key":
            assert all(set(r) == {"problem", "gold", "reply", "replies"} for r in audit.load(path))
    key = audit.load(tmp_path / "key.jsonl")
    assert audit.Counter(k["stratum"] for k in key) == {"11": 114, "00": 86, "01": 200}
    assert sum(k["weight"] for k in key) == pytest.approx(6400)
    assert all(k["stratum"] == "01" for k in key if k["reader_line"])

    def generate(items, **kwargs):
        return ["CORRECT" if "/01/" in r["problem"] else "INCORRECT" for r in items]

    monkeypatch.setattr(r1, "generate", generate)
    audit.judge(tmp_path)
    with pytest.raises(FileExistsError):
        audit.judge(tmp_path)
    answers = iter(["bad", "CORRECT", "INCORRECT"] * 20)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    audit.read_blind(tmp_path)
    audit.read_blind(tmp_path)
    audit.analyze(tmp_path)
    report = json.loads((tmp_path / "analysis.json").read_text())
    for name in ("b", "timing"):
        assert report["corrected"]["N1d160"][name]["corrected"] == pytest.approx(1066/3200)
        assert report["corrected"]["A_rqb"][name]["corrected"] == pytest.approx(1210/3200)
    assert report["reader_disagreements"]["b"]["recall"]["rate"] == 0
    assert report["reader_disagreements"]["timing"]["fpr"]["rate"] == 1
    path = tmp_path / "judge.jsonl"
    path.write_text(path.read_text().replace('"INCORRECT"', '"PARSE_FAILURE"', 1))
    with pytest.raises(ValueError, match="explicit R1 verdict"):
        audit.analyze(tmp_path)
