import gzip
import json
import sys

import pytest

from analysis.exp02 import rl_eot_calibration


def jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def test_calibration_joins_export_and_censors_model(tmp_path, monkeypatch):
    source, teacher, trace, out = [tmp_path / name for name in
                                   ("episodes.jsonl", "train.jsonl", "trace.jsonl.gz", "calibration")]
    episodes, examples, receipts = [], [], []
    for sid, task, reply in [("early", "dolly", 99), ("late", "dolly", 125), ("missing", "null", None)]:
        ids = [10, 11, 12] if reply is not None else [10, 11]
        episodes.append(dict(spec=dict(id=sid), ids=ids, arrivals=[[100, 0], [300, 1]],
                             clock_at=[0, 80, reply] if reply is not None else [0, 100],
                             kinds=[None, "think", "reply"] if reply is not None else [None, "think"]))
        p = dict(source="old_p2", spec_id=sid, round=0, cand=0)
        examples.append(dict(id=sid, task=task, input_ids=ids, provenance=p))
        receipts.append(dict(id=sid, kind="streaming", input=str(source), provenance=p,
                             reply=[[2, 3]] if reply is not None else []))
    examples[1]["input_ids"] = [10, 55, 12]  # thinking-only edit
    examples += [dict(id="late#branch", task="dolly", branch=dict(o=1, delay_s=2), provenance=p),
                 dict(id="chat/0", task="chat", provenance=dict(source="chat"))]
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "episodes.jsonl").write_text(jsonl([episodes[1]]))
    teacher.with_name("manifest.json").write_text(json.dumps(dict(inputs={
        str(replay / name): {} for name in ("episodes.jsonl", "streaming.jsonl", "ids_failed.jsonl")
    })))
    receipts[1].update(input=str(tmp_path / "a3_streaming.jsonl"), treatment="reuse")
    source.write_text(jsonl([episodes[0], episodes[2]]))
    teacher.write_text(jsonl(examples))
    teacher.with_name("selection_ids.jsonl").write_text(jsonl(receipts))

    def episode(opens, trace):
        return dict(spec=dict(task="dolly"), arrivals=[[100, 0], [150, 1]], clock=175,
                    rule_log=dict(opens=[[opens]] if opens is not None else [], trace=trace))

    with gzip.open(trace, "wt") as stream:
        stream.write(jsonl([episode(125, [[99, .9, 0], [125, .4, 0], [150, 1, 0]]),
                            episode(None, [[125, .2, 0], [150, .5, 0]]),
                            episode(99, [[99, 1, 0], [100, 1, 1]])]))
    monkeypatch.setattr(sys, "argv", ["calibration", "--teacher", str(teacher), "--trace", str(trace), "--out", str(out)])
    rl_eot_calibration.main()
    result = json.loads(out.with_suffix(".json").read_text())
    assert result["teacher_chat_excluded"] == 1
    assert result["teacher"]["dolly"] == dict(n=3, early=1, missing=0, median_s=.5,
                                               cdf={"0.5": 2/3, "1": 2/3, "2": 2/3, "3": 1})
    assert result["teacher"]["null"]["missing"] == 1
    model = result["model"]["dolly"]
    assert (model["n"], model["censored"], model["early"], model["median_s"]) == (2, 1, 1, 1)
    assert model["cdf"] == pytest.approx({"0.5": .3, "1": .65, "2": .65, "3": .65})
    assert "| dolly | model | 2 | 1 | 1 | 0.300 | 0.650 | 0.650 | 0.650 | 1.000 |" in (
        out.with_suffix(".md").read_text())
