"""CPU checks for R1 reply structure and R1x."""
import gzip
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from analysis.exp02 import retention_r1 as r1, retention_r1_structure as rs
from rtstream.format import TS_IDS

VOCAB = {"<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3, "<|rt_sleep|>": 4,
         "<|rt_sleep_5|>": 5, "<|rt_now_0|>": 6, "<|rt_wake_5|>": 7, "<|rt_in_0|>": 8}
TOK = SimpleNamespace(convert_tokens_to_ids=VOCAB.__getitem__, get_added_vocab=lambda: VOCAB,
                      decode=lambda ids: "text")
PARSER = rs.Segments(TOK)


def test_model_content_and_cut_off_reply():
    ids = [2, 9, 1, 10, 4, 2, 11, 1, 12, 3, 5, 7, 13, 2, 14, 1, *TS_IDS, 6, 8, 15, 2, 16]
    roles = ["env" if i in (0, 7) else "model" for i in range(len(ids))]
    assert PARSER.parse(ids, roles) == dict(before=2, after=2, replies=3, later_answer=True)
    ids = [2, 10, 3, 1, 5, *TS_IDS, 2, 3]
    assert PARSER.parse(ids, ["model"] * len(ids)) == dict(before=0, after=0, replies=2, later_answer=False)
    assert PARSER.parse([9, 1, 10], ["model"] * 3) == dict(before=2, after=0, replies=0, later_answer=False)


def dump(i, clock):
    return dict(ids=[2, 2 if clock is not None else 1, 9, 3], roles=["env", "model", "model", "model"],
                clock_at=[0, clock, 400, 401], input_end=100, spec=dict(set="math500", id=i))


def test_opening_matches_stream_score(monkeypatch):
    monkeypatch.setattr(r1.p3_metrics, "ifeval_strict", lambda *args: False)
    rows = [dump(i, t) for i, t in enumerate([99, 100, 150, 151, 200, 350, 351, None])]
    for row in rows:
        row["spec"]["set"] = "ifeval"
    metrics = r1.stream_metrics(rows, TOK, "ifeval")
    delays = [rs.opening_delay(row, PARSER.reply) for row in rows]
    assert delays == [-.02, 0, 1, 1.02, 2, 5, 5.02, None]
    summary = rs.summarize([dict(delay=d, correct=i % 2 == 0, after=i % 2, before=2,
                                 replies=int(d is not None)) for i, d in enumerate(delays)])
    assert summary["opening"] == {k: v for k, v in metrics.items() if k != "strict"}
    assert summary["tokens"]["median"] == 51
    acc = summary["accuracy"]
    assert [acc[k]["n"] for k in ("within_1s", "1_to_5s", "over_5s", "premature", "unopened")] == [2, 3, 1, 1, 1]
    assert acc["within_1s"]["wilson95_pct"] == pytest.approx([9.4531, 90.5469], abs=.0001)
    assert acc["1_to_5s"]["count"] == 1
    assert acc["yes"]["count"] == 0 and acc["no"]["count"] == acc["no"]["n"] == 4
    assert acc["yes"]["wilson95_pct"] == pytest.approx([0, 48.9891], abs=.0001)


def test_teacher_selection_and_mask(tmp_path):
    base = dict(input_ids=[2, 9, 1, 10, 2, 11], clock_at=[1, 2, 3, 4, 5, 6], input_end=1)
    rows = [dict(base, id="a", task="lmath", model=[1] * 6),
            dict(base, id="a#branch", task="gsm8k", branch={}, model=[0] * 4 + [1, 1]),
            dict(id="gsm8k", task="corr", provenance={"task": "gsm8k"}), dict(task="chat_gsm8k")]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    items, selection = rs.teacher_items(tmp_path, PARSER)
    assert selection["counts"] == {"streaming": {"lmath": 1}, "branches": {"gsm8k": 1}}
    assert [r["delay"] for r in items] == [0, .08]
    assert [r["after"] for r in items] == [1, 0]
    assert rs.summarize(items, teacher=True)["later_answer"]["pct"] == 50


def test_teacher_source_and_branch_clocks():
    rows = {"x": dict(id="x", timing_policy=dict(treatment="retime_later", old=110, opening=121)),
            "x#branch": dict(id="x#branch", branch=dict(delay_s=1)),
            "x#slbranch": dict(id="x#slbranch", branch=dict(sleeping_listener=True, delay_s=2))}
    clocks = {"x": (100, 110), "x#branch": (100, 120)}
    assert [rs.teacher_delay(r, rows, [], clocks, 2) for r in rows.values()] == [.42, 1.42, 2.46]
    boundary = dict(input_ids=[2, 2], clock_at=[20, 130], arrivals=[[100, 0], [120, 1]])
    assert rs.teacher_delay(boundary, rows, ["env", "model"], {}, 2) == .6


@pytest.mark.parametrize("b,t,gain,positive", [
    (20, 20, 15, True), (20.01, 20.01, 15.01, True), (19.99, 21, 16, False),
    (21, 19.99, 16, False), (20, 20, 14.99, False), (20, 20, -15, False)])
def test_interpretation(b, t, gain, positive):
    result = rs.interpretation(30 + b, 30 + t, 30, 40 + gain, 40)
    expected = "A_rqb skips in-reply reasoning" if positive else "no evidence of skipped in-reply reasoning"
    assert result["line"] == expected
    assert not rs.interpretation(90, 90, 10, None, 2)["accuracy_condition"]


@pytest.mark.parametrize("model", ["N1c", "N1d160"])
def test_join_verdicts_and_optional_native_model(tmp_path, model):
    run = tmp_path / model
    (run / rs.DUMP).parent.mkdir(parents=True)
    with gzip.open(run / rs.DUMP, "wt") as f:
        for i in range(3):
            print(json.dumps(dump(i, 100 + i)), file=f)
    assert "accuracy" not in rs.summarize(rs.model_items(run, PARSER, expected=3))
    judge = run / "judge/stream_math500.jsonl"
    judge.parent.mkdir()
    verdicts = [dict(id=i, judge_verdict=v) for i, v in enumerate(("CORRECT", "NO_ANSWER", "PARSE_FAILURE"))]
    judge.write_text("".join(json.dumps(r) + "\n" for r in reversed(verdicts)))
    items = rs.model_items(run, PARSER, expected=3)
    assert [x["correct"] for x in items] == [True, False, False]
    assert rs.summarize(items)["accuracy"]["yes"]["wilson95_pct"] is None
    judge.write_text(json.dumps(verdicts[0]))
    with pytest.raises(ValueError, match="mismatched"):
        rs.model_items(run, PARSER, expected=3)


@pytest.mark.parametrize("key", ["RT_DECISION_HEAD", "RT_NATIVE_RESTRICTED", "RT_DECISION_POINTS_ONLY",
                                 "RT_R_BIAS", "RT_DECISION_QUERY", "RT_HEAD_TURN_ONLY"])
@pytest.mark.parametrize("model", ["N1c", "N1d160"])
def test_native_refuses_inherited_settings(tmp_path, key, model):
    env = {"RTSTREAM_ROOT": str(tmp_path), "PATH": os.environ["PATH"], key: "1"}
    result = subprocess.run(["bash", "scripts/retention_r1.sh", "stream", model], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 2 and key in result.stderr
    assert not (tmp_path / "runs").exists()


def test_table_optional_column(tmp_path):
    r1.table(tmp_path)
    assert "N1c" not in (tmp_path / "report.md").read_text()
    assert "N1c" not in json.loads((tmp_path / "report.json").read_text())["models"]
    judge = tmp_path / "N1c/judge"
    judge.mkdir(parents=True)
    (judge / "chat_math500.DONE").touch()
    (judge / "chat_math500.json").write_text(json.dumps(dict(acc=r1.proportion(2, 3), parse_failures=0,
                                                           no_answer=1, acc_artefact_free=r1.proportion(2, 2))))
    r1.table(tmp_path)
    md = (tmp_path / "report.md").read_text()
    assert "| A_checkin | N1c |" in md
    assert "66.67 [" in next(line for line in md.splitlines() if line.startswith("| Chat · MATH500 judge accuracy |"))
    assert json.loads((tmp_path / "report.json").read_text())["models"]["N1c"]["status"]["chat"] == "scored"
    original = [(tmp_path / f"report.{ext}").read_bytes() for ext in ("json", "md")]
    run = tmp_path / "N1d160"
    (run / rs.DUMP).parent.mkdir(parents=True)
    r1.table(tmp_path)
    assert original == [(tmp_path / f"report.{ext}").read_bytes() for ext in ("json", "md")]
    (run / rs.DUMP).write_bytes(b"fixture")
    (run / "judge").mkdir()
    (run / "judge/stream_math500.DONE").touch()
    (run / "judge/stream_math500.json").write_text(json.dumps(dict(acc=r1.proportion(120, 200),
                                                                   parse_failures=0, no_answer=1)))
    r1.table(tmp_path)
    models = json.loads((tmp_path / "report.json").read_text())["models"]
    assert models["N1d160"]["stream"]["math500"]["acc"]["pct"] == 60
    assert models["N1d160"]["status"]["chat"] == "not run"
    assert "| N1c | N1d160 |" in (tmp_path / "report.md").read_text()
    original = json.loads((tmp_path / "report.json").read_text())
    (tmp_path / "B3_final").mkdir()
    r1.table(tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["labels"].pop("B3_final") == "B3_final"
    assert report["models"].pop("B3_final")["status"]["chat"] == "not run"
    assert json.dumps(original) == json.dumps(report)


def test_teacher_receipts_for_shared_and_replaced_parents(tmp_path):
    """Fixed branches may use a different recording than the current streaming row."""
    base = tmp_path / "fixed"
    base.mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(dict(timing_policy=dict(source=str(base)))))
    streams = []
    branches = []
    for sid in ("shared", "changed"):
        provenance = dict(spec_id=sid, source="old_p2", round=0, cand=0)
        streams.append(dict(id=sid, task="gsm8k", input_ids=[2, 9], model=[1, 1], provenance=provenance))
        branches.append(dict(id=sid + "#branch", task="gsm8k", input_ids=[5, 7, 2, 9], model=[0, 0, 1, 1],
                             branch=dict(delay_s=1)))

    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    for directory in (base, tmp_path):
        write_rows(directory / "streaming.jsonl", streams)
        receipts = []
        for row in streams:
            sid = row["id"]
            path = (base if sid == "shared" else directory) / f"{sid}.jsonl"
            clock = 130 if path.parent == base else 140
            write_rows(path, [dict(spec=dict(id=sid), ids=[2, 9], input_end=100, roles=["model", "model"],
                                   clock_at=[clock, clock + 1], kinds=["marker", "reply"])])
            receipts.append(dict(kind="streaming", id=sid, input=str(path), reply=[[1, 2]],
                                 provenance=row["provenance"]))
        write_rows(directory / "selection_ids.jsonl", receipts)
    write_rows(tmp_path / "train.jsonl", streams + branches)
    items, selection = rs.teacher_items(tmp_path, PARSER)
    assert [x["delay"] for x in items] == [.6, .8, 1.62, 1.62]
    assert selection["counts"]["branches"] == {"gsm8k": 2}


def test_reply_structure_optional_dump(tmp_path):
    teacher = dict(id="teacher", task="lmath", input_ids=[2, 1, 9, 2, 9], model=[1] * 5,
                   clock_at=[10, 11, 12, 13, 14], input_end=10)
    (tmp_path / "train.jsonl").write_text(json.dumps(teacher) + "\n")
    for key in ("S", "W2", "BT", "A_rqb", "N1c"):
        run = tmp_path / key
        path = run / rs.DUMP
        path.parent.mkdir(parents=True)
        if key == "N1c":
            data, md = rs.reply_structure(tmp_path, tmp_path, TOK)
            assert "N1c" not in data["models"] and "N1c" not in md
        else:
            (run / "judge").mkdir()
            (run / "judge/stream_math500.jsonl").write_text(
                "".join(json.dumps(dict(id=i, judge_verdict="CORRECT")) + "\n" for i in range(200)))
        with gzip.open(path, "wt") as stream:
            for i in range(200):
                print(json.dumps(dump(i, 100)), file=stream)
    data, md = rs.reply_structure(tmp_path, tmp_path, TOK)
    assert list(data["models"]) == ["teacher", "S", "W2", "BT", "A_rqb", "N1c"]
    assert "| N1c | 0/200 (0.00%) |" in md
    assert "accuracy" not in data["models"]["N1c"]
    assert data["interpretation"]["line"] in md
    path = tmp_path / "N1d160" / rs.DUMP
    path.parent.mkdir(parents=True)
    assert rs.reply_structure(tmp_path, tmp_path, TOK) == (data, md)
    path.write_bytes((tmp_path / "N1c" / rs.DUMP).read_bytes())
    added, md = rs.reply_structure(tmp_path, tmp_path, TOK)
    assert "| N1d160 | 0/200 (0.00%) |" in md
    assert added["models"].pop("N1d160") == data["models"]["N1c"]
    assert data == added
    b3_dump = tmp_path / "B3_final" / rs.DUMP
    b3_dump.parent.mkdir(parents=True)
    present, original_md = rs.reply_structure(tmp_path, tmp_path, TOK)
    b3_dump.write_bytes(path.read_bytes())
    added, md = rs.reply_structure(tmp_path, tmp_path, TOK)
    assert added["models"].pop("B3_final") == present["models"]["N1c"]
    assert json.dumps(present) == json.dumps(added)
    assert original_md == "".join(line for line in md.splitlines(keepends=True) if "| B3_final |" not in line)
