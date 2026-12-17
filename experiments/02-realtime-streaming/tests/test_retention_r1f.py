"""First-marker timing and sentence-level exposure for R1 IFEval."""
from rtstream import paths as rtpaths

from collections import Counter
import json
import os
from pathlib import Path

import pytest

from analysis.exp02 import r1f_premature as diag
from analysis.exp02.retention_r1_structure import opening_delay, opening_metrics


def synthetic():
    # The filler starts after 0.1 s but is delivered 0.6 s after the quote.
    units = [(0.2, 'Done?"', False), (.8, " uh", True), (1., " Use", False),
             (1.4, " caps.", False), (1.9, " Thanks", False)]
    arrivals = [[t, 0, i, 1, onset] for i, (t, onset) in
                enumerate([(10, 0), (40, 15), (50, 40), (70, 50), (95, 90)])]
    return diag.schedule(dict(id="example", units=units), arrivals)


@pytest.mark.parametrize("clock,group,silence,words,sentences", [
    (9, "C", None, 4, 3), (10, "B", 0, 3, 2), (34, "B", .48, 3, 2),
    (35, "A", .5, 3, 2), (40, "C", 0, 3, 2), (60, "C", .2, 2, 2),
    (70, "B", 0, 1, 1), (95, "on_time", None, None, None),
    (96, "on_time", None, None, None), (None, "empty", None, None, None),
])
def test_opening(clock, group, silence, words, sentences):
    row = dict(ids=[5, 5, 5], roles=["env", "model", "model"] if clock is not None else ["env"] * 3,
               clock_at=[0, clock, 110], input_end=95)
    item = diag.classify(row, synthetic(), 5)
    assert item["group"] == group
    assert item.get("silence_s") == silence
    assert item.get("words_left") == words
    assert item.get("sentences_left") == sentences


def test_pauses():
    plan = synthetic()
    assert plan.ends == [1, 3, 4]
    assert [p["gap_s"] for p in plan.pauses] == [.6, .5]
    assert [p["to_onset_s"] for p in plan.pauses] == [.1, .4]
    result = diag.pause_summary({"s": dict(sentences=3, pauses=plan.pauses, checks=[])})
    assert result["gap_s"]["ge_0.6"]["count"] == 1
    assert result["to_onset_s"]["ge_0.5"]["count"] == 0


def test_exposure():
    prompt = dict(words=4, sentence_end_words=[1, 3, 4],
                  checks=[dict(first=a, last=b) for a, b in [(1, 1), (2, 2), (1, 2), (3, 3)]])
    assert diag.exposure(prompt, dict(words_left=3)) == ["before", "after", "overlap", "after"]
    assert diag.exposure(prompt, dict(words_left=2)) == ["before", "overlap", "overlap", "after"]


def test_long_silence_subset_and_empty_class():
    rows = {i: dict(group="A", delay_s=-1, correct=True, words_left=2, sentences_left=1,
                    silence_s=s, next_word_started=False, exposure="after", failed_positions=[])
            for i, s in enumerate([.5, .58, .6])}
    result = diag.summarize(rows)
    a = result["classes"]["A"]
    assert a["ge_06"] == diag.proportion(1, 3)
    assert a["ge_06_strict"]["count"] == 1
    assert result["classes"]["empty"]["strict"]["wilson95_pct"] is None


def test_failures_and_pairs():
    rows = [dict(correct=ok, group="A", exposure="after", failed_positions=failed)
            for ok, failed in [(True, []), (False, ["after", "before"]), (False, ["before"]), (False, None)]]
    result = diag.absorption(rows)
    assert result["strict"]["after"]["pct"] == 25
    assert result["failed_after"] == diag.proportion(1, 3)
    assert result["only_after"] == 0 and result["only_before"] == result["blank"] == 1
    for row in rows:
        row.update(positions=["before", "after"], each=[row["correct"], row["correct"]])
    bt = {i: dict(group=k, correct=i == 1, each=[i == 1, True])
          for i, k in enumerate(["on_time", "on_time", "B", "empty"])}
    matched = diag.paired(dict(BT=dict(items=bt), other=dict(items=dict(enumerate(rows)))))["other"]
    pairs = matched["all"]
    assert pairs["model"]["n"] == 2 and pairs["wins"] == pairs["losses"] == 1
    assert matched["after"]["late_model"]["count"] == 1
    assert matched["after"]["late_bt"]["count"] == 2


def test_real_models_match_r1(monkeypatch):
    storage = Path(rtpaths.root())
    root = storage / "runs/retention/r1"
    if not (root / "specs/specs_r1_ifeval.jsonl").exists():
        pytest.skip("R1 specs unavailable")
    from transformers import AutoTokenizer
    from rtstream import sentsplit

    monkeypatch.setattr(sentsplit, "ON", True)
    monkeypatch.setattr(sentsplit, "NLTK_DATA", str(storage / "nltk_data"))
    tok = AutoTokenizer.from_pretrained(storage / "runs/rt_base_markers", local_files_only=True)
    reply = tok.convert_tokens_to_ids("<|rt_r|>")
    specs, schedules, prompts = diag.inputs(root, tok)
    assert len(prompts) == 541
    assert sum(len(p["checks"]) for p in prompts.values()) == 834
    expected = {"A_rqb": (1, 66.0), "N1c": (2, 62.66), "BT": (2, 25.88)}
    for model in diag.MODELS:
        path = root / model / diag.DUMP
        if not path.exists():
            continue
        delays, counts = [], Counter()
        for _, row, item in diag.openings(path, specs, schedules, reply):
            counts[item["group"]] += 1
            delay = opening_delay(row, reply)
            if delay is not None:
                delays.append(delay)
        ref = opening_metrics(delays, 541)
        assert counts.total() == 541
        assert counts["empty"] == ref["empty"]["count"]
        assert sum(counts[g] for g in diag.EARLY) == ref["premature"]["count"]
        assert ref["premature"] == json.loads((path.parents[1] / "score.json").read_text())["premature"]
        if model in expected:
            digits, pct = expected.pop(model)
            assert round(ref["premature"]["pct"], digits) == pct
    assert not expected
