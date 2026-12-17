"""CPU checks for N1d160 timing, voicing and blind judge validation."""
from collections import Counter
import gzip
import json
from types import SimpleNamespace

import pytest

from analysis.exp02 import r1f_premature as timing, retention_r1_anchoring as anchor
from analysis.exp02 import retention_r1_validation as review
from analysis.exp02.retention_r1_structure import Segments, wilson


def test_letter_variation_only_counts_strict_changes(tmp_path, monkeypatch):
    path = tmp_path / "dump.gz"
    items = {"other": dict(correct=True)}
    with gzip.open(path, "wt") as f:
        for i, marker in ((19, "#"), (22, "!")):
            sid = f"ifeval/{i}/speech_mid"
            items[sid] = dict(correct=i == 19)
            check = dict(id="keywords:letter_frequency", kwargs=dict(letter=marker))
            print(json.dumps(dict(spec=dict(id=sid, constraints=[check]))), file=f)

    def evaluate(row, tok, reply):
        spec = row["spec"]
        return dict(all="19" in spec["id"] and spec["constraints"][0]["kwargs"]["letter"] == "z")

    monkeypatch.setattr(timing.p3_metrics, "derive_kinds", lambda *args: None)
    monkeypatch.setattr(timing.p3_metrics, "reply_segments", lambda *args: [])
    monkeypatch.setattr(timing.p3_metrics, "ifeval_checks", evaluate)
    assert timing.letter_variation(path, None, items) == dict(
        variable_ids=["ifeval/19/speech_mid"], minimum=1, maximum=2)


def test_voicing_keeps_missing_finals_and_distinguishes_switches():
    def row(first, post, final, later=True):
        return anchor.analyze(dict(first_reply=first, post_thinking=post, final_reply=final,
                                   gold="2", later_reply=later))

    result = anchor.voicing([row("1", "2", "2"), row("1", "2", "unsure", False),
                             row("2", "2", "2"), row("unsure", "2", "2"), row("1", "3", "3")])
    assert result["switch"] == dict(final_matches=anchor.rate(1, 2), no_later_reply=1)
    assert result["all"] == dict(final_matches=anchor.rate(3, 4), no_later_reply=1)


def test_anchoring_optional_b3_preserves_existing_rows(tmp_path, monkeypatch):
    def items(model):
        return [anchor.analyze(dict(id=str(i), source=model, problem="p", gold="2", branch=False,
                                    judge_verdict="CORRECT" if i < 5 else "INCORRECT",
                                    first_reply="1", post_thinking="2", final_reply="2",
                                    thought_after=True, later_reply=True, trailing_empty=False))
                for i in range(10)]

    monkeypatch.setattr(anchor.structure, "Segments", lambda tok: None)
    monkeypatch.setattr(anchor, "model_items", lambda out, model, parser, tok: items(model))
    monkeypatch.setattr(anchor, "teacher_items", lambda *args: items("teacher"))
    n1c = tmp_path / "N1c" / anchor.structure.DUMP
    n1c.parent.mkdir(parents=True)
    n1c.touch()
    before, original_md = anchor.anchoring(None, tmp_path, None)
    files = {path.name: path.read_bytes() for path in (tmp_path / "anchoring").iterdir()}
    b3 = tmp_path / "B3_final" / anchor.structure.DUMP
    b3.parent.mkdir(parents=True)
    assert anchor.anchoring(None, tmp_path, None) == (before, original_md)
    b3.touch()
    after, md = anchor.anchoring(None, tmp_path, None)
    for section in ("models", "voicing"):
        assert after[section].pop("B3_final") == before[section]["N1c"]
    assert json.dumps(after) == json.dumps(before)
    assert original_md == "".join(line for line in md.splitlines(keepends=True)
                                  if not line.startswith(("| B3_final |", "- B3_final ")))
    assert files == {name: (tmp_path / "anchoring" / name).read_bytes() for name in files}


def test_blind_segments_join_across_empty_reply(monkeypatch):
    vocab = {"<|rt_r|>": 1, "<|rt_end|>": 2, "<|rt_t|>": 3, "<|rt_sleep|>": 4}
    long = "A" * 320 + "B" * 320
    tok = SimpleNamespace(convert_tokens_to_ids=vocab.__getitem__, get_added_vocab=lambda: vocab,
                          decode=lambda ids: "".join(long if i == 8 else str(i) for i in ids))
    ids = [1, 8, 3, 5, 1, 2, 6, 4, 6, 1, 7, 1, 9, 3, 6]
    roles = ["model"] * len(ids)
    roles[8] = "env"
    row = dict(ids=ids, roles=roles, spec=dict(id="id", text="p", gold="g"))
    short = dict(row, ids=ids[:11], roles=roles[:11])
    monkeypatch.setattr(anchor.structure, "model_rows", lambda run: [(row, "CORRECT"), (short, "INCORRECT")])
    result, = anchor.long_replies(None, Segments(tok), tok)
    assert result == dict(id="id", problem="p", gold="g", thinking_tokens_between=[2, 0],
                          segments=["A"*300 + "…" + "B"*299, "7", "9"])


def population(positives=40):
    return [dict(id=str(i), problem="p", gold="g", reply=f"exact {i} ", no_answer=None,
                 judge_verdict="CORRECT" if i < positives else "INCORRECT", raw="secret", segments=i % 6 + 1)
            for i in range(80)]


@pytest.mark.parametrize("positives,expected", [(40, 20), (3, 3), (75, 35)])
def test_sampling(positives, expected):
    rows = population(positives)
    rows += [dict(id="missing", judge_verdict="NO_ANSWER"), dict(id="error", judge_verdict="PARSE_FAILURE")]
    sample = review.sample(rows)
    assert sample == review.sample(rows[::-1])
    assert len({r["id"] for r in sample}) == len(sample) == 40
    assert Counter(r["judge_verdict"] for r in sample) == {"CORRECT": expected, "INCORRECT": 40-expected}
    if expected == 20:
        assert Counter(r["judge_verdict"] for r in sample if r["segments"] >= 4) == {"CORRECT": 10, "INCORRECT": 10}
    with pytest.raises(ValueError, match="distinct"):
        review.sample(rows + rows[:1])
    with pytest.raises(ValueError, match="40"):
        review.sample(rows[:39])


def test_agreement_by_segment_count():
    rows = [dict(id=i, judge_verdict=v, human_verdict=h, segments=n) for i, (v, h, n) in enumerate([
        ("CORRECT", "INCORRECT", 3), ("CORRECT", "CORRECT", 4), ("INCORRECT", "INCORRECT", 3),
        ("INCORRECT", "CORRECT", 2), ("INCORRECT", "INCORRECT", 1)])]
    result = review.agreement(rows)
    assert result["overall"]["agreement"] == .6
    assert result["overall"]["kappa"] == pytest.approx(1/6)
    assert result["overall"]["disagreements"] == [rows[0], rows[3]]
    assert result["segments_ge3"]["false_positive_rate"] == review.proportion(1, 2)
    assert result["segments_ge3"]["agreement"] == pytest.approx(2/3)
    assert result["segments_ge3"]["kappa"] == pytest.approx(.4)
    assert result["segments_lt3"]["false_positive_rate"] == review.proportion(0, 0)
    assert review.agreement(rows[:1])["segments_lt3"]["agreement"] is None


@pytest.mark.parametrize("phase,finish", [("judge-sample", "judge-agreement"), ("judge-candidates", "judge-corrected")])
def test_review_files(tmp_path, monkeypatch, phase, finish):
    from transformers import AutoTokenizer

    rows = population()
    rows.append(dict(id="missing", judge_verdict="NO_ANSWER", segments=5))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(review, "population", lambda *args: rows)
    dest = tmp_path / "review"

    def run(command):
        review.validate(tmp_path, tmp_path, dest, command)

    run(phase)
    path = dest / (phase[6:] + ".jsonl")
    blind = review.read_rows(path)
    assert all(set(r) == {"id", "problem", "gold", "reply", "no_answer", "human_verdict"}
               and r["human_verdict"] is None and r["reply"] == f"exact {sid} " for sid, r in blind.items())
    if phase == "judge-sample":
        key = review.read_rows(dest / "key.jsonl")
        assert key.keys() == blind.keys()
        assert all(set(r) == {"id", "judge_verdict", "raw", "segments"} for r in key.values())
    else:
        assert blind.keys() == {str(i) for i in range(40) if i % 6 >= 2}
    with pytest.raises(ValueError, match="CORRECT"):
        run(finish)
    responses = [dict(r, human_verdict="INCORRECT" if i == 0 else "CORRECT")
                 for i, r in enumerate(reversed(blind.values()))]

    def fill(items):
        path.write_text("".join(json.dumps(r)+"\n" for r in items))

    fill(responses[:-1])
    with pytest.raises(ValueError, match="IDs"):
        run(finish)
    fill(responses + responses[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        run(finish)
    fill([dict(responses[0], reply="other"), *responses[1:]])
    with pytest.raises(ValueError, match="Changed"):
        run(finish)
    fill(responses)
    original = path.read_bytes()
    run(phase)
    assert path.read_bytes() == original
    run(finish)
    result = json.loads((dest / (finish[6:] + ".json")).read_text())
    if phase == "judge-sample":
        assert result["overall"]["n"] == 40
        (dest / "key.jsonl").write_text("")
        with pytest.raises(ValueError, match="key"):
            run(finish)
    else:
        assert result["reviewed"] == len(blind)
        assert result["original"] == review.proportion(40, 81)
        assert result["corrected"] == dict(review.proportion(39, 81), wilson95_pct=wilson(39, 81))
