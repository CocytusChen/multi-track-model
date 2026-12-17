"""Fixed definition, dump boundaries and paired inference for the repetition audit."""
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.exp02 import repeated_segments as rep


VOCAB = {"<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3, "<|rt_sleep|>": 4}
TOK = SimpleNamespace(convert_tokens_to_ids=VOCAB.__getitem__, get_added_vocab=lambda: VOCAB,
                      decode=lambda ids: "".join(ids))
TEXT = "abc def ghijklmnopqr"


def test_definition():
    assert rep.normalize("  ＨI，  It's\tME! — \n") == "hi its me"
    assert len(TEXT) == 20
    for changes, hits in [(1, (1, 1, 1)), (2, (1, 1, 0)), (3, (1, 0, 0)),
                          (4, (1, 0, 0)), (5, (0, 0, 0))]:
        later = TEXT[:-changes] + "z" * changes
        counts, _ = rep.score_item([[rep.Segment(TEXT), rep.Segment(later)]], TOK)
        assert tuple(counts[r] for r in rep.RATIOS) == hits
    long = "some prefix " + TEXT + " plus a suffix"
    assert rep.match_score(TEXT, long) == rep.match_score(long, TEXT) == 1
    assert rep.match_score(TEXT[:-1], long) == 0
    two = "supercalifragilistic expialidocious"
    assert rep.match_score(two, two) == rep.match_score(long + two, two) == 0
    assert rep.match_score(two, two + " now") == 0
    assert rep.match_score("i am ok", "i am ok") == 1


def test_arrivals_empty_openings_and_r1():
    # A wake, an empty reply and a user remark at the last opening.
    ids = [2, TEXT, 3, 1, "ab", 4, 2, " ", 3, "cd", 2, TEXT, 3, 2, TEXT]
    row = dict(ids=ids, roles=["model"] * len(ids), clock_at=list(range(len(ids))),
               arrivals=[[0, 0], [13, 1]])
    row["roles"][5] = "env"
    parser = rep.Segments(TOK)
    timing = list(rep.turns(row, parser, TOK, True))
    assert [len(g) for g in timing] == [2, 1]
    assert timing[0][0].thinking == ["ab", "cd"]
    counts, examples = rep.score_item(timing, TOK)
    assert counts["after_first"] == counts[.90] == 1
    assert examples[0]["thinking"] == "abcd"
    assert examples[0]["thinking_tokens"] == 2
    r1, _ = rep.score_item(rep.turns(row, parser, TOK, False), TOK)
    assert r1["after_first"] == r1[.90] == 2
    row["arrivals"].append([7, 0])
    counts, _ = rep.score_item(rep.turns(row, parser, TOK, True), TOK)
    assert counts["after_first"] == counts[.90] == 0


def test_latest_match_nonadjacent_thinking_and_denominators():
    group = [rep.Segment(TEXT, ["a" * 300]), rep.Segment("something else", ["b" * 305]),
             rep.Segment(TEXT.upper() + "!"), rep.Segment(TEXT), rep.Segment(TEXT)]
    counts, cases = rep.score_item([group], TOK)
    assert [x["earlier_index"] for x in cases] == [1, 3, 4]
    assert cases[0]["thinking"] == "a" * 300 + "…" + "b" * 299
    assert counts["no_new_thinking"] == 3
    assert counts["short"] == 1
    silent, _ = rep.score_item([], TOK)
    summary = rep.summarize({("p1", 0, "first"): counts, ("p1", 0, "second"): silent})
    rates = summary["rates"]["0.90"]
    assert rates["repeated_segments"] == dict(count=3, n=4, pct=75)
    assert rates["items"] == rates["heavy"] == rep.item_rate(1, 2)
    assert rates["items"]["wilson95_pct"] == pytest.approx([9.4531, 90.5469], abs=.0001)
    assert rates["max_repeats"] == 3
    assert rep.summarize({("p1", 0, "silent"): silent})["rates"]["0.90"]["repeated_segments"]["pct"] is None


def test_precedent_rules():
    classify = rep.precedent
    assert classify(4, "Again. Again.", "", "") == "no_new_thinking"
    assert classify(5, "Check the algebra!", "Check the algebrx.", "") == "thinking_loop"
    assert classify(5, "Start again. Start again.", "", "") == "thinking_loop"
    eight = "one two three four five six seven eight"
    assert classify(18, eight + " " + eight, "", "") == "thinking_loop"
    assert not rep.thinking_loop("", eight + " " + eight + " extra")
    assert rep.thinking_loop(eight, eight + " extra")
    assert classify(5, "Maybe it is 9", "", "") == "unfinished_thought"
    assert classify(5, "No idea.", "", "") == "unfinished_thought"
    assert classify(5, "Try 3.", "We saw 3.", "") == "unfinished_thought"
    assert classify(5, "Try 3.", "", "The answer is 3.") == "unfinished_thought"
    assert classify(5, "Try 4.", "", "The answer is 3.") == "other"
    assert classify(5, "Now x = y.", "", "") == "other"
    assert classify(5, "Now x = y.", "", "Given x=y") == "unfinished_thought"


def test_paired_bootstrap_and_mcnemar():
    keys = [("content", i % 2, str(i // 2)) for i in range(10)]
    d = dict.fromkeys(keys, True)
    c = {k: i >= 8 for i, k in enumerate(keys)}
    c["v2", 0, "0"] = True
    stats = rep.paired(d, c)
    assert stats == rep.paired(d, dict(reversed(list(c.items()))))
    assert (stats["n"], stats["unmatched_c"], stats["spec_ids"]) == (10, 1, 5)
    assert (stats["d_only"], stats["c_only"]) == (8, 0)
    assert stats["difference_pp"] == 80
    assert stats["ci95_pp"] == [50, 100]
    assert stats["id_block_ci95_pp"] == [40, 100]
    assert stats["mcnemar_exact_p"] == 2 / 256
    assert rep.paired(d, d)["mcnemar_exact_p"] == 1
    assert rep.paired(c, d)["ci95_pp"] == [-100, -50]
    d[keys[9]] = False
    assert rep.paired(d, c)["mcnemar_exact_p"] == 2 * (1 + 9) / 512
    assert rep.paired(d, {})["n"] == 0


def test_missing_suite_seed_and_pairing(tmp_path):
    for model, seed in [("N1d160", 0), ("N1c", 1)]:
        path = tmp_path / "timing" / rep.READ_ROOTS[model] / "p1/specs/dump"
        path.mkdir(parents=True)
        with gzip.open(path / f"tsample_c0_r1.0_seed{seed}.jsonl.gz", "wt") as stream:
            stream.write(json.dumps(dict(spec=dict(id="same"), ids=[], roles=[], arrivals=[])) + "\n")
    result, examples = rep.analyze(tmp_path, TOK)
    assert result["pairs"]["pooled_read"]["n"] == 0
    assert not examples
    md = rep.markdown(result)
    assert "N1d160 p1 seed 1 missing" in md
    assert "BT content seed 0 missing" in md


def test_blind_reader():
    runs = Path(os.environ.get("RTSTREAM_ROOT", ".")) / "runs"
    directory = runs / "retention/r1/anchoring"
    if not (directory / "segments4_reader_N1d160_20261212.json").exists():
        pytest.skip("Needs the archived blind reader and R1 stream")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(runs / "rt_base_markers", local_files_only=True)
    parser = rep.Segments(tok)
    flags = {}
    with (directory / "segments4_N1d160.jsonl").open() as stream:
        extract = {r["id"]: r for r in map(json.loads, stream)}
    with gzip.open(rep.dumps(runs, "N1d160", "math500")[0], "rt") as stream:
        for row in map(json.loads, stream):
            sid = row["spec"]["id"]
            groups = list(rep.turns(row, parser, tok, False))
            if sid in extract:
                group, = groups
                texts = [s.text if len(s.text) <= 600 else s.text[:300] + "…" + s.text[-299:] for s in group]
                assert texts == extract[sid]["segments"]
                assert [len(s.thinking) for s in group[:-1]] == extract[sid]["thinking_tokens_between"]
            counts, _ = rep.score_item(groups, tok)
            flags["math500", 0, sid] = counts[.90] > 0
    check = rep.reader_check(directory, flags)
    ids = (23, 62, 80, 89, 175, 183, 206, 264, 311, 375, 377, 419, 444, 497)
    assert set(check["repetition"]) == {f"math500/{i}/speech_mid" for i in ids}
    assert check["n_read"] == 41 and check["missing"] == 0
    assert check["flagged"] == 11
    assert {sid for sid, hit in check["repetition"].items() if not hit} == {
        f"math500/{i}/speech_mid" for i in (89, 175, 311)
    }
