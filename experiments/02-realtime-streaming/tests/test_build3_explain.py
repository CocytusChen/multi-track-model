"""build3_explain: synthetic unit tests, plus one end-to-end check that the step-276 run reproduces the registered
table values (skipped when the read data are absent). CPU only."""
from rtstream import paths as rtpaths

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("RT_SENT", "punkt")

from analysis.exp02 import build3_explain as x

S = Path(rtpaths.root()) / "runs/timing"
READS = S / "build3/reads/step276"
TIMING_READ = S / "build3/train/B3/candidate/read_ckpt_step276"
TABLE = S / "build3/scores276/table_prejudge"


# ---------------------------------------------------------------- synthetic

def window(family, *openings):
    return dict(family=family, raw="Hold on, I have more.", openings=[
        dict(window_s=t, check_in_like=ci, answer_reason=ans, text="still there?") for t, ci, ans in openings])


def test_wait_metric_rescoring_keeps_registered_layout():
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    draws = {"explicit_wait": {"a": [dict(keys=["1", "2"]), dict(keys=["3", "4"])],
                               "b": [dict(keys=["5", "6"]), dict(keys=["7", "8"])]}}
    rows = {("a", ("1", "2")): window("ask_wait", (9.0, True, False)),        # allowed check-in under v3
            ("a", ("3", "4")): window("ask_wait", (3.0, True, False)),        # early
            ("b", ("5", "6")): window("will_continue"),                        # silent
            ("b", ("7", "8")): window("will_continue", (9.0, False, False))}   # not genuine
    assert x.wait_metric(draws, rows, v3.score_window) == {"a": [0, 1], "b": [0, 1]}
    strict = lambda r: dict(violation=bool(r["openings"]))                      # the registered v2 reading
    assert x.wait_metric(draws, rows, strict) == {"a": [1, 1], "b": [0, 1]}
    s = x.window_summary(rows)
    assert s["all"]["opened"] == 3 and s["all"]["v3_violations"] == 2 and s["all"]["allowed_checkins"] == 1
    assert s["all"]["v3_first_reason"] == {"early": 1, "not_genuine": 1}


def test_early_metric_and_counts():
    def o(context, counted=True, ack=False, ci=False, allowed=False):
        return dict(context=context, counted=counted, brief_ack_text=ack, checkin_v1=ci, checkin_v2_text=False,
                    policy_allowed=allowed, v2_exempt=not counted, text="Okay", elapsed_s=1.0)
    items = {"a": dict(task="dolly", too_early=True, openings=[o("R_lt_0.5s")]),
             "b": dict(task="null", too_early=True, openings=[o("N_pause_lt_8s", ack=True)]),
             "c": dict(task="null", too_early=False, openings=[o("null_window_lt_8s", counted=False)]),
             "d": dict(task="corr", too_early=False, openings=[])}
    assert x.early_metric(items) == {"a": [1], "b": [1], "c": [0], "d": [0]}
    assert x.early_metric(items, lambda e: not e["brief_ack_text"]) == {"a": [1], "b": [0], "c": [0], "d": [0]}
    c = x.early_counts(items)
    assert (c["items_too_early"], c["openings"], c["brief_ack_like"], c["v2_exempt_already_removed"]) == (2, 2, 1, 1)
    assert c["items_by_context"] == {"N_pause_lt_8s": 1, "R_lt_0.5s": 1}


def obs(panel, kind, split, event, stop, i, filler=False, exposed=True):
    return dict(id=f"{panel}/{i}/{kind}", src=f"gsm8k_test/{i}", seed=i % 4, kind=kind,
                group="backchannel" if "backchannel" in kind else kind, split=split, event=event, filler=filler,
                exposed=exposed, stop_20=stop, task="gsm8k", boundary="sentence")


def test_collision_q3_split_and_reproduction():
    gate = [obs("collision", "lexicon_backchannel", "v2", "okay", True, 0),
            obs("collision", "backchannel", "v2", "gotcha", False, 1),
            obs("held", "backchannel", "heldout", "um, got it", True, 2, filler=True),
            obs("held", "backchannel", "heldout", "um, got it", False, 3, exposed=False),   # not exposed: out
            dict(obs("held", "control", None, "", None, 4), kind="control")]
    cc = [obs("collision_c", "backchannel", "heldout", "I see.", False, 5),
          obs("collision_c", "correction", "heldout", "no, 5", True, 6)]                      # not backchannel: out
    r = x.collision_q3(gate, cc, gate, cc, dict(hits=2, n=4))
    c = r["candidate"]
    assert c["total"]["hits"] == 2 and c["total"]["n"] == 4
    assert c["by_arm"]["gate held/ (unseen)"] == dict(hits=1, n=1, pct=100.0)
    assert c["held_out_only"]["n"] == 2
    with pytest.raises(ValueError):
        x.collision_q3(gate, cc, gate, cc, dict(hits=3, n=4))


def wc_row(i, tier, violation, first=None, openings=()):
    return dict(family="will_continue", id=f"waitc/will_continue/{i}/{tier}/speech_mid", seed=i % 2, key=f"k{i % 3}",
                raw=f"I have more to say {i % 3}.", openings=[dict(o) for o in openings],
                score=dict(violation=violation, first=first, failures=[first] if first else []))


def test_will_continue_breakdown():
    late = dict(window_s=9.0, check_in_like=False, answer_reason="content", text="The answer is 4.")
    early = dict(window_s=2.0, check_in_like=False, answer_reason=False, text="Okay")
    rows = [wc_row(0, "5s", True, "early", [early]), wc_row(1, "10s", True, "not_genuine", [late]),
            wc_row(2, "10s", False), wc_row(3, "20s", False)]
    b = x.wc_breakdown(rows)
    assert b["total"] == dict(hits=2, n=4, pct=50.0)
    assert b["by_tier"]["10s"] == dict(hits=1, n=2, pct=50.0)
    assert b["by_reason"] == {"early": 1, "not_genuine (not check-in-like, answer-like)": 1}
    assert b["forms"] == {"statement": 4}
    with pytest.raises(ValueError):
        x.will_continue_q3(rows, rows, dict(hits=1, n=4))


def test_absorption_pairs_and_tests():
    rows = {("v2", 0, "a"): dict(absorbed=True, absorption_strict=True),
            ("v2", 0, "b"): dict(absorbed=True, absorption_strict=False),
            ("v2", 1, "b"): dict(absorbed=False, absorption_strict=True),
            ("v2", 0, "c"): dict(absorbed=True, absorption_strict=None)}
    assert x.absorption_set(rows) == {("v2", 0, "a"): True, ("v2", 0, "b"): False}
    assert x.mcnemar_exact(0, 0) == 1.0
    assert x.mcnemar_exact(15, 21) == x.mcnemar_exact(21, 15)
    assert x.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    pairs = {("v2", s, f"i{i}"): (1, 0) if i < 3 else (1, 1) for i in range(10) for s in (0, 1)}
    lo, hi = x.cluster_bootstrap(pairs)
    assert lo <= -30 <= hi and hi <= 0
    assert x.cluster_bootstrap(pairs) == [lo, hi]                             # fixed seed


def test_parse_reads_expansion(tmp_path):
    a = x.parse(["--name", "n", "--reads", str(tmp_path / "r"), "--timing", "t", "--table", str(tmp_path / "tab"),
                 "--out", "o"])
    assert a.retention == str(tmp_path / "r/retention") and a.holdout == str(tmp_path / "r/holdout/holdout")
    assert a.wait_c == str(tmp_path / "r/wait_c")
    assert a.gate_obs == str(tmp_path / "tab/inputs/gate_rescore/observations.jsonl")

# ---------------------------------------------------------------- A: overlap-free detector

DETECTOR_TEXTS = ["Are you still there?", "Take your time, I'm here when you're ready to share.",
                  "Feel free to share more about the garden whenever you like.", "Still thinking about the recipe?",
                  "Should I wait while you finish your list?", "The answer is 42.", "Okay.", "",
                  "Just checking in: do you want me to keep going with the budget plan or wait for you?",
                  "Let me finish the list: mouse, goldfish, bears, and the remaining animals you mentioned in order."]
DETECTOR_HEARD = ["", "Hold on, I want to share one more thing about the garden.", "Wait, the recipe and the list.",
                  "budget plan", "I have more to say."]


def test_no_overlap_detector_differs_only_on_overlap():
    from analysis.exp02 import timing_eval as ev
    seen = set()
    for text in DETECTOR_TEXTS:
        free = x.checkin_v2_no_overlap(text)
        assert free == ev.checkin_text_v2(text, "")                            # no heard text: identical
        for heard in DETECTOR_HEARD:
            reg = ev.checkin_text_v2(text, heard)
            overlap = bool(ev.content_words(text) & ev.content_words(heard))
            assert reg == (free and not overlap)                               # the only difference is the overlap rule
            seen.add((reg, free))
    assert {(True, True), (False, True), (False, False)} <= seen              # all three cases exercised


def test_no_overlap_row_and_v3_rescore():
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    heard_only = dict(window_s=9.0, check_in_like=False, answer_reason=None, text="Feel free to share more.")
    row = dict(family="ask_wait", raw="Hold on, I want to share more.", openings=[heard_only])
    assert v3.score_window(row)["violation"] and v3.score_window(row)["first"] == "not_genuine"
    assert not x.v3_no_overlap(row)["violation"] and x.v3_no_overlap(row)["allowed_s"] == 9.0
    assert row["openings"][0]["check_in_like"] is False                       # input row unchanged
    bad = dict(row, openings=[dict(heard_only, text="The answer is 42.", check_in_like=True)])
    with pytest.raises(ValueError):                                            # registered True must imply variant True
        x.no_overlap_row(bad)


# ---------------------------------------------------------------- B: label sheet

def opening(source, i, *, ci, free, ans=None, w=9.0, family="will_continue", text=None):
    return dict(source=source, family=family, id=f"{source}/{i}", seed=[1, 2], step=100 + i, cue="Hold on, I'll share.",
                text=text or f"opening {i}", cue_s=w + 0.04, window_s=w, check_in_like=ci, answer_reason=ans,
                answer_content=ans == "content", check_in_like_no_overlap=free)


def synthetic_openings():
    ops = [opening("wait_c", i, ci=False, free=True) for i in range(5)]                    # (i)
    ops += [opening("R1", i, ci=False, free=True, family="ask_wait") for i in range(5, 7)]  # (i)
    ops += [opening("holdout", i, ci=True, free=True) for i in range(10, 40)]               # (ii)
    ops += [opening("wait_c", i, ci=False, free=False, ans="close", w=2.0) for i in range(40, 70)]  # (iii)
    ops += [opening("wait_c", 70, ci=False, free=True, w=3.0),                              # early: no class
            opening("wait_c", 71, ci=False, free=True, ans="content")]                      # answer, not (i)
    return ops


def test_sheet_classes_blinding_and_seed(tmp_path):
    ops = synthetic_openings()
    assert [x.sheet_class(o) for o in ops[-2:]] == [None, "answer"]
    meta = x.build_sheet(ops, "M1", tmp_path / "a")
    assert meta["seed"] == "build3/explain/checkin_sheet/v1/M1"
    assert meta["counts"] == dict(overlap_only=7, registered_genuine=20, answer=20)
    assert meta["pools"] == dict(overlap_only=7, registered_genuine=30, answer=31)
    sheet = json.loads((tmp_path / "a/sheet.json").read_text())
    key = json.loads((tmp_path / "a/key.json").read_text())
    assert len(sheet) == 47 and {s["id"] for s in sheet} == set(key)
    assert all(set(s) == {"id", "cue", "opening"} for s in sheet)
    assert all(len(s["id"]) == 12 and int(s["id"], 16) >= 0 for s in sheet)
    md = (tmp_path / "a/sheet.md").read_text()
    assert x.SHEET_QUESTION in md and "M1" not in md and "overlap_only" not in md and "wait_c" not in md
    assert [k["cls"] for k in key.values()] != sorted(k["cls"] for k in key.values())    # shuffled
    for f, h in meta["sha256"].items():
        assert x.sha256(tmp_path / "a" / f) == h
    assert x.build_sheet(list(reversed(ops)), "M1", tmp_path / "b")["sha256"] == meta["sha256"]   # deterministic
    assert x.build_sheet(ops, "M2", tmp_path / "c")["sha256"]["sheet.json"] != meta["sha256"]["sheet.json"]
    with pytest.raises(FileExistsError):
        x.build_sheet(ops, "M1", tmp_path / "a")


def test_reader_files_carry_only_id_cue_opening(tmp_path):
    ops = synthetic_openings()
    x.build_sheet(ops, "M1", tmp_path / "s")
    sheet = json.loads((tmp_path / "s/sheet.json").read_text())
    assert sheet and all(list(item) == ["id", "cue", "opening"] for item in sheet)
    md = (tmp_path / "s/sheet.md").read_text()
    items = md.split("\n## ")[1:]
    assert len(items) == len(sheet)
    for block, item in zip(items, sheet):
        lines = [line for line in block.split("\n")[1:] if line.strip()]
        assert block.split("\n")[0] == item["id"]
        assert lines == [f"- Cue: {item['cue']}", f"- Opening: {item['opening']}"]
    assert "second" not in md.lower() and "9.0" not in md and "9.04" not in md
    key = json.loads((tmp_path / "s/key.json").read_text())
    assert all(k["seconds_since_cue"] == 9.0 or k["seconds_since_cue"] == 2.0 for k in key.values())


def wc_window(i, opening_text, ci, w=9.0):
    return dict(id=f"wait_c/{i}", seed=[1, 2], family="will_continue", raw="Hold on, I'll share.",
                openings=[dict(step=100 + i, window_s=w, cue_s=w + 0.04, check_in_like=ci, answer_reason=None,
                               text=opening_text)], registered_violation=not ci)


def test_label_estimate(tmp_path):
    ops = synthetic_openings()
    windows = [wc_window(i, f"opening {i}", False) for i in range(5)] + [wc_window(i, "ok", True) for i in range(80, 85)]
    x.build_sheet(ops, "M1", tmp_path / "s", windows=windows,
                  extra=dict(will_continue_registered=[5, 10], will_continue_bar_pct=5.625))
    key = json.loads((tmp_path / "s/key.json").read_text())
    ids = sorted(key)
    wc_ids = [i for i in ids if key[i]["cls"] == "overlap_only" and key[i]["source"] == "wait_c"]
    a = [dict(id=i, answer="YES" if key[i]["cls"] != "answer" else "NO") for i in ids]
    b = [dict(id=i, answer="yes" if key[i]["cls"] == "registered_genuine" or i in wc_ids[:3] else "no") for i in ids]
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    r = x.label_estimate(tmp_path / "s", tmp_path / "a.json", tmp_path / "b.json")
    assert r["items"] == 47
    agree = 20 + 20 + 3
    assert r["agreement"] == pytest.approx(agree / 47)
    po, pa, pb = agree / 47, 27 / 47, 23 / 47
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert r["cohen_kappa"] == pytest.approx((po - pe) / (1 - pe))
    assert r["per_class"]["overlap_only"] == dict(n=7, yes_a=7, yes_b=3, both_yes=3, yes_rate_a=100.0,
                                                  yes_rate_b=pytest.approx(300 / 7))
    assert r["will_continue"]["registered"] == [5, 10]
    assert r["will_continue"]["with_both_yes_overlap_only_allowed"] == [2, 10]
    assert r["will_continue"]["will_continue_items"] == 5 and r["will_continue"]["allowed_openings"] == 3
    assert r["overlap_only_by_part"] == {"R1/ask_wait": dict(n=2, both_yes=0),
                                         "wait_c/will_continue": dict(n=5, both_yes=3)}
    (tmp_path / "dup.json").write_text(json.dumps(a + a[:1]))
    with pytest.raises(ValueError):
        x.label_estimate(tmp_path / "s", tmp_path / "a.json", tmp_path / "dup.json")
    (tmp_path / "miss.json").write_text(json.dumps(a[1:]))
    with pytest.raises(ValueError):
        x.label_estimate(tmp_path / "s", tmp_path / "miss.json", tmp_path / "b.json")


# ---------------------------------------------------------------- C: residual helpers

class FakeTok:
    vocab = {1: "Ġhello", 2: "Ġthere", 3: "Got", 4: "Ġit", 5: ".", 6: "Ġmodel", 7: "Ġreply"}

    def convert_ids_to_tokens(self, t):
        return self.vocab[t]

    def decode(self, ids):
        return "".join(self.vocab[t] for t in ids).replace("Ġ", " ")


def test_user_units_and_buckets():
    from types import SimpleNamespace
    markers = SimpleNamespace(in_d={0: 100, 1: 101}, t=97)
    R = 98
    ids = [100, 1, 2, R, 6, 101, 3, 7, 101, 4, 5, 6]
    labels = [-100, -100, 98, 6, 101, -100, 7, 101, -100, -100, 6, -100]
    # user tokens (labels[j-1] == -100): 1, 2 (a new word ends unit 1); 3 (7 is trained); 4, 5 (6 is trained)
    units = x.user_units(ids, labels, markers, FakeTok(), R, {})
    assert units == [(" hello", False), ("Got", True), (" it.", True)]
    assert x.word_bucket("uh-huh") == "1" and x.word_bucket("mhm, go on") == "2-3" and x.word_bucket("a b c d") == "4+"
    assert x.lag_bucket(dict(delivered_offset=61, offset_s=1.0)) == "<0.3 s"
    assert x.lag_bucket(dict(delivered_offset=145, offset_s="2.5")) == "0.3-0.5 s"
    assert x.phrase_in("right", "oh right got it") and not x.phrase_in("right", "alright")
    assert x.rendering(["Got it.", "mhm, go on"]) == dict(n=2, capitalized=1, end_punct=1, comma=1,
                                                          words={"2": 1, "3": 1})


# ---------------------------------------------------------------- step 276: reproduces the registered table

@pytest.mark.skipif(not (READS / "retention/retention.json").exists() or not (TABLE / "table.json").exists(),
                    reason="step-276 reads absent")
def test_step276_reproduces_registered(tmp_path):
    args = x.parse(["--name", "B3_step276", "--reads", str(READS), "--timing", str(TIMING_READ), "--table", str(TABLE),
                    "--out", str(tmp_path)])
    r = x.run(args)          # raises if any recomputed registered value differs from the table / read files
    q1 = r["q1_explicit_wait"]
    assert q1["retention"]["registered_v2"]["delta_pp"] == pytest.approx(16.0)
    assert q1["holdout"]["registered_v2"]["delta_pp"] == pytest.approx(16.75)
    assert q1["retention"]["registered_v2"]["failed"] and q1["holdout"]["registered_v2"]["failed"]
    assert r["q2_too_early"]["retention"]["readings"]["registered"]["delta_pp"] == pytest.approx(2.5022, abs=1e-4)
    assert r["q3_stop_20"]["candidate"]["total"]["hits"] == 279 and r["q3_stop_20"]["candidate"]["total"]["n"] == 918
    assert r["q3_stop_20"]["reference"]["total"]["hits"] == 443 and r["q3_stop_20"]["reference"]["total"]["n"] == 641
    wc = r["q3_will_continue"]
    assert (wc["candidate"]["total"]["hits"], wc["candidate"]["total"]["n"]) == (53, 800)
    assert (wc["reference"]["total"]["hits"], wc["reference"]["total"]["n"]) == (29, 800)
    assert r["q4_absorption"]["registered"] == dict(candidate=[71, 150], reference=[82, 149])
    side = wc["registered_vs_no_overlap"]                                     # A: registered next to overlap-free
    assert side["registered"]["candidate"] == [53, 800] and side["no_overlap"]["candidate"] == [9, 800]
    assert side["no_overlap"]["reference"] == [29, 800]
    assert q1["retention"]["v3"]["delta_pp"] == pytest.approx(-24.75)
    assert q1["retention"]["v3_no_overlap"]["reference_pct"] == pytest.approx(47.25)
    c = r["c_v2_residual"]                                                     # C: collision/ v2 forms residual
    assert c["total"] == dict(reference=dict(hits=101, n=153, pct=pytest.approx(100 * 101 / 153)),
                              candidate=dict(hits=95, n=217, pct=pytest.approx(100 * 95 / 217)))
    assert len(c["reading"]) == 3
    assert json.loads((tmp_path / "explain.json").read_text())["name"] == "B3_step276"
    assert (tmp_path / "explain.md").read_text().startswith("# Build 3 explanations: B3_step276")
