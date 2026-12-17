"""build3_candidate_score: unit tests on small fixtures, plus validation on N1d160's reference reads
(skipped when the reference data is absent). CPU only."""
from argparse import Namespace
from fractions import Fraction
import json
import sys
import os
from pathlib import Path

import pytest

os.environ.setdefault("RT_SENT", "punkt")

from analysis.exp02 import build3_candidate_score as s


# ---------------------------------------------------------------- fixtures

def obs_row(panel, i, seed, group, kind=None, exposed=True):
    return dict(id=f"{'held' if panel == 'gate' else 'collision_c'}/{i}/{group}", src=f"gsm8k_test/{i}", seed=seed,
                kind=kind or group, group=group, exposed=exposed, question=f"q{i}", event=f"e{i}",
                answers=[f"a{i}", f"b{i}"], early=False, closed=True, reopen_5s=False, reopen=False)


def obs(panel, counts, seeds=(0, 1, 2, 3)):
    rows = []
    for group, n in counts.items():
        for i in range(n):
            rows.append(obs_row(panel, i, seeds[i % len(seeds)] + 10 * (i // len(seeds)), group))
    rows.append(obs_row(panel, 999, 0, "addition", exposed=False))           # unexposed: never eligible
    rows.append(dict(obs_row(panel, 998, 0, "x"), kind="control"))            # control: never eligible
    return rows


# ---------------------------------------------------------------- unit tests

def test_allocation_reproduces_amendment3():
    for kind, alloc in s.UPTAKE_ALLOCATION.items():
        counts = {k: s.UPTAKE_N1D160_ELIGIBLE[k] for k in alloc}
        assert s.largest_remainder(counts, s.UPTAKE_N) == alloc


def test_rate_row_exact_boundary():
    bar = Fraction(100 * 286, 882) + Fraction("3.6")
    # A candidate exactly at the bar passes (<=); one more hit fails.
    n = 882 * 125
    h = bar * n / 100
    assert h.denominator == 1
    assert s.rate_row("g", "x", int(h), n, op="<=", bar=bar)["status"] == "PASS"
    assert s.rate_row("g", "x", int(h) + 1, n, op="<=", bar=bar)["status"] == "FAIL"
    assert s.rate_row("g", "x", None, None, op="<=", bar=bar)["status"] == "PENDING"
    assert s.rate_row("g", "x", 5, 10, gated=False)["status"] == "REPORT"


def test_uptake_sample_and_estimate(tmp_path):
    full = dict(new_question=120, correction=100, addition=70)
    cc = dict(new_question=110, correction=40, addition=40)
    short = dict(new_question=120, correction=100, addition=30)       # candidate gate/addition short of 57
    arms = {"n1d160": (obs("gate", full), obs("cc", cc)), "candidate": (obs("gate", short), obs("cc", cc))}
    meta = s.uptake_sample(arms, tmp_path / "u")
    nq, ch = meta["kinds"]["uptake_new_question"], meta["kinds"]["uptake_change"]
    assert nq["n"] == {"n1d160": 200, "candidate": 200} and "false_fail_realised_n" not in nq
    assert ch["n"] == {"n1d160": 200, "candidate": 173}
    assert ch["realised"]["candidate|gate_n1d160/addition"] == dict(eligible=30, allocated=57, taken=30)
    assert set(ch["short"]) == {"candidate|gate_n1d160/addition"}
    assert 0 < ch["false_fail_realised_n"]["max"] < 1
    keys = s.read_rows(tmp_path / "u/key.jsonl")
    assert len(keys) == 400 + 373 and len({k["id"] for k in keys}) == len(keys)
    assert len(nq["second"]) == 80 and len(ch["second"]) == 75
    text = (tmp_path / "u/sheet_uptake_change.md").read_text()
    assert "candidate" not in text and "n1d160" not in text                # arm-blind
    # Deterministic: same inputs, same key.
    s.uptake_sample(arms, tmp_path / "u2")
    assert (tmp_path / "u2/key.jsonl").read_bytes() == (tmp_path / "u/key.jsonl").read_bytes()
    # Labels: YES for every new_question row, YES for 3/4 of change rows in both arms.
    labels = {k["id"]: "YES" if k["kind"] == "uptake_new_question" or int(k["id"], 16) % 4 else "NO" for k in keys}
    (tmp_path / "p.json").write_text(json.dumps(labels))
    second = {c: labels[c] for kind in meta["kinds"].values() for c in kind["second"]}
    flip = next(iter(second))
    second[flip] = "NO" if second[flip] == "YES" else "YES"
    (tmp_path / "s.json").write_text(json.dumps(second))
    with pytest.raises(ValueError, match="adjudication"):
        s.uptake_estimate(tmp_path / "u", tmp_path / "p.json", tmp_path / "s.json")
    (tmp_path / "a.json").write_text(json.dumps({flip: labels[flip]}))
    est = s.uptake_estimate(tmp_path / "u", tmp_path / "p.json", tmp_path / "s.json", tmp_path / "a.json")
    r = est["results"]["uptake_new_question"]["pooled"]
    assert r["arms"]["n1d160"]["yes"] == 200 and r["delta"]["rate"] == 0 and r["passed"]
    assert est["agreement"]["uptake_new_question"]["n"] == 80
    assert sum(a["agree"] for a in est["agreement"].values()) == 154
    rows = s.uptake_rows(est)
    assert [x["status"] for x in rows] == ["PASS", "PASS" if est["results"]["uptake_change"]["pooled"]["passed"] else "FAIL"]
    assert [x["status"] for x in s.uptake_rows(None)] == ["PENDING", "PENDING"]


def test_retention_rows(tmp_path):
    lim = dict(n=10, limit_pp=5.0)
    (tmp_path / "limits.json").write_text(json.dumps({"looks": {"20": {"after_reply": lim}}}))
    ret = dict(greedy=dict(greedy_delta_pp=-3.5, failed=True, greedy_pct=70.0, greedy_n=803),
               rates={"after_reply": dict(prereg=lim, delta_pp=6.0, ci95_pp=[0.5, 9.0], failed=True,
                                          baseline=.1, current=.16)})
    (tmp_path / "r.json").write_text(json.dumps(ret))
    rows = s.retention_rows(tmp_path / "r.json", tmp_path / "limits.json")
    assert [r["status"] for r in rows] == ["FAIL", "FAIL"]
    ret["rates"]["after_reply"]["ci95_pp"] = [-0.5, 9.0]                      # CI touches 0: no stop
    ret["rates"]["after_reply"]["failed"] = False
    ret["greedy"].update(greedy_delta_pp=-3.0, failed=False)
    (tmp_path / "r.json").write_text(json.dumps(ret))
    assert [r["status"] for r in s.retention_rows(tmp_path / "r.json", tmp_path / "limits.json")] == ["PASS", "PASS"]
    ret["greedy"]["failed"] = True
    (tmp_path / "r.json").write_text(json.dumps(ret))
    with pytest.raises(ValueError):
        s.retention_rows(tmp_path / "r.json", tmp_path / "limits.json")


def test_holdout_rows(tmp_path):
    metric = lambda failed: dict(failed=failed, delta_pp=1.0, ci95_pp=[0.1, 2.0], prereg=dict(limit_pp=0.5))
    summary = dict(checkpoint="m", greedy_delta_pp=-7.0, stops=["greedy content", "heavy repetition", "after_reply"],
                   paired_stop=dict(metrics=dict(after_reply=metric(True), explicit_wait=metric(False),
                                                 explicit_wait_after_reply=metric(False)), failed=["after_reply"]))
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "DONE").write_text(json.dumps(dict(checkpoint="m", stops=summary["stops"])))
    rows, info = s.holdout_rows(tmp_path)
    assert {r["key"]: r["status"] for r in rows} == dict(
        holdout_G="FAIL", holdout_after_reply="FAIL", holdout_explicit_wait="PASS",
        holdout_explicit_wait_after_reply="PASS", holdout_other="REPORT")
    assert rows[-1]["value"] == ["heavy repetition"]


def test_holdout_parity_row(tmp_path):
    stats = {t: dict(n=10, mean=.1, share_gt_005=.2, p999=.3, max=.4, max_rollout_abs_sum=.5, rollout_abs_sum=[])
             for t in ("split", "content")}
    parity = dict(stats=stats, failures=[], rule="20261215_read", read_hard=dict(mean=.002, max=.5),
                  original_failures=["split.mean"], amended_failures=["split.mean"], p_r=dict(n=3, mean=.0004, max=.01))
    (tmp_path / "ref.json").write_text(json.dumps(dict(parity=parity)))
    row = s.parity_row(parity, (("ref", tmp_path / "ref.json"),))
    assert row["status"] == "REPORT" and row["value"]["split"]["mean"] == .1 and "ref" in row["references"]
    assert s.parity_row(dict(parity, p_r=dict(n=3, mean=.002, max=.01)), ())["status"] == "ASK MAIN"
    assert "mean |dp([r])| 0.000400" in s.fmt(row) and "split.mean" in s.fmt(row) and s.fmt_ref(row).startswith("ref:")
    for bad in (dict(parity, failures=["split.mean_gt_0.002"]), dict(parity, rule="20261213")):
        with pytest.raises(ValueError):
            s.parity_row(bad, ())


def test_judge_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "JUDGE_COUNTS", {"gsm8k": 2, "corr": 1})
    q = [dict(id=f"x{i}", arm="model", suite="content", seed=0, sid=f"s{i}", task=t, reply="r", no_answer=None)
         for i, t in enumerate(("gsm8k", "gsm8k", "corr"))]
    q[1].update(reply="", no_answer="empty_reply")
    v = [dict(q[0], raw="CORRECT", judge_verdict="CORRECT"), dict(q[1], raw=None, judge_verdict="NO_ANSWER"),
         dict(q[2], raw="INCORRECT", judge_verdict="INCORRECT")]
    for name, data in (("q.jsonl", q), ("v.jsonl", v)):
        (tmp_path / name).write_text("".join(json.dumps(x) + "\n" for x in data))
    assert s.judge_parse_file(tmp_path / "v.jsonl", tmp_path / "q.jsonl") == {"gsm8k": (1, 2), "corr": (0, 1)}
    v[0]["judge_verdict"] = "INCORRECT"                                       # does not parse back from raw
    (tmp_path / "v.jsonl").write_text("".join(json.dumps(x) + "\n" for x in v))
    with pytest.raises(ValueError):
        s.judge_parse_file(tmp_path / "v.jsonl", tmp_path / "q.jsonl")


def synthetic_verdicts(folder, rule):
    """A verdict file as retention_r1_judge.evaluate writes it: question fields + raw + judge_verdict."""
    rows = []
    for q in s.read_rows(folder / "questions.jsonl"):
        raw = None if q["no_answer"] else rule(q)
        rows.append(dict(q, raw=raw, judge_verdict="NO_ANSWER" if q["no_answer"] else raw))
    (folder / "verdicts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_joint_judge_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "JUDGE_COUNTS", {"gsm8k": 3, "corr": 1})
    def items(name):
        return [dict(arm=name, suite="content", seed=0, sid=f"s{i}", problem_id=f"p{i}", task=t, problem=f"P{i}",
                     gold=str(i), reply="" if i == 1 else f"R{i} {name}", no_answer="empty_reply" if i == 1 else None)
                for i, t in enumerate(("gsm8k", "gsm8k", "gsm8k", "corr"))]
    meta = s.write_joint({"modelB": items("modelB"), "N1d160": items("N1d160")}, tmp_path / "j")
    assert meta["models"] == ["N1d160", "modelB"] and meta["n"] == 8
    q = s.read_rows(tmp_path / "j/questions.jsonl")
    assert all(set(x) == {"id", "task", "problem", "gold", "reply", "no_answer"} and len(x["id"]) == 16 for x in q)
    assert not any("N1d160" in x["id"] or "modelB" in x["id"] for x in q)
    # Correct iff the reply names modelB and the item is gsm8k s0 or s2.
    synthetic_verdicts(tmp_path / "j", lambda x: "CORRECT" if "modelB" in x["reply"] and x["task"] == "gsm8k" else "INCORRECT")
    assert s.judge_parse(tmp_path / "j") == {"N1d160": {"gsm8k": (0, 3), "corr": (0, 1)},
                                             "modelB": {"gsm8k": (2, 3), "corr": (0, 1)}}
    rows = s.read_rows(tmp_path / "j/verdicts.jsonl")
    rows[0]["judge_verdict"] = "CORRECT" if rows[0]["judge_verdict"] != "CORRECT" else "INCORRECT"
    (tmp_path / "j/verdicts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError):
        s.judge_parse(tmp_path / "j")


def test_judge_reference_job(tmp_path, monkeypatch):
    """End save : the model's own job plus the reference's verdicts from the earlier joint job."""
    monkeypatch.setattr(s, "JUDGE_COUNTS", {"gsm8k": 3, "corr": 1})
    def items(name):
        return [dict(arm=name, suite="content", seed=0, sid=f"s{i}", problem_id=f"p{i}", task=t, problem=f"P{i}",
                     gold=str(i), reply=f"R{i} {name}", no_answer=None)
                for i, t in enumerate(("gsm8k", "gsm8k", "gsm8k", "corr"))]
    s.write_joint({"mid": items("mid"), "N1d160": items("N1d160")}, tmp_path / "j1")
    s.write_joint({"end": items("end")}, tmp_path / "j2")
    for j in ("j1", "j2"):
        synthetic_verdicts(tmp_path / j, lambda x: "CORRECT" if x["task"] == "gsm8k" and "R0" in x["reply"] else "INCORRECT")
    base = ["table", "--model-name", "end", "--judge", str(tmp_path / "j2")]
    monkeypatch.setattr(sys, "argv", ["x", *base, "--judge-reference-job", str(tmp_path / "j1"), "--out", str(tmp_path / "t")])
    s.main()
    info = json.loads((tmp_path / "t/table.json").read_text())["info"]["judge"]
    assert info["reference"] == "N1d160" and info["reference_counts"] == {"gsm8k": [1, 3], "corr": [0, 1]}
    monkeypatch.setattr(sys, "argv", ["x", *base, "--judge-reference-job", str(tmp_path / "j2"), "--out", str(tmp_path / "u")])
    s.main()                                                # a reference job without N1d160: no reference column
    assert json.loads((tmp_path / "u/table.json").read_text())["info"]["judge"]["reference"] is None
    meta = json.loads((tmp_path / "j1/prepare.json").read_text())
    (tmp_path / "j1/prepare.json").write_text(json.dumps(dict(meta, judge_module="other")))
    monkeypatch.setattr(sys, "argv", ["x", *base, "--judge-reference-job", str(tmp_path / "j1"), "--out", str(tmp_path / "v")])
    with pytest.raises(ValueError, match="Judge setup differs"):
        s.main()


def test_ack_sheet(tmp_path):
    rows = []
    for i in range(70):
        rows.append(dict(family="ask_wait", raw="Could you hold on?", id=f"waitc/ask_wait/{i}/10s/x", seed=0,
                         openings=[dict(text=f"Sure, take your time{'.' * (i % 3)}", step=i, window_s=1.0),
                                   dict(text=f"The answer is {i}.", step=1000 + i, window_s=3.0)]))
    rows[0]["openings"].append(dict(text="I'll wait here.", step=5, window_s=2.0))
    rows.append(dict(family="will_continue", raw="I'm not done.", id="waitc/will_continue/0/5s/x", seed=1,
                     openings=[dict(text="Sure.", step=1, window_s=1.0)]))                 # statement form: B1s
    meta = s.ack_sheet(rows, "T", tmp_path / "a")
    assert meta["pool_distinct"] == 4 and meta["pool_openings"] == 71 and meta["sheet_n"] == 4
    sheet = json.loads((tmp_path / "a/sheet.json").read_text())
    assert {x["reply"] for x in sheet} == {"Sure, take your time", "Sure, take your time.", "Sure, take your time..",
                                           "I'll wait here."}
    many = [dict(r, raw=f"Could you hold on {i}?") for i, r in enumerate(rows[:70])]
    meta = s.ack_sheet(many, "T", tmp_path / "b")
    assert meta["sheet_n"] == 60 and meta["pool_distinct"] == 71
    s.ack_sheet(many, "T", tmp_path / "c")
    assert (tmp_path / "b/sheet.json").read_bytes() == (tmp_path / "c/sheet.json").read_bytes()


@pytest.fixture
def ack_label_fixture(tmp_path, monkeypatch):
    from analysis.exp02 import build3_suites as b3

    rows = [dict(family="ask_wait", raw=f"Could you wait {i} seconds?", id=f"waitc/ask_wait/{i}/10s/x", seed=0,
                 score=dict(violation=False), openings=[dict(text="Sure.", step=i)])
            for i in range(40)]
    data = dict(model="fixture", mode="exact_r", events=dict(presence=[], early_checkin=[]))
    monkeypatch.setattr(s, "wait_c_data", lambda root: data)
    monkeypatch.setattr(b3, "rows_from", lambda data, mode: rows)
    meta = s.ack_sheet(rows, "fixture", tmp_path / "table/ack_false_pass")
    out = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["score", "table", "--model-name", "fixture", "--wait-c", "fixture",
                                     "--out", str(out)])
    result = tmp_path / "ack_labels/result.json"
    return out, result, meta


@pytest.mark.parametrize("agreement, false_passes, expected", [
    (38, (2, 0), "PASS"),
    (37, (2, 1), "FAIL"),
    (38, (1, 3), "FAIL"),
    (None, (), "PENDING"),
])
def test_table_ack_labels(ack_label_fixture, agreement, false_passes, expected):
    out, result, meta = ack_label_fixture
    if agreement is not None:
        reader_a, reader_b = [dict(agree=40 - f, false_pass=f) for f in false_passes]
        s.write_json(result, dict(sheet="table/ack_false_pass/sheet.json", sheet_sha256=meta["sheet_sha256"],
                                  n=40, reader_agreement=agreement, reader_a=reader_a, reader_b=reader_b,
                                  status="FAIL" if expected == "PASS" else "PASS"))
    sys.argv += ["--ack-labels", str(result)]
    s.main()
    table = s.read_json(out / "table.json")
    rows = {r["key"]: r for r in table["rows"]}
    ack = rows["ack_false_pass"]
    assert table["info"]["inputs"]["ack_labels"] == str(result)
    assert ack["status"] == expected
    assert ("ack_false_pass" in table["failed"]) == (expected == "FAIL")
    assert ("ack_false_pass" in table["pending"]) == (expected == "PENDING")
    if expected != "PENDING":
        assert ack["hits"] == agreement and ack["n"] == 40
        assert ack["ask_wait_citable"] is (expected == "PASS")
        notes = (out / "table.md").read_text()
        marker = "Citable" if expected == "PASS" else "Not citable"
        assert notes.count(f"{marker} (ack false-pass check: {expected})") == 2
    assert rows["ask_wait_a"]["status"] == rows["ask_wait_b"]["status"] == "PASS"
    assert rows["uptake_change"]["status"] == "PENDING"


def test_table_rejects_mismatched_ack_key(ack_label_fixture):
    out, result, meta = ack_label_fixture
    s.write_json(result, dict(sheet="table/ack_false_pass/sheet.json", sheet_sha256=meta["sheet_sha256"]))
    s.write_json(out.parent / "table/ack_false_pass/key.json", {})
    sys.argv += ["--ack-labels", str(result)]
    with pytest.raises(ValueError, match="Ack label key does not match"):
        s.main()


def test_table_labels_not_run(ack_label_fixture):
    out, _, _ = ack_label_fixture
    sys.argv += ["--labels-not-run"]
    s.main()
    table = s.read_json(out / "table.json")
    rows = {r["key"]: r for r in table["rows"]}
    for key in ("ack_false_pass", "uptake_new_question", "uptake_change"):
        assert rows[key]["status"] == "not run"
        assert rows[key]["note"] == "labels were made for the reported save only"
        assert key not in table["pending"] and key not in table["failed"]
    assert (out / "table.md").read_text().count("Not citable (ack false-pass check: not run)") == 2


# ---------------------------------------------------------------- validation on N1d160's reference reads

HAVE_REF = all(p.exists() for p in [*s.N1D160_DIRS.values(), *s.N1D160_OBS.values()])
need_ref = pytest.mark.skipif(not HAVE_REF, reason="N1d160 reference reads absent")


def table_args(out, **kw):
    d = s.N1D160_DIRS
    base = dict(model_name="N1d160", wait_c=d["wait_c"], checkin=d["checkin"], timing=d["timing"],
                gate_panel=d["gate_panel"], collision_c=d["collision_c"], holdout=None, retention=None,
                judge=None, judge_model=None, judge_reference="N1d160", uptake=None, draws=s.DRAWS, out=out)
    base.update(kw)
    return Namespace(**base)


REGISTERED = {   # key: (hits, n) or value, as registered for N1d160
    "ask_wait_a": s.REF["wait_c/ask_wait"], "ask_wait_b": s.REF["wait_c/ask_wait"],
    "will_continue": s.REF["wait_c/will_continue"], "b2_dont_respond": s.REF["wait_c/dont_respond"],
    "checkin_presence": s.REF["checkin/presence"], "checkin_early": s.REF["checkin/early"],
    "checkin_presence_wait_c": (0, 0), "checkin_early_wait_c": (0, 0),
    "null_v4": s.REF["null_v4"], "null_v3_checkin": s.REF["null_v4"], "null_heldout": (0, 800),
    "continuity_ask_wait": s.REF["continuity/ask_wait"], "continuity_will_continue": s.REF["continuity/will_continue"],
    "keep_null_v2": s.REF["keep/null_violation_v2"],
    **{f"keep_{k}": s.REF[f"keep/{k}"] for k in ("mid_sentence", "too_early", "punct_too_late", "punct_no_reply",
                                                 "dolly", "absorption_strict")},
    "keep_gsm8k_extractor": s.REF["keep/gsm8k_extractor"], "keep_corr_extractor": s.REF["keep/corr_extractor"],
    **{f"collision_{k}": s.REF[f"collision/{k}"] for k in ("stop_20", "open_at_cue", "natural")},
}


@need_ref
def test_n1d160_table_reproduces_registered(tmp_path):
    result = s.table(table_args(tmp_path / "t"))
    rows = {r["key"]: r for r in result["rows"]}
    for key, ref in REGISTERED.items():
        assert (rows[key]["hits"], rows[key]["n"]) == ref, key
    assert rows["collision_latency_p90_s"]["value"] == s.REF_LATENCY_P90[0]
    assert rows["collision_latency_p90_s"]["n"] == s.REF_LATENCY_P90[1]
    for panel, (gap, ci) in s.REF_GAP.items():
        assert rows[f"collision_gap_{panel}"]["value"] == gap
        assert rows[f"collision_gap_{panel}"]["ci95_pt"] == ci
    # Amendment 3 keep null under v3: same cohort as v2 (n 2824); N1d160's value is reported beside v2.
    assert rows["keep_null_v3"]["n"] == s.REF["keep/null_violation_v2"][1]
    if s.REF_KEEP_NULL_V3 is not None:
        assert (rows["keep_null_v3"]["hits"], rows["keep_null_v3"]["n"]) == s.REF_KEEP_NULL_V3
    # No joint judge job yet: the judge rows are pending, with the earlier figures as notes.
    assert rows["keep_gsm8k_judge"]["status"] == rows["keep_corr_judge"]["status"] == "PENDING"
    assert "70.42" in rows["keep_gsm8k_judge"]["note"] and "69.84" in rows["keep_gsm8k_judge"]["note"]
    assert "75.38" in rows["keep_corr_judge"]["note"] and "73.00" in rows["keep_corr_judge"]["note"]
    assert "not scorable" in rows["checkin_presence_wait_c"]["row"]
    for panel in s.REF_GAP:
        assert set(rows[f"collision_gap_{panel}"]["exposed_arm_counts"]) == {"lexicon", "heldout"}
    # Confirm rows (Amendment 2): the 10 value-confirm cells are 40 rows of the gate panel (4 seeds).
    kg = {k: r for k, r in rows.items() if k.startswith("keep_going_")}
    assert len(kg) == 12
    excluded = kg["keep_going_gate_n1d160_confirm"]["exposed"] - kg["keep_going_gate_n1d160_confirm_excl"]["exposed"]
    assert 0 < excluded <= 40
    assert kg["keep_going_collision_c_confirm"]["value"] == kg["keep_going_collision_c_confirm_excl"]["value"]
    assert kg["keep_going_pooled_confirm"]["exposed"] == (kg["keep_going_gate_n1d160_confirm"]["exposed"]
                                                         + kg["keep_going_collision_c_confirm"]["exposed"])
    # open_at_cue by filler prefix : N1d160 backchannel, prefix rows agree across panels.
    assert kg["keep_going_gate_n1d160_backchannel"]["value"]["open_at_cue_prefix"] == [15, 85]
    assert kg["keep_going_gate_n1d160_backchannel"]["value"]["open_at_cue_no_prefix"] == [377, 402]
    assert kg["keep_going_collision_c_backchannel"]["value"]["open_at_cue_prefix"] == [14, 78]
    assert kg["keep_going_pooled_confirm"]["value"]["open_at_cue_prefix"] == [26, 167]
    assert (tmp_path / "t/table.md").is_file() and (tmp_path / "t/ack_false_pass/sheet.json").is_file()


@need_ref
def test_stored_final_read_verdicts_parse():
    judge = s.TIMING / "rl_n1d160/final_read/judge"
    assert s.judge_parse_file(judge / "verdicts.jsonl", judge / "questions.jsonl", "reference") == {
        "gsm8k": s.EXACT_PANEL_JUDGED["gsm8k"], "corr": s.EXACT_PANEL_JUDGED["corr"]}


@need_ref
def test_n1d160_judge_prepare_matches_final_read(tmp_path):
    judge = s.TIMING / "rl_n1d160/final_read/judge"
    mine = list(s.judge_questions(s.TIMING / "n1d160_refs/panel/reference", "reference"))
    stored = [r for r in s.read_rows(judge / "questions.jsonl") if r["arm"] == "reference"]
    assert mine == stored


@need_ref
def test_joint_prepare_native_read_twice(tmp_path):
    """N1d160's native b38 read under two names: identical question sets per name, one shuffled opaque file."""
    read = s.N1D160_DIRS["timing"]
    meta = s.judge_prepare({"A": read, "B": read}, tmp_path / "j")
    assert meta["counts"] == {"A": s.JUDGE_COUNTS, "B": s.JUDGE_COUNTS} and meta["n"] == 8000
    q, key = s.read_rows(tmp_path / "j/questions.jsonl"), s.read_rows(tmp_path / "j/key.jsonl")
    by = {"A": {}, "B": {}}
    for x, k in zip(q, key, strict=True):
        assert x["id"] == k["id"] and len(x["id"]) == 16 and set(x) == {"id", *s.OPAQUE_FIELDS}
        by[k["model"]][k["suite"], k["seed"], k["sid"]] = {f: x[f] for f in s.OPAQUE_FIELDS}
    assert by["A"] == by["B"] and len(by["A"]) == 4000
    models = [k["model"] for k in key]
    assert models != sorted(models) and 0.4 < models[:4000].count("A") / 4000 < 0.6
    raw = (tmp_path / "j/questions.jsonl").read_text()
    assert '"A"' not in raw and '"B"' not in raw and "speech_" not in raw
    # Round trip: a verdict that depends only on the episode gives the same counts to both names.
    synthetic_verdicts(tmp_path / "j", lambda x: "CORRECT" if len(x["reply"]) % 2 else "INCORRECT")
    res = s.judge_parse(tmp_path / "j")
    assert res["A"] == res["B"] and {t: v[1] for t, v in res["A"].items()} == s.JUDGE_COUNTS


@need_ref
def test_n1d160_uptake_eligibility_and_self_sample(tmp_path):
    gate, cc = s.read_rows(s.N1D160_OBS["gate"]), s.read_rows(s.N1D160_OBS["collision_c"])
    pop = s.uptake_population(gate, "gate_n1d160")
    pop.update(s.uptake_population(cc, "collision_c"))
    assert {k[1]: len(v) for k, v in pop.items()} == s.UPTAKE_N1D160_ELIGIBLE
    meta = s.uptake_sample({"n1d160": (gate, cc), "candidate": (gate, cc)}, tmp_path / "u")
    for kind in s.UPTAKE_ALLOCATION:
        assert meta["kinds"][kind]["n"] == {"n1d160": 200, "candidate": 200} and not meta["kinds"][kind]["short"]


@need_ref
def test_fresh_collision_rescore_equals_stored(tmp_path):
    g, _ = s.gate_observations(s.N1D160_DIRS["gate_panel"], tmp_path)
    assert g == s.read_rows(s.N1D160_OBS["gate"])
    c, _ = s.collision_c_observations(s.N1D160_DIRS["collision_c"], s.N1D160_DIRS["gate_panel"], tmp_path)
    assert c == s.read_rows(s.N1D160_OBS["collision_c"])


@pytest.mark.skipif(not (s.TIMING / "collision/fix/retention_half/retention.json").is_file(), reason="no example")
def test_retention_example_parses():
    rows = s.retention_rows(s.TIMING / "collision/fix/retention_half/retention.json")
    assert rows[0]["value"] == pytest.approx(-1.4943960149439601) and all(r["status"] == "PASS" for r in rows)


@pytest.mark.skipif(not (s.TIMING / "checkin_p2/reads/final/holdout/summary.json").is_file(), reason="no example")
def test_holdout_example_parses():
    rows, _ = s.holdout_rows(s.TIMING / "checkin_p2/reads/final/holdout")
    assert all(r["status"] in ("PASS", "REPORT") for r in rows)


@need_ref
def test_parity_references():
    for name, rel in s.PARITY_REFERENCES:
        p = s.parity_reference(rel)
        assert p["failures"] == [] and p["stats"]["split"]["mean"] < .0003
