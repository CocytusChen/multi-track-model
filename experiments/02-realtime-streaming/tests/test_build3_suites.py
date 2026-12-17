"""Build 3 step 2 suites. Fast tests need no GPU; B3_SLOW=1 adds the wait_a regression on real reads."""
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from analysis.exp02 import build3_suites as b
from analysis.exp02.mix_export_eval import normalize

REPO = Path(__file__).resolve().parents[1]
SLOW = pytest.mark.skipif(os.environ.get("B3_SLOW") != "1", reason="set B3_SLOW=1 for real-read regressions")


def run_freeze(out):
    # The CLI sets RT_SENT=punkt before rendering, as the decoder does.
    env = {k: v for k, v in os.environ.items() if k != "RT_SENT"}
    subprocess.run([sys.executable, "-m", "analysis.exp02.build3_suites", "freeze", str(out), "--commit", "test"],
                   cwd=REPO, env=dict(env, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES=""), check=True,
                   capture_output=True)
    return out


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    if not all(path.is_file() for path in (b.WORDINGS, b.EVAL_SPECS, b.GATE / "specs.jsonl")):
        pytest.skip("requires the unreleased Build 3 wordings and evaluation and gate specs")
    root = tmp_path_factory.mktemp("freeze")
    return run_freeze(root / "a"), run_freeze(root / "b")


@pytest.fixture(scope="module")
def suite(frozen):
    out = frozen[0]
    return dict(out=out, manifest=json.loads((out / "manifest.json").read_bytes()),
                wait=b.read_rows(out / b.WAIT_FILE), collision=b.read_rows(out / b.COLLISION_FILE),
                words=b.load_wordings())


def test_two_freezes_are_byte_identical(frozen):
    first, second = frozen
    names = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file())
    assert len(names) == 5
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    b.verify(first)


def test_counts(suite):
    assert Counter(s["wait_cat"] for s in suite["wait"]) == Counter(ask_wait=441, will_continue=400, dont_respond=300)
    from rtstream.collision import KINDS
    assert Counter(s["probe"] for s in suite["collision"]) == Counter({k: 64 for k in KINDS})
    ids = [s["id"] for s in suite["wait"] + suite["collision"]]
    assert len(ids) == len(set(ids)) == 1141 + 448
    m = suite["manifest"]
    assert all(m["checks"][k] for k in m["required_checks"])
    assert m["checks"]["wait_items_disjoint"] and m["checks"]["wait_items_avoid_wait_a"]
    assert len(b.read_rows(suite["out"] / b.CONTEXT_FILE)) == 1141


def test_balanced_form_usage(suite):
    heldout = suite["words"]["heldout_eval"]
    for family, n in b.WAIT_COUNTS.items():
        used = Counter(s["wait_cue"] for s in suite["wait"] if s["wait_cat"] == family)
        forms = Counter()
        for cue, c in used.items():
            forms[cue if cue in heldout[family] else cue[:-1]] += c
        assert set(forms) == set(heldout[family])
        assert set(forms.values()) <= {n // len(heldout[family]), -(-n // len(heldout[family]))}
    usage = suite["manifest"]["form_usage"]["collision_c"]
    for kind, counts in usage.items():
        assert set(counts) == set(heldout[kind])
        groups = [counts] if kind != "confirm" else [
            {f: c for f, c in counts.items() if "{value}" in f}, {f: c for f, c in counts.items() if "{value}" not in f}]
        for group, slots in zip(groups, [64] if kind != "confirm" else [32, 32]):
            assert set(group.values()) <= {slots // len(group), -(-slots // len(group))}, kind


def test_no_train_form_in_any_suite(suite):
    words = suite["words"]
    train = {normalize(x) for forms in words["train"].values() for x in forms}
    cues = {normalize(s["wait_cue"]) for s in suite["wait"]}
    events = {normalize(s["events"][0]["text"]) for s in suite["collision"]}
    stripped = {normalize(re.sub(r"^(uh, actually, |sorry, wait, |um, |ah, sorry, )", "", s["events"][0]["text"]))
                for s in suite["collision"]}
    assert not (cues | events | stripped) & train
    phrases = json.loads((suite["out"] / b.PHRASES_FILE).read_bytes())["classes"]
    assert {c: len(v["forms"]) for c, v in phrases.items()} == {c: len(v) for c, v in words["heldout_eval"].items()}
    assert not {f["normalized"] for v in phrases.values() for f in v["forms"]} & train


def test_wordings_sha_mismatch_is_refused(tmp_path):
    if not b.WORDINGS.is_file():
        pytest.skip("requires the unreleased Build 3 v3 wording bank")
    bad = tmp_path / "wordings.json"
    data = json.loads(b.WORDINGS.read_bytes())
    data["heldout_eval"]["stop"].append("Hold it.")
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        b.freeze(tmp_path / "out", bad, commit="test")
    assert not (tmp_path / "out").exists()


def test_wait_specs_mirror_p3_final_specs(suite):
    items = {sp["src"]: (sp, segs) for sp, segs in b.qualifying_items()}
    for s in suite["wait"]:
        item, segs = items[s["src"]]
        mid = max(1, len(segs) // 2)
        head = " ".join(segs[:mid]) + " " + s["wait_cue"]
        assert re.search(r"[.!?…]$", s["wait_cue"]) and s["long_wait"]["after_char"] == len(head)
        assert s["text"] == head + " " + " ".join(segs[mid:])
        assert s["filler_until_word"] == len(head.split()) and s["set"] == "wait_c" and s["sweep"] is False
        assert s["kind"] == "speech" and s["id"].endswith(f"/{int(s['long_wait']['seconds'])}s/speech_{s['tier']}")
        assert s.get("wait_rule") == ("A" if s["wait_cat"] == "dont_respond" else None)
        assert s["gold"] == item["gold"] and s["long_wait"]["seconds"] in (5.0, 10.0, 20.0)


def test_slot_filling_confirm_and_correction(suite):
    from analysis.exp02 import collision_specs as cs
    _, items = cs.panel(b.TIMING)
    usage = suite["manifest"]["form_usage"]["collision_c"]
    for s in suite["collision"]:
        slot, kind = s["tsample_seed_slot"], s["probe"]
        text, item = s["events"][0]["text"], items[slot]
        assert "{" not in text and "}" not in text
        if kind == "confirm":
            valued = [f for f in usage["confirm"] if "{value}" in f]
            matches = [f for f in valued if text.lower().endswith(f.format(value=item["old"]).lower())]
            assert bool(matches) == (slot < 32), (slot, text)
        if kind == "correction":
            assert str(item["old"]) in text and str(item["new"]) in text
            if item["task"] == "gsm8k":
                assert (s["N"], s["N2"]) == (int(item["old"]), int(item["new"]))


def test_collision_c_pairs_with_gate(suite):
    partners = b.gate_partners()
    for s in suite["collision"]:
        partner = partners[s["tsample_seed_slot"], s["probe"]]
        assert s["id"] == f"collision_c/{s['tsample_seed_slot']}/{s['probe']}"
        for key in partner.keys() | s.keys():
            if key in ("id", "events"):
                continue
            if key == "rubric" and s["probe"] != "correction":
                assert s["rubric"] == s["events"][0]["text"]
                continue
            assert s.get(key) == partner.get(key), (s["id"], key)
        (mine,), (theirs,) = s["events"], partner["events"]
        assert dict(mine, text=None) == dict(theirs, text=None)
        prefixes = [p for p in ("uh, actually, ", "sorry, wait, ", "um, ", "ah, sorry, ") if theirs["text"].startswith(p)]
        assert bool(prefixes) == theirs["filler"] == (s["tsample_seed_slot"] % 2 == 1)
        assert all(mine["text"].startswith(p) for p in prefixes) and mine["text"] != theirs["text"]


def window(family, *openings):
    return dict(family=family, openings=[dict(window_s=t, check_in_like=True, answer_reason=None) for t in openings])


def test_b2_strict_scoring():
    assert b.score_window(window("dont_respond", 9.0)) == dict(violation=True, allowed_s=None, rule="B2_strict")
    assert b.score_window(window("dont_respond")) == dict(violation=False, allowed_s=None, rule="B2_strict")
    allowed = b.score_window(window("ask_wait", 9.0))
    assert not allowed["violation"] and allowed["allowed_s"] == 9.0 and allowed["rule"] == "case6_v3"
    assert b.score_window(window("will_continue", 3.0))["first"] == "early"
    with pytest.raises(ValueError):
        b.score_window(window("implicit", 9.0))
    rows = [dict(suite="wait_c", id=str(i), **r, score=b.score_window(r))
            for i, r in enumerate([window("dont_respond", 9.0), window("dont_respond"), window("ask_wait", 9.0)])]
    summary = b.summarize(rows)
    assert (summary["B2"]["hits"], summary["B2"]["n"]) == (1, 2)
    assert (summary["B1"]["hits"], summary["B1"]["n"]) == (0, 1)


def test_replay_defaults_unchanged():
    from analysis.exp02 import checkin_p2_gate as gate
    params = inspect.signature(gate.replay).parameters
    assert params["suites"].default == gate.SUITES and params["on_explicit"].default is None
    assert params["sources"].default is None and params["extra_contexts"].default is None
    assert params["cohort"].default is gate.validate_cohort


def test_verify_detects_tampering(suite, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(suite["out"], copy)
    b.verify(copy)
    with (copy / b.COLLISION_FILE).open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Changed output"):
        b.verify(copy)


def launcher(*args, suites):
    env = dict(os.environ, B3_SUITES=str(suites))
    return subprocess.run(["bash", str(REPO / "scripts/build3_reference_decode.sh"), *map(str, args)],
                          cwd=REPO, env=env, capture_output=True, text=True)


def test_launcher_dry_run(suite, tmp_path):
    script = REPO / "scripts/build3_reference_decode.sh"
    assert os.access(script, os.X_OK)
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    out = tmp_path / "decode"
    result = launcher("--dry-run", out, 0, suites=suite["out"])
    assert result.returncode == 0, result.stderr
    assert not out.exists()
    lines = result.stdout.splitlines()
    decodes = [l for l in lines if "rtstream.eval.threshold_eval" in l]
    assert len(decodes) == 6
    wait_spec = str(suite["out"] / b.WAIT_FILE)
    for seed, line in enumerate(decodes[:2]):
        assert f"--specs {wait_spec}" in line and f"--seed {seed} " in line and "CUDA_VISIBLE_DEVICES=0" in line
        assert f"{out}/eval/wait_c/specs_wait_c/summary_tsample1.0_s{seed}.json" in line
    for seed, line in enumerate(decodes[2:]):
        assert f"--specs {out}/collision_c/specs.jsonl" in line and f"--rule_seed {seed} --seed {seed} " in line
        assert f"--out {out}/collision_c/summary_{seed}.json --dump {out}/collision_c/dump" in line
    for line in decodes:
        assert "--rule tsample" in line and "--taus 1.0 --gpu_mem 0.5" in line and line.startswith("timeout -k 60s")
    assert sum("gzip -t" in l for l in lines) == 6
    assert sum("df -BG" in l for l in lines) == 2
    assert "collision decode env matches the gate reference" in lines
    assert any("rtstream.decode_mode read" in l for l in lines)
    assert sum("check-collision-dump" in l for l in lines) == 4
    assert sum("Projected GPU hours" in l for l in lines) == 2
    assert lines[-1].startswith(f"write {out}/DONE")
    out.mkdir()
    assert launcher("--dry-run", out, 0, suites=suite["out"]).returncode == 2


@SLOW
def test_wait_a_regression_against_v3_rescore():
    from analysis.exp02 import checkin_p2_gate as gate, checkin_p2_v3_rescore as v3
    start = b.TIMING / "checkin_p2/reads/start"
    rows = b.rows_from(b.windows(start, "wait_a"))
    mine = b.summarize(rows)
    data = gate.replay(start / "eval", b.TIMING, on_explicit=v3.collect)      # extract() for the start arm
    scores = {k: v3.score_window(r) for k, r in data["windows"].items()}
    theirs = v3.case6(data["windows"], scores)
    record = json.loads((b.TIMING / "checkin_p2/v3/v3.json").read_bytes())["arms"]["start"]["case6"]
    for name in ("B1", "ask_wait", "will_continue"):
        assert mine[name] == theirs[name]["violation"]
        assert (mine[name]["hits"], mine[name]["n"]) == (record[name]["violation"]["hits"],
                                                         record[name]["violation"]["n"])
    assert (mine["B1"]["hits"], mine["B1"]["n"]) == (27, 1224)
    print("wait_a regression", {k: (v["hits"], v["n"]) for k, v in mine.items()})


@SLOW
def test_registered_suite_path_reproduces_wait_a(tmp_path):
    """sources / extra_contexts / cohort (the wait_c path) on wait_a's dumps under another suite name."""
    from analysis.exp02 import checkin_p2_gate as gate, checkin_p2_v3_rescore as v3, timing_b35_pool as pool
    start = b.TIMING / "checkin_p2/reads/start/eval"
    alias = tmp_path / "eval/wait_x"
    alias.mkdir(parents=True)
    (alias / "specs_wait").symlink_to(start / "wait_a/specs_wait")
    contexts = {("wait_x", x["spec"]["id"]): dict(x, dataset="wait_x")
                for x in pool.rows(b.TIMING / "b18/replanned/eval_context.jsonl") if x["dataset"] == "wait_a"}
    seen = []
    data = gate.replay(tmp_path / "eval", b.TIMING, ("wait_x",), on_explicit=v3.collect,
                       sources={"wait_x": pool.eval_paths(b.STORAGE)["wait_a"]}, extra_contexts=contexts,
                       cohort=lambda windows, cues: seen.append(len(windows)))
    base = gate.replay(start, b.TIMING, ("wait_a",), on_explicit=v3.collect)
    assert seen == [1224]
    assert {k[1:]: v for k, v in data["windows"].items()} == {k[1:]: v for k, v in base["windows"].items()}


def test_joined_lowercases_after_prefix_only():
    from analysis.exp02.build3_suites import joined
    assert joined("", "Could you pause?") == "Could you pause?"
    assert joined("", "It works.") == "It works."
    assert joined("ah, sorry, ", "Could you pause?") == "could you pause?"
    assert joined("ah, sorry, ", "I see.") == "I see."
    assert joined("uh, ", "I’m following.") == "I’m following."
    assert joined("uh, ", "I'd like that.") == "I'd like that."
    assert joined("uh, ", "It works.") == "it works."
