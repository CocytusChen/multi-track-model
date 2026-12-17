import json
import re
import sys
import subprocess

import pytest

from analysis.exp02 import build3_wordings as w


def test_screen():
    raw = {"train": {"backchannel": ["Hi!", "hi", "!", "skip", "word " * 13, "{bad}"],
                     "confirm": ["yes {value}", "right {value}"],
                     "correction": ["use {new}", "{old} becomes {new}"],
                     "new_question": ["which " * 14]},
           "heldout_eval": {"ask_wait": ["HI.", "wait " * 16, "hang on"]}}
    pools, counts = w.screen(raw, {"yes #"}, {"skip"})
    assert pools["train"] == dict(backchannel=["Hi!"], confirm=["right {value}"],
                                  correction=["{old} becomes {new}"], new_question=["which " * 14])
    assert pools["heldout_eval"]["ask_wait"] == ["hang on"]
    assert list(counts["train"]["backchannel"].values()) == [6, 5, 4, 3, 2, 1, 1]


def stub(jobs):
    return ["\n".join(f"- {j['kind']} {j['seed']} {i}" + (" {old} {new}" if j["kind"] == "correction" else "")
                      for i in range(j["n"])) for j in jobs]


def test_round_trip(tmp_path):
    refs = set(), set(), dict(wait={"askwait"}, collision={"stop"})
    run = tmp_path / "run"
    w.generate(run, list(w.KINDS), 41, refs, factory=lambda: stub)
    receipt = w.gate.load(run / "receipt.json")
    jobs = receipt["requests"]
    assert len({j["seed"] for j in jobs}) == len(jobs) == 90
    assert sum(j["n"] for j in jobs) == 2595
    assert all(j["sha256"] == w.digest(j["prompt"].encode()) for j in jobs)
    assert receipt["projections"][0]["done"] == 9
    review = tmp_path / "review"
    pools = w.candidates([run], refs)
    w.sheets(review, pools)
    key = w.gate.load(review / "private.json")
    for role in ("primary", "second"):
        ids = []
        for sheet in (review / role).glob("*.json"):
            rows = w.gate.load(sheet)
            assert 0 < len(rows) <= 300
            assert len({key[r["id"]]["pool"] for r in rows}) == 1
            assert len({w.KINDS[key[r["id"]]["class"]] for r in rows}) == 1
            for r in rows:
                assert set(r) == {"id", "text", "question"}
                assert not re.search("train|heldout_eval|Write 30", json.dumps(r))
                assert re.fullmatch("[0-9a-f]{32}", r["id"])
                ids.append(r["id"])
        assert len(set(ids)) == len(ids)
        assert set(ids) == {i for i in key if role == "primary" or key[i]["subset"]}
        w.gate.save(tmp_path / role / "answers.json",
                    [dict(id=i, belongs=key[i]["asked"] == key[i]["class"], natural=True) for i in ids])
    assert len(ids)/len(key) == pytest.approx(.2, abs=.005)
    for k in w.KINDS:
        group = [r for r in key.values() if r["asked"] == k]
        assert sum(r["class"] != k for r in group)/len(group) == pytest.approx(.1, abs=.01)
    out = tmp_path / "accepted"
    w.accept(out, review, tmp_path / "primary", tmp_path / "second", refs)
    report = w.gate.load(out / "report.json")
    result = w.pinned(out / "wordings_v2.json", report["sha256"])
    for pool, classes in pools.items():
        for kind, texts in classes.items():
            assert result[pool][kind] == sorted(texts, key=w.normalize)
    assert report["attention"]["primary"]["rate"] == 1
    assert report["counts"]["heldout_eval"]["stop"]["shortfall"] == 0


def test_budget_stop(tmp_path):
    ticks = iter([0, 20, 310])
    with pytest.raises(RuntimeError, match="0.8 GPU-h"):
        w.generate(tmp_path, list(w.KINDS), 1, (), factory=lambda: stub, clock=lambda: next(ticks))
    assert w.gate.load(tmp_path / "progress.json")["done"] == 9
    assert not (tmp_path / "receipt.json").exists()


@pytest.mark.parametrize("bad", ["{}", "[]", "[1]", '[{"id":"ID","belongs":1,"natural":true}]',
                                 '[{"id":"ID","belongs":true,"natural":true,"text":"extra"}]',
                                 '[{"id":"ID","belongs":true,"natural":false,"natural":true}]',
                                 '[{"id":"ID","belongs":true}]', '[{"id":"bad","belongs":true,"natural":true}]'])
def test_bad_labels(tmp_path, bad):
    (tmp_path / "a.json").write_text(bad.replace("ID", "a"*32))
    with pytest.raises(ValueError):
        w.labels(tmp_path, {"a"*32})


def test_duplicate_and_unknown(tmp_path):
    row = dict(id="f"*32, belongs=True, natural=False)
    w.gate.save(tmp_path / "one.json", [row])
    with pytest.raises(ValueError):
        w.labels(tmp_path, {"a"*32})
    w.gate.save(tmp_path / "two.json", [row])
    with pytest.raises(ValueError):
        w.labels(tmp_path, {row["id"]})


def test_agreement_and_screen():
    key = {i: {"pool": "train" if i < 3 else "heldout_eval", "class": "stop", "asked": "stop",
               "text": text, "subset": True} for i, text in enumerate(["Hold it!", "a", "b", "hold on"])}
    a = {i: dict(belongs=True, natural=i in (0, 3)) for i in key}
    b = {i: dict(belongs=i in (0, 1, 3), natural=True) for i in key}
    pools, report = w.evaluate(key, a, b, {"collision": {"on"}, "wait": {"later"}})
    assert report["agreement"]["stop"]["accuracy"] == .75
    assert report["agreement"]["stop"]["kappa"] == .5
    assert report["counts"]["train"]["stop"]["shortfall"] == 39
    row, = report["jaccard"]["stop"]
    assert row["new"]["distance"] == pytest.approx(2/3)
    assert row["new"]["nearest_train"] == "hold it"
    assert row["old"]["distance"] == .5


def test_launcher(tmp_path):
    launcher = ["bash", "scripts/build3_wordings_generate.sh"]
    assert "Usage" in subprocess.check_output(launcher + ["--help"], text=True)
    lines = subprocess.check_output(launcher + ["--dry-run", str(tmp_path / "dry"), "3"], text=True)
    assert all(line.startswith("timeout") for line in lines.splitlines())
    assert "CUDA_VISIBLE_DEVICES=3" in lines and "df -B1" in lines and "test -s" in lines
    assert not (tmp_path / "dry").exists()


def test_launcher_stops_before_gpu(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    for tool, command in (("df", "printf 'Avail\\n32212254719\\n'"), ("nvidia-smi", "exit 99")):
        path = tmp_path / tool
        path.write_text("#!/bin/bash\nset -euo pipefail\n" + command + "\n")
        path.chmod(0o700)
    run = subprocess.run(["bash", "scripts/build3_wordings_generate.sh", str(tmp_path), "0"],
                         text=True, capture_output=True)
    assert run.returncode == 2 and "Need 30 GiB" in run.stderr


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["wordings", *map(str, args)])
    monkeypatch.setattr(w, "references", lambda _: (set(), set(), dict(wait={"askwait"}, collision={"stop"})))
    monkeypatch.setattr(w.signal, "alarm", lambda _: None)
    w.main()


def test_v1_defaults(tmp_path, monkeypatch):
    # Round-one gen/receipt.json requests without the post-generation lines and parsed fields.
    def capture(out, kinds, seed, refs, **options):
        options.pop("watchdog")
        assert not options.pop("prior")
        jobs = w.requests(kinds, seed, **options)
        assert w.digest(json.dumps(jobs, sort_keys=True).encode()) == (
            "394614b45e3b44eefe4543987dc8902d819cd7395a4070cb20385b5d8488c2d3")

    monkeypatch.setattr(w, "generate", capture)
    cli(monkeypatch, "generate", tmp_path)


def test_v2_prompts_and_anchors():
    kinds = list(w.ANCHORS["contrast"])
    jobs = w.requests(kinds, 73, "v2", 31)
    assert {j["seed"] for j in jobs} == set(range(73, 97))
    for job in jobs:
        pool, kind, prompt = job["pool"], job["kind"], job["prompt"]
        assert job["n"] in (1, 30)
        assert "while the assistant is speaking or just about to answer" in prompt
        assert w.GROUPS[w.KINDS[kind]][kind] in prompt
        assert w.ANCHORS["contrast"][kind] in prompt
        assert w.STYLES[pool] in prompt
        anchors = w.ANCHORS["anchors"][pool][kind]
        assert len(anchors) == 3 and "; ".join(f'"{a}"' for a in anchors) in prompt
        assert all(w.valid_slots(kind, a) for a in anchors)
        raw = {p: {kind: [a.upper() for a in anchors]} for p in w.TARGETS}
        screened, _ = w.screen_candidates(raw, (set(), set()))
        assert all(not classes[kind] for classes in screened.values())
    with pytest.raises(ValueError, match="anchors"):
        w.requests(["addition"], 9, "v2")


def test_prior(tmp_path, monkeypatch):
    def batch(jobs):
        return [f"- Already seen!\n- Eval only\n- Fresh {j['pool']}" for j in jobs]

    monkeypatch.setattr(w, "engine", lambda sampling: batch)
    args = ["--kinds", "stop"]
    for pool, phrase in zip(w.TARGETS, ["already seen", "eval only"]):
        source = tmp_path / pool
        path = source / "candidates.json"
        w.gate.save(path, {pool: {"continue": [phrase]}})
        w.gate.save(source / "receipt.json", dict(classes_sha256=w.CLASSES_SHA,
                                                    candidates_sha256=w.digest(path.read_bytes())))
        args.extend(["--prior", source])
    out = tmp_path / "out"
    cli(monkeypatch, "generate", out, *args)
    counts = w.gate.load(out / "receipt.json")["counts"]
    for pool, cross in zip(w.TARGETS, [3, 2]):
        assert w.load_candidates(out)[pool]["stop"] == [f"Fresh {pool}"]
        assert counts[pool]["stop"]["cross_pool"] == cross
        assert counts[pool]["stop"]["prior"] == 1
    path.write_text("{}")
    with pytest.raises(ValueError, match="Pin mismatch"):
        cli(monkeypatch, "generate", tmp_path / "other", *args)


def test_partial_review(tmp_path, monkeypatch):
    def fake_engine(sampling):
        assert sampling == dict(temperature=.8, top_p=.95, max_tokens=1000)
        return stub

    monkeypatch.setattr(w, "engine", fake_engine)
    out, review = tmp_path / "out", tmp_path / "review"
    cli(monkeypatch, "generate", out, "--kinds", "stop", "--pools", "train", "--count", 18, "--prompt", "v2")
    receipt = w.gate.load(out / "receipt.json")
    assert receipt["sampling"]["temperature"] == .8
    assert len(receipt["requests"]) == 1
    foils = tmp_path / "wordings_v2.json"
    w.gate.save(foils, {"train": {"continue": ["Go ahead", "Please finish"], "ask_wait": ["Wait"]}})
    foils.with_suffix(".json.sha256").write_text(w.digest(foils.read_bytes()) + "  wordings_v2.json\n")
    cli(monkeypatch, "sheets", review, out, "--foils", foils)
    rows = w.gate.load(review / "private.json").values()
    assert len(rows) == 20 and sum(r["subset"] for r in rows) == 4
    assert all(r["asked"] == "stop" and r["pool"] == "train" for r in rows)
    assert {r["text"] for r in rows if r["class"] != "stop"} == {"Go ahead", "Please finish"}
    foils.write_text("{}")
    with pytest.raises(ValueError, match="Pin mismatch"):
        cli(monkeypatch, "sheets", tmp_path / "bad", out, "--foils", foils)


def test_multi_round(tmp_path, monkeypatch):
    args = []
    for name, train, held in [("one", "End it", "Enough please"), ("two", "Enough please!", "Enough now")]:
        review = tmp_path / name
        key = {}
        answers = []
        for i, (pool, text) in enumerate([("train", train), ("train", "end it!"), ("heldout_eval", held),
                                          ("train", "Go ahead")]):
            uid = f"{i:032x}"
            key[uid] = {"pool": pool, "asked": "stop", "class": "continue" if i == 3 else "stop",
                        "text": text, "subset": True}
            answers.append(dict(id=uid, belongs=i != 3, natural=True))
        w.gate.save(review / "private.json", key)
        args.extend(["--round", review])
        for role in ("primary", "second"):
            w.gate.save(review / role / "answers.json", answers)
            args.append(review / role)
    # Fixed second-round labels evaluated by the original positional command at 9f56110.
    legacy = tmp_path / "legacy"
    cli(monkeypatch, "accept", legacy, *args[-3:])
    assert w.digest((legacy / "report.json").read_bytes()) == (
        "90623362a9db2b7bbc86b387cdb756d1996b431b96903eb9fc3f5608b601b314")
    assert w.digest((legacy / "wordings_v2.json").read_bytes()) == (
        "5e122d42097e6f4f1ac3b60bea0f1c0eda6e18a3faf1daa0729855aa5f7b11c3")

    out = tmp_path / "final"
    cli(monkeypatch, "accept", out, *args)
    report = w.gate.load(out / "report.json")
    pools = w.pinned(out / "wordings_v2.json", report["sha256"])
    assert pools["train"]["stop"] == ["End it", "Enough please!"]
    assert pools["heldout_eval"]["stop"] == ["Enough now"]
    assert len(report["rounds"]) == 2
    for part in report["rounds"]:
        assert part["attention"]["primary"]["rate"] == 1
        assert part["agreement"]["stop"]["n"] == 3
        assert part["counts"]["heldout_eval"]["stop"]["accepted"] == 1
    assert report["counts"]["train"]["stop"] == dict(accepted=2, target=40, shortfall=38)
    row, = report["jaccard"]["stop"]
    assert row["new"]["nearest_train"] == "enough please"


def test_launcher_options(tmp_path, monkeypatch):
    for key, value in dict(PROMPT="v2", COUNT="36", POOLS="train heldout_eval", PRIOR="one two").items():
        monkeypatch.setenv("B3_" + key, value)
    lines = subprocess.check_output(["bash", "scripts/build3_wordings_generate.sh", "--dry-run",
                                     str(tmp_path), "3"], text=True)
    assert "df -BG" in lines
    assert "--prompt v2 --count 36 --pools train heldout_eval --prior one --prior two" in lines


def test_v3_prompts_eval_style_and_anchor_union():
    kinds = list(w.ANCHORS_V3["contrast"])
    jobs = w.requests(kinds, 11, "v3", 5)
    for job in jobs:
        pool, kind, prompt = job["pool"], job["kind"], job["prompt"]
        assert w.STYLES_V3[pool] in prompt
        anchors = w.ANCHORS_V3["anchors"][pool][kind]
        assert "; ".join(f'"{a}"' for a in anchors) in prompt
        assert all(w.valid_slots(kind, a) for a in anchors)
    assert w.STYLES_V3["train"] == w.STYLES["train"]
    assert w.STYLES_V3["heldout_eval"] != w.STYLES["heldout_eval"]
    assert w.ANCHORS_V3["anchors"]["train"] == w.ANCHORS["anchors"]["train"]
    # Both anchor versions stay blocked from every pool.
    for anchors in (w.ANCHORS, w.ANCHORS_V3):
        for pool, classes in anchors["anchors"].items():
            for forms in classes.values():
                assert all(w.normalize(a) in w.ANCHOR_KEYS for a in forms)
    v2 = w.requests(kinds, 11, "v2", 5)
    assert all(a["prompt"] != b["prompt"] for a, b in zip(v2, jobs) if a["pool"] == "heldout_eval")


def test_v4q_train_question_prompts():
    jobs = w.requests(["ask_wait", "dont_respond"], 13, "v4q", 40, pools=("train",))
    assert {j["kind"] for j in jobs} == {"ask_wait", "dont_respond"} and {j["pool"] for j in jobs} == {"train"}
    for job in jobs:
        assert w.STYLES_V4Q["train"] in job["prompt"] and "question mark" in job["prompt"]
        anchors = w.ANCHORS_V4Q["anchors"]["train"][job["kind"]]
        assert "; ".join(f'"{a}"' for a in anchors) in job["prompt"]
        assert all(a.endswith("?") for a in anchors)
    assert all(w.normalize(a) in w.ANCHOR_KEYS for forms in w.ANCHORS_V4Q["anchors"]["train"].values() for a in forms)
    assert w.STYLES_V4Q["heldout_eval"] == w.STYLES["heldout_eval"]
    # Earlier prompt versions are unchanged.
    assert w.requests(["ask_wait"], 13, "v1", 40, pools=("train",))[0]["prompt"] == \
        w.requests(["ask_wait"], 13, "v1", 40, pools=("train",))[0]["prompt"]
    with pytest.raises(ValueError):
        w.requests(["ask_wait"], 13, "v4q", 40, pools=("heldout_eval",))
