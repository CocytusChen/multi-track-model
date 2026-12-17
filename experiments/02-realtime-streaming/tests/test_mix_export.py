"""CPU release-gate regressions using copies of actual P2v2 and chat records."""
from rtstream import paths as rtpaths

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from types import ModuleType

import pytest

from analysis.exp02 import mix_dryrun, mix_export as mix
from analysis.exp02.mix_export_eval import EvalIndex, hit_key, load_para_whitelist, question, residual_rows, source_ids
from analysis.exp02.mix_manual import apply_manual
from rtstream import p2_filter, p3_data


@pytest.fixture(scope="module")
def originals():
    from transformers import AutoTokenizer

    storage = Path(rtpaths.root())
    base = storage / "runs/rt_base_markers"
    streaming = storage / "runs/p2v2_pilot/fr_gsm8k_clean_mf1127/episodes.jsonl"
    chat = storage / "runs/fullrun_specs/fr_B_K5.1f/chat_examples_b3.jsonl"
    for required in (streaming, chat, base / "tokenizer.json"):
        if not required.is_file():
            pytest.skip(f"real P2v2 fixture unavailable: {required}")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    usable = []
    with streaming.open() as f:
        for line in f:
            d = json.loads(line)
            branch, _ = p3_data.branch_of(d, tok, 1)
            if branch is None or len(d["ids"]) < 100:
                continue
            if "\\boxed" in tok.decode([i for i, m in zip(d["ids"], d["roles"]) if m == "model"]):
                continue
            if p2_filter.cue_leak(p2_filter.stream_text(d, tok, "reply")):
                continue
            if not any(e["spec"]["id"] == d["spec"]["id"] for e in usable):
                usable.append(d)
            if len(usable) == 2:
                break
    assert len(usable) == 2
    with chat.open() as f:
        return base, tok, usable, json.loads(next(f))


@pytest.fixture
def bundle(tmp_path, originals):
    base, tok, records, chat_rec = originals
    path = tmp_path / "fr_gsm8k_clean_test/episodes.jsonl"
    path.parent.mkdir()
    mix.write_rows(path, records)
    chat_path = tmp_path / "chat_examples_b3.jsonl"
    mix.write_rows(chat_path, [chat_rec])
    out = tmp_path / "out"
    selection = out / "_selection"
    selection.mkdir(parents=True)
    files = {k: [] for k in mix.KINDS}
    audit = []
    for d in mix.rows(path):
        d["_mix_input"] = path
        sp = d["spec"]
        ex = mix.stream_example("gsm8k", "new_p2v2", sp["id"], d, "fr_gsm8k", False)
        reply = [k == "reply" for k in d["kinds"]]
        audit.append(mix.receipt("streaming", ex, path, question(sp), source_ids(sp, training=True), reply))
        audit[-1]["think"] = mix.compact_mask([k == "think" for k in d["kinds"]])
        files["streaming"].append(ex)
        if not files["branch"]:
            b, _ = p3_data.branch_of(d, tok, 1)
            ex_b = mix.branch_example(ex, b)
            late = b["branch"]["o"] + 2
            audit.append(mix.receipt("branch", ex_b, path, reply=[0] * (late + 1) + [1] * (len(b["model"]) - late - 1)))
            files["branch"].append(ex_b)
    chat_ex = dict(chat_rec, provenance=mix.provenance("chat", tmp_path.name, chat_path, chat_rec))
    files["chat"].append(chat_ex)
    audit.append(mix.receipt("chat", chat_ex, chat_path))
    for k, filename in mix.KINDS.items():
        mix.write_rows(out / filename, files[k])
    mix.write_rows(out / "selection_ids.jsonl", audit)
    with (out / "train.jsonl").open("xb") as f:
        for filename in mix.KINDS.values():
            with (out / filename).open("rb") as part:
                shutil.copyfileobj(part, f)
    reference = mix.dryrun_dir(tmp_path)
    reference.mkdir(parents=True)
    mix.write_json(reference / mix.DRY_FILES[0], dict(
        rows=[dict(task="gsm8k", source="new_p2v2", episodes=2, branches=1)],
        streaming_episodes=2, branches=1, chat=1, exclusions={},
    ))
    mix.write_rows(reference / mix.DRY_FILES[1], [
        dict(task=e["task"], source=e["provenance"]["source"], id=e["id"]) for e in files["streaming"]
    ])
    for name in mix.DRY_FILES:
        shutil.copyfile(reference / name, selection / name)
    counts = mix.summary(files)
    mix.write_json(out / "manifest.json", dict(
        reference=str(reference), tokenizer=dict(path=str(base), sha256=mix.sha256(base / "tokenizer.json")),
        env={"RTSTREAM_ROOT": str(tmp_path)}, exclusions={}, exclusions_by_cell=[], counts=counts,
        totals={key: sum(r[key] for r in counts) for key in ("examples", "tokens", "model_tokens")},
        inputs={str(p): mix.fingerprint(p) for p in (path, chat_path)},
        outputs={name: mix.sha256(out / name) for name in (*mix.KINDS.values(), "train.jsonl", "selection_ids.jsonl")},
    ))
    mix.write_rows(out / "accepted.jsonl", [])
    return out, tok, files, audit


def run(bundle, max_len=12288, items=(), **kw):
    accepted = kw.pop("accepted", bundle[0] / "accepted.jsonl")
    return mix.check(bundle[0], max_len, eval_index=EvalIndex(items, load_para_whitelist()), tokenizer=bundle[1],
                     accepted=accepted, **kw)


def rewrite(bundle, kind, examples):
    path = bundle[0] / mix.KINDS[kind]
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def test_original_examples(bundle):
    r = run(bundle)
    assert r["ok"], r["failures"]
    assert [r["files"][k]["collated"] for k in mix.KINDS] == [2, 1, 1]


@pytest.mark.parametrize("field", [None, "cell", "source"])
def test_missing_provenance(bundle, field):
    examples = bundle[2]["streaming"]
    if field:
        del examples[0]["provenance"][field]
    else:
        del examples[0]["provenance"]
    rewrite(bundle, "streaming", examples)
    assert "streaming.provenance" in run(bundle)["failures"]


@pytest.mark.parametrize("kind", ["prompt", "environment"])
def test_wrong_label(bundle, kind):
    _, tok, examples, _ = bundle
    ex = examples["streaming"][0]
    i = 1 if kind == "prompt" else ex["input_ids"].index(tok.convert_tokens_to_ids("<|rt_in_0|>"))
    ex["model"][i] = 1
    rewrite(bundle, "streaming", examples["streaming"])
    assert f"streaming.mask.{kind}_label" in run(bundle)["failures"]


@pytest.mark.parametrize("text,reason", [(r"\boxed{3}", "box"), (" without starting over", "cue")])
def test_planted_reply_text(bundle, text, reason):
    _, tok, examples, audit = bundle
    ex = examples["streaming"][0]
    ids = tok.encode(text, add_special_tokens=False)
    start, _ = next((a, b) for a, b in audit[0]["reply"] if b - a >= len(ids))
    ex["input_ids"][start:start + len(ids)] = ids
    rewrite(bundle, "streaming", examples["streaming"])
    assert f"streaming.{reason}" in run(bundle)["failures"]


def test_dropped_streaming_line_and_orphan(bundle):
    rewrite(bundle, "streaming", bundle[2]["streaming"][1:])
    failures = run(bundle)["failures"]
    assert "streaming.count" in failures
    assert "missing_branch_parent" in failures


def test_duplicate_across_files(bundle):
    ex = bundle[2]["branch"][0]
    ex["id"] = bundle[2]["streaming"][0]["id"]
    rewrite(bundle, "branch", [ex])
    assert "duplicate_id" in run(bundle)["failures"]


def test_duplicate_within_file(bundle):
    exs = bundle[2]["streaming"]
    rewrite(bundle, "streaming", [*exs, exs[0]])
    assert "duplicate_id" in run(bundle)["failures"]


@pytest.mark.parametrize("match", ["exact", "source_ids", "residual_13grams"])
def test_contaminated_question(bundle, match):
    audit = bundle[3][0]
    text, ids = audit["question"], set()
    if match == "source_ids":
        text, ids = "A differently worded held-out item.", set(audit["source_ids"])
    if match == "residual_13grams":
        text = "A held-out variant. " + " ".join(text.split()[:16])
    r = run(bundle, items=[("planted", "eval-1", text, ids)])
    assert r["failures"]["contamination"] >= 1
    assert any(match in h and h["id"] == audit["id"] and h["eval_id"] == "eval-1" for h in r["contamination_hits"])


def test_maximum_length(bundle):
    ex = bundle[2]["streaming"][0]
    limit = len(ex["input_ids"]) - 1
    r = run(bundle, max_len=limit)
    assert "streaming.over_max_len" in r["failures"]
    assert dict(id=ex["id"], task=ex["task"], length=limit + 1) in r["files"]["streaming"]["over_max_len"][limit]["examples"]


def test_cli_failure_exit(bundle, monkeypatch, capsys):
    monkeypatch.setattr(mix, "check", lambda *args, **kwargs: dict(ok=False, contamination_hits=[]))
    monkeypatch.setattr("sys.argv", ["mix_export.py", "check", str(bundle[0]), "--max-len", "1",
                                    "--accepted", str(bundle[0] / "accepted.jsonl")])
    assert mix.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"]
    assert Path(result["residual_path"]).read_text() == ""


def refresh(bundle):
    """Re-sign fixture outputs so planted failures exercise the specific gate."""
    out, _, files, audit = bundle
    (out / "selection_ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in audit))
    with (out / "train.jsonl").open("wb") as combined:
        for kind, name in mix.KINDS.items():
            rewrite(bundle, kind, files[kind])
            with (out / name).open("rb") as f:
                shutil.copyfileobj(f, combined)
    path = out / "manifest.json"
    m = json.loads(path.read_text())
    m["counts"] = mix.summary(files)
    m["totals"] = {k: sum(r[k] for r in m["counts"]) for k in m["totals"]}
    m["outputs"] = {name: mix.sha256(out / name) for name in m["outputs"]}
    path.write_text(json.dumps(m))


def test_thinking_box_is_report_only(bundle):
    _, tok, examples, audit = bundle
    ex = examples["streaming"][1]
    origin = next(r for r in audit if r["id"] == ex["id"])
    ids = tok.encode(r"\boxed{3}", add_special_tokens=False)
    start, _ = next((a, b) for a, b in origin["think"] if b - a >= len(ids))
    ex["input_ids"][start:start + len(ids)] = ids
    refresh(bundle)
    result = run(bundle)
    assert result["ok"], result["failures"]
    counts = result["files"]["streaming"]["boxes"]
    assert counts["reply"]["examples"] == 0
    assert counts["thinking"]["by_task"]["gsm8k"] == dict(examples=1, occurrences=1, first_ids=[ex["id"]])


def test_branch_reply_box(bundle):
    _, tok, examples, audit = bundle
    ex = examples["branch"][0]
    ids = tok.encode(r"\boxed{3}", add_special_tokens=False)
    receipt = next(r for r in audit if r["kind"] == "branch")
    start, _ = next((a, b) for a, b in receipt["reply"] if b - a >= len(ids))
    ex["input_ids"][start:start + len(ids)] = ids
    rewrite(bundle, "branch", [ex])
    assert "branch.box" in run(bundle)["failures"]


def test_para_sentence_is_whitelisted(bundle):
    from smodel.sb_general import render

    _, sentence = render("length_constraints:nth_paragraph_first_word",
                         dict(num_paragraphs=3, nth_paragraph=2, first_word="Unusual"), random.Random(0), template=1)
    train = "What should we do about the power cut? " + sentence
    heldout = "Describe the colour of open water. " + sentence
    bundle[3][0]["question"] = train
    refresh(bundle)
    assert list(EvalIndex([("heldout", "1", heldout, ())]).hits("train", "streaming", train, ()))
    result = run(bundle, items=[("heldout", "1", heldout, ())])
    assert result["ok"], result["failures"]


def test_accepted_pair_must_match_current_text(bundle):
    out, _, examples, audit = bundle
    ex = examples["streaming"][1]
    origin = next(r for r in audit if r["id"] == ex["id"])
    text = "Held-out variant. " + " ".join(origin["question"].split()[:16])
    items = [("planted", "eval-1", text, ())]
    result = run(bundle, items=items)
    assert result["failures"]["contamination"] == 1
    candidate, = residual_rows(result["contamination_hits"], review=True)
    assert candidate["reason"] == "" and hit_key(candidate) == (ex["id"], "planted", "eval-1")
    accepted = out / "reviewed.jsonl"
    mix.write_rows(accepted, [dict(candidate, reason="reviewed")])
    approved = run(bundle, items=items, accepted=accepted)
    assert approved["ok"] and approved["accepted_residuals"] == 1
    assert run(bundle, items=[], accepted=accepted)["unused_acceptances"] == [dict(candidate, reason="reviewed")]
    changed = run(bundle, items=[("planted", "eval-1", text + " Changed text.", ())], accepted=accepted)
    assert changed["failures"]["contamination"] == 1
    exact = out / "reviewed_exact.jsonl"
    exact_items = [("planted", "eval-1", origin["question"], ())]
    exact_pair, = residual_rows(run(bundle, items=exact_items)["contamination_hits"], review=True)
    mix.write_rows(exact, [dict(exact_pair, reason="reviewed")])
    assert run(bundle, items=exact_items, accepted=exact)["failures"]["contamination"] == 1


def test_whitelist_edited_by_hand(bundle):
    path = bundle[0] / "whitelist.txt"
    path.write_bytes(mix.PARA_WHITELIST.read_bytes() + b"manual\n")
    with pytest.raises(ValueError, match="whitelist differs"):
        run(bundle, whitelist_path=path)


@pytest.fixture
def manual_bundle(bundle):
    out, _, examples, audit = bundle
    path = out / "manual.jsonl"
    excluded = examples["streaming"][0]
    chat = examples["chat"][0]
    mix.write_rows(path, [
        dict(task=excluded["task"], source="new_p2v2", id=excluded["id"], kind="streaming", reason="fixture"),
        dict(task="chat", source="chat", id=chat["id"], kind="chat", reason="fixture"),
    ])
    kept = [(*mix.selection_key(ex), ex) for ex in examples["streaming"]]
    branches = [(ex["task"], "new_p2v2", ex["id"].removesuffix("#branch")) for ex in examples["branch"]]
    kept, branches, chat, metadata = apply_manual(path, kept, branches, examples["chat"])
    assert len(kept) == 1 and not branches and not chat
    draft = out / "draft_selection_ids.jsonl"
    shutil.copyfile(out / "selection_ids.jsonl", draft)
    selection = out / "_selection"
    baseline = selection / "baseline"
    baseline.mkdir()
    for name in mix.DRY_FILES:
        shutil.copyfile(selection / name, baseline / name)
    excluded_ids = {r["id"] for v in metadata["dropped"].values() for r in v}
    for kind in mix.KINDS:
        examples[kind][:] = [e for e in examples[kind] if e["id"] not in excluded_ids]
    audit[:] = [r for r in audit if r["id"] not in excluded_ids]
    task, source, sid, _ = kept[0]
    (selection / mix.DRY_FILES[0]).write_text(json.dumps(dict(
        rows=[dict(task=task, source=source, episodes=1, branches=0)],
        streaming_episodes=1, branches=0, chat=0, total_examples=1, manual_exclusions=metadata,
    )))
    (selection / mix.DRY_FILES[1]).write_text(json.dumps(dict(task=task, source=source, id=sid)) + "\n")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["manual_exclusions"] = metadata
    manifest["env"]["MIX_EXCLUDE_MANUAL"] = str(path)
    manifest["inputs"][str(path)] = mix.fingerprint(path)
    manifest_path.write_text(json.dumps(manifest))
    refresh(bundle)
    return bundle, draft, excluded


def test_manual_drop_exactly_declared_rows(manual_bundle):
    bundle, draft, excluded = manual_bundle
    assert run(bundle, selection_reference=draft)["ok"]
    rewrite(bundle, "streaming", [*bundle[2]["streaming"], excluded])
    failures = run(bundle, selection_reference=draft)["failures"]
    assert "manually_excluded_id" in failures


def test_missing_nonexcluded_row(manual_bundle):
    bundle, draft, _ = manual_bundle
    rewrite(bundle, "streaming", [])
    assert "streaming.ids" in run(bundle, selection_reference=draft)["failures"]


def test_dryrun_fixture(tmp_path, originals, monkeypatch, capsys):
    from transformers import AutoTokenizer
    from rtstream import reject_rules

    old = ModuleType("dryrun_reviewed")
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(["git", "show", "24c580d:analysis/exp02/mix_dryrun.py"], cwd=root, text=True)
    exec(compile(source, "reviewed/mix_dryrun.py", "exec"), old.__dict__)
    _, tok, samples, chat = originals
    mix.write_rows(tmp_path / "chat_examples_b3.jsonl", [chat])
    monkeypatch.delenv("MIX_EXCLUDE_MANUAL", raising=False)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(reject_rules, "adopted", lambda *a: None)
    monkeypatch.setattr(p2_filter, "latex_ext_hits", lambda *a: False)
    source_path = tmp_path / "fixture_clean/episodes.jsonl"
    source_path.parent.mkdir()
    mix.write_rows(source_path, samples)
    selected = {d["spec"]["id"]: dict(d, _mix_input=source_path) for d in mix.rows(source_path)}

    def fake_old(task, *args):
        return selected if task == "gsm8k" else {}

    for variant, mod in (("before", old), ("after", mix_dryrun)):
        monkeypatch.setattr(mod, "old_episodes", fake_old)
        for k in ("S", "F", "P", "SD"):
            monkeypatch.setattr(mod, k, str(tmp_path))
        for k, value in dict(FRAC=0.5, CHAT_SHARE=0.25, D2_HITS="", D2_REPAIRED=[]).items():
            monkeypatch.setattr(mod, k, value)
        path = tmp_path / variant
        mod.main(str(path))
        (path / "stdout.log").write_text(capsys.readouterr().out)
    for name in (*mix.DRY_FILES, "stdout.log"):
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()

    unfiltered = mix.SelectorCapture(mix_dryrun).run(tmp_path / "unfiltered", ())
    (task, source, sid), = unfiltered["br"]
    path = tmp_path / "reviewed_drop.jsonl"
    mix.write_rows(path, [
        dict(task=task, source=source, id=sid, kind="streaming", reason="fixture"),
        dict(task="chat", source="chat", id=chat["id"], kind="chat", reason="fixture"),
    ])
    monkeypatch.setenv("MIX_EXCLUDE_MANUAL", str(path))
    baseline = tmp_path / "manual_baseline"
    baseline.mkdir()
    capture = mix.SelectorCapture(mix_dryrun)
    filtered = capture.run(tmp_path / "manual", (), baseline)
    assert all(mix.same_reference(baseline, tmp_path / "before").values())
    files, _ = mix.assemble(capture, filtered, set())
    assert [r["id"] for r in files["streaming"]] == [key for _, _, key, _ in unfiltered["kept"] if key != sid]
    assert files["branch"] == files["chat"] == []
    assert filtered["rep"]["manual_exclusions"]["dropped"]["branch"][0]["id"] == sid + "#branch"
