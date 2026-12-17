"""CPU checks for the fixed MMLU sample, MATH judge and chat comparison."""
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from analysis.exp02 import p3_retention as chat, retention_r1 as r1, retention_r1_judge as judge
from rtstream import retention_r1_specs as specs
from rtstream.format import TS_IDS


def test_subject_sample(tmp_path, monkeypatch):
    # Test split sizes in alphabetical subject order from the 57 cached MMLU configurations.
    sizes = [100, 135, 152, 100, 265, 144, 100, 100, 100, 173, 102, 100, 235, 114, 145, 378, 126, 100,
             310, 203, 100, 165, 198, 193, 390, 270, 238, 151, 545, 216, 204, 237, 223, 131, 121, 108,
             163, 112, 103, 234, 100, 783, 346, 895, 306, 311, 324, 282, 1534, 272, 612, 110, 245, 201,
             100, 166, 171]
    population = {f"s{i:02}": n for i, n in enumerate(sizes)}
    selection = specs.mmlu_subset(population)
    assert selection == specs.mmlu_subset(dict(reversed(list(population.items()))))
    assert len(selection) == 57 and sum(sizes) == 14042
    assert sum(map(len, selection.values())) == 2809
    for subject, ids in selection.items():
        n = population[subject]
        assert ids == sorted(set(ids)) and 0 <= min(ids) <= max(ids) < n
        assert len(ids) == round(.2 * n)
    assert specs.mmlu_subset({"tiny": 1}) == {"tiny": [0]}

    storage = tmp_path / "storage"
    monkeypatch.setenv("RTSTREAM_ROOT", str(storage))
    dataset_cache = tmp_path / "cache/huggingface/datasets"
    monkeypatch.setenv("RTSTREAM_DATASETS_CACHE", str(dataset_cache))
    out = storage / "runs/retention/r1/specs"
    out.mkdir(parents=True)
    for sub, n in population.items():
        dest = dataset_cache / f"hails___mmlu_no_train/{sub}/version/hash"
        dest.mkdir(parents=True)
        info = dict(splits=dict(dev=dict(num_examples=5), test=dict(num_examples=n)))
        (dest / "dataset_info.json").write_text(json.dumps(info))
    hashes = {}
    for suite in r1.SUITES:
        path = out / f"specs_r1_{suite}.jsonl"
        path.write_text(suite)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = out / "specs_manifest.json"
    manifest.write_text(json.dumps(dict(sha256=hashes, math500_by_level={}, render={})))
    specs.main()
    first = manifest.read_bytes()
    specs.main()
    assert first == manifest.read_bytes()
    assert hashes.items() <= json.loads(first)["sha256"].items()
    assert specs.load_mmlu(out)["subjects"] == selection
    with (out / "mmlu_subset.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="Inconsistent"):
        specs.load_mmlu(out)


def test_mmlu_filter_passed_to_lm_eval(tmp_path):
    # The native --samples argument filters test docs in the included tasks.
    subjects = specs.mmlu_subset({"first": 100, "second": 125})
    binary = tmp_path / "venvs/vllm/bin/lm_eval"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/bash\nset -euo pipefail\nprintf "%s\\n" "$@"\n')
    binary.chmod(0o700)
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), RETENTION_MMLU_INCLUDE=str(tmp_path / "include"),
               RETENTION_MMLU_SAMPLES=json.dumps(r1.mmlu_samples(subjects)), BACKEND="vllm", SM_DRYRUN="",
               LMEVAL=str(binary))
    subprocess.run(["bash", "scripts/run_retention.sh", "999", "model", str(tmp_path), "mmlu"], env=env, check=True)
    args = (tmp_path / "mmlu.log").read_text().splitlines()
    assert "--limit" not in args and "--apply_chat_template" not in args
    assert args[args.index("--num_fewshot") + 1] == "5"
    assert args[args.index("--include_path") + 1] == env["RETENTION_MMLU_INCLUDE"]
    selected = json.loads(args[args.index("--samples") + 1])
    assert selected == {"mmlu_first": subjects["first"], "mmlu_second": subjects["second"]}
    assert selected["mmlu_first"] != list(range(20))


def test_rescore_samples(tmp_path):
    directory = tmp_path / "mmlu/model"
    directory.mkdir(parents=True)
    spec = dict(subjects={"a": [1, 3], "b": [0]}, sha256="test")
    full = tmp_path / "mmlu.json"
    full.write_text("unchanged")
    for subject in ("a", "b"):
        rows = [dict(doc_id=i, acc=int(i in (0, 3))) for i in reversed(range(5))]
        path = directory / f"samples_mmlu_{subject}_date.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    r1.score_mmlu(tmp_path, spec, full_run=True)
    result = json.loads((tmp_path / "mmlu_subset.json").read_text())
    assert result["count"] == 2 and result["n"] == 3 and result["acc"] == 2 / 3
    assert full.read_text() == "unchanged"
    with pytest.raises(ValueError, match="Wrong MMLU"):
        r1.rescore_samples(directory.parent, spec["subjects"], result_path=directory / "results_date.json")
    path.write_text("")
    with pytest.raises(ValueError, match="Wrong MMLU"):
        r1.score_mmlu(tmp_path, spec, full_run=True)


def test_last_stream_reply():
    tok = SimpleNamespace(convert_tokens_to_ids={"<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3}.__getitem__,
                          get_added_vocab=lambda: {"<|rt_sleep|>": 4},
                          decode=lambda ids: "".join({5: "wrong", 6: "three ", 7: "halves[sleep]"}[i] for i in ids))
    ids = [2, 5, 3, 1, 5, 2, 6, 5, 4, *TS_IDS, 7, 3, 5]
    row = dict(ids=ids, roles=["env" if i == 7 else "model" for i in range(len(ids))])
    assert judge.final_reply(row, tok) == "three halves"
    row["ids"].extend([2, 3])
    row["roles"].extend(["model", "model"])
    assert judge.final_reply(row, tok) == ""
    assert judge.final_reply(dict(ids=[1, 5], roles=["model"] * 2), tok) == ""


@pytest.mark.parametrize("text", ["CORRECT", "INCORRECT", "correct", "CORRECT.", " CORRECT", "CORRECT\n",
                                  "INCORRECT because", "", "CORRECT or INCORRECT"])
def test_strict_verdict(text):
    expected = text if text in ("CORRECT", "INCORRECT") else "PARSE_FAILURE"
    assert judge.parse_verdict(text) == expected


def test_judge_greedy_and_skips_unclosed(monkeypatch, tmp_path):
    # Keep the model and revision checks while isolating the mock from cached checkpoints.
    monkeypatch.setenv("RTSTREAM_HUB_CACHE", str(tmp_path / "hub"))

    def template(messages, **opts):
        assert opts == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]["content"]

    def generate(prompts, params):
        assert params == dict(temperature=0, seed=0, max_tokens=8)
        assert len(prompts) == 3 and all("three halves" in p and "3/2" in p and "Question" in p for p in prompts)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=t)]) for t in ("CORRECT", "INCORRECT", "yes")]

    def model(**opts):
        assert opts["model"] == "Qwen/Qwen3-8B"
        assert opts["revision"] == opts["tokenizer_revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
        assert opts["gpu_memory_utilization"] <= .6
        return SimpleNamespace(generate=generate)

    tokenizer = SimpleNamespace(apply_chat_template=template)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, **kw: tokenizer)))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=model, SamplingParams=dict))
    items = [judge.chat_item(dict(id=i, text="Question", gold="3/2", closed=i != 1, reply="three halves"))
             for i in range(4)]
    rows, summary = judge.evaluate(items)
    assert [r["judge_verdict"] for r in rows] == ["CORRECT", "NO_ANSWER", "INCORRECT", "PARSE_FAILURE"]
    assert rows[1]["reply"] == "" and rows[1]["raw"] is None
    assert summary["parse_failures"] == summary["no_answer"] == 1
    assert summary["acc"] == chat.proportion(1, 4)
    assert summary["acc_artefact_free"] == chat.proportion(1, 3)


@pytest.mark.parametrize("positive,expected", [(30, 20), (3, 3), (55, 35)])
def test_validation_strata(positive, expected):
    rows = [dict(id=i, judge_verdict="CORRECT" if i < positive else "INCORRECT") for i in range(60)]
    rows.append(dict(id=60, judge_verdict="PARSE_FAILURE"))
    sample = judge.validation_sample(rows)
    assert sample == judge.validation_sample(rows)
    assert len({r["id"] for r in sample}) == 40
    assert all(r["human_verdict"] is None for r in sample)
    assert Counter(r["judge_verdict"] for r in sample) == {"CORRECT": expected, "INCORRECT": 40 - expected}


def test_agreement_and_sample_preservation(tmp_path):
    rows = [dict(id=i, problem="problem", gold="gold", reply="reply", judge_verdict=judge.VERDICTS[i % 2])
            for i in range(50)]
    source = tmp_path / "S/judge/stream_math500.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r1.judge_validation(tmp_path, "judge-sample")
    path = tmp_path / "judge_validation/sample.jsonl"
    items = list(map(json.loads, path.read_text().splitlines()))
    with pytest.raises(ValueError, match="Need CORRECT"):
        judge.agreement(items)
    for i, row in enumerate(items):
        row["human_verdict"] = judge.VERDICTS[(row["id"] + int(i < 10)) % 2]
    path.write_text("".join(json.dumps(row) + "\n" for row in items))
    r1.judge_validation(tmp_path, "judge-sample")
    r1.judge_validation(tmp_path, "judge-agreement")
    result = json.loads(path.with_name("agreement.json").read_text())
    assert result["agreement"] == .75 and result["kappa"] == .5
    assert result["disagreements"] == items[:10]
    assert judge.agreement(items[-1:])["kappa"] is None


@pytest.mark.parametrize("gap", [-10.01, -10, -9.99, 0, 9.99, 10, 10.01])
def test_verbosity_edge(gap):
    if abs(gap) <= 10:
        assert r1.verbosity_note(gap) == "shared cap artefact"
    else:
        assert r1.verbosity_note(gap) == f"verbosity difference vs base: {gap:+.2f} points"


def test_judge_table(tmp_path):
    for model, unclosed in (("base", 1), ("S", 3)):
        run = tmp_path / model
        (run / "chat").mkdir(parents=True)
        (run / "chat/score.DONE").touch()
        rows = [dict(closed=i >= unclosed, reply="x" if i >= unclosed else "") for i in range(10)]
        metrics = chat.chat_metrics(rows, acc=[False] * 10)
        (run / f"chat/{model}.score.json").write_text(json.dumps(dict(chat_mode_artefacts=dict(
            math500=metrics, ifeval=metrics))))
    (run / "chat/mmlu.json").write_text(json.dumps(chat.proportion(6, 10)))
    dest = run / "stream/math500"
    dest.mkdir(parents=True)
    (dest / "DONE").touch()
    (dest / "score.json").write_text(json.dumps(dict(acc=chat.proportion(0, 10))))
    assert "acc" not in r1.collect(run)["stream"]["math500"]
    (run / "judge").mkdir()
    for mode in ("stream", "chat"):
        path = run / f"judge/{mode}_math500.json"
        path.write_text(json.dumps(dict(acc=chat.proportion(5, 10), parse_failures=1, no_answer=3,
                                        acc_artefact_free=chat.proportion(5, 7))))
        path.with_suffix(".DONE").touch()
    r1.table(tmp_path)
    data = json.loads((tmp_path / "report.json").read_text())["models"]["S"]
    assert "mmlu" not in data["chat"] and data["chat"]["mmlu_full"]["acc"]["pct"] == 60
    assert data["stream"]["math500"]["acc"]["pct"] == 50
    assert data["chat"]["math500"]["judge_acc"]["pct"] == 50
    assert data["chat"]["math500"]["acc"]["pct"] == 0
    md = (tmp_path / "report.md").read_text()
    for text in ("IFEval think-unclosed", "MATH500 think-unclosed", "verbosity difference vs base: +20.00 points",
                 "MMLU subset", "MMLU full", "judge accuracy", "boxed accuracy", "not run", "parse failures 1"):
        assert text in md


@pytest.mark.parametrize("phase,model,mode", [("judge", "S", "stream"), ("judge-chat", "S", "chat"),
                                              ("judge-chat", "base", "chat"), ("judge", "N1c", "stream"),
                                              ("judge-chat", "N1c", "chat"), ("judge", "N1d160", "stream")])
def test_judge_launcher_resume(tmp_path, phase, model, mode):
    run = tmp_path / "runs/retention/r1" / model
    if mode == "stream":
        source = run / "stream/math500/dump/tsample_c0_r1.0_seed0.jsonl.gz"
        done = run / "stream/math500/DONE"
    else:
        source = run / f"chat/{model}.jsonl"
        done = run / "chat/run.DONE"
    source.parent.mkdir(parents=True)
    source.write_text("fixture")
    stubs = tmp_path / "venvs/vllm/bin"
    stubs.mkdir(parents=True)
    (stubs / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
    (stubs / "python").write_text("""#!/bin/bash
set -euo pipefail
[[ "$HF_HUB_OFFLINE" == 1 && "$TRANSFORMERS_OFFLINE" == 1 ]]
echo "$*"
echo '{}' > "$PREFIX.jsonl"
[[ "$FAIL" == 0 ]] || exit 1
echo '{}' > "$PREFIX.json"
""")
    for path in stubs.iterdir():
        path.chmod(0o700)
    prefix = run / f"judge/{mode}_math500"
    stamp = prefix.with_suffix(".DONE")
    env = dict(os.environ, PATH=f"{stubs}:{os.environ['PATH']}", RTSTREAM_ROOT=str(tmp_path), GPUS="999",
               CUDA_VISIBLE_DEVICES="999", PREFIX=str(prefix), FAIL="1", VLLM_PYTHON=str(stubs / "python"))
    cmd = ["bash", "scripts/retention_r1.sh", phase, model]
    assert subprocess.run(cmd, env=env).returncode == 2  # input unfinished
    done.write_text("source stamp")
    assert subprocess.run(cmd, env=env).returncode == 1 and not stamp.exists()
    env["FAIL"] = "0"
    if mode == "stream":
        # A partial output blocks retries until the caller provides a clean destination.
        partial = prefix.with_suffix(".jsonl")
        result = subprocess.run(cmd, env=env, capture_output=True)
        assert result.returncode == 2 and b"Refusing" in result.stderr and not result.stdout
        assert partial.read_text() == "{}\n"
        partial.rename(tmp_path / "partial.jsonl")
    assert subprocess.check_output(cmd, env=env, text=True).strip() == f"-m analysis.exp02.retention_r1 {phase} {model}"
    assert stamp.is_file() and not subprocess.check_output(cmd, env=env)
    source.write_text("changed")
    if mode == "stream":
        old = stamp.read_bytes()
        result = subprocess.run(cmd, env=env, capture_output=True)
        assert result.returncode == 2 and b"Refusing" in result.stderr and not result.stdout
        assert stamp.read_bytes() == old
    else:
        assert subprocess.check_output(cmd, env=env)
    assert done.read_text() == "source stamp"


def test_reuse_full_s(tmp_path):
    run = tmp_path / "runs/retention/r1/S"
    (run / "chat").mkdir(parents=True)
    (run / "chat/mmlu.json").write_text("frozen")
    for phase in ("chat", "chat-score", "stream", "stream-score"):
        subprocess.run(["bash", "scripts/retention_r1.sh", phase, "S"],
                       env=dict(os.environ, RTSTREAM_ROOT=str(tmp_path)), check=True)
    assert (run / "chat/mmlu.json").read_text() == "frozen"
    assert not (run / "stream").exists()
