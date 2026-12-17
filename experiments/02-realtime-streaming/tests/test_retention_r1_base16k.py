"""CPU checks for the matched R1 chat run, three cuts and streaming clocks."""
import gzip
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from analysis.exp02 import p3_retention as chat, retention_r1 as r1, retention_r1_latency as lat


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def spec(i):
    return dict(set="math500", id=f"math500/{i}/speech_mid", text=f"question {i}", gold="42")


def sample(i, k=49, n=250, reply="42", truncated=False):
    return dict(spec(i), id=str(i), n_tokens=n, think_tokens=k, closed=k < n,
                truncated=truncated, reply=reply, partial_replies={})


class Tokenizer:
    def get_added_vocab(self):
        return {}

    def convert_tokens_to_ids(self, marker):
        return {"</think>": 10, "<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3}[marker]

    def apply_chat_template(self, turns, **options):
        assert options == dict(tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return turns[0]["content"]

    def decode(self, ids, **kwargs):
        return "".join(str(i) for i in ids)


def fake_engine(monkeypatch, tokenizer, engine):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=engine, SamplingParams=dict))


def test_think16k_subset_and_prefix(monkeypatch, tmp_path):
    specs = tmp_path / "specs.jsonl"
    jsonl(specs, [spec(i) for i in reversed(range(0, 400, 2))])
    monkeypatch.setattr(chat, "math500_docs", lambda: [dict(problem=f"question {i}", answer="42") for i in range(500)])

    def generate(prompts, params):
        assert prompts == [f"question {i}" for i in reversed(range(0, 400, 2))]
        assert params == dict(temperature=0, seed=0, max_tokens=16384, logit_bias=None)
        result = SimpleNamespace(text="thought</think>42", token_ids=[1] * 4094 + [10, 4, 2], finish_reason="stop")
        return [SimpleNamespace(outputs=[result]) for _ in prompts]

    def engine(model, **kwargs):
        assert kwargs["max_model_len"] >= 16384 + 2048 and kwargs["seed"] == 0
        return SimpleNamespace(generate=generate)

    fake_engine(monkeypatch, Tokenizer(), engine)
    chat.run("model", "base", tmp_path, "think16k", math500_specs_path=specs)
    rows = lat.chat_rows(tmp_path / "base.jsonl", chat.math500_specs(specs), exact=True)
    assert len(rows) == 200 and rows["0"] == dict(sample(0, 4094, 4097), rt_marker_after_think=False,
                                                partial_replies={"4096": "4"})
    assert lat.cut_item(rows["0"], 4096)["reply"] == "4"
    assert lat.cut_item(rows["0"], 4096)["no_answer"] == "answer_truncated"
    assert lat.cut_item(rows["0"], 8192)["answered"]


@pytest.mark.parametrize("change", [dict(text="different"), dict(gold="43"), dict(id="math500/0/x"),
                                     dict(id="math500/001/x"), dict(set="ifeval")])
def test_bad_mapping(tmp_path, change):
    path = tmp_path / "specs"
    jsonl(path, [spec(0), dict(spec(1), **change)] + [spec(i) for i in range(2, 200)])
    with pytest.raises(ValueError):
        chat.select_math500([sample(i) for i in range(200)], chat.math500_specs(path))


def test_cut_boundaries_and_dedup(monkeypatch, tmp_path):
    monkeypatch.setattr(r1.judge, "T8", str(tmp_path / "judge"))
    partial = sample(0, 4095, 8192)
    assert lat.cut_item(partial, 4096)["closed"]
    assert lat.cut_item(partial, 4096)["reply"] == ""
    assert lat.cut_item(partial, 8192)["answered"]
    assert not lat.cut_item(sample(1, 4096, 4100), 4096)["closed"]
    assert lat.cut_item(sample(1, n=4096), 4096)["answered"]
    full = [partial, sample(1, reply="[r]"), sample(2, 16384, 16384, "", True),
            sample(3, 9000, 16384, "4", True), sample(4), dict(sample(5), text="question 4")]
    items = [lat.cut_item(row, cap) for cap in chat.CUTS for row in full]
    calls = []

    def template(turns, **opts):
        assert opts == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return turns[0]["content"]

    def generate(prompts, params):
        calls.append(prompts)
        assert params == dict(temperature=0, max_tokens=8, seed=0)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=t)]) for t in ("CORRECT", "wrong syntax")]

    def engine(**kwargs):
        assert kwargs["model"] == r1.judge.T8 and kwargs["max_model_len"] > 16384
        return SimpleNamespace(generate=generate)

    fake_engine(monkeypatch, SimpleNamespace(apply_chat_template=template), engine)
    rows, summary = lat.judge_cuts(items)
    assert calls == [[r1.judge.PROMPT.format(**items[i]) for i in (4, 6)]]
    assert summary["judged"] == 2
    metrics = lat.cut_metrics(rows)
    assert metrics["4096"]["acc"]["wilson95_pct"] == r1.wilson(2, 6)
    assert metrics["8192"]["parse_failures"] == 1
    assert metrics["16384"]["no_answer"] == 3 and metrics["16384"]["unclosed"]["count"] == 1
    times = lat.base_times(rows)
    assert times[2] == (None, None, False) and times[3] == (9001 / 50, None, False)
    assert times[4] == (1, 5, True)


def dump(i):
    # Environment markers are silent. Only the second segment contains the answer.
    return dict(spec=spec(i), ids=[2, 2, 5, 3, 1, 2, 4, 7, 3, 1],
                roles=["env"] + ["model"] * 9, input_end=100, clock_at=[0, 50, 51, 52, 60, 300, 301, 302, 350, 500])


def verdict(i, mode, correct):
    s = spec(i)
    return dict(id=s["id"] if mode == "stream" else str(i), problem=s["text"], gold=s["gold"],
                reply="47" if mode == "stream" else "42", judge_verdict="CORRECT" if correct else "INCORRECT")


def test_last_nonempty_or_absent(tmp_path):
    last_empty = dump(0)
    last_empty.update(ids=last_empty["ids"] + [2, 3], roles=last_empty["roles"] + ["model"] * 2,
                      clock_at=last_empty["clock_at"] + [501, 502])
    absent = dict(dump(1), ids=[2], roles=["env"], clock_at=[0])
    cutoff = dict(dump(2), ids=[2, 4, 7], roles=["model"] * 3, clock_at=[50, 149, 150])
    jsonl(tmp_path / lat.DUMP, [last_empty, absent, cutoff])
    judged = {str(i): dict(reply="", judge_verdict="NO_ANSWER") for i in range(2)}
    judged["2"] = verdict(2, "stream", True)
    times = lat.stream_times(tmp_path, {str(i): spec(i) for i in range(3)}, judged, Tokenizer())
    assert times == [(-1, 5, False), (None, None, False), (-1, 1, True)]
    metrics = lat.latency(times, [0, 1, 5])
    assert metrics["first_s"]["median"] == -1 and metrics["final_s"]["p90"] == 5
    assert metrics["points"]["1"] == dict(acc=chat.proportion(1, 3), started=chat.proportion(2, 3))
    assert metrics["curve"]["acc_pct"] == [0, 100 / 3, 100 / 3]


def test_cpu_phases_and_legacy_table(tmp_path, monkeypatch):
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    out = tmp_path / "runs/retention/r1"
    jsonl(out / lat.SPEC, [spec(i) for i in range(200)])
    jsonl(out / "chat16k/base.jsonl", [sample(i) for i in reversed(range(200))])
    original = out / "chat/base.jsonl"
    jsonl(original, [sample(0, 4096, 4096, "", True)] + [sample(i) for i in range(1, 201)])
    saved = original.read_bytes()
    for model in ("base", "S"):
        jsonl(out / model / "judge/chat_math500.jsonl", [verdict(i, "chat", i < 80) for i in range(201)])
    for model in ("BT", "N1d160", "N1c"):
        jsonl(out / model / "judge/stream_math500.jsonl", [verdict(i, "stream", i >= 60) for i in range(200)])
        jsonl(out / model / lat.DUMP, [dump(i) for i in reversed(range(200))])
    r1.table(out)
    old = [(out / name).read_bytes() for name in ("report.json", "report.md")]
    fake_engine(monkeypatch, Tokenizer(), None)
    monkeypatch.setattr(r1.judge, "generate", lambda items, **kw: ["CORRECT"] * len(items))
    for args in (["judge-chat16k", "base"], ["latency-accuracy"], ["table"]):
        monkeypatch.setattr(sys, "argv", ["r1", *args])
        r1.main()
    assert original.read_bytes() == saved
    data = json.loads((out / "latency_accuracy.json").read_text())
    assert data["same_items"]["BT stream"] == dict(correct=140, only_model=120, only_base=60, both=20,
                                                   neither=0, no_answer=0)
    assert data["agreement_4096"]["closed"]["mismatch_ids"] == ["0"]
    assert data["agreement_4096"]["reply"]["count"] == 199
    assert data["models"]["base chat 16k"]["points"]["1"]["acc"]["count"] == 0
    assert data["models"]["base chat 16k"]["points"]["5"]["acc"]["count"] == 200
    assert data["models"]["N1c stream"]["points"]["5"]["acc"]["count"] == 140
    assert data["models"]["BT stream"]["curve"]["acc_pct"][data["grid_s"].index(5)] == 70
    md = (out / "latency_accuracy.md").read_text()
    assert "Same items: turn-based vs streaming" in md and md in (out / "report.md").read_text()
    assert json.loads((out / "report.json").read_text())["latency_accuracy"]["cuts"] == data["cuts"]
    (out / "B3_final").mkdir()
    assert data == lat.latency_accuracy(out, Tokenizer())
    jsonl(out / "B3_final/judge/stream_math500.jsonl", [verdict(i, "stream", i >= 60) for i in range(200)])
    jsonl(out / "B3_final" / lat.DUMP, [dump(i) for i in reversed(range(200))])
    added = lat.latency_accuracy(out, Tokenizer())
    added_md = lat.markdown(added)
    for section in ("models", "same_items"):
        assert added[section].pop("B3_final stream") == data[section]["N1c stream"]
    assert json.dumps(added) == json.dumps(data)
    assert md == "".join(line for line in added_md.splitlines(keepends=True) if "| B3_final stream |" not in line)
    # Keep the optional run outside the legacy table comparison below.
    (out / "B3_final").rename(tmp_path / "b3-fixture")
    (out / "latency_accuracy.json").unlink()
    r1.table(out)
    assert old == [(out / name).read_bytes() for name in ("report.json", "report.md")]
    jsonl(out / "BT/judge/stream_math500.jsonl", [verdict(0, "stream", True)] * 200)
    with pytest.raises(ValueError, match="verdict"):
        lat.latency_accuracy(out, Tokenizer())
    jsonl(out / "chat16k/base.jsonl", [sample(i, n=251) for i in range(200)])
    with pytest.raises(ValueError, match="stale"):
        lat.read_cuts(out, chat.math500_specs(out / lat.SPEC))


def test_launcher_isolated_resume(tmp_path):
    storage = tmp_path / "storage"
    (storage / "base").mkdir(parents=True)
    out = storage / "runs/retention/r1"
    jsonl(out / lat.SPEC, [spec(0)])
    original = out / "base/chat/base.jsonl"
    jsonl(original, [sample(0)])
    saved = original.read_bytes()
    arrow = tmp_path / "cache/huggingface/datasets/HuggingFaceH4___math-500/default/v/h/math-500-test.arrow"
    arrow.parent.mkdir(parents=True)
    arrow.write_text("data")
    stubs = storage / "venvs/vllm/bin"
    stubs.mkdir(parents=True)
    (stubs / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
    (stubs / "python").write_text("""#!/bin/bash
set -euo pipefail
if [[ "$1" == -c ]]; then exec "$TEST_PYTHON" "$@"; fi
out="$RTSTREAM_ROOT/runs/retention/r1/chat16k"
echo "$*"
case "$3" in
    run)
        [[ "$6" == "$out" && "$7" == think16k && "$9" == math500 && "${10}" == --math500-specs ]]
        seq 200 > "$out/base.jsonl" ;;
    judge-chat16k)
        [[ "$4" == base ]]
        seq 600 > "$out/judge_math500.jsonl"
        echo '{}' > "$out/judge_math500.json" ;;
    latency-accuracy) [[ -z "$CUDA_VISIBLE_DEVICES" ]] ;;
    *) exit 2 ;;
esac
""")
    for path in stubs.iterdir():
        path.chmod(0o700)
    env = dict(os.environ, PATH=f"{stubs}:{os.environ['PATH']}", RTSTREAM_ROOT=str(storage), GPUS="999",
               CUDA_VISIBLE_DEVICES="999", VLLM_PYTHON=str(stubs / "python"), TEST_PYTHON=sys.executable,
               RTSTREAM_BASE_MODEL=str(storage / "base"), RTSTREAM_DATASETS_CACHE=str(arrow.parents[4]))
    for phase in ("chat16k", "judge-chat16k"):
        cmd = ["bash", "scripts/retention_r1.sh", phase]
        assert subprocess.run(cmd + ["S"], env=env).returncode == 2
        assert subprocess.check_output(cmd + ["base"], env=env)
        assert not subprocess.check_output(cmd + ["base"], env=env)
    subprocess.run(["bash", "scripts/retention_r1.sh", "latency-accuracy"], env=env, check=True)
    assert not (out / "chat").exists() and original.read_bytes() == saved
