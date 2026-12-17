"""Exercise the positive sampler against small evaluation dumps."""

import gzip
import json
import sys

from analysis.exp02 import stub_sample
from rtstream.stub_check import read_rows


def dump(storage, directory, seed, task, texts):
    path = storage / stub_sample.DUMP_ROOT / directory / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xt") as stream:
        for index, text in texts.items():
            spec = dict(id=f"{task}/{index}/speech_mid", kind="speech", task=task)
            row = dict(spec=spec, fragment=text)
            stream.write(json.dumps(row) + "\n")


def fragment(record, _):
    spec = record["spec"]
    return [dict(id=spec["id"], task=spec["task"], fragment=record["fragment"], heard="", later="")]


def invoke(monkeypatch, storage, *args):
    out = storage / "output"
    monkeypatch.setenv("RTSTREAM_ROOT", str(storage))
    monkeypatch.setattr(stub_sample, "OUT_DIR", out)
    monkeypatch.setattr(stub_sample, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(stub_sample, "fragments", fragment)
    monkeypatch.setattr(sys, "argv", ["stub_sample", *args])
    stub_sample.main()
    items = list(read_rows(out / "judge_items.jsonl"))
    key = list(read_rows(out / "judge_key.jsonl"))
    stats = json.loads((out / "fragments_all_stats.json").read_text())
    return items, key, stats


def test_positives_only_and_repeatable_exclusions(monkeypatch, tmp_path):
    directory = "eval_p2v2/4b/c0_r1.0/sweep"
    dump(tmp_path, directory, 0, "gsm8k", {0: "12 apples", 1: "13 apples", 2: "Let me think."})
    dump(tmp_path, directory, 1, "gsm8k", {0: "12 apples", 1: "14 apples", 3: "12 apples"})
    first = tmp_path / "first.jsonl"
    first.write_text(json.dumps(dict(id="4b/sweep/seed0/gsm8k/0/speech_mid/early1",
                                     fragment="12 apples")) + "\n")
    second = tmp_path / "second.jsonl"
    second.write_text(json.dumps(dict(id="4b/sweep/seed0/gsm8k/1/speech_mid/early1")) + "\n")

    items, key, stats = invoke(monkeypatch, tmp_path, "--positives-only", "80",
                               "--exclude", str(first), "--exclude", str(second))

    expected = {"4b/sweep/seed1/gsm8k/1/speech_mid/early1", "4b/sweep/seed1/gsm8k/3/speech_mid/early1"}
    assert {row["id"] for row in items} == expected
    assert [row["id"] for row in items] == [row["id"] for row in key]
    assert all(row["verdict"] == "content" for row in key)
    assert all(set(row) == {*stub_sample.BLIND_FIELDS, "double_read"} for row in items)
    assert (stats["requested"], stats["available"], stats["sampled"], stats["seed"]) == (80, 2, 2, 2)


def test_all_sources_stratum_proportions(monkeypatch, tmp_path):
    dump(tmp_path, "eval_p2v2/4b/c0_r1.0/sweep", 0, "gsm8k", dict.fromkeys(range(5), "12 apples"))
    dump(tmp_path, "eval_p2v2_baseline/4b/c0_r1.0/specs_null_heldout", 0, "null",
         dict.fromkeys(range(3), "12 apples"))
    dump(tmp_path, "ood_probes/eval/current_4b/specs_null_p3w10", 0, "null",
         dict.fromkeys(range(2), "12 apples"))

    items, key, stats = invoke(monkeypatch, tmp_path, "--sources", "all", "--positives-only", "6")

    assert stats["by_stratum"] == [
        dict(group="baseline", task="null", available=3, sampled=2),
        dict(group="gate", task="gsm8k", available=5, sampled=3),
        dict(group="ood_p3", task="null", available=2, sampled=1),
    ]
    assert {source["directory"]: source["available"] for source in stats["by_source_task"]} == {
        "eval_p2v2/4b/c0_r1.0/sweep": {"gsm8k": 5},
        "eval_p2v2_baseline/4b/c0_r1.0/specs_null_heldout": {"null": 3},
        "ood_probes/eval/current_4b/specs_null_p3w10": {"null": 2},
    }
    assert len({row["id"] for row in items}) == len(key) == 6
    assert sum(row["double_read"] for row in items) == 1
