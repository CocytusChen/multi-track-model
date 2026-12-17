"""CPU checks for monitor_0's original null requests and full-episode comparison."""
import json
import os
from pathlib import Path
import sys

import pytest

from rtstream import rl_native as rl, rl_native_null_repro as repro, rl_native_null_seeds as null
from rtstream import rl_native_paired as paired
from tests.rl_native_helpers import Tokens


def episode(hit=False):
    terms = {k: {"value": 0.} for k in (*rl.monitor.EARLY, "no_reply")}
    terms["null_violation"]["value"] = -.5 if hit else 0.
    return dict(spec=dict(id="null/test", task="null", events=[dict(anchor="reply_end", label="backchannel")]),
                horizon_hit=False, terms=dict(timing=dict(terms=terms, null_eligible=True, too_late=False)),
                ids=[1, 2, 3, 4, 5], roles=["env", "model", "env", "model", "model"],
                clock_at=[0, 20, 50, 449, 450], arrivals=[[40, 1, 0], [50, 1, 1]], episode_end=500)


def test_identical_and_prefix():
    a = episode()
    same = repro.compare_episode(a, episode())
    assert same["identical"] and same["first_divergence"] is None
    assert same["streams_identical"] == {"env": True, "model": True}
    shorter = dict(a, **{key: a[key][:-1] for key in ("ids", "roles", "clock_at")})
    for left, right in ((a, shorter), (shorter, a)):
        diff = repro.compare_episode(left, right)["first_divergence"]
        assert diff["index"] == 4 and diff["clock"] == 450 and diff["position"] == "after"
    b = episode()
    b["roles"][0] = "model"
    assert not repro.compare_episode(a, b)["identical"]
    b = episode()
    b["clock_at"][1] += 1
    comparison = repro.compare_episode(a, b)
    assert comparison["identical"] and not comparison["clocks_identical"]


@pytest.mark.parametrize("index,position", [(1, "before"), (2, "during"), (3, "during"), (4, "after")])
def test_divergence(index, position):
    a, b = episode(), episode(True)
    b["ids"][index:] = [9] * (len(b["ids"]) - index)
    item = repro.compare_episode(a, b)
    assert not item["identical"] and not item["streams_identical"][a["roles"][index]]
    diff = item["first_divergence"]
    assert diff["index"] == index and diff["clock"] == a["clock_at"][index]
    assert diff["seconds"] == diff["clock"] / 50 and diff["position"] == position
    summary = repro.summarize([item, dict(repro.compare_episode(a, a), id="null/other")])
    assert summary == dict(n=2, identical=1, first_divergence_indices={index: 1},
                           first_divergence_positions={position: 1}, archived_violations=0, reproduced_violations=1,
                           discordant_pairs=[dict(id="null/test", archived_violation=False, reproduced_violation=True)])
    b["arrivals"] = []
    assert repro.compare_episode(a, b)["first_divergence"]["reproduced_position"] == "undelivered"


@pytest.fixture
def archive():
    storage = Path(os.environ.get("RTSTREAM_ROOT", "."))
    runs = storage / "runs/timing/rl_n1d160"
    root = runs / "main_ab28365/main"
    if not (root / "worker_0/res_20.json").exists():
        pytest.skip("Needs main worker IPC")
    return storage, root, runs / "train_code4/lock"


def test_whole_request_and_keys(archive):
    storage, root, lock = archive
    paired.identity(storage / "code/ab28365")
    args, panel, baseline = paired.inputs(root, lock, paired.LOCK)
    selected = null.select_specs(panel, "after_reply")
    batches = repro.prepare(root, args, Tokens(), panel, selected, baseline)
    assert [b.serial for b in batches] == list(range(15, 21))
    assert [len(b.targets) for b in batches] == [1, 29, 3, 18, 33, 2]
    assert [len(b.request["specs"]) for b in batches] == [128] * 5 + [7]
    index = {s["id"]: i for i, s in enumerate(s for s in panel if "B" not in s["streams"])}
    for batch in batches:
        expected = json.loads((root / f"worker_0/req_{batch.serial}.json").read_bytes())
        assert dict(batch.request, retain_request=True) == expected
        rows = json.loads((root / f"worker_0/res_{batch.serial}.json").read_bytes())["results"]
        for item in repro.compare_batch(batch, rows):
            i = index[item["id"]]
            key = f"{100160 + 128 * (i // 128)}/{i % 128}"
            assert item["split_key"] == key == f"{expected['seed']}/{item['slot']}"
            assert item["content_key"] == key == f"{expected['content_seed']}/{item['slot']}"
    # A non-target in the last request must fail the same preflight as a target.
    non_b = [s for s in panel if "B" not in s["streams"]]
    next(s for s in non_b[-7:] if s not in selected)["text"] = "changed"
    with pytest.raises(ValueError, match="req_20"):
        repro.prepare(root, args, Tokens(), panel, selected, baseline)


@pytest.mark.parametrize("mode", ["complete", "subset", "stop", "missing"])
def test_cpu_replay(archive, tmp_path, monkeypatch, mode):
    storage, root, _ = archive
    out = tmp_path / "replay"
    sent, closed = [], []
    expected = [16, 19] if mode == "subset" else list(range(15, 21))

    class Replay:
        startup_s = 0.

        def __init__(self, args):
            assert (out / "setup.json").exists() and args.out == out
            assert args.init == storage / "runs/timing/b38/N1d160/final"
            (out / "worker_0").mkdir()
            (out / "worker_0/READY").write_text((root / "worker_0/READY").read_text())
            (out / "worker.log").write_text((root / "worker.log").read_text())

        def draw(self, request):
            serial = expected[len(sent)]
            sent.append(serial)
            assert dict(request, retain_request=True) == json.loads((root / f"worker_0/req_{serial}.json").read_bytes())
            return json.loads((root / f"worker_0/res_{serial}.json").read_bytes())["results"]

        def close(self):
            closed.append(True)

    monkeypatch.setattr(rl, "Engine", Replay)
    monkeypatch.setattr(rl.p4_grpo, "load_tokenizer", lambda path: Tokens())
    monkeypatch.setenv("RT_EXACT_R", "1")
    monkeypatch.setenv("RT_CONTENT_DRAW", "full")
    monkeypatch.setenv("RL_SPLIT_FROM", "raw")
    for k in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_ENABLE_V1_MULTIPROCESSING", "RT_STEP_TOPK"):
        monkeypatch.setenv(k, "overridden")
    monkeypatch.setattr(sys, "argv", ["test", "--out", str(out), "--keys", "monitor0_exact", "--cap_gpu_h", ".08"])
    if mode == "subset":
        sys.argv.extend(["--requests", "19", "16", "19"])
    if mode in ("stop", "missing"):
        # The integration case already verifies the full checkpoint digest.
        monkeypatch.setattr(repro, "setup", lambda *args: dict(archived=repro.engine_settings(root)))
    if mode == "stop":
        project = repro.project
        monkeypatch.setattr(repro, "project", lambda batches, k, *a: project(batches, k, 95., batches[0].archived_s))
        assert null.main() == rl.TIMEOUT and sent == [15] and closed == [True]
        projection = json.loads((out / "projection.json").read_text())
        assert projection["projected_s"] == pytest.approx(95 + projection["archived_remaining_s"])
        assert (out / "STOP").is_file() and not (out / "repro.json").exists()
    elif mode == "missing":
        write = rl.write
        monkeypatch.setattr(rl, "write", lambda p, x: write(p, x) if p.name != "repro.json" else None)
        with pytest.raises(RuntimeError, match="Missing repro.json"):
            null.main()
    else:
        assert null.main() == 0 and sent == expected and closed == [True]
        result = json.loads((out / "repro.json").read_text())
        assert result["requests"] == expected
        assert f"cold at request {expected[0]}" in result["engine_history"]
        assert f"processed requests 0 through {expected[0] - 1}" in result["engine_history"]
        n, violations = (62, 5) if mode == "subset" else (86, 6)
        assert result["identical"] == result["n"] == n
        assert result["archived_violations"] == result["reproduced_violations"] == violations
        assert result["discordant_pairs"] == []
        setup = result["engine"]
        assert setup["weights"]["sha256"] == repro.WEIGHTS_SHA256
        assert setup["archived"]["vllm_version"] == "0.32.0"
        assert setup["archived"]["enforce_eager"] is False and setup["archived"]["max_model_len"] == 16384
        assert None not in setup["archived"].values() and setup["differences"] == []
        assert setup["worker_overrides"]["RT_STEP_TOPK"] == "20"
        assert setup["environment"]["archived_launcher"]["RT_MODEL"] is None
        assert setup["environment"]["archived_launcher"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        items = list(paired.data.rows(out / "episodes.jsonl"))
        targets = [(serial, s["id"]) for serial in expected
                   for s in json.loads((root / f"worker_0/req_{serial}.json").read_bytes())["specs"]
                   if s["task"] == "null" and s["event_pos"] == "after_reply"]
        assert [(x["archive_request"], x["id"]) for x in items] == targets
        assert result["target_ids"] == [key for _, key in targets]
        if mode == "complete":
            assert sum(not x["archived_windows"] for x in items) == 3


@pytest.mark.parametrize("flag,value", [("--placement", "all"), ("--content_keys", "fresh"),
                                        ("--cap_gpu_h", ".081"), ("--max_wall_s", "289"),
                                        ("--requests", "14"), ("--requests", "21")])
def test_exact_limits(monkeypatch, flag, value):
    monkeypatch.setattr(sys, "argv", ["test", "--out", "never", "--keys", "monitor0_exact", flag, value])
    with pytest.raises(SystemExit) as exc:
        null.main()
    assert exc.value.code == 2
