"""CPU coverage of the build-3 R1 launcher and checkpoint compatibility."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from analysis.exp02 import retention_r1 as r1, retention_r1_b3 as b3

LAUNCH = ["bash", "scripts/retention_r1.sh"]
KEY = "B3_final"
CHECKPOINT = "runs/timing/build3/train/B3/candidate/final"
OVERRIDES = ("RT_DECISION_HEAD", "RT_NATIVE_RESTRICTED", "RT_DECISION_POINTS_ONLY",
             "RT_R_BIAS", "RT_DECISION_QUERY", "RT_HEAD_TURN_ONLY")


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_release_table_from_saved_scores(tmp_path):
    storage = tmp_path / "storage"
    root = storage / "runs/retention/r1"
    output = tmp_path / "release table"
    worker = storage / "venvs/vllm/bin/python"
    write(worker, '#!/bin/bash\nset -eu\n[[ -z "$CUDA_VISIBLE_DEVICES" ]]\nexec "$R1_TEST_PYTHON" "$@"\n')
    worker.chmod(0o700)

    def save(path, data, done):
        write(done, "completed\n")
        write(path, json.dumps(data))

    prop = r1.proportion
    for model in b3.RELEASE_MODELS:
        run = root / model
        if model != "N1d160":
            chat = run / "chat"
            save(chat / f"{model}.score.json", dict(
                chat_mode_artefacts=dict(
                    ifeval=dict(prompt_level_strict_acc=prop(3, 5), empty=prop(1, 5),
                                empty_classes=dict(think_unclosed=1)),
                    math500=dict(acc=prop(2, 5), empty=prop(2, 5), acc_artefact_free=prop(2, 3),
                                 empty_classes=dict(think_unclosed=1))),
                truncated_pct=dict(math500=60, ifeval=40)), chat / "score.DONE")
        if model != "base":
            stream = run / "stream"
            save(stream / "ifeval/score.json", dict(strict=prop(2, 5), empty=prop(1, 5), premature=prop(3, 5)),
                 stream / "ifeval/DONE")
            save(stream / "math500/score.json",
                 dict(acc=prop(1, 5), pre_end=prop(1, 5), within_1s=prop(2, 4), within_1s_all=prop(2, 5)),
                 stream / "math500/DONE")
        for mode, judged in (("chat", model in b3.RELEASE_CHAT_JUDGED), ("stream", model != "base")):
            if judged:
                path = run / f"judge/{mode}_math500.json"
                save(path, dict(acc=prop(4, 5), parse_failures=0, no_answer=1, acc_artefact_free=prop(4, 4)),
                     path.with_suffix(".DONE"))

    write(root / KEY / "model_receipt.json",
          json.dumps(dict(effective_rope_theta=1_000_000, snapshot_commit="a" * 40, model_sha256="b" * 64)))
    launch = storage / "runs/timing/build3/train_launch"
    write(launch / "r1b3.log", "2026-12-16T02:00:00Z start GPU chain\n2026-12-16T02:30:00Z GPU chain rc=0\n")
    write(launch / "run_r1b3.sh", "timeout -k 60s 4680s bash -c '\n"
          'bash scripts/gpujob3.sh r1b3_${ph} 3 bash scripts/retention_r1.sh $ph B3_final\n')
    # A legacy table would demand a classification for this dump.
    write(root / "BT/stream/ifeval/dump/tsample_c0_r1.0_seed0.jsonl.gz", "unused")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RT_", "R1_"))}
    env.update(RTSTREAM_ROOT=str(storage), R1_OUTPUT_ROOT=str(output), CUDA_VISIBLE_DEVICES="999",
               VLLM_PYTHON=sys.executable)
    subprocess.run(LAUNCH + ["table", KEY], env=env, check=True, capture_output=True, text=True)
    report = output / "r1_b3final.md"
    original = report.read_text()
    assert "02:00:00-02:30:00 UTC on GPU 3 = 0.50 GPU-h" in original
    assert "| base | 60.0 | 40.0 | 80.0 | — | — | — | — | — | — |" in original
    assert "| BT | 60.0 | 40.0 | — | 40.0 | 20.0 | 60.0 | 80.0 | 50.0 | 20.0 |" in original
    assert "| N1d160 | — | — | — | 40.0 | 20.0 | 60.0 | 80.0 | 50.0 | 20.0 |" in original
    assert "| B3_final | 60.0 | 40.0 | 80.0 | 40.0 | 20.0 | 60.0 | 80.0 | 50.0 | 20.0 |" in original
    assert "Truncated: MATH500 60.0%, IFEval 40.0%." in original
    assert not (storage / CHECKPOINT).exists()
    assert not (root / "scratch").exists()

    (root / KEY / "judge/stream_math500.DONE").unlink()
    failed = subprocess.run(LAUNCH + ["table", KEY], env=env, capture_output=True, text=True)
    assert failed.returncode and "B3_final: missing saved stream math500 acc" in failed.stderr
    assert report.read_text() == original


@pytest.fixture
def checkpoint(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    path = tmp_path / "storage" / CHECKPOINT
    for name in (b3.WEIGHTS, "chat_template.jinja"):
        write(path / name, "fixture\n")
    write(path / "config.json", json.dumps(dict(model_type="qwen3", rope_theta=None,
                rope_parameters=dict(rope_type="default", rope_theta=1_000_000))))
    write(path / "tokenizer_config.json", json.dumps(dict(tokenizer_class="PreTrainedTokenizerFast",
                extra_special_tokens=["<|rt_r|>"])))
    Tokenizer(WordLevel({"[UNK]": 0, "<|rt_r|>": 1}, unk_token="[UNK]")).save(str(path / "tokenizer.json"))
    return path


def test_5_19_compatibility(checkpoint, tmp_path, monkeypatch):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from rtstream.checkpoint import load_hf

    original = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    view = tmp_path / "compat"
    with monkeypatch.context() as legacy:
        legacy.setattr(transformers, "__version__", "4.57.1")
        b3.prepare(checkpoint, view)
    assert (view / b3.WEIGHTS).is_symlink()
    assert json.loads((view / "config.json").read_text())["rope_theta"] == 1_000_000
    assert json.loads((view / "tokenizer_config.json").read_text())["additional_special_tokens"] == ["<|rt_r|>"]
    load_hf(AutoConfig, view, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(view, local_files_only=True)
    assert tok.convert_tokens_to_ids("<|rt_r|>") == 1
    assert tok.decode([1], skip_special_tokens=True) == ""
    assert original == {p.name: p.read_bytes() for p in checkpoint.iterdir()}


@pytest.mark.parametrize("theta", [10_000, None])
def test_effective_rope_guard(checkpoint, tmp_path, theta):
    pytest.importorskip("vllm")
    source = checkpoint / "config.json"
    config = json.loads(source.read_text())
    config.update(rope_theta=theta, rope_parameters=None)
    source.write_text(json.dumps(config))
    view = tmp_path / "compat"
    b3.prepare(checkpoint, view)
    with pytest.raises(ValueError, match="rope_theta"):
        b3.effective_rope(view)


@pytest.fixture
def launcher(checkpoint, tmp_path):
    pytest.importorskip("vllm")
    storage = tmp_path / "storage"
    cache = tmp_path / "cache/huggingface"
    scratch = tmp_path / "dry scratch"
    scratch.mkdir()
    for suite in r1.SUITES:
        write(storage / f"runs/retention/r1/specs/specs_r1_{suite}.jsonl", "{}\n")
    write(storage / "runs/rt_base_markers/tokenizer.json", "{}\n")
    write(cache / "datasets/HuggingFaceH4___math-500/default/0/hash/math-500-test.arrow",
          "fixture\n")
    write(cache / "hub/datasets--google--IFEval/snapshots/"
          "966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl", "{}\n")
    judge = cache / ("hub/models--Qwen--Qwen3-8B/snapshots/"
                        "b968826d9c46dd6066d109eabc6255188de91218")
    write(judge / "config.json", json.dumps(dict(model_type="qwen3", rope_theta=1_000_000)))
    for name in ("model.safetensors.index.json", "tokenizer.json"):
        write(judge / name, "{}\n")
    worker = storage / "venvs/vllm/bin/python"
    write(worker, r"""#!/bin/bash
set -euo pipefail
if [[ "$2" == analysis.exp02.retention_r1_b3 ]]; then
    [[ -z "$CUDA_VISIBLE_DEVICES" ]]
    exec "$R1_TEST_PYTHON" "$@"
fi
[[ "${R1_DRY_RUN:-0}" == 0 ]]
printf '%s\n' "$*"
case "$2" in
    analysis.exp02.p3_retention)
        [[ "$3" == run && -L "$4/model.safetensors" ]]
        printf '{}\n%.0s' {1..1041} > "$6/$5.jsonl"
        ;;
    rtstream.eval.threshold_eval)
        [[ ! -v RT_DECISION_HEAD && ! -v RT_DECISION_QUERY && ! -v RT_NATIVE_RESTRICTED ]]
        [[ "$RT_STEP_TOPK" == 20 && "$RT_CONTENT_T" == 0 && -L "$4/model.safetensors" ]]
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --out) echo '{}' > "$2" ;;
                --dump) echo fixture > "$2/tsample_c0_r1.0_seed0.jsonl.gz" ;;
            esac
            shift
        done
        ;;
    *) exit 99 ;;
esac
""")
    fake_nvidia = worker.parent / "nvidia-smi"
    write(fake_nvidia, '#!/bin/bash\n[[ "${R1_DRY_RUN:-0}" == 0 && "$2" == 999 ]]\n')
    for stub in (worker, fake_nvidia):
        stub.chmod(0o700)
    trainer = storage / "venvs/streaming-model/bin/python"
    trainer.parent.mkdir(parents=True)
    trainer.symlink_to(worker)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("RT_", "R1_"))}
    env.update(RTSTREAM_ROOT=str(storage), TMPDIR=str(scratch), R1_TEST_PYTHON=sys.executable,
               RTSTREAM_HUB_CACHE=str(cache / "hub"), RTSTREAM_DATASETS_CACHE=str(cache / "datasets"),
               VLLM_PYTHON=str(worker), TRAIN_PYTHON=str(trainer),
               CUDA_VISIBLE_DEVICES="", PATH=f"{worker.parent}:{env['PATH']}")
    return env, storage / "runs/retention/r1" / KEY


@pytest.mark.parametrize("phase,modules", [
    ("chat", ["analysis.exp02.p3_retention"]),
    ("stream", ["rtstream.eval.threshold_eval"] * 2),
    ("judge", ["analysis.exp02.retention_r1"]),
    ("chat-score", ["analysis.exp02.p3_retention"] * 2),
    ("stream-score", ["analysis.exp02.retention_r1"] * 2),
    ("judge-chat", ["analysis.exp02.retention_r1"]),
])
def test_dry_runs(launcher, checkpoint, phase, modules):
    env, run = launcher
    lines = subprocess.check_output(LAUNCH + [phase, KEY], env=dict(env, R1_DRY_RUN="1"), text=True).splitlines()
    assert lines[0] == f"phase={phase} model={checkpoint} output={run} decode=legacy"
    data, = [json.loads(line) for line in lines if line.startswith("{")]
    assert data["effective_rope_theta"] == 1_000_000
    assert data["model_sha256"] == hashlib.sha256((checkpoint / b3.WEIGHTS).read_bytes()).hexdigest()
    commands = [shlex.split(line) for line in lines if line.startswith("command ")]
    assert [cmd[4] for cmd in commands] == modules
    assert all(cmd[1] == ("(CPU)" if phase.endswith("-score") else "(GPU)") for cmd in commands)
    if phase == "stream":
        for cmd, suite in zip(commands, r1.SUITES, strict=True):
            assert cmd[cmd.index("--rule"):cmd.index("--gpu_mem")] == [
                "--rule", "tsample", "--rule_seed", "0", "--seed", "0", "--taus", "1.0"]
            assert cmd[-1] == str(run / f"stream/{suite}/dump")
    if phase == "chat":
        assert commands[0][-2:] == ["--sets", "ifeval,math500"]
    if phase.startswith("judge"):
        assert commands[0][-2:] == [phase, KEY]
        assert any(line.startswith("judge_model=") and line.endswith("effective_rope_theta=1000000")
                   for line in lines)
    assert not run.exists()
    assert not list(Path(env["TMPDIR"]).iterdir())


def test_real_launcher_with_stub_workloads(launcher, checkpoint):
    env, run = launcher
    env.update(CUDA_VISIBLE_DEVICES="999", GPUS="999")
    chat = subprocess.check_output(LAUNCH + ["chat", KEY], env=env, text=True)
    assert " think --sets ifeval,math500" in chat and (run / "chat/run.DONE").is_file()
    receipt = run / "model_receipt.json"
    original = receipt.read_bytes()
    stream = subprocess.check_output(LAUNCH + ["stream", KEY], env=env, text=True)
    assert stream.count("--rule tsample --rule_seed 0 --seed 0 --taus 1.0") == 2
    assert all((run / f"stream/{suite}/DONE").is_file() for suite in r1.SUITES)
    assert receipt.read_bytes() == original
    assert json.loads(original) == dict(model=str(checkpoint),
            model_sha256=hashlib.sha256((checkpoint / b3.WEIGHTS).read_bytes()).hexdigest(),
            effective_rope_theta=1_000_000, snapshot_commit=b3.snapshot_commit())
    (checkpoint / b3.WEIGHTS).write_bytes(b"changed")
    refused = subprocess.run(LAUNCH + ["stream", KEY], env=env, capture_output=True, text=True)
    assert refused.returncode == 2 and "mismatched B3 checkpoint receipt" in refused.stderr
    assert receipt.read_bytes() == original


def test_dry_run_refuses_wrong_effective_rope(launcher, checkpoint):
    env, run = launcher
    write(checkpoint / "config.json", json.dumps(dict(model_type="qwen3", rope_theta=10_000)))
    result = subprocess.run(LAUNCH + ["stream", KEY], env=dict(env, R1_DRY_RUN="1"),
                            capture_output=True, text=True)
    assert result.returncode == 2 and "effective rope_theta" in result.stderr
    assert "command (GPU)" not in result.stdout and not run.exists()


@pytest.mark.parametrize("phase,mode", [("judge", "stream"), ("judge-chat", "chat")])
def test_judge_cli_accepts_b3(tmp_path, monkeypatch, phase, mode):
    monkeypatch.setattr(sys, "argv", ["r1", phase, KEY])
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    for key in ("RT_EXACT_R", "RT_CONTENT_DRAW"):
        monkeypatch.delenv(key, raising=False)
    calls = []
    monkeypatch.setattr(r1, "judge_math", lambda *args: calls.append(args))
    r1.main()
    assert calls == [(tmp_path, tmp_path / "runs/retention/r1" / KEY, mode)]


@pytest.mark.parametrize("name,value", [(key, "") for key in OVERRIDES]
                         + [("RT_EXACT_R", "1"), ("RT_CONTENT_DRAW", "full")])
def test_stream_refuses_overrides(tmp_path, name, value):
    env = dict(PATH=os.environ["PATH"], RTSTREAM_ROOT=str(tmp_path), R1_DRY_RUN="1")
    env[name] = value
    result = subprocess.run(LAUNCH + ["stream", KEY], env=env, capture_output=True, text=True)
    assert result.returncode == 2 and name in result.stderr
    assert not list(tmp_path.iterdir())


def test_dry_run_checks_environment_and_arguments(tmp_path):
    env = dict(PATH=os.environ["PATH"], RTSTREAM_ROOT=str(tmp_path), TMPDIR=str(tmp_path), R1_DRY_RUN="1")
    for args in (["bad-phase", KEY], ["stream"], ["stream", KEY, "extra"], ["stream", "N1c"]):
        assert subprocess.run(LAUNCH + args, env=env, capture_output=True).returncode == 2
    result = subprocess.run(LAUNCH + ["stream", KEY], env=env, capture_output=True, text=True)
    assert result.returncode == 2 and "Missing R1 Python environment" in result.stderr
    assert not list(tmp_path.iterdir())
