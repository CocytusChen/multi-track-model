"""CPU coverage of the released checkpoint replay entry points."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rtstream import demo_replay as demo
from rtstream.format import BASE_VOCAB, Ids, MARKERS
from rtstream.p2_build import DEFAULT_HORIZON_S, PROMPT, R


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "rtstream/demo_scripts"
EXAMPLES = ("spoken_math", "wait_checkin", "interjection")


class TinyTokenizer:
    def __init__(self):
        self.vocab = {**{m: BASE_VOCAB + i for i, m in enumerate(MARKERS)}, "ab": 1, " cd": 2, "?": 3,
                      " mm": 4, PROMPT: 5}
        self.backend_tokenizer = SimpleNamespace(
            normalizer=None,
            pre_tokenizer=SimpleNamespace(pre_tokenize_str=lambda text: [
                (m[0], m.span()) for m in re.finditer(r" ?[a-z]+|.", text)
            ]),
            model=SimpleNamespace(tokenize=lambda chunk: [SimpleNamespace(id=self.vocab[chunk])]),
        )

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.vocab[text]]

    def decode(self, ids):
        inverse = {v: k for k, v in self.vocab.items()}
        return "".join(inverse[i] for i in ids)

    def convert_tokens_to_ids(self, tokens):
        return self.vocab[tokens] if isinstance(tokens, str) else [self.vocab[t] for t in tokens]

    def get_added_vocab(self):
        return self.vocab


@pytest.mark.parametrize(("data", "error"), [
    ([], "at least one"),
    ([{"t": True, "text": "a"}], "finite nonnegative"),
    ([{"t": float("nan"), "text": "a"}], "finite nonnegative"),
    ([{"t": -1, "text": "a"}], "finite nonnegative"),
    ([{"t": 2, "text": "a"}, {"t": 1, "text": "b"}], "nondecreasing"),
    ([{"t": 0, "text": ""}], "nonempty string"),
    ([{"t": 0, "text": "a"}, {"anchor": "reply_start"}], "requires kind"),
])
def test_invalid_scripts(data, error):
    with pytest.raises(ValueError, match=error):
        demo.parse_script(data)


def test_plan_and_reply_relative_delivery(monkeypatch):
    tok = TinyTokenizer()
    ids = Ids.of(tok)
    data = [
        {"t": 0, "text": "a"}, {"t": 0.02001, "text": "b"}, {"t": 0.2, "text": " cd"},
        {"t": 0.2, "text": "?"},
        {"kind": "backchannel", "anchor": "reply_start", "offset_s": 0.22,
         "units": [{"t": 0.02001, "text": " mm"}]},
    ]
    plan = demo.build_plan(data, tok, ids)
    assert plan.prompt == tok.encode(PROMPT, add_special_tokens=False)
    assert plan.t_max == int((data[3]["t"] + DEFAULT_HORIZON_S) * R)
    assert plan.arrivals == [(0, [], False, 0), (2, [1], False, 2), (10, [2], False, 10), (10, [3], True, 10)]
    monkeypatch.setenv("RT_NOW_THINK", "1")
    m = plan.machine(ids)
    m.pending_env()
    m.on_model(ids.t)
    m.tl.advance(1)
    assert m.pending_env() == [ids.in_d[0], 1]
    m.tl.advance(8)
    assert m.pending_env() == [ids.in_d[0], 2, 3]
    m.on_model(ids.r)
    m.on_model(1)
    m.tl.advance(11)
    assert m.fired == [(0, 21, 10)]
    assert m.pending_env() == [ids.in_d[1], 4]
    m.on_model(ids.sleep_k[1])
    assert m.pending_env() == [ids.wake_k[1]]
    m.on_model(ids.t)
    m.on_model(ids.end)
    assert m.pending_env() == [ids.now_s[1]]
    assert list(demo.timeline_rows(m, tok)) == [
        (0.0, "think", "[t]"), (0.04, "user", "ab"), (0.2, "user", " cd?"),
        (0.2, "reply", "[r]"), (0.22, "reply", "ab"), (0.46, "user", " mm"),
        (0.46, "sleep", "[sleep 1]"), (0.68, "wake", "<wake 1>"),
        (0.68, "think", "[t]"), (0.7, "think", "[/]"), (0.72, "now", "<now 1>"),
    ]


@pytest.mark.parametrize("part", ["wait_c", "checkin"])
def test_decode_matches_candidate_gate(tmp_path, monkeypatch, part):
    gate = ROOT / "scripts/build3_candidate_read.sh"
    ckpt = tmp_path / "final"
    command = ["bash", str(gate), "--print-env", part, str(ckpt), str(tmp_path / "out"), "0"]
    printed = subprocess.check_output(command, cwd=ROOT, text=True)
    gate_env = dict(line.split("=", 1) for line in printed.splitlines() if "=" in line)
    assert demo.DECODE_ENV == {key: gate_env[key] for key in demo.DECODE_ENV}

    tok = TinyTokenizer()
    ids = Ids.of(tok)
    plan = demo.build_plan([{"t": 0, "text": "ab"}], tok, ids)
    for key in tuple(os.environ):
        if key.startswith("RT_"):
            monkeypatch.delenv(key)
    with monkeypatch.context() as reference:
        for key in gate_env.keys() - os.environ.keys():
            if key.startswith("RT_"):
                reference.setenv(key, gate_env[key])
        gate_mode = demo.requested_mode()
    for key, value in demo.DECODE_ENV.items():
        monkeypatch.setenv(key, value)
    settings = demo.settings_for("final", 0, ids, None, plan)
    part_body = gate.read_text().split(f"part_{part}() {{", 1)[1].split("\n}", 1)[0]
    decode = next(line for line in part_body.replace("\\\n", " ").splitlines()
                  if line.lstrip().startswith("decode --model "))
    flags = shlex.split(decode)
    assert settings["rule"] == flags[flags.index("--rule") + 1]
    assert settings["reply_temperature"] == float(flags[flags.index("--taus") + 1])
    assert settings["engine"]["gpu_memory_utilization"] == float(flags[flags.index("--gpu_mem") + 1])
    assert settings["decode_mode"] == gate_mode
    assert settings["content_temperature"] == float(gate_env["RT_CONTENT_T"])
    assert settings["engine"]["max_logprobs"] == int(gate_env["RT_STEP_TOPK"])
    assert settings["now_think"] == (gate_env["RT_NOW_THINK"] == "1")


@pytest.mark.parametrize("example", EXAMPLES)
def test_final_checkpoint_dry_run(tmp_path, example):
    model_dir = os.environ.get("RTSTREAM_DEMO_MODEL")
    if not model_dir:
        root = os.environ.get("RTSTREAM_ROOT")
        if not root:
            pytest.skip("RTSTREAM_ROOT is unset")
        model_dir = Path(root) / "runs/timing/build3/train/B3/candidate/final"
    model = Path(model_dir).resolve()
    if not all((model / name).is_file() for name in ("config.json", "tokenizer.json", "tokenizer_config.json")):
        pytest.skip("B3 final config and tokenizer are unavailable")
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "class BlockVllm:\n"
        "    def find_spec(self, name, *args):\n"
        "        if name == 'vllm':\n"
        "            raise AssertionError('dry run imported vLLM')\n"
        "sys.meta_path.insert(0, BlockVllm())\n"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", VLLM_PYTHON=sys.executable, PYTHONPATH=os.pathsep.join(
        (str(tmp_path), str(ROOT))), PYTHONDONTWRITEBYTECODE="1", RT_CONTENT_T="2", RT_EXACT_R="0",
        RT_DECISION_HEAD="bogus", RT_CONTENT_DRAW="full")
    out = tmp_path / "unused.jsonl"
    args = ["--model", str(model), "--script", str(SCRIPTS / f"{example}.json"), "--seed", "3",
            "--dry-run", "--out", str(out)]
    command = [sys.executable, "-m", "rtstream.demo_replay"]
    if example == "interjection":
        command = ["bash", str(ROOT / "scripts/demo_replay.sh")]
    result = subprocess.run([*command, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    settings, clock, prompt, *rows = result.stdout.splitlines()
    decoded_settings = json.loads(settings.removeprefix("Settings "))
    config = json.loads((model / "config.json").read_text())
    assert decoded_settings["rope_theta"] == config["rope_parameters"]["rope_theta"]
    assert decoded_settings["rule_seed"] == decoded_settings["engine"]["seed"] == 3
    assert decoded_settings["decode_mode"] == "exact_r"
    assert decoded_settings["content_temperature"] == 0
    assert "steps/s, horizon" in clock and prompt.startswith("Prompt step=0 ids=[")
    units, events = demo.parse_script(json.loads((SCRIPTS / f"{example}.json").read_text()))
    assert sum(" ids=[" in row for row in rows) == len(units) + sum(len(event[4]) for event in events)
    assert sum("units relative to event start" in row for row in rows) == len(events)
    assert not out.exists()
