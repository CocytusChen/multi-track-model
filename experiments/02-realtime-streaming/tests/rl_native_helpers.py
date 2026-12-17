"""Synthetic rollout engine and training fixtures for native RL tests."""
import copy
import gzip
import json
from types import SimpleNamespace as NS

import pytest
import torch

from analysis.exp02 import decision_head_h1 as targets, rl_native_judge
from rtstream import p4_grpo, p4_worker, rl_gate, rl_native as rl, rl_native_data as data
from rtstream.drivers.common import Plan, banned_ids
from rtstream.format import Ids


I = Ids(t=3, r=4, sleep=5, end=6, sleep_k={}, in_d={}, wake_k={}, now_s={0: 7})


class Tokens:
    pad_token_id = 0

    def __init__(self):
        self.vocab = {"<|rt_r|>": 4, "<|rt_t|>": 3, "<|rt_end|>": 6, "<|rt_sleep_5|>": 5}
        self.pieces = {7: "The answer is 42.", 8: "No, the answer is 5.", 9: "thinking"}

    def convert_tokens_to_ids(self, t):
        if isinstance(t, list):
            return [self.convert_tokens_to_ids(x) for x in t]
        return self.vocab.get(t, 1)

    def decode(self, ids):
        return "".join(self.pieces.get(i, "") for i in ids)

    def get_added_vocab(self):
        return self.vocab

    def save_pretrained(self, path):
        (path / "tokenizer.json").write_text(json.dumps(self.vocab))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(11, 5)
        self.lm_head = torch.nn.Linear(5, 11)

    def model(self, input_ids, **kwargs):
        return NS(last_hidden_state=self.emb(input_ids))

    def save_pretrained(self, path, *, state_dict, **kwargs):
        path.mkdir()
        torch.save(state_dict, path / "weights.pt")


def example():
    return dict(item="train", id="train", kind="streaming", input_ids=[2, 9, 4, 7], labels=[2, 9, 4, 7],
                positions=[[1, 0, targets.SURVIVE, -1, -1], [2, 0, targets.WINDOW, 0, 40],
                           [3, 0, targets.MASKED, -1, -1]])


def spec(i, stream, task="gsm8k"):
    s = dict(id=str(i), streams=stream, text="What is six times seven?", task=task,
             gold="42", events=[], units=["What is", " six times seven?"])
    if "C" in stream:
        s.update(task="dolly", constraints=[dict(id="punctuation:no_comma", kwargs={})])
    return s


class Fake:
    record_policy = True

    def __init__(self, policy, tok):
        self.policy, self.tok = policy, tok
        self.training = None
        self.requests = []

    def run(self, plans, rule, temperature, **kwargs):
        results = []
        for j, p in enumerate(plans):
            assert p.max_model_tokens >= p.t_max
            early = j % 2 and self.req["n"] > 1
            reply = 8 if early else 7
            if self.req["tag"] == "b_feasibility" and j < 24:
                reply = 7 if j < 8 else 8
            t = 30 if early else 160
            ids = [2, 2, 9, 5, 4, reply, 3, 9, 5, 4, reply, 6]
            roles = ["prompt", "env"] + ["model"] * 10
            clocks = [0, 0, 5, 20, t, t+1, t+2, 171, 172, 190, 191, 192]
            split = [2, 3, 4, 7, 8, 9]
            arr = [NS(step=s, utt=0, idx=k, ids=[2], onset=s) for k, s in enumerate((0, 100))]
            m = NS(tl=NS(ids=ids, roles=roles, clock_at=clocks, clock=193, prompt_len=1), input_end=100,
                   main_last=100, done=True, arrivals=arr, nxt=2, model_token_cap_hit=False)
            result = NS(machine=m, split=split, split_p=[], rule_log=dict(opens=[], exact_r=True))
            if self.record_policy:
                result.blocked, result.pure_effect = [], []
                x = torch.tensor([ids])
                with torch.no_grad():
                    a, b = p4_grpo.tempered_logprobs(
                        self.policy, x, torch.ones_like(x), torch.tensor([[0, 0] + [1]*10]),
                        torch.tensor([[int(i in split) for i in range(len(ids))]]),
                        .3, 1., 4, banned_ids(self.tok), with_terms=True)
                result.policy_terms = [(float(a[i-2]) if i in split else None, None if ids[i] == 4 else float(b[i-2]))
                                       for i in range(2, len(ids))]
                if kwargs.get("observe_c3"):
                    result.c3 = [(i == 2, abs(float(a[i-2])) if i == 2 else 0.) for i in split]
            results.append(result)
        return results

    def draw(self, req):
        self.req = req
        self.requests.append(req)
        rows, _ = p4_worker.rollouts(req, 0, self, self.tok, I, None, None, timing_labels={})
        if req["tag"] == "train":
            self.training = rows
        return rows

    def evaluate(self, directory):
        return [dict(q, judge_verdict="CORRECT") for q in rl_native_judge.load(directory / "questions.jsonl")]

    def close(self):
        pass


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from smodel import joint_head_native

    def plans(specs, *_, prepared_specs, max_model_tokens):
        if prepared_specs is not None:
            prepared_specs.extend(specs)
        assert all(s["horizon_s"] == 90 for s in specs)
        return [Plan([2], [], 4600, max_model_tokens=max_model_tokens) for s in specs]

    monkeypatch.setattr("rtstream.eval.threshold_eval.plans_for", plans)
    monkeypatch.setattr(joint_head_native, "R_ID", 4)
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setenv("RT_CONTENT_DRAW", "full")
    monkeypatch.setenv("RL_SPLIT_FROM", "raw")
    monkeypatch.setenv("RT_FINALREPLY", "1")
    out = tmp_path / "run"
    out.mkdir()
    hold = [dict(spec("g", "A"), src="gsm8k_train/4"), spec("c", "A", "corr"), spec("i", "AC"),
            dict(spec("m", "B"), set="math_train")]
    info = dict(timing_sha="timing", math_sha="math", panel_sha="panel")
    _, _, _, lock = data.write_panel(tmp_path, hold, info, 160)
    args = rl.parser(tmp_path).parse_args(["--init", "i", "--ref", "i", "--out", str(out), "--steps", "1",
                                           "--holdout_lock", lock, "--save_at", "1", "--groups_per_step", "3",
                                           "--mix", "1", "1", "1"])
    args.timing_pool = args.math_pool = args.receipt = tmp_path / "source"
    args.receipt.write_text("test")
    mix = tmp_path / "mix.jsonl.gz"
    with gzip.open(mix, "wt") as f:
        print(json.dumps([example()]), file=f)
    buckets = {k: [spec(i, data.STREAM[k])] for i, k in enumerate(data.STREAM)}
    buckets["gsm8k"] = []
    buckets["math"] = [dict(spec(f"math/{i}", "B"), set="math_train") for i in range(32)]
    monkeypatch.setattr(rl, "TRANSPORT_ROOT", tmp_path / "shm")
    monkeypatch.setattr(rl.shutil, "disk_usage", lambda _: NS(free=100 * 2**30))
    torch.manual_seed(27)
    model = Tiny()
    engine = Fake(model, Tokens())
    limits = {k: dict.fromkeys(rl_gate.FIELDS, .0001) for k in rl_gate.TERMS}
    run = rl.Run(args, engine, model, copy.deepcopy(model), engine.tok, (buckets, hold, set(), info),
                 mix, limits, rl.locked_panel(args, hold, info))
    return run


def arm(run):
    a = run.args
    a.steps, a.save_at, a.early_z = 20, [5, 10, 15, 20], 100.
    with gzip.open(run.mix, "wt") as f:
        for i in range(20):
            print(json.dumps([dict(example(), id=f"batch{i}")]), file=f)
