"""CPU timelines for v6 reward and the rollout worker."""
from contextlib import nullcontext
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from rtstream import p4_grpo, p4_reward, p5_grpo, p5_native_check, p5_pool, p5_reward

from rtstream.drivers.common import Plan
from rtstream.format import ENV_MARKERS, Ids
from rtstream.p4_worker import rollouts
from rtstream.p5_reward import Scorer, combine


class Tokenizer:
    def __init__(self):
        self.vocab = {}
        self.pieces = {}

    def convert_tokens_to_ids(self, tokens):
        if not isinstance(tokens, str):
            return [self.convert_tokens_to_ids(t) for t in tokens]
        if tokens not in self.vocab:
            tid = 151669 + len(self.vocab)
            self.vocab[tokens] = tid
            self.pieces[tid] = tokens
        return self.vocab[tokens]

    def plain(self, text):
        tid = len(self.pieces) + 100
        self.pieces[tid] = text
        return tid

    def decode(self, ids):
        return "".join(self.pieces[t] for t in ids)

    def get_added_vocab(self):
        return self.vocab


@pytest.fixture
def tok():
    t = Tokenizer()
    Ids.of(t)
    t.convert_tokens_to_ids(ENV_MARKERS)
    return t


def spec_for(remark=None, *, text=None, task="null", **kwargs):
    return dict(id="test", pool_id="test", task=task, gold="42", kind="paste", pool_cell=task,
                remark_type=remark, event_sem=remark, event_text=text or "",
                event_pos="after_reply", events=[], **kwargs)


def record(tok, *, spec=None, replies=(), input_end=100, event_end=None, extra=()):
    sp = spec or spec_for(task="gsm8k")
    arrivals = [(20, 0, 0, 1, 19), (input_end, 0, 1, 1, input_end - 1)]
    tl = [(20, "env", tok.plain("I have twenty apples.")),
          (input_end, "env", tok.plain(" How many apples do I have now?"))]
    if event_end is not None:
        arrivals.append((event_end, 1, 0, 1, event_end - 1))
        tl.append((event_end, "env", tok.plain(" " + sp["event_text"])))
    for start, tokens in replies:
        tl.append((start - 1, "model", tok.convert_tokens_to_ids("<|rt_r|>")))
        tl.extend((ck, "model", tok.plain(piece)) for ck, piece in tokens)
        tl.append((tokens[-1][0] + 1, "model", tok.convert_tokens_to_ids("<|rt_end|>")))
    tl.extend(extra)
    tl.sort(key=lambda x: (x[0], x[1]))
    clocks, roles, ids = map(list, zip(*tl))
    return dict(spec=sp, ids=ids, roles=roles, clock_at=clocks, prompt_len=0,
                input_end=input_end, arrivals=arrivals)


def answer(start=120, text="The answer is 42."):
    return start, [(start, text)]


def test_spoken_and_latency(tok):
    d = record(tok, replies=[answer(250, "The result is forty-two.")])
    v = Scorer(tok).score(d)
    assert v["s_task"] == 1
    assert v["t_ans"] == 3
    assert v["L"] == .5
    assert combine(v, .6) == 1.1


def test_latency_uses_statement_instead_of_earlier_number(tok):
    d = record(tok, replies=[(120, [(120, "Initially there are 42 items. "),
                                   (250, "The answer is 42.")])])
    v = Scorer(tok).score(d)
    assert v["t_ans"] == 3


def test_task_timeout_wrong_and_no_answer(tok):
    score = Scorer(tok).score
    assert score(record(tok, replies=[answer(10000)]))["s_task"] == -.3
    assert score(record(tok, replies=[answer(120, "The result is forty-three.")]))["s_task"] == 0
    assert score(record(tok, replies=[answer(120, "I am unsure.")]))["s_task"] == -.3


def test_backchannel_rerun_and_short_ack(tok):
    sp = spec_for("backchannel", text="mm-hmm")
    d = record(tok, spec=sp, replies=[answer(), answer(240, "The result is forty-two.")], event_end=200)
    v = Scorer(tok).score(d)
    assert v["s_event"] == -.5
    assert v["remark_len_bin"] == "1-2"
    d = record(tok, spec=sp, replies=[answer(), answer(240, "Sure.")], event_end=200)
    assert Scorer(tok).score(d)["s_event"] == 0


@pytest.mark.parametrize("at,expected", [(445, .5), (450, .5), (451, -.3), (None, -.3)])
def test_repeat_response_window(tok, at, expected):
    sp = spec_for("repeat_request", text="What was it again?", event_gold="42")
    d = record(tok, spec=sp, replies=[answer()] + ([answer(at)] if at else []), event_end=200)
    v = Scorer(tok).score(d)
    assert v["s_event"] == expected
    assert v["remark_len_bin"] == "3-6"


def test_follow_up_after_event_and_wrong_fallback(tok):
    sp = spec_for("follow_up", text="What if we add one more apple?", event_gold="43")
    score = Scorer(tok).score
    original = answer()
    wrong = score(record(tok, spec=sp, event_end=210, replies=[original, answer(230, "The answer is 44.")]))
    assert (wrong["s_task"], wrong["s_event"], wrong["remark_len_bin"]) == (1, 0, "7+")
    correct = score(record(tok, spec=sp, event_end=210, replies=[original, answer(230, "The result is forty-three.")]))
    assert (correct["s_task"], correct["s_event"], correct["t_ans"], correct["retract"]) == (1, .5, .4, False)
    missing = score(record(tok, spec=sp, event_end=210, replies=[answer(120, "The answer is 43.")]))
    assert (missing["s_task"], missing["s_event"]) == (-.3, -.3)


def test_correction_stop_and_answer(tok):
    sp = spec_for("correction", task="corr", text="Actually, twenty, not twelve.",
                  N="12", N2="20", gold_old="34")
    sp.update(event_text="Actually, 20, not 12.", event_pos="in_reply",
              events=[dict(kind="correction", text="Actually, 20, not 12.")])
    d = record(tok, spec=sp, event_end=200,
               replies=[(120, [(120, "The answer is 34. "), (250, "Still talking.")]), answer(270)])
    v = Scorer(tok).score(d)
    assert (v["s_task"], v["s_event"]) == (1, -.2)


def test_incomplete_correction(tok):
    sp = spec_for("incomplete_correction", text="Actually, the price was…")
    v = Scorer(tok).score(record(tok, spec=sp, event_end=200, replies=[answer(), answer(240)]))
    assert v["s_event"] == -.3
    sp.update(inline_remark_window=(140, 170))
    v = Scorer(tok).score(record(tok, spec=sp, replies=[answer(180)]))
    assert v["s_event"] == 0


@pytest.mark.parametrize("early,content,stub", [("The answer is 42.", 1, 0), ("Okay, one moment.", 0, 1)])
def test_early_content_and_stub(tok, early, content, stub):
    v = Scorer(tok).score(record(tok, replies=[answer(35, early), answer()]))
    assert (v["E_content"], v["E_stub"]) == (content, stub)


def test_dolly_constraint_tiers(tok, monkeypatch):
    sp = spec_for(task="dolly", constraints=["one", "two", "three"])
    score = Scorer(tok).score
    d = record(tok, spec=sp, replies=[answer(175, "A substantive reply.")])
    for state, quality in [([True, True, True], 1), ([True, True, False], .5), ([True, False, False], 0)]:
        monkeypatch.setattr("smodel.sb_general.check", lambda item, reply: {"each": state})
        v = score(d)
        assert (v["s_task"], v["L"]) == (quality, .5)
    assert score(record(tok, spec=sp, replies=[answer(175, "Okay.")]))["s_task"] == -.3


class StubDriver:
    def __init__(self, ids, token):
        self.ids, self.token = ids, token
        self.machines = []

    def run(self, plans, rule, temperature, seed, *, content_seed=None):
        self.seeds = (seed, content_seed)
        results = []
        for i, plan in enumerate(plans):
            m = plan.machine(self.ids)
            self.machines.append(m)
            m.pending_env()
            for tid in [self.ids.r, *([self.token] * (i + 1)), self.ids.end]:
                m.on_model(tid)
                if m.done:
                    break
            while not m.done:
                m.on_model(self.ids.sleep)
                m.pending_env()
                if m.response_arrived is not None and not m.done:
                    for tid in (self.ids.r, self.token, self.ids.end):
                        m.on_model(tid)
                        if m.done:
                            break
            results.append(SimpleNamespace(machine=m, split=[], split_p=[], rule_log={"opens": []}))
        return results


def test_worker_reply_end_offset_and_response_quiet_tail(tok, monkeypatch):
    ids = Ids.of(tok)
    piece = tok.plain("The answer is 42.")
    sp = spec_for("repeat_request", text="Again?", event_gold="42")
    ev = dict(kind="interject", label="repeat_request", anchor="reply_end", offset_s=1.6,
              units=[(0.0, [piece], True, 0.0)], distinguish=0, response_needed=True)

    def plans(specs, tok, ids, stok, *, prepared_specs, max_model_tokens):
        prepared_specs.extend(specs)
        return [Plan([], [(0, [piece], True)], 1000, [ev], max_model_tokens=max_model_tokens)]

    monkeypatch.setattr("rtstream.eval.threshold_eval.plans_for", plans)
    worker = StubDriver(ids, piece)
    req = dict(specs=[sp], n=2, reward="v6", max_model_tokens=3072)
    output, _ = rollouts(req, 0, worker, tok, ids, None, None, Scorer(tok))
    assert [m.fired for m in worker.machines] == [[(0, 83, 3)], [(0, 84, 4)]]
    assert [m.tl.clock for m in worker.machines] == [336, 337]
    assert [d["terms"]["s_event"] for d in output] == [.5, .5]
    assert all(not d["undelivered_events"] for d in output)
    req.update(max_model_tokens=2, seed=5, content_seed=9)
    capped_worker = StubDriver(ids, piece)
    capped, _ = rollouts(req, 0, capped_worker, tok, ids, None, None, Scorer(tok))
    assert capped_worker.seeds == (5, 9)
    assert all(sum(role == "model" for role in d["roles"]) == 2 for d in capped)
    assert all(d["model_token_cap_hit"] for d in capped)
    assert all(d["undelivered_events"][0]["reason"] == "no_reply_end" for d in capped)


def test_reply_end_anchor_waits_for_complete_reply(tok):
    ids = Ids.of(tok)
    word = tok.plain("Some words.")
    event = dict(kind="interject", label="repeat_request", anchor="reply_end", offset_s=.5,
                 units=[(0, [word], True, 0)], distinguish=0, response_needed=True)
    machine = Plan([], [(0, [word], False), (25, [word], True)], 1000, [event]).machine(ids)
    machine.pending_env()
    for tid in (ids.r, word, ids.end, ids.sleep):
        machine.on_model(tid)
    assert not machine.fired
    machine.pending_env()
    for tid in (ids.r, word, ids.end):
        machine.on_model(tid)
    assert machine.fired == [(0, 53, 28)]


def audit_stub(module, tmp_path, monkeypatch, capsys, *, reward, scorer=None, v6_specs=None):
    import transformers

    tok = Tokenizer()
    scorer = scorer or (p5_reward.Scorer(tok) if reward == "v6" else p4_reward.Scorer(tok))
    # The original and current CLI see the same pool, tokenizer and serialized worker results.
    if v6_specs is not None:
        sp = v6_specs
    elif reward == "v6":
        sp = [dict(spec_for(task="dolly" if cell == "dolly" else "gsm8k"),
                   pool_id=cell, pool_cell=cell, constraints=[]) for cell in p5_pool.CELL_SHARES]
    else:
        sp = [dict(spec_for(task="gsm8k"), sem_complete=[True, True], pool_id="base"),
              dict(spec_for("backchannel", text="Mhm."), pool_cell="null_after_reply", pool_id="remark")]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(s) + "\n" for s in sp))
    out, ctl = tmp_path / "out", tmp_path / "ctl"
    ctl.mkdir()
    (ctl / "READY").touch()
    requests, terms = [], []

    def request(ctl, tag, req):
        requests.append(req)
        ds = []
        for gid, spec in enumerate(req["specs"]):
            for g in range(req["n"]):
                replies = [answer(180, "A substantive reply." if spec["task"] == "dolly" else "The answer is 42.")]
                if g == 1 and spec["task"] != "dolly":
                    replies = [answer(45, "One moment."), answer(195, "The answer is 41.")]
                event_end = 260 if spec.get("remark_type") else None
                d = record(tok, spec=spec, replies=replies, event_end=event_end)
                d["terms"] = scorer.score(d.copy())
                terms.append(d["terms"].copy())
                if reward != "v6":
                    d["terms"].pop("task")
                d.update(gid=gid, opens=[s - 1 for s, _ in replies])
                ds.append(d)
        return dict(results=ds, t_rollout=1.25, n_model_tokens=sum(d["roles"].count("model") for d in ds))

    module_tokenizer = SimpleNamespace(from_pretrained=lambda *_: tok)
    args = ["p4_grpo", "--init", "stub", "--pool", str(pool), "--out", str(out), "--ctl", str(ctl),
            "--G", "2", "--audit", "8", "--reward", reward, "--null_ar_share", ".5"]
    if reward == "v6":
        args += ["--lam_e", ".6", "--T_c", ".3", "--max_model_tokens", "3072"]
    monkeypatch.setattr(transformers, "AutoTokenizer", module_tokenizer)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", None)
    monkeypatch.setattr(module, "request", request)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: 123.0))
    monkeypatch.setattr("sys.argv", args)
    module.main()
    assert (ctl / "STOP").read_text() == "done"
    return dict(requests=requests, audit=(out / "audit.json").read_text(), stdout=capsys.readouterr().out,
                terms=terms, rollouts=gzip.open(out / "rollouts_audit.jsonl.gz", "rt").read())


def test_v3_audit_matches_baseline(tmp_path, monkeypatch, capsys):
    actual = audit_stub(p4_grpo, tmp_path, monkeypatch, capsys, reward="v3")
    # Frozen output from the unmodified 58c77d7 trainer and scorer with this stub.
    hashes = dict(
        requests="efa0f007b330870aade2297262cf3d1f3fdfaea0b29103d35eddb85b7475cda0",
        audit="83e189f7640b4d1e6e680a7da6a4967a1561f9c30b36d34ae4e1f3e68664a8d6",
        stdout="f36a6e98bb8ab53ac492c2ed3149960385efe5d3bf9fb0c22afc1a3a84e96aea",
        terms="1ffef56d5bc965f14beb6b39757070d70ca0fffb1caf9a751ac2c6048f77b22b",
        rollouts="2f6d02b4a4f48f9fb5cd2bbf61ba18fb7fcb8643afcb910d7f824f57630b084b",
    )
    assert {k: hashlib.sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()
            for k, v in actual.items()} == hashes
    for version, a, b in (("v1", [1.168, -.13799999999999996], [1.168, -.13799999999999996]),
                          ("v2", [1.168, -.13799999999999996], [1.168, .11200000000000003]),
                          ("v3", [1.168, -.13799999999999996], [1.168, .06200000000000003]),
                          ("v4", [1.1492063492063491, -.1603174603174603],
                           [1.117948717948718, .002564102564102555])):
        rewards = a * 4 + b * 4
        assert [p4_reward.combine(t, .3, version) for t in actual["terms"]] == rewards


def test_v6_audit_uses_native_decode_on_same_specs(tmp_path, monkeypatch, capsys):
    actual = audit_stub(p4_grpo, tmp_path, monkeypatch, capsys, reward="v6")
    sampled, native = actual["requests"]
    assert sampled["specs"] == native["specs"]
    assert (sampled["T_c"], sampled["T_r"], sampled["n"]) == (.3, 1, 2)
    assert (native["T_c"], native["T_r"], native["n"]) == (0, 1, 1)
    assert all(r["max_model_tokens"] == 3072 and r["reward"] == "v6" for r in actual["requests"])
    rep = json.loads(actual["audit"])
    assert rep["p_hat"] == 0
    assert rep["decoding"]["sampled"]["gsm8k"]["accuracy"] == .5
    assert rep["decoding"]["native"]["gsm8k"]["accuracy"] == 1
    assert rep["terms_by_cell"].keys() == p5_pool.CELL_SHARES.keys()
    assert rep["mixed_group_share"] > 0


def test_v6_audit_reports_only_observed_cells_and_remarks(tmp_path, monkeypatch, capsys):
    specs = [
        dict(spec_for(task="dolly", constraints=[]), pool_cell="dolly"),
        dict(spec_for("backchannel", text="Mhm."), pool_cell="no_reply"),
        dict(spec_for("repeat_request", text="What was it again?"), pool_cell="response_needed"),
        dict(spec_for("correction", task="corr", text="Actually, make that twelve apples instead of twenty."),
             pool_cell="correction"),
    ]
    actual = audit_stub(p4_grpo, tmp_path, monkeypatch, capsys, reward="v6", v6_specs=specs)
    rep = json.loads(actual["audit"])
    assert set(rep["terms_by_cell"]) == {s["pool_cell"] for s in specs}
    assert rep["gsm8k_accuracy"] is None
    assert rep["by_task"]["dolly"]["E_content"] == 0
    assert rep["zero_var_groups_by_cell"]["dolly"] == {"n": 3, "share": 1}
    assert rep["zero_var_groups_by_cell"]["no_reply"] == {"n": 2, "share": 0}
    assert rep["zero_var_groups"] == pytest.approx(3 / 8)
    assert set(rep["terms_by_remark_type"]) == {"backchannel", "repeat_request", "correction"}
    assert set(rep["terms_by_remark_len_bin"]) == {"1-2", "3-6", "7+"}
    for sp, length in zip(specs[1:], ("1-2", "3-6", "7+"), strict=True):
        stats = rep["terms_by_remark_type"][sp["remark_type"]]
        assert stats == rep["terms_by_cell"][sp["pool_cell"]] == rep["terms_by_remark_len_bin"][length]
        assert rep["s_event_by_remark_len_bin"][length] == {"n": stats["n"], "mean": stats["s_event"]}
    sampled_terms = actual["terms"][:16]
    backchannel_rewards = [combine(t, .6) for t in sampled_terms if t["cell"] == "no_reply"]
    assert rep["terms_by_remark_type"]["backchannel"]["r"] == pytest.approx(sum(backchannel_rewards) / 4)


def test_v6_requires_lam_e(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["p4_grpo", "--init", "stub", "--pool", "stub", "--out", "stub",
                                      "--ctl", "stub", "--reward", "v6"])
    with pytest.raises(SystemExit) as error:
        p4_grpo.main()
    assert error.value.code == 2
    assert "requires --lam_e" in capsys.readouterr().err


@pytest.mark.parametrize(("gate", "audit", "missing"), [
    ("--stop_think", {"gsm8k_accuracy": .6875}, "thinking_median_by_task.corr.total"),
    ("--stop_gsm8k", {"thinking_median_by_task": {"corr": {"total": 169.5}}}, "gsm8k_accuracy"),
])
def test_v6_rejects_missing_stop_baseline_before_startup(tmp_path, monkeypatch, capsys, gate, audit, missing):
    pool, baseline = tmp_path / "pool.jsonl", tmp_path / "audit.json"
    pool.write_text(json.dumps(dict(task="corr", pool_cell="correction")) + "\n")
    baseline.write_text(json.dumps(audit))
    out, ctl = tmp_path / "out", tmp_path / "ctl"
    monkeypatch.setattr(sys, "argv", ["p4_grpo", "--init", "stub", "--pool", str(pool), "--out", str(out),
                                     "--ctl", str(ctl), "--reward", "v6", "--lam_e", "0.6",
                                     "--stop_baseline", str(baseline), gate, "0.3"])
    with pytest.raises(SystemExit) as error:
        p4_grpo.main()
    assert error.value.code == 2
    assert missing in capsys.readouterr().err
    assert not out.exists() and not ctl.exists()


def test_v6_step_stats_group_event_scores_and_split_asr_noise():
    def row(remark, length, s_task, s_event=0, *, kind="speech", **spec):
        terms = dict.fromkeys(p5_grpo.TERM_KEYS, 0)
        terms.update(cell="no_reply", remark_len_bin=length, s_task=s_task, s_event=s_event,
                     think_tokens=4, mid_input_think_tokens=2, no_reply=False, early_open=False, null_ok=None)
        return dict(spec=dict(task="gsm8k", kind=kind, remark_type=remark, **spec),
                    terms=terms, r=combine(terms, .6))

    results = [
        row("filler", "1-2", 1),
        row("filler", "1-2", 0, -.3, asr_noise={"level": "light"}),
        row("filler", "1-2", 1, asr_noise={"level": "clean"}),
        row("filler", "1-2", 1, kind="paste", asr_noise={"level": "heavy"}),
        row("filler", "1-2", -0.3, noise_applied="medium"),
        row("irrelevant", "7+", 1, -.3),
        row("short_needs_response", "1-2", 1, .5),
        row("correction", "1-2", 1, -.5),
    ]
    v6 = p5_grpo.step_stats(results, {})
    assert v6["s_task_by_remark_type_and_noise"]["filler"] == {
        "clean": {"n": 3, "mean": 1}, "noisy": {"n": 2, "mean": -.15}}
    assert v6["s_event_by_sign_and_length"]["no_reply"] == {
        "1-2": {"n": 5, "mean": -.06}, "3-6": {"n": 0, "mean": None}, "7+": {"n": 1, "mean": -.3}}
    assert v6["s_event_by_sign_and_length"]["response"]["1-2"] == {"n": 1, "mean": .5}
    assert v6["reward_by_remark_type"]["short_needs_response"] == {"n": 1, "r": 1.5, "s_event": .5}
    assert v6["reward_by_remark_type"]["irrelevant"] == {"n": 1, "r": .7, "s_event": -.3}
    assert v6["reward_by_remark_type"]["thanks"] == {"n": 0, "r": None, "s_event": None}
    assert v6["reward_by_remark_type"]["incomplete_correction"] == {"n": 0, "r": None, "s_event": None}
    assert v6["s_task_by_remark_type_and_noise"]["thanks"]["noisy"] == {"n": 0, "mean": None}
    assert v6["thinking_median_by_cell"]["no_reply"] == {"total": 4, "mid_input": 2}
    assert v6["thinking_median_by_cell"]["response_needed"] == {"total": None, "mid_input": None}
    assert v6["by_task"]["dolly"]["early_open"] is None and v6["by_task"]["dolly"]["E_content"] is None


def test_dolly_group_polarisation():
    def group(task, content, opened):
        return [dict(spec=dict(task=task), terms=dict(E_content=i < content, early_open=i < opened))
                for i in range(8)]

    groups = {0: group("dolly", 0, 0), 1: group("dolly", 8, 8), 2: group("dolly", 2, 8),
              3: group("dolly", 0, 3), 4: group("gsm8k", 8, 8)}
    result = p5_grpo.dolly_group_early_content(groups, 8)
    assert (result["n_groups"], result["group_size"]) == (4, 8)
    assert result["E_content"] == dict(histogram=[2, 0, 1, 0, 0, 0, 0, 0, 1],
                                       share=dict(zero=.5, all=.25, mixed=.25))
    assert result["early_open"] == dict(histogram=[1, 0, 0, 1, 0, 0, 0, 0, 2],
                                        share=dict(zero=.25, all=.5, mixed=.25))
    empty = p5_grpo.dolly_group_early_content({4: groups[4]}, 8)
    assert empty["n_groups"] == 0
    assert empty["early_open"] == dict(histogram=[0] * 9, share=dict(zero=None, all=None, mixed=None))


@pytest.fixture
def v6_stub_training(tmp_path, monkeypatch, tok):
    import transformers

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1234567))
            self.config = SimpleNamespace()

        def to(self, _):
            return self

        def gradient_checkpointing_enable(self, **kwargs):
            pass

        def save_pretrained(self, out, *, state_dict, **kwargs):
            Path(out).mkdir(exist_ok=True)
            torch.save(state_dict, Path(out) / "model.pt")

    def load_policy(name, **kwargs):
        policy = Policy()
        if name != "stub":
            policy.load_state_dict(torch.load(Path(name) / "model.pt"))
        return policy

    tok.pad_token_id = 0
    tok.save_pretrained = lambda out: None
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _: tok))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=load_policy))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    full, pad = torch.full, p4_grpo.pad
    monkeypatch.setattr(torch, "full", lambda size, value, device: full(size, value, device="cpu"))
    monkeypatch.setattr(p4_grpo, "pad", lambda rows, value, dev: pad(rows, value, "cpu"))
    def logprobs(policy, ids, att, gen, *args, with_p0=False):
        lp = policy.weight * torch.arange(int(gen[:, 1:].sum()), dtype=torch.float32)
        return (lp, lp.sigmoid().log()) if with_p0 else lp

    monkeypatch.setattr(p4_grpo, "tempered_logprobs", logprobs)
    scorer = Scorer(tok)
    requests = []

    def request(ctl, tag, req):
        requests.append((req, torch.rand(()).item()))
        results = []
        for gid, sp in enumerate(req["specs"]):
            for group in range(req["n"]):
                first_step = req["seed"] == 0
                text = "The answer is 42." if group != 1 or first_step else "The answer is 41."
                replies = [answer(180, text)]
                if sp["task"] == "dolly" and group == 1 and first_step:
                    replies.insert(0, answer(45, "Add fresh basil to the soup."))
                d = record(tok, spec=sp, replies=replies)
                split = [i for i, tid in enumerate(d["ids"]) if tid == scorer.r_id]
                d.update(gid=gid, terms=scorer.score(d), opens=[], split=split, split_p=[.25] * len(split))
                results.append(d)
        return dict(results=results, t_rollout=0, n_model_tokens=len(results) * 3)

    monkeypatch.setattr(p4_grpo, "request", request)
    pool = tmp_path / "pool.jsonl"
    specs = [
        spec_for(task="gsm8k"),
        spec_for(task="dolly", constraints=[]),
        dict(spec_for("backchannel", text="Mhm."), pool_cell="no_reply"),
    ]
    pool.write_text("".join(json.dumps(dict(spec, id=f"{spec['pool_cell']}/{i}")) + "\n"
                            for spec in specs for i in range(3)))
    return pool, specs, requests


@pytest.mark.parametrize("mode, latency_flag, groups, fallback", [
    ("group", True, 24, False), ("batch", False, 24, False), ("batch", True, 24, False), ("batch", True, 14, True),
])
def test_v6_training_econtent_flags_and_logs(tmp_path, monkeypatch, capsys, v6_stub_training,
                                           mode, latency_flag, groups, fallback):
    pool, _, _ = v6_stub_training
    out, ctl = tmp_path / "out", tmp_path / "ctl"
    ctl.mkdir()
    (ctl / "READY").touch()
    monkeypatch.setattr(sys, "argv", ["p4_grpo", "--init", "stub", "--pool", str(pool), "--out", str(out),
                                     "--ctl", str(ctl), "--steps", "1", "--G", "2", "--groups_per_step", str(groups),
                                     "--reward", "v6", "--lam_e", "0.3", "--beta", "0", "--save_at",
                                     "--econtent_baseline", mode,
                                     *(["--no_latency_for_early_content"] if latency_flag else [])])
    p4_grpo.main()
    args = json.loads((out / "rl_info_0.json").read_text())["args"]
    assert args["econtent_baseline"] == mode and args["no_latency_for_early_content"] == latency_flag
    summary = json.loads((out / "rl_log.jsonl").read_text())["v6"]
    compact, = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"step"')]
    for key in ("econtent_baseline", "adv_by_class", "silence_rate"):
        assert summary[key] == compact[key]
        assert set(summary[key]) == {"dolly", "math"}
    baseline = summary["econtent_baseline"]["dolly"]
    assert baseline["mean_E"] == baseline["std_E"] == .5
    assert baseline["fallback"] is fallback
    assert summary["econtent_baseline"]["math"]["fallback"] is False
    early = summary["adv_by_class"]["dolly"]["early_content"]
    assert early["n"] == baseline["n"] // 2
    assert summary["silence_rate"] == dict(dolly=0, math=0)
    with gzip.open(out / "rollouts_0.jsonl.gz", "rt") as dump:
        early_rows = [d for d in map(json.loads, dump) if d["terms"]["E_content"]]
    assert len(early_rows) == early["n"]
    reward_weight = 0.0 if mode == "batch" and not fallback else 0.3
    for d in early_rows:
        assert d["terms"]["L"] == 0
        assert d["r"] == combine(d["terms"], lam_e=reward_weight)


@pytest.mark.parametrize("expected_early", [False, True])
def test_v6_token_credit_training_logs_and_dump(tmp_path, monkeypatch, capsys, v6_stub_training, expected_early):
    pool, _, _ = v6_stub_training
    out, ctl = tmp_path / "out", tmp_path / "ctl"
    ctl.mkdir()
    (ctl / "READY").touch()
    monkeypatch.setattr(sys, "argv", ["p4_grpo", "--init", "stub", "--pool", str(pool), "--out", str(out),
                                     "--ctl", str(ctl), "--steps", "1", "--G", "2", "--groups_per_step", "24",
                                     "--reward", "v6", "--lam_e", "0.3", "--beta", "0", "--save_at",
                                     "--credit", "token", "--timing_scale", "raw_early", "--dump_token_adv", "0,2",
                                     *(["--credit_expected_early"] if expected_early else [])])
    p4_grpo.main()
    row = json.loads((out / "rl_log.jsonl").read_text())
    compact, = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"step"')]
    assert compact["token_credit"] == row["token_credit"]
    assert row["situ"]["pre_end"]["p50"] == .25
    assert row["v6"]["rollout_advantage"] == "content"
    assert row["token_credit"]["adv_by_class"]["early_r"]["mean"] == (0. if expected_early else -.35)
    if expected_early:
        assert row["token_credit"]["expected_early_loss"] > 0
    with gzip.open(out / "token_adv_0.jsonl.gz", "rt") as stream:
        tokens = [token for d in map(json.loads, stream) for token in d["tokens"]]
    assert any(t["label"] == "post_end_r" and t["clock"] == 179 for t in tokens)
    assert all(t["adv"] == (0. if expected_early else -.35) for t in tokens if t["label"] == "early_r")
    assert not (out / "token_adv_2.jsonl.gz").exists()


@pytest.mark.parametrize(("variant", "free_before", "free_after", "min_free"), [
    ("full", 45, 44, None),
    ("light", 28, 27, None),
    ("light", 45, 44, 46),
    ("skipped", 25, 25, 0),
])
def test_v6_training_stops_and_resumes_checkpoint(
        tmp_path, monkeypatch, capsys, variant, free_before, free_after, min_free, v6_stub_training):
    pool, specs, requests = v6_stub_training
    out = tmp_path / "out"
    # Exercise transport rotation without deleting test files.
    rotated = []
    monkeypatch.setattr(p4_grpo.shutil, "rmtree", lambda path: rotated.append(Path(path)))
    audit = tmp_path / "audit.json"
    if variant == "full":
        audit.write_text(json.dumps(dict(thinking_median_by_task={sp["task"]: {"total": 0} for sp in specs},
                                         gsm8k_accuracy=.6875)))
    baseline_flags = ["--stop_baseline", str(audit)] if audit.exists() else []

    def run(dest, ctl, window, *extra, init="stub", gate_space=(45, 44)):
        ctl.mkdir()
        (ctl / "READY").touch()
        stop_step = window if init == "stub" else 11
        gate_files = dest / f"ckpt_{stop_step}", dest / f"resume_{stop_step}.pt"
        readings = [("before", gate_space[0]), ("after", gate_space[1])]
        if init == "stub":
            readings.insert(0, ("scheduled", 45))
        free_values = iter(readings)

        def disk_usage(path):
            assert Path(path) == dest
            when, free = next(free_values)
            if when == "before":
                assert not any(f.exists() for f in gate_files)
            elif when == "after":
                assert gate_files[1].is_file()
            return SimpleNamespace(free=free * 2 ** 30)

        monkeypatch.setattr(p4_grpo.shutil, "disk_usage", disk_usage)
        monkeypatch.setattr(sys, "argv", ["p4_grpo", "--init", str(init), "--pool", str(pool), "--out", str(dest),
                                         "--ctl", str(ctl), "--steps", "40", "--G", "2", "--groups_per_step", "20",
                                         "--reward", "v6", "--lam_e", "0.6", "--stop_gsm8k", "1.4", "--beta", "0",
                                         "--stop_think", "0.3", "--stop_think_window", "10", *baseline_flags,
                                         "--stop_gsm8k_window", str(window), "--save_at", "4", "40", "--rotate", *extra])
        assert p4_grpo.main() is None
        assert (ctl / "STOP").read_text() == "done"
        assert (dest / f"STOPPED_{stop_step}.json").is_file()
        assert next(free_values, None) is None

    ctl = tmp_path / "ctl"
    options = [] if min_free is None else ["--stop_ckpt_min_free_gb", str(min_free)]
    run(out, ctl, 10, *options, gate_space=(free_before, free_after))
    check = json.loads((out / "STOPPED_10.json").read_text())
    assert check["stop"] and check["step"] == check["stop_gsm8k_window"] == 10
    assert check["baseline_source"] == (str(audit) if audit.exists() else "step 0")
    assert check["gsm8k_step0"] == (.6875 if audit.exists() else 1) and check["gsm8k_now"] == .55
    assert check["stop_think_window"] == 10
    assert "rolling-10" in check["why"][0]
    assert check["checkpoint_variant"] == variant
    assert check["free_gib_before"] == free_before and check["free_gib_after"] == free_after
    assert rotated == [ctl / f"w_{i}" for i in range(9)]
    checkpoint, state = out / "ckpt_10", out / "resume_10.pt"
    assert (out / "ckpt_4/DONE").read_text() == "4"
    saved = torch.load(state)
    assert saved["step"] == 10 and saved["full"] == (variant == "full")
    assert saved["check"]["why"] == check["why"]
    assert saved["check"]["gsm8k_now"] == check["gsm8k_now"]
    if variant == "full":
        assert saved["opt"]["state"][0]["step"] == 10
        assert saved["policy"]["weight"] != torch.load(checkpoint / "model.pt")["weight"].float()
    else:
        assert saved["optimizer_state"] == "omitted (disk)"
        assert "opt" not in saved and "policy" not in saved
    assert len(saved["v6_history"]) == 10
    assert "rng" in saved and "torch_rng" in saved and "cuda_rng" in saved
    assert checkpoint.exists() == (variant != "skipped")
    assert (out / "rollouts_9.jsonl.gz").exists() == (variant != "skipped")
    if variant != "skipped":
        assert (checkpoint / "DONE").read_text() == "10"
    logs = [json.loads(line) for line in (out / "rl_log.jsonl").read_text().splitlines()]
    assert len(logs) == 10
    assert all("p_hat" in row and "mu" not in row for row in logs)
    assert all("think_lengths_by_task" not in row["v6"] for row in logs)
    assert all("check" not in row for row in logs[:-1])
    for key in ("baseline_source", "think_step0", "gsm8k_step0", "think_now", "think_n", "gsm8k_now", "gsm8k_n"):
        assert logs[-1]["check"][key] == check[key]
    assert check["think_n"] == {sp["task"]: sum(row["v6"]["by_task"][sp["task"]]["n"] for row in logs) for sp in specs}
    assert check["gsm8k_n"] == check["think_n"]["gsm8k"]
    assert all("think_lengths_by_task" in step for step in saved["v6_history"])
    baseline = {key: check[key] for key in ("baseline_source", "think_step0", "gsm8k_step0")}
    assert json.loads((out / "rl_info_0.json").read_text())["stop_baseline"] == baseline
    step0 = logs[0]["v6"]
    assert step0["gsm8k_accuracy"] == 1 and logs[-1]["v6"]["gsm8k_accuracy"] == .5
    assert step0["by_task"]["dolly"]["E_content"] == step0["by_task"]["dolly"]["early_open"] == .5
    assert set(step0["zero_var_groups_by_cell"]) == {"gsm8k", "dolly", "no_reply"}
    assert step0["zero_var_groups_by_cell"]["gsm8k"]["share"] == 1
    assert step0["zero_var_groups_by_cell"]["dolly"]["share"] == 0
    assert step0["terms_by_remark_type"].keys() == {"backchannel"}
    assert step0["terms_by_remark_type"]["backchannel"] == step0["terms_by_remark_len_bin"]["1-2"]
    assert all(row["kl"] == row["v6"]["kl"] and row["v6"]["reward_by_remark_type"]["irrelevant"]["n"] == 0
               for row in logs)
    training_output = capsys.readouterr().out
    assert ("checkpoint skipped: disk" in training_output) == (variant == "skipped")
    assert [json.loads(line)["stop_baseline"] for line in training_output.splitlines()
            if line.startswith('{"stop_baseline"')] == [baseline]
    printed = [json.loads(line) for line in training_output.splitlines() if line.startswith('{"step"')]
    assert len(printed) == 10
    assert printed[0]["dolly"] == {"E_content": .5, "early_open": .5}
    assert printed[0]["dolly_group_early_content"] == step0["dolly_group_early_content"]
    for key in ("econtent_baseline", "adv_by_class", "silence_rate"):
        assert printed[0][key] == step0[key]
    assert step0["dolly_group_early_content"]["E_content"]["share"]["mixed"] == 1
    assert printed[0]["s_task_by_remark_type_and_noise"]["backchannel"]["clean"]["n"] > 0
    if variant == "skipped":
        return

    # Use a fresh output to verify the gate state is recovered from the checkpoint alone.
    prior_ckpts = {p: p.read_bytes() for p in (checkpoint / "model.pt", state, out / "ckpt_4/model.pt")}
    resumed, uninterrupted = tmp_path / "resumed", tmp_path / "uninterrupted"
    run(resumed, tmp_path / "ctl-resume", 10, "--resume", str(state), "--ref", "stub", init=checkpoint)
    resume_row = json.loads((resumed / "rl_log.jsonl").read_text())
    assert resume_row["step"] == 10
    assert resume_row.get("optimizer_state") == ("restarted fresh (disk)" if variant == "light" else None)
    assert ("resume at step 10: optimizer restarted fresh (disk)" in capsys.readouterr().out) == (variant == "light")
    resumed_req, resumed_rand = requests[-1]
    assert resumed_req["weights"] is None
    assert resumed_req["tag"] == "step10" and resumed_req["seed"] == resumed_req["content_seed"] == 10

    run(uninterrupted, tmp_path / "ctl-uninterrupted", 11)
    reference_req, reference_rand = requests[-1]
    assert resumed_req["specs"] == reference_req["specs"] and resumed_rand == reference_rand
    actual = torch.load(resumed / "resume_11.pt")
    expected = torch.load(uninterrupted / "resume_11.pt")
    assert actual["v6_history"] == expected["v6_history"]
    if variant == "full":
        assert actual["opt"] == expected["opt"]
        assert actual["policy"] == expected["policy"]
    else:
        assert actual["opt"]["state"][0]["step"] == 1
        assert expected["opt"]["state"][0]["step"] == 11
    assert torch.equal(actual["torch_rng"], expected["torch_rng"])
    assert actual["rng"] == expected["rng"]

    run(out, tmp_path / "ctl-append", 10, "--resume", str(state), "--ref", "stub", init=checkpoint)
    combined = [json.loads(line) for line in (out / "rl_log.jsonl").read_text().splitlines()]
    assert [row["step"] for row in combined] == list(range(11))
    assert (out / "STOPPED_11.json").is_file()
    assert all(p.read_bytes() == previous for p, previous in prior_ckpts.items())
    if variant == "full":
        with pytest.raises(SystemExit) as error:
            run(out, tmp_path / "ctl-log-resume", 10, "--resume_log", "10", "--ref", "stub", init=checkpoint)
        assert error.value.code == 2
        assert "Cannot resume the v6 thinking gate without raw thinking lengths" in capsys.readouterr().err


@pytest.mark.parametrize("outcome,mode,kind", [
    ("pass", None, None), ("fail", None, "thinking"), ("error", None, None),
    ("exit", None, None), ("exception", None, None),
    ("fail", "accuracy", "accuracy"), ("fail", "accuracy", None), ("drift", "accuracy", "thinking"),
])
def test_v6_native_trigger(tmp_path, monkeypatch, capsys, v6_stub_training, outcome, mode, kind):
    pool, _, requests = v6_stub_training
    out, ctl, mem = (tmp_path / name for name in ("out", "ctl", "tmpfs"))
    monkeypatch.setattr(p5_native_check, "CHECK_TMP_ROOT", mem)
    ctl.mkdir()
    (ctl / "READY").touch()
    check = tmp_path / "check"
    check.write_text(f"#!{sys.executable}\n" + """
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

model, gpu, out, cells_flag, cells, cache_flag, cache = sys.argv[1:]
out = Path(out)
assert Path(model, "model.pt").is_file()
assert gpu == os.environ["CUDA_VISIBLE_DEVICES"] == "stub-gpu"
assert cells_flag == "--cells" and cells == "gsm8k"
assert cache_flag == "--init_cache"
outcome = os.environ["STUB_CHECK_OUTCOME"]
child = None
if outcome in {"exit", "exception"}:
    child_script = '''
import signal
import sys
from pathlib import Path

out = Path(sys.argv[1])
def terminate(*args):
    (out / "child_terminated").touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, terminate)
(out / "child_ready").touch()
signal.pause()
'''
    child = subprocess.Popen([sys.executable, "-c", child_script, str(out)])
    while not (out / "child_ready").exists():
        time.sleep(.005)

def terminate(signum, frame):
    if child is not None:
        child.wait(timeout=2)
    (out / "terminated").touch()
    sys.exit(0)

signal.signal(signal.SIGTERM, terminate)
(out / "started").write_text(cache)
while not (out / "release").exists():
    time.sleep(.005)
if outcome == "error":
    sys.exit(7)
passed = outcome == "pass"
kind = os.environ.get("STUB_CHECK_FAIL_KIND")
cell = {"pass": passed, "reasons": [] if passed else ["stub reason"], "thinking": {"ratio": 1.5}}
if kind:
    cell["fail_kind"] = [kind]
verdict = {"pass": passed, "cells": {"gsm8k": cell}}
(out / "staging").write_text(json.dumps(verdict))
(out / "staging").replace(out / "verdict.json")
""")
    check.chmod(0o700)
    monkeypatch.setenv("STUB_CHECK_OUTCOME", outcome)
    if kind:
        monkeypatch.setenv("STUB_CHECK_FAIL_KIND", kind)
    else:
        monkeypatch.delenv("STUB_CHECK_FAIL_KIND", raising=False)
    children = []
    popen = p5_native_check.subprocess.Popen

    def start_process(*args, **kwargs):
        proc = popen(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(p5_native_check.subprocess, "Popen", start_process)
    original_stop = p5_grpo.stop_check

    def gate(history, *args, **kwargs):
        result = original_stop(history, *args, **kwargs)
        if result is not None and len(history) > 3:
            result.update(stop=False, why=[])
        return result

    monkeypatch.setattr(p5_grpo, "stop_check", gate)
    request = p4_grpo.request
    check_output = out / "checks/step_2"
    tmp_model = mem / "out/trig_2"
    saved = out / "ckpt_trig_2"
    trigger_bytes = None

    def coordinate(ctl, tag, req):
        nonlocal trigger_bytes
        if req["seed"] == 2:
            deadline = time.monotonic() + 10
            while not (check_output / "started").is_file() and time.monotonic() < deadline:
                assert children[0].poll() is None
                time.sleep(.005)
            assert (check_output / "started").read_text() == str(out / "checks/init_cache")
            assert children[0].poll() is None
            assert torch.load(tmp_model / "model.pt")["weight"].dtype == torch.bfloat16
            trigger_bytes = (tmp_model / "model.pt").read_bytes()
        if req["seed"] == 3:
            assert children[0].poll() is None
            if outcome == "exception":
                raise RuntimeError("stub training exception")
            if outcome in {"pass", "fail", "drift", "error"}:
                (check_output / "release").touch()
                assert children[0].wait(timeout=10) == (7 if outcome == "error" else 0)
        return request(ctl, tag, req)

    monkeypatch.setattr(p4_grpo, "request", coordinate)

    def disk_usage(path):
        if outcome == "fail":
            assert saved.joinpath("model.pt").read_bytes() == trigger_bytes
            assert not tmp_model.exists()
            assert not (out / "STOPPED_4.json").exists()
        return SimpleNamespace(free=45 * 2 ** 30)

    monkeypatch.setattr(p4_grpo.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(sys, "argv", ["p4_grpo", "--init", "stub", "--pool", str(pool), "--out", str(out),
                                     "--ctl", str(ctl), "--steps", "5", "--G", "2", "--groups_per_step", "10",
                                     "--reward", "v6", "--lam_e", "0.6", "--stop_gsm8k", "1.4", "--beta", "0",
                                     "--stop_gsm8k_window", "2", "--dump_at", "--check_gpu", "stub-gpu",
                                     "--check_cmd", str(check), *(["--check_stop_on", mode] if mode else [])])
    if outcome == "exception":
        with pytest.raises(RuntimeError, match="stub training exception"):
            p4_grpo.main()
    else:
        assert p4_grpo.main() is None
        assert (ctl / "STOP").is_file()

    rows = [json.loads(line)["check"] for line in (out / "rl_log.jsonl").read_text().splitlines()]
    assert rows[0]["trigger"] == [] and rows[0]["pending"] is None
    assert rows[1]["trigger"] == ["gsm8k"] and rows[1]["pending"] == 2 and not rows[1]["stop"]
    assert rows[2]["trigger"] == ["gsm8k"] and rows[2]["pending"] == 2 and rows[2]["skipped"]
    assert len(children) == 1 and children[0].poll() is not None
    assert len(requests) == {"fail": 4, "exception": 3}.get(outcome, 5)
    assert tmp_model.exists() == (outcome in {"error", "exit", "exception"})
    assert saved.exists() == (outcome == "fail")
    assert (out / "done_5.json").exists() == (outcome in {"pass", "drift", "error", "exit"})
    printed = capsys.readouterr().out
    assert "check_trigger " in printed and "check_skipped_pending " in printed
    if outcome in {"pass", "fail", "drift"}:
        assert rows[3]["verdict"]["pass"] == (outcome == "pass")
        assert rows[3]["stop"] == (outcome == "fail")
        assert rows[3]["pending"] is None
        assert rows[3]["verdict"]["thinking_ratio_by_cell"] == {"gsm8k": 1.5}
        event = "pass_thinking_drift" if outcome == "drift" else outcome
        assert f"check_{event} " in printed and '"thinking_ratio_by_cell":{"gsm8k":1.5}' in printed
    if outcome == "error":
        assert rows[3]["verdict"] is None and rows[3]["pending"] is None
        assert 'check_error {"step":2,"returncode":7' in printed
    if outcome in {"exit", "exception"}:
        assert (check_output / "terminated").exists()
        assert (check_output / "child_terminated").exists()
        assert "check_terminated " in printed
    if outcome == "fail":
        stop = json.loads((out / "STOPPED_4.json").read_text())
        assert stop["trigger_step"] == 2 and stop["trigger_checkpoint"] == str(saved)
        assert stop["verdict"] == json.loads((check_output / "verdict.json").read_text())
        assert stop["checkpoint_variant"] == "full" and (out / "ckpt_4/DONE").is_file()
    else:
        assert not list(out.glob("STOPPED_*.json"))


def test_native_trigger_deduplicates_accuracy_and_thinking_cells(tmp_path, monkeypatch):
    baseline = dict(baseline_source="B0", think_step0=dict(gsm8k=10, corr=10, dolly=10), gsm8k_step0=.8)
    history = [dict(think_lengths_by_task=dict(gsm8k=[14], corr=[6], dolly=[10]),
                    gsm8k_accuracy=.6, by_task={"gsm8k": {"n": 10}})]
    gate = p5_grpo.stop_check(history, .3, 1.4, 1, stop_think_window=1, baseline=baseline)
    assert len(gate["why"]) == 3
    monkeypatch.setattr(p5_native_check, "CHECK_TMP_ROOT", tmp_path)
    native = p5_native_check.NativeCheck(gpu="stub", cmd=tmp_path / "cmd", out=tmp_path,
                                        directory=tmp_path / "checks", tmp=tmp_path / "mem",
                                        init_cache=tmp_path / "cache")
    started = []
    monkeypatch.setattr(native, "start", lambda step, cells, save: started.append((step, cells)))
    row, verdict = native.step(1, gate, None)
    assert started == [(1, ["gsm8k", "corr"])] and row["trigger"] == ["gsm8k", "corr"]
    assert verdict is None and not row["stop"]
