import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head_h1 as h1, decision_head_h1_fit as fit
from rtstream.decision_head_h1 import REQUEST_KEY, R_ID, DecisionMLP, replace_reply_logit
from rtstream.format import Ids

MARKERS = Ids(t=101, r=102, sleep=103, end=104, sleep_k={}, in_d={0: 105}, wake_k={1: 106}, now_s={})


def collect_steps(sequence, arrivals, labels=None, **spec):
    ids, roles, clocks = zip(*[(1, "env", 0), *sequence], strict=True)
    trace = dict(ids=list(ids), roles=list(roles), clock_at=list(clocks), prompt_len=1,
                 spec=dict(id="toy", **spec), arrivals=arrivals, clock=clocks[-1])
    return h1.listening_positions(trace, MARKERS, lambda x: x == 6, lambda x: x < 100, labels or {})


def test_listening_episodes_reopen_and_include_late_mid_thought_steps():
    m, e = "model", "env"
    steps = collect_steps(
        [(105, e, 10), (101, m, 10), (5, m, 34), (102, m, 35), (8, m, 36), (104, m, 37),
         (106, e, 100), (5, m, 100), (105, e, 120), (101, m, 144), (5, m, 145),
         (5, m, 195), (5, m, 196), (5, m, 300), (102, m, 301), (8, m, 302), (104, m, 303)],
        [(10, 0, 0), (120, 0, 1)], {"Question?": 1.0}, units=["Question?", " More?"])
    real = [p for p in steps if p["target"] != h1.PROBE]
    assert [p["clock"] for p in real] == [10, 34, 35, 100, 144, 145, 195, 196, 300, 301]
    assert [p["episode"] for p in real] == [0] * 3 + [1] * 7
    assert [p["target"] for p in real] == [
        h1.SURVIVE, h1.SURVIVE, h1.WINDOW, h1.SURVIVE, h1.SURVIVE,
        h1.WINDOW, h1.WINDOW, h1.OVERDUE, h1.OVERDUE, h1.OVERDUE]
    assert [p["clock"] for p in steps if p["target"] == h1.PROBE] == [38, 304]
    assert real[3]["segment_elapsed"] == 62 and real[3]["r_elapsed"] == -1
    assert real[5]["window"] == real[6]["window"] != real[2]["window"]
    assert real[-2]["type"] == "mid_thought" and not real[-2]["gate_step"]
    assert real[-2]["position_type"] == real[-1]["position_type"] == h1.POSITION_TYPES.index("mid_thought")


def test_mid_sentence_and_reply_interruption():
    m, e = "model", "env"
    steps = collect_steps(
        [(105, e, 0), (101, m, 0), (5, m, 40), (105, e, 120), (102, m, 160),
         (105, e, 165), (8, m, 166), (104, m, 170), (106, e, 191), (102, m, 191)],
        [(0, 0, 0), (120, 0, 1), (165, 1, 0)], {"An incomplete": 1.0},
        units=["An incomplete", " question?"], events=[dict(label="correction", anchor="reply_start")])
    assert steps[1]["mid_sentence"] and steps[1]["target"] == h1.SURVIVE
    assert steps[-1]["episode"] == 1 and steps[-1]["target"] == h1.WINDOW
    assert steps[-1]["r_elapsed"] == 26


@pytest.mark.parametrize("spec, expected", [
    ({"null_remark": True, "checkin_text": "OK?"}, [0, 1, 1, 0, 0]),
    ({"null_remark": True}, [0, 0, 0, 0, 0]),
    ({"wait_rule": "B", "wait_window": [0, 12], "checkin_text": "OK?"}, [0, 1, 1, 0, 0]),
    ({"wait_rule": "A", "wait_window": [0, 12], "checkin_text": "OK?"}, [0, 0, 0, 0, 0]),
])
def test_checkin_window_and_explicit_wait(spec, expected):
    trace = [(105, "env", 0)] + [(5, "model", i) for i in [399, 400, 500, 501, 550]]
    steps = collect_steps(trace, [(0, 0, 0)], units=["A remark."], **spec)
    assert [p["target"] for p in steps] == expected


def test_survival_matches_enumeration_and_equal_episode_weight():
    p = torch.tensor([.1, .2, .5, .8, .03, .4, .25, .6], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 1, 1, 2, 0, 1, 1, 1])
    window = fit.window_indices(np.array([-1, 0, 0, -1, -1, 1, 2, 2]))
    actual = fit.survival_loss(p.logit(), target, window, 2)

    def opening(*ps):
        return sum(h * math.prod(1 - s for s in ps[:i]) for i, h in enumerate(ps))

    brute = -math.log(.9 * opening(.2, .5) * .8 * .97 * opening(.4) * opening(.25, .6)) / 2
    assert actual.item() == pytest.approx(brute)
    actual.backward()
    assert p.grad.isfinite().all() and p.grad[0] > 0 and p.grad[1] < 0 and p.grad[3] < 0

    z = torch.tensor([-300., -301., 300.], requires_grad=True)
    tail = fit.survival_loss(z, torch.tensor([1, 1, 2]), torch.tensor([[0, 1]]), 1)
    tail.backward()
    assert tail.item() == pytest.approx(300 - math.log1p(math.exp(-1)), abs=1e-4)
    assert z.grad.isfinite().all()


def test_gates_use_trace_products_only_and_hold_probe_apart():
    data = dict(item=["n", "r", "r", "r", "r"], policy=["N", "R", "R", "R", "N"],
                clock=[55, 55, 75, 96, 95], silence=[55, 55, 75, 96, 90],
                t_open=[-1, 40, 40, 40, -1], r_start=[-1, 0, 0, 0, -1],
                mid_sentence=[True, False, False, False, True], at_wake=[True, True, False, False, False],
                before_first_open=[True, True, True, False, False], before_post_r_open=[True, True, True, False, False],
                gate_step=[True, True, True, True, False], immediate_after_reply=[False] * 4 + [True],
                p_bt=[.1, .1, .1, .1, .02], is_opening=[False, False, True, False, False],
                end=[100] * 5, target=[0, 1, 1, 2, 3])
    p = np.array([.02, .8, .6, .9, .04])
    result = fit.gate_metrics({k: np.array(v) for k, v in data.items()}, p, ["n", "r", "no steps"])
    metrics = result["metrics"]
    assert metrics["too_early"] == pytest.approx(100 / 3 * .02)
    assert metrics["mid"] == pytest.approx(1.6 * 100 / 3 * .02)
    assert metrics["too_late"] == pytest.approx(100 * .2 * .4)
    assert metrics["after_reply_end_ratio"] == pytest.approx(2)
    assert metrics["post_r_wake"] == pytest.approx(.8)
    assert result["passed"]


def test_b33_item_assignments_and_seeded_remainder():
    items = [str(i) for i in range(20)] + ["0", "1"]
    previous = {"0": "fit", "1": "heldout", "18": "fit", "not present": "heldout"}
    split = h1.item_split(items, previous)
    assert split == h1.item_split(reversed(items), previous)
    assert len(split) == 20
    assert sum(v == "heldout" for v in split.values()) == 4
    assert {i: split[i] for i in ("0", "1", "18")} == {i: previous[i] for i in ("0", "1", "18")}


def test_reply_logit_only_and_off_registration_identity(monkeypatch):
    pytest.importorskip("vllm")
    from rtstream.drivers.steprule import StepRuleDriver
    from rtstream import vllm_decision_head_h1 as hook
    from vllm.v1.sample.sampler import Sampler

    base = torch.randn(4, R_ID + 2, dtype=torch.bfloat16)
    z = torch.tensor([-12., 1., 8., 2.])
    mask = torch.tensor([True, True, True, False])
    patched = replace_reply_logit(base, z, mask)
    assert torch.equal(patched[:, :R_ID], base[:, :R_ID])
    assert torch.equal(patched[:, R_ID + 1:], base[:, R_ID + 1:])
    assert torch.equal(patched[-1], base[-1])
    raw = Sampler.compute_logprobs(patched).exp()[:3, R_ID]
    torch.testing.assert_close(raw, z[:3].sigmoid(), atol=2e-6, rtol=2e-6)

    monkeypatch.delenv("RT_DECISION_HEAD", raising=False)
    registrations = []
    monkeypatch.setattr(hook.ModelRegistry, "register_model", lambda *args: registrations.append(args))
    assert StepRuleDriver.__new__(StepRuleDriver).extra_llm_options() == hook.llm_options() == {}
    monkeypatch.setattr(hook.Qwen3ForCausalLM, "compute_logits", lambda *_: base)
    monkeypatch.setattr(hook, "STREAM_MASK", None)
    model = hook.Qwen3WithH1.__new__(hook.Qwen3WithH1)
    off = model.compute_logits(base)
    assert off.data_ptr() == base.data_ptr() and off.view(torch.int16).numpy().tobytes() == base.view(
        torch.int16).numpy().tobytes()
    assert registrations == []
    monkeypatch.setenv("RT_DECISION_HEAD", "/fixture/head.pt")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    assert hook.llm_options()["hf_overrides"] == {"architectures": [hook.ARCH]}
    assert registrations == [(hook.ARCH, hook.Qwen3WithH1)]


def test_request_mask_tracks_mixed_batches(monkeypatch):
    pytest.importorskip("vllm")
    from rtstream import vllm_decision_head_h1 as hook
    from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality

    monkeypatch.setattr(hook, "STREAM_MASK", None)
    proc = hook.H1RequestMask(None, torch.device("cpu"), False)
    active = SimpleNamespace(extra_args={REQUEST_KEY: True})
    inactive = SimpleNamespace(extra_args={REQUEST_KEY: False})
    proc.update_state(BatchUpdate(2, [], [(0, active, [], []), (1, inactive, [], [])], []))
    assert hook.STREAM_MASK.tolist() == [True, False]
    proc.update_state(BatchUpdate(2, [], [], [(0, 1, MoveDirectionality.SWAP)]))
    assert hook.STREAM_MASK.tolist() == [False, True]
    proc.update_state(BatchUpdate(1, [1], [], []))
    assert hook.STREAM_MASK is None


def test_linear_head_checkpoint_stays_float32_under_vllm_default(tmp_path):
    from rtstream.decision_head_h1 import load_head

    head = DecisionMLP(3)
    path = tmp_path / "head.pt"
    torch.save(dict(arm="hidden", inputs=3, state_dict=head.state_dict()), path)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        loaded, _ = load_head(path, deploy=True)
    finally:
        torch.set_default_dtype(previous)
    for expected, actual in zip(head.parameters(), loaded.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_cpu_fit_and_gates_with_separate_sources(tmp_path, monkeypatch):
    from analysis.exp02 import decision_head as h0

    job = dict(manifest_sha256="toy", bt_row_sha256=h0.array_digest(np.zeros(4)), shards=1)
    monkeypatch.setattr(h0, "bt_row", lambda _: np.zeros(4))
    shards = tmp_path / "feats"
    shards.mkdir()
    h0.save_json(shards / "manifest.json", job)
    h0.save_json(shards / "complete.json", job)
    h0.save_json(tmp_path / "collect.json",
                 dict(manifest_sha256="toy", heldout_items={"rollout": ["test_r"], "export": ["test_e"]}))
    item = ["fit" + str(i) for i in range(10)] + ["test_r", "test_e"]
    n = len(item)
    state = ["N", "R", "R", "N"]
    repeat = lambda seq: np.tile(seq, n)
    hidden = np.tile([[0, -1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]], (n, 1))
    np.savez(shards / "000.npz", h=hidden.astype(np.float16), item=np.repeat(item, 4),
             source=np.repeat(["rollout"] * (n - 1) + ["export"], 4),
             split=np.repeat(["fit"] * (n - 2) + ["heldout"] * 2, 4), episode=repeat([0, 0, 0, -1]),
             target=repeat([0, 1, 2, 3]), window=repeat([-1, 0, -1, -1]), clock=repeat([50, 60, 80, 90]),
             policy=repeat(state), t_open=repeat([-1, 40, 40, -1]), r_start=repeat([0, 0, 0, -1]),
             mid_sentence=repeat([True, False, False, False]), at_wake=repeat([True, True, False, False]),
             before_post_r_open=repeat([True, True, True, False]), before_first_open=repeat([True, True, True, False]),
             silence=repeat([50, 50, 70, 80]), gate_step=repeat([True, True, True, False]),
             immediate_after_reply=repeat([False, False, False, True]), p_bt=repeat([.01, .5, .5, .01]),
             is_opening=repeat([False, False, False, False]), end=repeat([100] * 4),
             segment_elapsed=repeat([50, 60, 80, 0]), r_elapsed=repeat([-1, 60, 80, -1]),
             prefix_mid_sentence=repeat([True, False, False, False]),
             position_type=repeat([1, 1, 2, 0]))
    args = SimpleNamespace(threads=1, run=tmp_path, base=tmp_path, epochs=2, patience=1, arm=None)
    fit.fit(args)
    fit.gates(args)
    report = h0.read_json(tmp_path / "gates.json")
    assert set(report["arms"]) == {"hidden", "timing"}
    for arm, metrics in report["arms"].items():
        training = h0.read_json(tmp_path / "fit" / arm / "report.json")
        assert len(training["validation_items"]) == 2
        assert training["episodes"] == {"fit": 8, "heldout": 2}
        assert metrics["rollout"]["metrics"]["n_traces"] == 1
        assert metrics["export"]["metrics"]["n_traces"] == 1
        assert not metrics["rollout"]["passed"]
    args.arm = "causal"
    fit.fit(args)
    fit.gates(args)
    assert set(h0.read_json(tmp_path / "gates.json")["arms"]) == {"hidden", "timing", "causal"}
