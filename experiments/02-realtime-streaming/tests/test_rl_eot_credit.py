from functools import partial
from statistics import mean, pstdev

import pytest
import torch

from rtstream import p4_grpo, p5_reward


R, T, END, WORD = 1, 2, 3, 4
FIXED = partial(p5_reward.combine, lam_e=.3)
TOKEN = dict(r_id=R, end_id=END, reply_markers={R, T, END}, lam_e=.3, lam_s=.05, lam_l=.2,
             c_open=.05, expected_early=False, timing_scale="raw_early")


def rollout(gid, opening=None, *, task="dolly", content=False, stub=False, score=1., episode_end=300):
    schedule = [(0, 0, "env", False), (10, T, "model", True),
                (11, WORD, "model", True), (100, 0, "env", False)]
    if opening not in (100, 101):
        schedule.append((101, T, "model", True))
    if opening is not None:
        schedule += [(opening, R, "model", True), (opening + 1, WORD, "model", False),
                     (opening + 2, END, "model", False),
                     (opening + 3, T, "model", True), (opening + 4, WORD, "model", True)]
    clock, ids, roles, mask = map(list, zip(*sorted(step for step in schedule if step[0] <= episode_end)))
    split = [i for i, flag in enumerate(mask) if flag]
    return dict(gid=gid, spec=dict(task=task), ids=ids, roles=roles, clock_at=clock,
                split=split, split_p=[.25] * len(split), episode_end=episode_end,
                gen=[role == "model" for role in roles],
                terms=dict(cell=task, task=task, s_task=score if opening is not None else -.3,
                           s_event=0., retract=False, talkover=False, no_reply=opening is None,
                           E_content=int(content), E_stub=int(stub), L=v6_latency(task, opening, score),
                           main_last=100, first_open=opening))


def v6_latency(task, opening, score):
    """The v6 latency term as p5_reward.score gives it: 0 without an answer; else the ramp from the end (main_last
    100) to the answer, here the opening. Early openings keep this value; token credit must zero it (review 3 Dec)."""
    if opening is None or score < 0:
        return 0.
    delay = max(0., (opening - 100) / p5_reward.R)
    return 1 - min(delay, p5_reward.D[task]) / p5_reward.D[task]


def for_class(row, label):
    return [adv for k, adv in zip(row["token_classes"], row["token_adv"]) if k == label]


@pytest.mark.parametrize("batch", [None, .3])
@pytest.mark.parametrize("suppress_latency", [False, True])
def test_legacy_advantage_tensor_and_loss_bits(batch, suppress_latency):
    rows = [rollout(i // 4, opening, content=opening == 30, stub=opening == 50, score=i % 3 / 2)
            for i, opening in enumerate([30, 50, 105, None] * 4)]
    rewards, expected = [], []
    early = [d["terms"]["E_content"] for d in rows]
    for d, e in zip(rows, early):
        t = d["terms"]
        latency = 0. if e and (batch is not None or suppress_latency) else t["L"]
        rewards.append(t["s_task"] + t["s_event"] - (0. if batch is not None else .3) * e
                       - .05 * t["E_stub"] + .2 * latency - .2 * t["retract"] - .3 * t["talkover"])
    for i, reward in enumerate(rewards):
        group = rewards[i // 4 * 4:i // 4 * 4 + 4]
        a = (reward - mean(group)) / max(pstdev(group), .1)
        if batch is not None:
            a += -batch * (early[i] - mean(early)) / max(pstdev(early), .1)
        expected.append(a)
    actual, *_ = p4_grpo.advantages(rows, None, FIXED, batch_econtent=batch,
                                    no_latency_for_early_content=suppress_latency, credit="rollout")
    assert [d["r"].hex() for d in actual] == [r.hex() for r in rewards]
    assert [d["adv"].hex() for d in actual] == [a.hex() for a in expected]
    reference = torch.cat([torch.full((sum(d["gen"][1:]),), a, device="cpu") for d, a in zip(rows, expected)])
    tensor = p4_grpo.advantage_tensor(actual, "cpu", "rollout")
    assert torch.equal(tensor.view(torch.int32), reference.view(torch.int32))
    lp = torch.linspace(-5, -.2, len(reference))
    assert (-(tensor * lp).sum() / len(lp)).item().hex() == (-(reference * lp).sum() / len(lp)).item().hex()


def test_opening_credit_signs_and_alignment():
    rows = [rollout(0), rollout(0, 30, content=True), rollout(0, 40, stub=True),
            rollout(0, 100), rollout(0, 201, score=.5)]
    stats = {}
    actual, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token", token_options=TOKEN, v6_stats=stats)
    silent, early, stub, prompt, slow = actual
    assert for_class(silent, "pre_end_wait") == [0., 0.]
    assert for_class(silent, "post_end_wait")[0] < 0
    assert silent["r"] == 0. and silent["post_return"] == -.3
    assert for_class(early, "early_r") == [-.35]
    assert for_class(stub, "early_r") == [-.1]
    assert early["terms"]["L"] == stub["terms"]["L"] == 0.
    assert prompt["terms"]["L"] == 1.
    assert for_class(prompt, "post_end_r")[0] > for_class(slow, "post_end_r")[0]
    assert for_class(slow, "post_end_wait") == for_class(slow, "post_end_r")
    assert for_class(early, "early_reply") == [early["adv"] - .3] * 2
    assert for_class(prompt, "content") == [prompt["adv"]] * 2
    assert for_class(early, "later") == [early["adv"]] * 3
    assert stats["post_end_baseline"]["dolly"]["n"] == 3
    tensor = p4_grpo.advantage_tensor(actual, "cpu", "token")
    assert tensor.tolist() == pytest.approx([a for d in actual for a in d["token_adv"]])
    log, situations = p4_grpo.token_credit_stats(actual)
    assert log["adv_by_class"]["early_r"] == dict(n=2, mean=pytest.approx(-.225))
    assert 0 < log["decision_abs_adv_share"] < 1
    assert situations["pre_end"]["p50"] == situations["post_end"]["p90"] == .25


@pytest.mark.parametrize("n", [15, 16])
def test_post_end_family_baseline_cutoff(n):
    rows = [rollout(0, task="gsm8k"), rollout(0, 100, task="gsm8k"),
            *[rollout(1, 200, task="null") for _ in range(n - 2)],
            rollout(1, 30, content=True, task="gsm8k"), rollout(1, task="gsm8k", episode_end=50),
            *[rollout(2, 100, task="dolly") for _ in range(16)]]
    stats = {}
    rows, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token", token_options=TOKEN, v6_stats=stats)
    family = stats["post_end_baseline"]["math"]
    assert family["n"] == n
    assert family["fallback"] is (n < 16)
    # The prompt/silent group alone has mean -.05, std .25.
    reference = -.3 + .05 if n < 16 else -.3 - family["mean"]
    scale = .25 if n < 16 else max(.1, family["std"])
    assert for_class(rows[0], "post_end_wait") == [pytest.approx(reference / scale)]


@pytest.mark.parametrize("n", [15, 16])
def test_batch_econtent_applies_only_to_first_early_reply(n):
    rows = [rollout(0, 30, content=True), *[rollout(0, 100) for _ in range(n - 1)]]
    rows, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token", token_options=TOKEN, batch_econtent=.3)
    penalty = -.3 if n < 16 else -.3 * (1 - 1 / n) / pstdev([1] + [0] * (n - 1))
    assert for_class(rows[0], "early_r") == [-.35]
    assert for_class(rows[0], "early_reply") == pytest.approx([penalty, penalty])
    assert for_class(rows[0], "later") == [0., 0., 0.]
    assert for_class(rows[1], "content") == [0., 0.]


def test_expected_early_loss_only_differentiates_pre_end_split():
    rows = [rollout(0, 30, content=True), rollout(0, 30, stub=True), rollout(0, 101)]
    rows, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token",
                                  token_options=dict(TOKEN, expected_early=True))
    assert for_class(rows[0], "early_r") == for_class(rows[1], "early_r") == [0.]
    assert rows[0]["expected_early_cost"] == .25
    labels = [label for d in rows for label in d["token_classes"]]
    logits = torch.zeros(len(labels), requires_grad=True)
    p = (logits - 1).sigmoid()
    loss = p4_grpo.expected_early_loss(p.log(), rows, 2., len(labels))
    ref = sum(.25 * ((logits[i] - 1) / 2).sigmoid() for i, label in enumerate(labels)
              if label in ("pre_end_wait", "early_r")) / len(labels)
    actual_grad, = torch.autograd.grad(loss, logits)
    expected_grad, = torch.autograd.grad(ref, logits)
    assert loss.item() == pytest.approx(ref.item())
    assert torch.allclose(actual_grad, expected_grad)


def test_rollout_latency_flag_includes_empty_opening_and_stub():
    rows = [rollout(0, 20, stub=True), rollout(0, 40), rollout(0, 100)]
    actual, *_ = p4_grpo.advantages(rows, None, FIXED, latency_post_end_only=True)
    assert [d["terms"]["L"] for d in actual] == [0., 0., 1.]


def test_token_credit_latency_needs_an_answer():
    """Review 3 Dec: a fast post-end opening without an answer earns no latency under token credit."""
    empty = rollout(0, 100, score=-.3)
    answered = rollout(0, 100)
    rows, *_ = p4_grpo.advantages([empty, answered], None, FIXED, credit="token", token_options=TOKEN)
    assert rows[0]["terms"]["L"] == 0. and rows[1]["terms"]["L"] == 1.
    assert for_class(rows[0], "post_end_r")[0] < for_class(rows[1], "post_end_r")[0]


def test_shared_timing_scale_divides_the_early_cost_by_the_post_end_std():
    """Smoke review (3 Dec): the early-[r] cost uses the same family post-end std as the post-end advantage."""
    rows = [rollout(0), rollout(0, 30, content=True), rollout(0, 40, stub=True), rollout(0, 100), rollout(0, 201, score=.5)]
    raw, *_ = p4_grpo.advantages([dict(d) for d in rows], None, FIXED, credit="token", token_options=TOKEN)
    stats = {}
    shared, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token",
                                    token_options=dict(TOKEN, timing_scale="shared"), v6_stats=stats)
    s = max(stats["post_end_baseline"]["dolly"]["std"], .1)
    assert for_class(shared[1], "early_r") == [pytest.approx(-.35 / s)]
    assert for_class(shared[2], "early_r") == [pytest.approx(-.1 / s)]
    for a, b in zip(raw, shared):
        for label in ("post_end_wait", "post_end_r", "pre_end_wait", "content", "later", "early_reply"):
            assert for_class(a, label) == pytest.approx(for_class(b, label))


def test_open_push_signs():
    """logged first-order push toward [r] per region; an early [r] pushes pre-end down, a no-reply
    rollout's post-end waits push post-end up."""
    rows = [rollout(0), rollout(0, 30, content=True), rollout(0, 100), rollout(0, 201, score=.5)]
    actual, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token", token_options=TOKEN)
    log, _ = p4_grpo.token_credit_stats(actual)
    assert log["open_push"]["pre_end"] < 0
    assert log["open_push"]["ratio_post_to_pre"] == pytest.approx(abs(log["open_push"]["post_end"])
                                                                   / abs(log["open_push"]["pre_end"]), abs=1e-3)


def test_expected_early_push_is_logged_with_lambda_pre():
    """Option B : the dense expected-cost term pushes pre-end P([r]) down, scaled by lambda_pre."""
    rows = [rollout(0, 30, content=True), rollout(0, 30, stub=True), rollout(0, 101)]
    rows, *_ = p4_grpo.advantages(rows, None, FIXED, credit="token", token_options=dict(TOKEN, expected_early=True))
    log1, _ = p4_grpo.token_credit_stats(rows, 1.0)
    log4, _ = p4_grpo.token_credit_stats(rows, 4.0)
    assert log1["open_push"]["pre_end"] < 0
    assert log4["open_push"]["pre_end"] == pytest.approx(4 * log1["open_push"]["pre_end"], rel=1e-3)
