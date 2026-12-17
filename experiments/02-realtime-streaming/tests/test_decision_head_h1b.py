import math

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head_h1b as h1b, decision_head_h1b_tags as tags, timing_eval as ev
from analysis.exp02 import timing_policy as policy
from analysis.exp02.decision_head_h1 import OVERDUE, SURVIVE, WINDOW


def test_eval_early_boundaries_and_active_onset():
    spec = dict(id="fixture", units=["Wait.", " Another unit.", " Can you answer?"],
                wait_window=[0, 1], wait_rule="A",
                events=[dict(anchor="reply_end", label="irrelevant")])
    arrivals = [(10, 0, 0), (50, 0, 1), (500, 0, 2), (570, 1, 0)]
    states = list(policy.states(spec, arrivals, {}, end=1100, threshold=.5))
    nulls = ev.null_intervals(spec, arrivals, states, end=1100)
    clocks = [0, 10, 449, 450, 524, 525, 580, 970]
    scores = list(ev.opening_flags(spec, arrivals, states, nulls, [(t, "") for t in clocks],
                                   include_context=True))
    assert [s["state_present"] for s in scores] == [False] + [True] * 7
    assert [s["kind"] for s in scores] == ["N", "explicit", "N", "N", "R", "R", "N", "N"]
    assert [s["onset"] for s in scores] == [0, 10, 50, 50, 500, 500, 570, 570]
    expected = [True, False, True, False, True, False, True, False]
    assert [s["too_early"] for s in scores] == expected
    assert ev.is_too_early(*(np.array([s[key] for s in scores]) for key in
                             ("state_present", "kind", "elapsed", "checkin"))).tolist() == expected
    checkin, = ev.opening_flags(spec, arrivals, states, nulls, [(580, "I'm here when you're ready.")],
                                include_context=True)
    assert checkin["checkin"] and checkin["too_early"]
    data = {k: np.array([s[k] for s in scores]) for k in tags.TAG_KEYS}
    data.update(item=np.repeat("trace", len(clocks)), clock=np.array(clocks))
    metrics = h1b.hazard_metrics(data, np.repeat(.1, len(clocks)), ["trace", "empty"])
    assert metrics["too_early"] == pytest.approx(50 * (1 - .9**4))
    assert metrics["null_violation"] == pytest.approx(5.)
    assert metrics["opening_n_after_8s"] == pytest.approx(50 * (1 - .9**2))


def test_overdue_joins_window_into_one_event_and_matches_first_open_enumeration():
    targets = np.array([SURVIVE, WINDOW, WINDOW, OVERDUE, OVERDUE, SURVIVE])
    survives, windows = h1b.target_windows(targets, np.array([-1, 0, 0, -1, -1, -1]),
                                            np.array([24, 25, 75, 76, 80, 90]),
                                            np.array([24, 25, 75, 76, 80, -1]))
    assert np.flatnonzero(survives).tolist() == [0, 5]
    assert [w.tolist() for w in windows] == [[1, 2, 3, 4]]
    batch = h1b.pack([h1b.Episode(np.arange(6), np.flatnonzero(survives), windows, "rollout")])
    p = torch.tensor([.1, .2, .3, .4, .5, .1], requires_grad=True)
    got = h1b.normalized_loss(p.logit(), batch.survival, batch.survival_episode, batch.windows,
                             batch.window_episode, batch.factors)
    hazards = [.2, .3, .4, .5]
    event = sum(h * math.prod(1 - earlier for earlier in hazards[:i]) for i, h in enumerate(hazards))
    assert got.item() == pytest.approx(-math.log(.9 * event * .9) / 3)
    got.sum().backward()
    assert p.grad.isfinite().all() and (p.grad[1:5] < 0).all()


def test_episode_normalization_for_different_lengths():
    batch = h1b.pack([h1b.Episode(np.arange(2), np.arange(2), [], "export"),
                      h1b.Episode(np.arange(2, 402), np.arange(400), [], "rollout")])
    p = torch.cat((torch.full((2,), .1), torch.full((400,), .2)))
    nll = h1b.normalized_loss(p.logit(), batch.survival, batch.survival_episode, batch.windows,
                              batch.window_episode, batch.factors)
    assert nll.tolist() == pytest.approx([-math.log(.9), -math.log(.8)], rel=1e-5)
    assert nll.mean().item() == pytest.approx(-.5 * (math.log(.9) + math.log(.8)), rel=1e-5)


def test_summed_episode_nll_matches_brute_force():
    # One R window extends through its overdue step, followed by a check-in window.
    survival, windows = h1b.target_windows(
        np.array([SURVIVE, WINDOW, OVERDUE, SURVIVE, WINDOW, WINDOW]),
        np.array([-1, 0, -1, -1, 1, 1]), np.array([24, 25, 76, 80, 400, 450]),
        np.array([24, 25, 76, -1, -1, -1]))
    batch = h1b.pack([h1b.Episode(np.arange(6), np.flatnonzero(survival), windows, "rollout"),
                      h1b.Episode(np.arange(6, 9), np.arange(3), [], "export")])
    p = torch.tensor([.1, .2, .4, .1, .3, .5, .2, .3, .4], dtype=torch.float64, requires_grad=True)
    indices = (batch.survival, batch.survival_episode, batch.windows, batch.window_episode, batch.factors.double())
    actual = h1b.normalized_loss(p.logit(), *indices, episode_norm="none")
    r_event = .2 + (1 - .2) * .4
    checkin = .3 + (1 - .3) * .5
    expected = [-math.log(.9 * r_event * .9 * checkin), -math.log(.8 * .7 * .6)]
    assert actual.tolist() == pytest.approx(expected)
    assert actual.mean().item() == pytest.approx(sum(expected) / 2)
    torch.testing.assert_close(h1b.normalized_loss(p.logit(), *indices), actual / batch.factors)
    actual.mean().backward()
    assert p.grad.isfinite().all() and (p.grad[1:3] < 0).all()


def test_linear_matches_h0b_hazard_at_init():
    w = np.array([.1, -.8, 1.4], dtype=np.float32)
    hidden = torch.tensor([[.3, .4, -.1], [1.4, -.2, -1.6]])
    log_s = torch.tensor([1., 2.])
    head = h1b.OffsetLinear(w, len(w))
    expected = (hidden @ torch.from_numpy(w) - log_s).sigmoid()
    torch.testing.assert_close(head(hidden, log_s).sigmoid(), expected)
    with_timing = h1b.OffsetLinear(w, len(w) + 1)
    x = torch.column_stack((hidden, torch.tensor([20., -10.])))
    torch.testing.assert_close(with_timing(x, log_s).sigmoid(), expected)


def test_causal_feature_allowlist_and_join_provenance():
    assert h1b.CAUSAL_FIELDS == ("silence", "segment_elapsed", "position_type", "prefix_mid_sentence")
    feature_input = dict(silence=np.array([-1, 25]), segment_elapsed=np.array([0, 75]),
                         position_type=np.array([0, 1]), prefix_mid_sentence=np.array([False, True]))
    assert h1b.causal_features(feature_input).shape == (2, 9)
    rows = dict(source=["export", "export"], item=["x", "x"], clock=[0, 0], index=[12, 13],
                split=["fit", "fit"])
    assert tags.verify_identity(rows, rows) == tags.identity_digest(rows)
    with pytest.raises(ValueError, match="join failed for index"):
        tags.verify_identity(rows, dict(rows, index=[13, 12]))


@pytest.mark.parametrize("eligible_count", [1, 2])
def test_capped_overdue_nll_matches_brute_force(eligible_count):
    target = np.array([SURVIVE, WINDOW, WINDOW, OVERDUE, OVERDUE, OVERDUE])
    w = np.array([-1, 0, 0, -1, -1, -1])
    elapsed = np.array([24, 25, 75, 76, 125 if eligible_count == 2 else 126, 127])
    survives, windows, overdue, weight = h1b.capped_targets(target, w, elapsed)
    assert overdue.tolist() == list(range(3, 3 + eligible_count))
    assert weight == 1 / eligible_count
    episode = h1b.Episode(np.arange(len(target)), np.flatnonzero(survives), windows, "rollout", overdue, weight)
    batch = h1b.pack([episode])
    p = torch.tensor([.1, .2, .4, .3, .7, .05], requires_grad=True)
    actual = h1b.normalized_loss(p.logit(), batch.survival, batch.survival_episode, batch.windows,
                                 batch.window_episode, batch.factors, episode_norm="none", overdue=batch.overdue)
    event = .2 + (1 - .2) * .4
    expected = -math.log(.9 * event) - weight * sum(math.log(x) for x in [.3, .7][:eligible_count])
    assert actual.item() == pytest.approx(expected)
    actual.sum().backward()
    assert p.grad[3].item() < 0
    assert p.grad[5].item() == 0


def test_checkin_does_not_fund_an_overdue_r_term():
    survives, windows, overdue, weight = h1b.capped_targets(
        np.array([WINDOW, OVERDUE]), np.array([0, -1]), np.array([-1, 76]))
    assert not survives.any()
    assert [w.tolist() for w in windows] == [[0]]
    assert overdue.tolist() == [1]
    assert weight == 0
