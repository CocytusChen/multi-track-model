import math
from types import SimpleNamespace

import pytest
import torch

from rtstream.p3_data import labels
from smodel.model import chunked_ce, hidden_states
from smodel.train import LossModel, opening_decisions

R, END, THINK, SLEEP = 1, 2, 3, 4
RESET = (END, THINK, SLEEP)


class ToyDecoder(torch.nn.Embedding):
    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


def toy():
    torch.manual_seed(7)
    net = torch.nn.Module()
    net.config = None
    net.model = ToyDecoder(16, 5)
    net.lm_head = torch.nn.Linear(5, 16, bias=False)
    tokens = [9, THINK, SLEEP, 10, R, 11, END, 12, 13]
    mask = [0, 1, 1, 0, 1, 1, 1, 0, 1]
    return net, dict(input_ids=torch.tensor([tokens]), attention_mask=torch.ones(1, len(tokens)),
                     labels=torch.tensor([labels(tokens, mask)]))


def test_open_loss_zero_is_bit_identical():
    net, batch = toy()
    mask = batch['labels'] != -100
    reference = chunked_ce(net.lm_head, hidden_states(net, batch, ms=False)[mask], batch['labels'][mask]).mean()
    ref_grads = torch.autograd.grad(reference, tuple(net.parameters()))
    actual, stats = LossModel(net, ms=False, open_w=0, reply_markers=(R, RESET))(**batch)
    actual_grads = torch.autograd.grad(actual, tuple(net.parameters()))
    assert stats == {'n_tok': int(mask.sum())}
    for a, b in zip((actual.view(1), *actual_grads), (reference.view(1), *ref_grads)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_open_loss_matches_weighted_hand_computation():
    net, batch = toy()
    reference, _ = LossModel(net, ms=False)(**batch)
    weight = 5
    actual, stats = LossModel(net, ms=False, open_w=weight, reply_markers=(R, RESET))(**batch)
    with torch.no_grad():
        p = net.lm_head(net.model(batch['input_ids']).last_hidden_state).softmax(-1)[0, :, R].tolist()
    # Positions predict [t], [sleep], [r], and a model token after the closing marker.
    bce_sum = -math.log(p[3]) - sum(math.log1p(-p[i]) for i in [0, 1, 7])
    hand_extra = weight * bce_sum / 6
    assert float((actual - reference).detach()) == pytest.approx(hand_extra, abs=1e-6)
    assert stats['open_bce'] == pytest.approx((bce_sum, 4))
    assert stats['open_p_pos'] == pytest.approx((p[3], 1))
    assert stats['open_p_neg'] == pytest.approx((p[0] + p[1] + p[7], 3))
    assert stats['open_loss_share'] == pytest.approx((hand_extra, float(actual.detach())))
    grads = torch.autograd.grad(actual, tuple(net.parameters()))
    assert all(g.isfinite().all() for g in grads)


def test_open_decisions_follow_driver_mode_at_predicting_position():
    tokens = [9, THINK, 13, R, 14, SLEEP, 10, 15, R, 14, END, 10, THINK, 8]
    base = [0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
    branch = [0] * 5 + base[5:]
    batch = torch.tensor([tokens, tokens])
    targets = torch.tensor([labels(tokens, m) for m in (base, branch)])
    actual = opening_decisions(batch, targets, R, RESET)
    assert [row.nonzero().flatten().tolist() for row in actual] == [[0, 1, 2, 6, 7, 11, 12], [6, 7, 11, 12]]


def test_open_loss_handles_an_empty_decision_set():
    net, batch = toy()
    batch['labels'][0, [0, 1, 3, 7]] = -100
    actual, stats = LossModel(net, ms=False, open_w=5, reply_markers=(R, RESET))(**batch)
    expected, _ = LossModel(net, ms=False)(**batch)
    assert torch.equal(actual, expected)
    assert stats['open_bce'] == (0, 0)
    assert all(g.isfinite().all() for g in torch.autograd.grad(actual, tuple(net.parameters())))
