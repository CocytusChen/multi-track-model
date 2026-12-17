from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head_arrival as e, decision_head_arrival_index as idx
from analysis.exp02 import decision_head_layer_extract as lx
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE


def test_arrival_index_and_gather_before_input_and_after_reply():
    markers = SimpleNamespace(in_d={0: 100}, now_s={}, wake_k={})
    ids = [9, 10, 100, 11, 101, 12, 100, 13, 14, 102, 15, 100, 16, 17, 18]
    model_steps = {1, 4, 5, 8, 9, 10, 13, 14}
    roles = ["model" if i in model_steps else "env" for i in range(len(ids))]
    clocks = [0, 0, 10, 10, 10, 11, 12, 12, 12, 13, 14, 15, 15, 15, 16]
    decisions = [1, 4, 10, 13, 14]
    anchors = idx.arrival_indices(ids, roles, clocks, 1, decisions, markers)
    # Index 8 is the decision right after input during a reply. The listening
    # position at index 10 uses it instead of the earlier listening state.
    assert anchors == [-1, 4, 8, 13, 13]
    stored, extra, missing = idx.gather_references(decisions, anchors)
    assert stored == [-1, 1, -1, 3, 3]
    assert extra == [-1, -1, 0, -1, -1] and missing == [8]
    x = np.arange(10, dtype=np.float16).reshape(5, 2)
    result = e.gather_arrivals(np.arange(5), np.array(stored), np.array(extra), x, np.array([[80, 81]]))
    np.testing.assert_array_equal(result, [[0, 0], [2, 3], [80, 81], [6, 7], [6, 7]])
    with pytest.raises(ValueError, match="supplemental extraction"):
        e.gather_arrivals(np.arange(5), np.array(stored), np.array(extra), x, None)


def test_absolute_after_reply_gate_uses_trace_products():
    data = dict(item=np.array(["a", "a", "b"]), target=np.array([PROBE, PROBE, SURVIVE]),
                immediate_after_reply=np.array([True, True, True]), p_bt=np.array([.00001, .00001, .9]))
    points = ["a", "b", "empty"]
    metrics = dict(too_early=2.0, mid=2.0, post_r_wake=.9, auc=.98,
                   **e.reopen_metrics(data, np.array([.01, .01, 1.]), points))
    assert metrics["reopen_n_probes"] == 2 and metrics["reopen_n_traces"] == 3
    assert metrics["reopen_pct"] == pytest.approx((1 - .99**2) * 100 / 3)
    assert metrics["reopen_ratio"] > 2 and e.gate_flags(metrics)["reopen_pct"]
    metrics.update(e.reopen_metrics(data, np.array([.02, .02, 0]), points))
    assert metrics["reopen_pct"] == pytest.approx((1 - .98**2) * 100 / 3)
    assert not e.gate_flags(metrics)["reopen_pct"]


def test_layer_join_rejects_reordered_rows_even_with_matching_shape():
    frozen = dict(source=np.array(["rollout", "export"]), item=np.array(["x", "x"]),
                  index=np.array([4, 4]), clock=np.array([100, 100]), split=np.array(["fit", "fit"]))
    extra = {f"extra_{k}": v[:1] for k, v in frozen.items()}
    index = dict(frozen, **extra)
    layer = dict(frozen, **extra, h=np.zeros((2, 3), dtype=np.float16),
                 extra_h=np.ones((1, 3), dtype=np.float16))
    hidden, supplement = lx.verify_layer_shard(layer, frozen, index, 3)
    assert hidden.shape == (2, 3) and supplement.shape == (1, 3)
    with pytest.raises(ValueError, match="join mismatch for source"):
        lx.verify_layer_shard(dict(layer, source=frozen["source"][::-1]), frozen, index, 3)
    with pytest.raises(ValueError, match="join mismatch for extra_index"):
        lx.verify_layer_shard(dict(layer, extra_index=np.array([5])), frozen, index, 3)


@pytest.mark.parametrize("display, free, passes", [(34, 34, False), (35, 34.9, False), (35, 35, True)])
def test_disk_guard_checks_reported_and_exact_free_space(monkeypatch, display, free, passes):
    seen = []

    def df(command, *, text):
        seen.append(command)
        return f"Avail\n{display}G\n"

    monkeypatch.setattr(lx.subprocess, "check_output", df)
    monkeypatch.setattr(lx.shutil, "disk_usage", lambda _: SimpleNamespace(free=free * lx.GIB))
    if passes:
        assert lx.disk_guard("/work/experiment") == 35
    else:
        with pytest.raises(RuntimeError, match="35 GiB free"):
            lx.disk_guard("/work/experiment")
    assert seen == [["df", "-BG", "--output=avail", "/work/experiment"]]


def test_cpu_toy_layer_capture_preserves_decision_and_extra_prefix_indices():
    class Add(torch.nn.Module):
        def forward(self, hidden):
            return hidden + 1

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Add() for _ in range(28))

        def forward(self, ids, *, use_cache):
            hidden = ids.unsqueeze(-1).float()
            for layer in self.layers:
                hidden = layer(hidden)
            return SimpleNamespace(last_hidden_state=hidden + 100)

    row = dict(source="rollout", item="x", split="fit", ids=[1, 2, 3, 4],
               positions=[dict(index=2, clock=20), dict(index=4, clock=40)])
    index = dict(source=np.array(["rollout"] * 2), item=np.array(["x"] * 2), split=np.array(["fit"] * 2),
                 index=np.array([2, 4]), clock=np.array([20, 40]), extra_row=np.array([-1, 0]),
                 extra_source=np.array(["rollout"]), extra_item=np.array(["x"]), extra_split=np.array(["fit"]),
                 extra_index=np.array([3]), extra_clock=np.array([30]))
    result = dict(lx.extract_shard(SimpleNamespace(model=Decoder()), [row], index,
                                   {"L14", "L21", "last"}, 1, "cpu"))
    np.testing.assert_array_equal(result["L14"]["h"].ravel(), [16, 18])
    np.testing.assert_array_equal(result["L21"]["h"].ravel(), [23, 25])
    np.testing.assert_array_equal(result["L14"]["extra_h"].ravel(), [17])
    np.testing.assert_array_equal(result["L21"]["extra_h"].ravel(), [24])
    np.testing.assert_array_equal(result["last"]["extra_h"].ravel(), [131])
