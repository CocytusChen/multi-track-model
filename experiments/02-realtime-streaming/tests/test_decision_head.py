import json
import random

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from analysis.exp02 import decision_head as h0
from rtstream.format import Ids


def test_label_rules():
    label = h0.decision_label
    assert label("R", 24, 124, 140) == 0
    assert label("R", 25, 125, 140) == h0.EXCLUDED
    assert label("R", 49, 149, 140) == h0.EXCLUDED
    assert label("R", 50, 150, 140) == 1
    assert label("R", 75, 175, 140) == 1
    assert label("R", 106, 206, 140) == 1
    assert label("R", 10, 110, 140) == 0
    assert label("R", 52, 152, 140, mid_input=True) == 0
    assert label("R", 30, 130, 140, mid_thought=True) == 0
    assert label("R", 106, 206, 140, mid_thought=True) == 0
    assert label("N", 106, 206, None) == 0
    assert label("explicit", 106, 206, None) == 0


def test_positions_and_reply_priority():
    ids = Ids(t=101, r=102, sleep=103, end=104, sleep_k={}, in_d={0: 105}, wake_k={1: 106}, now_s={})
    # Two input units with a pre-R mid-thought step, followed by a late first opening,
    # an explicit reply close, and a later reply with a teacher-labelled opening.
    seq = [1, 105, 2, ids.t, 4, 5, 6, 105, 7, ids.t, 8, 9, 20, ids.sleep, 106, ids.r,
           21, ids.end, 106, ids.t, 22, 23, ids.r, 24, ids.end]
    clocks = [0, 10, 10, 10, 11, 12, 13, 30, 30, 30, 31, 32, 33, 70, 120, 120,
              121, 122, 130, 130, 131, 132, 133, 134, 135]
    spec = dict(id="item", units=["question continued", " here."])
    arrivals = [(10, 0, 0), (30, 0, 1)]
    model = [i not in {0, 1, 2, 7, 8, 14, 18} for i in range(len(seq))]
    result = h0.collect_positions(spec, seq, model, clocks, arrivals, 1, 136, ids, lambda t: t == 5,
                                  lambda t: t < 100, {})
    tagged = {p.index: p for p in result}
    assert tagged[3].type == "after_input"
    assert (tagged[5].type, tagged[5].label, tagged[5].phase) == ("mid_thought", 0, "pre_R")
    assert tagged[6].type == "thought_boundary"
    assert (tagged[11].type, tagged[11].label, tagged[11].phase) == ("mid_thought", 0, "post_R")
    assert (tagged[13].type, tagged[13].in_loss) == ("thought_end", False)
    assert (tagged[15].type, tagged[15].label, tagged[15].silence) == ("wake", 1, 90)
    assert tagged[16].type == "inside_reply" and not tagged[16].in_loss
    assert tagged[18].type == "after_reply_end" and tagged[25].type == "after_reply_end"
    assert (tagged[19].type, tagged[19].label, tagged[19].at_wake) == ("reply_segment", 0, True)
    assert (tagged[21].type, tagged[21].label) == ("mid_thought", 0)
    assert (tagged[22].type, tagged[22].label) == ("reply_segment", 1)


def test_sampling_and_item_split():
    positions = [h0.Position(i, "mid_thought" if i < 80 else "wake", i, i, "N", "pre_R", 0, True, False, True)
                 for i in range(250)]
    sample = h0.sample_positions(positions, random.Random(0))
    assert len(sample) == 64 and sum(p.type == "mid_thought" for p in sample) <= 16
    assert sample == h0.sample_positions(positions, random.Random(0))
    export = [f"spec/{i}" for i in range(20)]
    rollout = [f"spec/{i}" for i in range(10, 30)]
    split = h0.item_splits(export + rollout)
    assert len(split) == 30 and sum(v == "heldout" for v in split.values()) == 6
    assert split == h0.item_splits(rollout + list(reversed(export)))
    assert all(split[a] == split[b] for a, b in zip(export[10:], rollout[:10], strict=True))


def test_offset_gradient_matches_finite_differences():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(11, 5))
    offset, anchor, w = rng.normal(size=11), rng.normal(size=5), rng.normal(size=5)
    y = np.array([0] * 8 + [1] * 3)
    weights = h0.class_weights(y, np.float64)

    def loss(w):
        return h0.offset_logistic(w, x, offset, y, weights, anchor, .08)

    _, grad = loss(w)
    eps = 1e-6 * np.eye(len(w))
    approx = [(loss(w + e)[0] - loss(w - e)[0]) / 2e-6 for e in eps]
    np.testing.assert_allclose(grad, approx, atol=1e-8, rtol=1e-8)


def test_extraction_matches_full_qwen_head(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    monkeypatch.setattr(h0, "R_ID", 3)
    config = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    model = Qwen3ForCausalLM(config).eval()
    seq = torch.tensor([[2, 5, 7, 9, 6]])
    index = torch.tensor([1, 3])
    with torch.inference_mode():
        full = model(seq, output_hidden_states=True)
        hidden, log_s, prob = h0.row_features(model, seq[:, :4], index)
    expected = full.logits[0, index].float()
    torch.testing.assert_close(hidden, full.hidden_states[-1][0, index])
    torch.testing.assert_close(log_s, expected[:, torch.arange(16) != 3].logsumexp(-1))
    torch.testing.assert_close(prob, expected.softmax(-1)[:, 3])


def test_gate_computation():
    data = dict(silence=[28, 30, 60, 60, 1, 1, 1, 1, 1, 80], policy=["R", "N", "R", "N"] + ["N"] * 6,
                type=["wake"] * 4 + ["mid_thought", "inside_reply", "after_reply_end",
                                     "reply_segment", "reply_segment", "reply_segment"],
                at_wake=[True] * 4 + [False] * 5 + [True],
                before_first_open=[True] * 5 + [False] * 5,
                phase=["post_R", "pre_R", "post_R"] + ["pre_R"] * 7,
                label=[-1, 0, 1, 0, 0, -2, -2, 1, 0, 0],
                p_bt=[.01, .1, .6, .05, .02, .10, .05, .4, .55, .4])
    arrays = {k: np.array(v) for k, v in data.items()}
    new = np.array([.8, .01, .9, .01, .01, .21, .03, .7, .3, .9])
    report = h0.gate_metrics(arrays, new)
    assert all(report[k]["passed"] for k in h0.REQUIRED_GATES)
    assert report["short_silence_auc"]["h0"] == 1
    assert report["short_silence_auc"]["bt"] == .5
    assert report["short_silence_auc"]["n_r"] == 2  # includes the R position excluded from fit
    assert report["wake_hazard"]["n_wake"]["n"] == 2
    assert report["off_label"]["inside_reply"]["delta"] == pytest.approx(.11)
    assert report["off_label"]["after_reply_end"]["delta"] == pytest.approx(-.02)
    assert report["off_label"]["reply_segment_accuracy"]["h0"] == pytest.approx(2 / 3)
    assert report["off_label"]["reply_segment_accuracy"]["bt"] == pytest.approx(1 / 3)
    new[[0, 1, 2, 4]] = [.001, .2, .5, .04]
    report = h0.gate_metrics(arrays, new)
    assert not any(report[k]["passed"] for k in h0.REQUIRED_GATES)
    empty = h0.gate_metrics({k: v[:0] for k, v in arrays.items()}, new[:0])
    assert not any(empty[k]["passed"] for k in h0.REQUIRED_GATES)


def test_checkpoint_writer(tmp_path):
    base = tmp_path / "bt"
    base.mkdir()
    shape = (h0.R_ID + 2, 4)
    head = torch.ones(shape, dtype=torch.bfloat16)
    tensors = {h0.HEAD: head, h0.EMBED: head.clone(), "model.norm.weight": torch.tensor([0., -0., float("nan")])}
    save_file(tensors, base / "model.safetensors")
    config = dict(model_type="qwen3", tie_word_embeddings=True, vocab_size=shape[0])
    (base / "config.json").write_text(json.dumps(config))
    (base / "DONE").write_text("BT done")
    dest = tmp_path / "bt_h0/final"
    row = np.array([.333, -1.7, 4.1, 5.], dtype=np.float32)
    gates = {name: dict(passed=True) for name in h0.REQUIRED_GATES}
    gates.update(passed=True, w_sha256="fixture", bt_row_sha256=h0.array_digest(h0.bt_row(base)))
    with pytest.raises(ValueError, match="all three"):
        h0.write_checkpoint(base, dest, row, dict(gates, wake_hazard={"passed": False}), "fixture")
    assert not dest.exists()
    h0.write_checkpoint(base, dest, row, gates, "fixture")
    after = load_file(dest / "model.safetensors")
    assert torch.equal(after[h0.HEAD][h0.R_ID], torch.from_numpy(row).to(torch.bfloat16))
    got = after[h0.HEAD].view(torch.int16)
    orig = head.view(torch.int16)
    assert torch.where((got != orig).any(dim=1))[0].tolist() == [h0.R_ID]
    for key in tensors.keys() - {h0.HEAD}:
        assert tensors[key].view(torch.uint8).numpy().tobytes() == after[key].view(torch.uint8).numpy().tobytes()
    assert json.loads((dest / "config.json").read_text()) == dict(config, tie_word_embeddings=False)
    assert json.loads((base / "config.json").read_text()) == config
    assert json.loads((dest / "DONE").read_text())["w_sha256"] == "fixture"
    assert torch.equal(load_file(base / "model.safetensors")[h0.HEAD], head)
