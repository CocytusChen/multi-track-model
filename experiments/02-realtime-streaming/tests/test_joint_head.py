import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from rtstream.checkpoint import load_hf
from analysis.exp02 import decision_head_joint as offline
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE, WINDOW, listening_positions
from analysis.exp02.decision_head_layer_extract import extract_shard
from rtstream.decision_head_h1 import DecisionMLP, R_ID, hidden_head_logits, load_head, replace_reply_logit
from rtstream.format import Ids
from smodel import joint_head_data as data, train_joint_head as joint
from smodel.masks import single_collate
from smodel.train import LossModel, P2Dataset

CPU = torch.device("cpu")


def tiny_model(layers=2):
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         tie_word_embeddings=True, use_cache=False)
    return Qwen3ForCausalLM(config)


def examples():
    trace = dict(ids=[1, 2, 3, 4, 5], spec=dict(id="roll"))
    roll = data.rollout_row(trace, [(2, 0, SURVIVE, -1, 0), (3, 0, WINDOW, 0, 25)])
    export = dict(id="teach", provenance=dict(spec_id="teach", source="fixture"),
                  input_ids=[19, 20, 13, 21], model=[0, 1, 1, 1])
    teacher = data.teacher_row(export, [(2, 0, SURVIVE, -1, 0), (3, 0, WINDOW, 0, 25)])
    return roll, teacher


def test_rollout_gradient_only_through_survival():
    model = tiny_model(22)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    head = DecisionMLP(16)
    roll, teacher = examples()
    batch = data.collate([roll, teacher], 0)
    assert (batch.tokens["labels"][0] == -100).all()
    ce, s, n = joint.losses(model, head, batch, CPU, "L21")
    assert n == 3 and batch.tokens["labels"][1, 1] == 13
    ce.backward(retain_graph=True)
    embed = model.get_input_embeddings().weight
    # Tied embeddings also predict the softmax, so inspect the decoder input's gradient
    # separately to establish that CE cannot use the rollout row.
    states = []
    handle = model.model.embed_tokens.register_forward_hook(lambda m, x, y: states.append(y))
    try:
        separate_ce, _, _ = joint.losses(model, head, batch, CPU, "L21", survival=False)
    finally:
        handle.remove()
    hidden_grad, = torch.autograd.grad(separate_ce, states[0])
    assert not hidden_grad[0].count_nonzero() and hidden_grad[1].count_nonzero()
    assert model.model.layers[21].self_attn.q_proj.weight.grad is not None
    model.zero_grad(set_to_none=True)
    s.backward()
    assert embed.grad[1:4].abs().sum() > 0
    assert model.model.layers[20].self_attn.q_proj.weight.grad is not None
    assert model.model.layers[21].self_attn.q_proj.weight.grad is None
    rollout_ce, rollout_s, n = joint.losses(model, head, data.collate([roll], 0), CPU, "last")
    assert n == 0 and rollout_ce.item() == 0 and not rollout_ce.requires_grad and rollout_s.requires_grad
    with pytest.raises(ValueError, match="nonempty CE mask"):
        data.collate([dict(roll, labels=[1] * 5)], 0)


def test_holdout_both_losses_and_balanced_batches():
    roll, teacher = examples()
    guard = dict(teacher, id="guard", item="held", positions=[])
    data.validate_rows([roll, teacher], {"held"})
    data.validate_rows([guard], {"held"}, guard=True)
    for contaminated in (dict(roll, item="held"), dict(teacher, item="held"), dict(teacher, id="held")):
        with pytest.raises(ValueError, match="hold-out membership"):
            data.validate_rows([contaminated], {"held"})
    with pytest.raises(ValueError, match="no S targets"):
        data.validate_rows([dict(guard, positions=teacher["positions"])], {"held"}, guard=True)
    batches = data.mixed_batches([roll], [dict(teacher, id=str(i)) for i in range(3)], 4)
    assert sorted(map(len, batches)) == [2, 4]
    assert all(sum(r["kind"] == "rollout" for r in b) * 2 == len(b) for b in batches)


def test_taps_match_b34_extractors():
    model = tiny_model(22).eval()
    row = dict(ids=[1, 2, 3, 4, 5], item="x", source="rollout", split="heldout",
               positions=[dict(index=2, clock=5, target=SURVIVE), dict(index=5, clock=9, target=PROBE)])
    primary = offline.heldout_identity([row])
    index = dict(primary, extra_row=np.array([0, 0]))
    index.update({f"extra_{k}": values[:1] for k, values in primary.items()})
    extracted = dict(extract_shard(model, [row], index, {"L21", "last"}, 16, CPU))
    ids = torch.tensor([row["ids"]])
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    with torch.inference_mode():
        final, middle = joint.decoder_states(model, batch, "L21")
        last, tap = joint.decoder_states(model, batch, "last")
        assert torch.equal(tap, last)
        assert torch.equal(last, model.model(ids, use_cache=False).last_hidden_state)
        assert torch.equal(last, final)
    assert np.array_equal(extracted["L21"]["h"], middle[0, [1, 4]].half().numpy())
    assert np.array_equal(extracted["last"]["extra_h"], last[0, [1]].half().numpy())


def test_probe_survives_in_following_episode():
    markers = Ids(t=50, r=51, sleep=52, end=53, sleep_k={}, in_d={0: 54}, wake_k={}, now_s={})
    trace = dict(ids=[1, 51, 2, 53], roles=["env", "model", "model", "model"], clock_at=[0, 2, 3, 4],
                 spec=dict(id="toy", units=["Question?"]), arrivals=[(0, 0, 0)], clock=4, prompt_len=1)
    args = (trace, markers, lambda _: False, lambda token: token < 50, {})
    assert listening_positions(*args)[-1]["target"] == PROBE
    probe = listening_positions(*args, supervise_probes=True)[-1]
    assert (probe["index"], probe["episode"], probe["target"]) == (4, 1, SURVIVE)


def test_calibration_toy_body_norms_and_median():
    body = torch.nn.Linear(1, 1, bias=False)
    head = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        body.weight.fill_(1)
        head.weight.fill_(2)
    x = torch.ones(1, 1)
    cases = ([(2, 1), (12, 2), (60, 10)], [(1, 1), (3, 1), (2, 1)])
    records = []
    for index, pairs in enumerate(cases):
        values = []
        for c, scale in pairs:
            value = c * body(x) if index == 0 else c * head(scale * body(x))
            grad, = torch.autograd.grad(value, body.parameters())
            values.append(dict(loss=value.item(), grad_norm=grad.norm().item()))
        records.append(values)
    result = joint.calibration_result(*records)
    assert result["lambda"] == 2.
    assert result["ce"] == pytest.approx((2 + 12 + 60) / 3)
    assert result["s"] == pytest.approx((2 + 4 + 6) / 3)
    assert result["lambda_s_over_ce"] == pytest.approx(2. * result["s"] / result["ce"])


def test_heldout_guard_saves_and_stops(tmp_path, monkeypatch):
    assert not joint.ce_guard(2., 2.06)
    assert joint.ce_guard(2., 2.061)
    model, head = tiny_model(), DecisionMLP(16)
    guard_values = iter([2.0, 2.061])
    monkeypatch.setattr(joint, "heldout_ce", lambda *args: next(guard_values))
    roll, teacher = examples()
    info = joint.train_epoch(model, head, None, [[roll, teacher]] * 3, [teacher], tmp_path, CPU, "last", .5,
                             micro_batch=2, global_batch=2, guard_interval=1)
    assert info["stopped"] and info["step"] == 1
    assert json.loads((tmp_path / "STOPPED_CE.json").read_text())["heldout_ce"] == 2.061
    assert (tmp_path / "final/config.json").is_file() and (tmp_path / "head.pt").is_file()
    assert not (tmp_path / "DONE").exists()


def test_training_head_round_trip_and_folded_hook_probability(tmp_path):
    norm = dict(mean=torch.linspace(-.2, .2, 16), scale=torch.linspace(.9, 1.2, 16))
    head = DecisionMLP(16, norm)
    model = tiny_model().eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        z = model.model(ids).last_hidden_state[0]
        original = hidden_head_logits(head, z)
    path = tmp_path / "head.pt"
    joint.save_head(path, head, "last")
    loaded, saved = load_head(path, deploy=True)
    assert all(v.dtype == torch.float32 for v in saved["state_dict"].values())
    torch.testing.assert_close(hidden_head_logits(loaded, z), original, rtol=0, atol=0)
    bias = -.75
    fold_path = tmp_path / "head_folded.pt"
    offline.publish_folded(path, fold_path, "last", dict(bias=bias, passed=False), features={"fixture": True})
    folded, folded_meta = load_head(fold_path, deploy=True)
    assert folded_meta["bias"] == bias and not folded_meta["passed"]
    raw = torch.randn(len(z), R_ID + 2, dtype=torch.bfloat16)
    hook_p = replace_reply_logit(raw, hidden_head_logits(folded, z)).softmax(-1)[:, R_ID]
    torch.testing.assert_close(hook_p, (original + bias).sigmoid(), atol=2e-6, rtol=2e-6)
    joint.save_head(path, head, "L21")
    load_head(path)
    with pytest.raises(ValueError, match="last-layer final-norm tap.*L21"):
        load_head(path, deploy=True)


def test_offline_bias_uses_first_rollout_pass_then_normalized_miss():
    def point(bias, early, mid, wake, source="rollout"):
        metrics = dict(too_early=early, mid=mid, post_r_wake=wake, auc=.96, reopen_pct=.2)
        flags = offline.arrival.gate_flags(metrics)
        return dict(bias=bias, source=source, passed=all(flags.values()), gates=flags, metrics=metrics)

    low, first, later = point(-2, 4, 3, .6), point(-1, 10, 3, .75), point(0, 12, 4, .8)
    teacher = point(-2, 4, 3, .8, source="export")
    assert offline.operating_points([later, teacher, low, first]) == (first, -1)
    high = point(0, 15, 3, .8)
    assert offline.operating_points([low, teacher, high]) == (high, 0)


def test_smodel_train_option_off_preserves_bt_ce(tmp_path):
    examples_path = tmp_path / "p2.jsonl"
    row = dict(input_ids=[2, 5, 13, 7], model=[0, 0, 1, 1], token_weights=[9., 8., .5, 1.])
    examples_path.write_text(json.dumps(row) + "\n")
    dataset = P2Dataset(str(examples_path), 8)
    expected_item = dict(input_ids=row["input_ids"], labels=[-100, 13, 7, -100],
                         token_weights=[8., .5, 1., 1.])
    assert dataset[0] == expected_item
    model = tiny_model()
    batch = single_collate([dataset[0]], 0)
    got, stats = LossModel(model, ms=False, open_w=0, ts_w=1)(**batch)
    hidden = model.model(batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
    mask = batch["labels"] != -100
    ce = F.cross_entropy(model.lm_head(hidden[mask]).float(), batch["labels"][mask], reduction="none")
    weights = batch["token_weights"][mask]
    reference = (ce * weights).sum() / weights.sum()
    assert got.detach().numpy().tobytes() == reference.detach().numpy().tobytes()
    assert stats == {"n_tok": 2}


def test_cpu_dry_run(tmp_path):
    model, head = tiny_model(22), DecisionMLP(16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    roll, teacher = examples()
    batches = [[roll, teacher]] * 3
    measured = joint.calibrate(model, head, batches[:2], 0, CPU, "L21")
    report = joint.train_epoch(model, head, None, batches, [teacher], tmp_path, CPU, "L21", measured["lambda"],
                               micro_batch=2, global_batch=4)
    assert (tmp_path / "DONE").is_file() and (tmp_path / "final/DONE").is_file()
    assert report["step"] == 2 and not report["stopped"]
    saved_body = load_hf(Qwen3ForCausalLM, tmp_path / "final", dtype=torch.bfloat16)
    assert saved_body.model.embed_tokens.weight.dtype == torch.bfloat16
    assert load_head(tmp_path / "head.pt")[1]["tap"] == "L21"
    print(f"tiny Qwen3 params={sum(p.numel() for p in model.parameters())} train_seconds={report['wall']:.4f}")
