from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path

import pytest
import torch

from analysis.exp02.decision_head_h1 import OVERDUE, PROBE, SURVIVE, WINDOW, listening_positions
from analysis.exp02.decision_head_h1b import normalized_loss
from smodel import joint_head_data as data, joint_head_restricted as mix, train_joint_head as joint
from tests.test_decision_head_h1 import MARKERS
from tests.test_joint_head import CPU, DecisionMLP, examples, tiny_model


@pytest.fixture
def toy_rollout():
    trace = dict(spec=dict(id="toy", task="dolly", units=["Question?"]), ids=[1, 105, 101, 5, 102, 8, 104],
                 roles=["env", "env", "model", "model", "model", "model", "model"], clock_at=[0, 0, 0, 24, 35, 36, 37],
                 arrivals=[(0, 0, 0)], clock=37, prompt_len=1)

    def build(trace, **kwargs):
        return listening_positions(trace, MARKERS, lambda _: False, lambda token: token < 100, {}, **kwargs)

    return trace, build


def test_collect_toy_rollout_matches_b34_and_retains_probe(toy_rollout):
    trace, build = toy_rollout
    row = mix.collect_rollout(trace, build)
    assert (row["item"], row["split"], row["family"]) == ("toy", "fit", "dolly_k0")
    assert [{k: v for k, v in p.items() if k != "probe_episode"} for p in row["positions"]] == build(trace)
    assert row["positions"][-1]["target"] == PROBE and row["positions"][-1]["probe_episode"] == 1
    filtered = mix.from_collected(row)
    assert filtered["labels"] == [-100] * len(trace["ids"])
    assert filtered["positions"][-1] == (7, 1, SURVIVE, -1, -1)
    assert not any(p["type"] == "mid_thought" and p["index"] in {v[0] for v in filtered["positions"]}
                   for p in row["positions"])


def test_collect_requires_complete_and_writes_only_fit(tmp_path, monkeypatch, toy_rollout):
    trace, build = toy_rollout
    root = tmp_path / "b35/roll"
    run = root / "roll_bt"
    (run / "dump").mkdir(parents=True)
    (root / "slice").mkdir()
    (root / "slice/specs_jh.jsonl").write_text(json.dumps(trace["spec"]) + "\n")
    with gzip.open(run / "dump/tsample_c0_r1.0_seed3.jsonl.gz", "wt") as stream:
        print(json.dumps(trace), file=stream)
    receipt = dict(labels_sha256="fixture", heldout_items={"rollout": ["held"]})
    monkeypatch.setattr(mix, "position_inputs", lambda _: (None, None, {}, build, receipt))
    with pytest.raises(ValueError, match="waiting for complete"):
        mix.collect(tmp_path)
    (run / "complete").touch()
    receipt["heldout_items"]["rollout"] = ["toy"]
    with pytest.raises(ValueError, match="overlaps"):
        mix.collect(tmp_path)
    receipt["heldout_items"]["rollout"] = ["held"]
    mix.collect(tmp_path)
    report = json.loads((root / "collect.json").read_text())
    assert report["items_by_split"] == {"fit": 1}
    assert report["b34_heldout_overlap"] == 0 and report["specs_without_labels"] == ["toy"]
    assert next(mix.rows(root / "positions.jsonl.gz"))["split"] == "fit"


def test_restricted_loss_matches_zero_hazard_likelihood():
    # The second window has no query. In the first window, a masked step is neutral in the survival product.
    values = [
        (SURVIVE, -1, 0, "wake", .2),
        (SURVIVE, -1, 10, "mid_thought", .9),
        (WINDOW, 0, 30, "thought_boundary", .3),
        (WINDOW, 0, 40, "mid_thought", .7),
        (WINDOW, 1, 50, "mid_thought", .6),
        (OVERDUE, -1, 76, "thought_end", .4),
        (OVERDUE, -1, 100, "mid_thought", .9),
        (OVERDUE, -1, 125, "wake", .6),
        (OVERDUE, -1, 126, "wake", .8),
    ]
    positions = [dict(index=i, episode=0, target=t, window=w, r_elapsed=r, type=kind)
                 for i, (t, w, r, kind, _) in enumerate(values, 1)]
    prepared = mix.restricted_positions(positions)
    row = dict(id="toy", kind="rollout", input_ids=[1] * 9, labels=[-100] * 9, positions=prepared)
    batch = data.collate([row], 0)
    pack = batch.survival
    probabilities = torch.tensor([p for *_, p in values], dtype=torch.float64)
    logits = probabilities[batch.token_index].logit()
    actual, = normalized_loss(logits, pack.survival, pack.survival_episode, pack.windows, pack.window_episode,
                              pack.factors.double(), episode_norm="none", overdue=pack.overdue)
    assert pack.overdue[2].tolist() == [.5, .5]
    assert batch.token_index.tolist() == [0, 2, 5, 7, 8]
    zero_hazard = [p if kind != "mid_thought" else 0. for *_, kind, p in values]
    expected = (-math.log1p(-zero_hazard[0]) - math.log1p(-zero_hazard[1])
                - math.log(1 - math.prod(1 - p for p in zero_hazard[2:4]))
                - .5 * sum(math.log(zero_hazard[i]) for i in (5, 7)))
    assert actual.item() == pytest.approx(expected)


def test_rollout_refill_and_teacher_slots():
    roll, teach = examples()
    b31 = [dict(roll, id=str(i)) for i in range(2)]
    fresh = [dict(roll, id="fresh", input_ids=[2] * 17, labels=[-100] * 17)]
    teacher = [dict(teach, id=str(i)) for i in range(6)]
    original = data.mixed_batches(b31, teacher, 4)
    draws, stats = mix.refill_rollouts(b31, fresh, len(teacher))
    assert Counter(row["id"] for row in draws) == {"0": 2, "1": 2, "fresh": 2}
    assert stats == dict(b31=2, fresh=1, distinct=3, repeats=3, without_replacement=3, with_replacement=0)
    assert mix.refill_rollouts(b31, fresh, len(teacher))[0] == draws
    assert mix.refill_rollouts(b31, fresh, 10)[1]["with_replacement"] == 4
    with pytest.raises(ValueError, match="distinct"):
        mix.refill_rollouts(b31, b31, len(teacher))
    restricted = mix.replace_halves(original, {row["id"]: row for row in teacher}, draws)
    assert mix.teacher_order_digest(restricted) == mix.teacher_order_digest(original)
    assert Counter(r["id"] for b in restricted for r in b if r["kind"] == "rollout") == {"0": 2, "1": 2, "fresh": 2}
    restricted[0][-2:] = reversed(restricted[0][-2:])
    assert mix.teacher_order_digest(restricted) != mix.teacher_order_digest(original)


def test_real_b35_teacher_order_receipt():
    storage = os.environ.get("RTSTREAM_ROOT")
    if not storage:
        pytest.skip("B35 artifact check requires RTSTREAM_ROOT")
    root = Path(storage) / "runs/timing/b35"
    if not (root / "data.json").is_file():
        pytest.skip("B35 prepared data are unavailable")
    rollouts, teachers, _, stats = data.load_mix(root)
    batches = data.mixed_batches(rollouts, teachers, 8)
    assert joint.verify_b35_batch_order(batches) == joint.B35_FIRST_50_BATCH_SHA256
    assert mix.teacher_order_digest(batches) == mix.B35_TEACHER_BATCH_SHA256
    assert mix.verify_ce_reference(root, stats, batches) == root / "A_lam0full/train_log.jsonl"


def test_replaced_rollout_padding_preserves_lambda_zero_body_gradient():
    roll, teach = examples()
    fresh = dict(roll, input_ids=[2] * 17, labels=[-100] * 17)
    gradients = []
    ce_values = []
    for sample in (roll, fresh):
        model = tiny_model()
        ce, _, n = joint.forward_losses(model, DecisionMLP(16), data.collate([sample, teach], 0), CPU, "last",
                                        survival=False)
        assert n == 3
        ce_values.append(ce.item())
        gradients.append(torch.autograd.grad(ce, tuple(model.parameters())))
    assert ce_values[0] == pytest.approx(ce_values[1])
    for a, b in zip(*gradients, strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=2e-6)


def test_restricted_paths_and_option_off(tmp_path):
    timing = tmp_path
    out, calib, init = joint.run_paths(timing, "A", "rq", "restricted")
    assert out == timing / "b35/A_rq"
    assert calib == out / "calib.json"
    assert init == timing / "b35/init_A_restricted/head.pt"
    base, old_calib = joint.training_paths(timing / "b35", "A", "cap_rb")
    assert joint.run_paths(timing, "A", "cap_rb", "unrestricted") == (base, old_calib, joint.init_path(timing, "A"))
    with pytest.raises(ValueError, match="reserved"):
        joint.run_paths(timing, "A", "rq", "unrestricted")
    with pytest.raises(ValueError, match="requires"):
        joint.run_paths(timing, "B", "rq", "restricted")
