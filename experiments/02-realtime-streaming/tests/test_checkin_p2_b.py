"""CPU checks for the option B native path and frozen epoch."""
from collections import Counter
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1
from analysis.exp02.checkin_p2_option_b import stratify
from analysis.exp02.rl_eot_calibration import rows
from smodel import joint_head_checkin_p2 as p2, joint_head_data as data, train_joint_head as trainer
from tests.test_joint_head import CPU, examples, tiny_model


def test_stratified_repeats_and_hash(tmp_path):
    groups = {"a": list(range(8)), "b": [8, 9]}
    hashes = []
    for i in range(2):
        draw, table = stratify(groups, Counter(b=4), 12, random.Random(0))
        assert table["b"]["replay"] == 5 and table["b"]["repeats"] == 3
        assert set(draw[7:9]) == set(draw[9:11]) == {8, 9}
        assert len(set(draw[:7])) == 7
        path = tmp_path / f"draw{i}.jsonl.gz"
        h0.save_positions_manifest(path, draw)
        hashes.append(h0.sha256(path))
    assert hashes[0] == hashes[1]


def test_replay_only_kl():
    model, ref = tiny_model(), tiny_model()
    roll, teacher = examples()
    roll["kl_indices"] = [0, 2]
    teacher["kl_indices"] = [1]
    added = dict(teacher, part="rule_A", input_ids=[90])  # Fails if forwarded.
    assert p2.replay_kl(model, ref, [[roll, teacher, added]], 0, CPU)["replay_kl"] == 0
    with torch.no_grad():
        model.lm_head.weight[2].add_(.25)
    model.zero_grad()
    result = p2.replay_kl(model, ref, [[roll, teacher, added]], 0, CPU)
    grad = model.lm_head.weight.grad.clone()
    assert result["kl_tokens"] == 3 and result["replay_kl"] > 0
    assert grad.norm() > 0 and all(p.grad is None for p in ref.parameters())
    model.zero_grad()
    assert p2.replay_kl(model, ref, [[roll, teacher]], 0, CPU) == result
    torch.testing.assert_close(grad, model.lm_head.weight.grad)


def test_native_recipe(tmp_path):
    def options(**changes):
        args = SimpleNamespace(native="checkin_p2", arm=None, prepare=False, init=None, mix=None,
                               trajectory_every=None, max_steps=None, guard_reference=None, query=None,
                               guard_interval=None, ce_log_interval=0, s_cap_ratio=None, lambda_value=None,
                               calibrate=False, tag=None, no_save=False, save_at_step=None)
        vars(args).update(changes)
        recipe, out, calibration, _ = trainer.native_options(args, tmp_path)
        assert recipe.mix == "build_b" and args.grad_cap and args.guard_interval == 10
        assert calibration == tmp_path / "checkin_p2/calib.json"
        return args, out

    options(calibrate=True)
    _, control = options(lambda_value=0., tag="control", no_save=True)
    args, _ = options(save_at_step=[100])
    trainer.validate_save_steps(args.save_at_step, 204)
    assert args.guard_reference == control / "train_log.jsonl"
    assert trainer.ce_guard(1., 1.030001) and not trainer.ce_guard(1., 1.03)
    for invalid in ({}, dict(save_at_step=[204]), dict(lambda_value=0., tag="control"),
                    dict(save_at_step=[100], guard_interval=20)):
        with pytest.raises(ValueError):
            options(**invalid)


@pytest.mark.skipif(os.getenv("CHECKIN_P2_B_REAL") != "1", reason="requires the frozen option B build")
def test_real_option_b():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    root = timing / "checkin_p2/build_b"
    batches, guard, stats = p2.load_batches(timing, option_b=True)
    assert stats["data_sha256"] == "3d287c99cf62af304a010ef833807bc256d2ad7e201be26320cf6e4c8b71f4f1"
    for name in ("case6_cues.json", "heldout_cues.json", "twin_diffs.json"):
        assert h0.sha256(root / name) == h0.sha256(root.parent / "build" / name)
    assert len(guard) == 256 and len(batches) == 204 * 8
    receipts = {tuple(r["key"]): r for r in rows(timing / "checkin_p2/build/scratch/replay_audit.jsonl.gz")}
    parts, pairs, families, active, ce, silence = (Counter() for _ in range(6))
    for batch in batches:
        packed = data.collate(batch, 0)
        assert packed.survival is not None and (packed.tokens["labels"] != -100).any()
        for row in batch:
            part = row.get("part", "replay")
            parts[part] += 1
            ce[part] += sum(t != -100 for t in row["labels"])
            active[part] += sum(p[2] != h1.MASKED for p in row["positions"])
            if part == "replay":
                families[row["replay_family"]] += 1
                assert not receipts[row["kind"], row["id"]]["d2"]
                idx = row["kl_indices"]
                assert idx and idx == sorted(set(idx)) and 0 <= idx[0] <= idx[-1] < len(row["input_ids"]) - 1
            else:
                assert "kl_indices" not in row
                if part in ("checkin", "twin"):
                    pairs[row["pair"]] += 1
                if part != "checkin":
                    silence[part + "_survive"] += len(row["silence_indices"])
    assert parts == dict(checkin=902, twin=902, after=451, null=451, rule_A=815, replay=9535)
    assert len(pairs) == 902 and set(pairs.values()) == {2}
    table = stats["audit"]["replay_families"]
    lookup = {tuple(r["key"]): r["family"] for r in rows(root / "scratch/families.jsonl.gz")}
    epoch = Counter(lookup[r["kind"], r["id"]] for batch in rows(timing / "b38/N1d/mix.jsonl.gz") for r in batch)
    assert epoch == {k: v["epoch"] for k, v in table.items()}
    assert sum(r["excluded"] for r in table.values()) == 891
    assert families == {k: v["replay"] for k, v in table.items()}
    for key, r in table.items():
        assert abs(families[key] / parts["replay"] - r["epoch"] / 13754) < 1 / 9535
    assert active.total() == stats["active_decisions"] == sum(stats["decision_classes"].values())
    for k, n in silence.items():
        assert stats["decision_classes"][k] == n
    assert stats["decision_shares"] == {k: n / active.total() for k, n in stats["decision_classes"].items()}
    assert stats["ce_shares"] == {k: n / ce.total() for k, n in ce.items()}
    for key in ("ce_shares", "decision_shares"):
        assert sum(stats[key].values()) == pytest.approx(1)
