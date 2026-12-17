"""Replay the trainer's v6 advantages on the arm-0.3 rollout dumps."""

from rtstream import paths as rtpaths

from functools import partial
import gzip
import json
import os
from pathlib import Path
from statistics import mean

import pytest

from rtstream.p4_grpo import advantages
from rtstream.p5_grpo import advantage_class
from rtstream.p5_reward import combine


LAM_E = 0.3
GROUP_REWARD = partial(combine, lam_e=LAM_E)
DUMP_DIR = (Path(rtpaths.root())
            / "runs/p3v3/rl_pool/screen3_e0.3")
CLASSES = ("early_content", "early_stub", "on_time", "no_reply")

# The (a)+(c) rows of runs/p3v3/adv_sim/sim_output.txt. Tuples are (n, sum, mean).
DOLLY_REPLAY = {
    0: dict(early_content=(41, -21.69, -0.529), early_stub=(2, -0.09, -0.043),
            on_time=(66, 37.23, 0.564), no_reply=(27, -15.45, -0.572),
            early_content_in_all_early_groups=(16, -7.31, -0.457),
            with_silent=(18, -10.06, -0.559), with_on_time=(7, -4.32, -0.617), other=(16, -7.31, -0.457)),
    37: dict(early_content=(55, -24.69, -0.449), early_stub=(11, 3.19, 0.290),
             on_time=(64, 29.26, 0.457), no_reply=(6, -7.76, -1.293),
             early_content_in_all_early_groups=(16, -5.83, -0.364),
             with_silent=(8, -1.59, -0.199), with_on_time=(31, -17.28, -0.557), other=(16, -5.83, -0.364)),
}


def load_dump(step):
    path = DUMP_DIR / f"rollouts_{step}.jsonl.gz"
    if not path.is_file():
        pytest.skip(f"Arm-0.3 replay dump unavailable: {path}")
    with gzip.open(path, "rt") as dump:
        return [dict(row, spec=dict(task=row["task"])) for row in map(json.loads, dump)]


def class_rows(rows):
    return {name: [d["adv"] for d in rows if advantage_class(d["terms"]) == name] for name in CLASSES}


def metrics(values):
    return len(values), sum(values), mean(values) if values else None


@pytest.mark.parametrize("step", DOLLY_REPLAY)
def test_batch_advantages_replay(step):
    rollouts = load_dump(step)
    dolly = [d for d in rollouts if d["task"] == "dolly"]
    config = dict(batch_econtent=LAM_E, no_latency_for_early_content=True)
    dolly_only, full_step = {}, {}
    advantages([dict(d) for d in dolly], None, GROUP_REWARD, v6_stats=dolly_only, **config)
    rows, _, groups, _ = advantages(rollouts, None, GROUP_REWARD, v6_stats=full_step, **config)
    for key in ("econtent_baseline", "adv_by_class", "silence_rate"):
        assert dolly_only[key]["dolly"] == full_step[key]["dolly"]
    assert full_step["econtent_baseline"]["dolly"]["fallback"] is False
    assert full_step["econtent_baseline"]["math"]["fallback"] is False

    dolly_rows = class_rows(dolly)
    dolly_rows.update(early_content_in_all_early_groups=[], with_silent=[], with_on_time=[], other=[])
    for group in groups.values():
        if group[0]["task"] != "dolly":
            continue
        by_class = class_rows(group)
        early = by_class["early_content"]
        if len(early) == len(group):
            dolly_rows["early_content_in_all_early_groups"].extend(early)
        composition = "with_silent" if by_class["no_reply"] else "with_on_time" if by_class["on_time"] else "other"
        dolly_rows[composition].extend(early)

    print(f"\nDolly step {step} | expected (n, sum, mean) | reproduced (n, sum, mean)")
    for name, (n, total, avg) in DOLLY_REPLAY[step].items():
        actual_n, actual_sum, actual_mean = metrics(dolly_rows[name])
        print(f"{name} | {n}, {total:.2f}, {avg:.3f} | {actual_n}, {actual_sum:.2f}, {actual_mean:.3f}")
        assert actual_n == n
        assert round(actual_sum, 2) == total
        assert round(actual_mean, 3) == avg

    print(f"Math step {step} | reproduced (n, sum, mean)")
    for name, values in class_rows([d for d in rows if d["task"] != "dolly"]).items():
        n, total, avg = metrics(values)
        assert full_step["adv_by_class"]["math"][name] == dict(n=n, mean=avg)
        avg_text = f"{avg:.3f}" if avg is not None else "—"
        print(f"{name} | {n}, {total:.2f}, {avg_text}")
    for family, baseline in full_step["econtent_baseline"].items():
        print(f"{family} | {baseline} | silence_rate={full_step['silence_rate'][family]:.6f}")


@pytest.mark.parametrize("step", DOLLY_REPLAY)
def test_default_group_advantages_match_dump_bits(step):
    rollouts = load_dump(step)
    original = [(d["r"].hex(), d["adv"].hex()) for d in rollouts]
    stats = {}
    rows, *_ = advantages(rollouts, None, GROUP_REWARD, v6_stats=stats)
    assert [(d["r"].hex(), d["adv"].hex()) for d in rows] == original
    assert all(not baseline["fallback"] for baseline in stats["econtent_baseline"].values())


def group(gid, task, early_flags):
    return [dict(gid=gid, spec=dict(task=task),
                 terms=dict(cell=task, s_task=1., s_event=0., E_content=early, E_stub=0,
                            L=.5, retract=False, talkover=False, no_reply=False)) for early in early_flags]


def test_batch_fallback_per_family_and_includes_lmath():
    dolly = [d for gid in range(3) for d in group(gid, "dolly", [1, 0, 0, 0, 0])]
    math_groups = dict(gsm8k=[1] * 4, corr=[0] * 4, null=[1, 0, 0, 0], lmath=[1, 1, 1, 0])
    math = [d for gid, (task, flags) in enumerate(math_groups.items(), start=3) for d in group(gid, task, flags)]
    stats = {}
    batch, *_ = advantages([dict(d) for d in dolly + math], None, GROUP_REWARD, batch_econtent=LAM_E, v6_stats=stats)
    fallback, *_ = advantages(dolly, None, GROUP_REWARD, no_latency_for_early_content=True)
    base, *_ = advantages(math, None, partial(combine, lam_e=0.0), no_latency_for_early_content=True)
    assert stats["econtent_baseline"]["dolly"] == dict(n=15, mean_E=.2, std_E=.4, fallback=True)
    assert stats["econtent_baseline"]["math"] == dict(n=16, mean_E=.5, std_E=.5, fallback=False)
    assert batch[:15] == fallback
    for actual, expected in zip(batch[15:], base):
        early = actual["terms"]["E_content"]
        assert actual["adv"] == pytest.approx(expected["adv"] + (-LAM_E if early else LAM_E))
    assert all(d["terms"]["L"] == (0. if d["terms"]["E_content"] else .5) for d in batch)


@pytest.mark.parametrize("early_flags", [[0] * 16, [1] * 16, [1] + [0] * 127])
def test_batch_advantages_std_floor(early_flags):
    rows = group(0, "dolly", early_flags)
    stats = {}
    actual, *_ = advantages([dict(d) for d in rows], None, GROUP_REWARD, batch_econtent=LAM_E, v6_stats=stats)
    base, *_ = advantages(rows, None, partial(combine, lam_e=0.0), no_latency_for_early_content=True)
    assert stats["econtent_baseline"]["dolly"]["std_E"] < .1
    mean_e = mean(early_flags)
    expected = [d["adv"] - LAM_E * (early - mean_e) / .1 for d, early in zip(base, early_flags)]
    assert [d["adv"] for d in actual] == expected
