"""Phase-2 labels, twin inverse diff, CE masks, frozen sampler and real epoch checks."""
from collections import Counter
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.exp02 import checkin_p2_build as build, decision_head as h0, decision_head_h1 as h1
from analysis.exp02.checkin_p2_baseline import repeats
from analysis.exp02.mix_export_eval import normalize
from analysis.exp02.rl_eot_calibration import rows
from rtstream.format import Ids
from smodel import joint_head_checkin_p2 as p2, joint_head_data as data

M = Ids(t=101, r=102, sleep=103, end=104, sleep_k={5: 108}, in_d={0: 105, 40: 110},
        wake_k={5: 106}, now_s={40: 107})


def test_checkin_exception_and_tail():
    points = [dict(clock=10 + i, is_opening=False) for i in [399, 400, 500, 501, 600, 601]]
    raw = [(i + 1, 0, h1.MASKED, -1, 55) for i in range(len(points))]
    converted = p2.checkin_exception(points, raw, 10, 800)
    assert [p[2] for p in converted] == [h1.SURVIVE, h1.WINDOW, h1.WINDOW, h1.OVERDUE, h1.OVERDUE, h1.SURVIVE]
    packed = data.collate([dict(input_ids=[0] * 7, labels=[-100] * 7, kind="streaming", positions=converted)], 0)
    indices, _, weights = packed.survival.overdue
    assert indices.tolist() == [3, 4] and weights.tolist() == [.5, .5]
    points[1]["is_opening"] = True
    post = p2.checkin_exception(points, raw, 10, 800)
    assert post[1][2] == h1.WINDOW and all(p[2] == h1.SURVIVE for p in post[2:])
    points[3]["is_opening"] = True
    with pytest.raises(ValueError, match="repeated"):
        p2.checkin_exception(points, raw, 10, 800)


def test_native_exception_overrides_within_turn_mid_thought_and_stops_at_arrival():
    tr = dict(spec=dict(id="fixture", units=["one", " two"], wait_window=[0, 15], wait_rule="B",
                        checkin_text="fixture"),
              ids=[1, M.r, M.end, M.t, 6, M.r, 7, M.end, M.sleep, M.sleep, M.sleep],
              clock_at=[0, 1, 2, 400, 401, 402, 403, 404, 405, 550, 780],
              roles=["env"] + ["model"] * 10, prompt_len=1, arrivals=[[0, 0, 0], [750, 0, 1]], clock=780)
    # First opening predates the otherwise arrival-free pause.
    tr["spec"]["wait_window"][0] = .04
    points = h1.listening_positions(tr, M, lambda _: False, lambda t: t < 100, {}, supervise_probes=True)
    converted, counts = p2.convert(tr, M, points, checkin=402)
    by_index = {p[0]: p[2] for p in converted}
    assert counts["within"] == 1 and by_index[5] == h1.WINDOW
    assert by_index[8] == by_index[9] == h1.SURVIVE
    assert by_index[10] == h1.WINDOW


@pytest.mark.parametrize("delayed_now", [False, True])
def test_twin_inverse_diff_rejects_answer_and_clock_changes(delayed_now):
    after = [M.sleep_k[5], 107] if delayed_now else [107, M.sleep_k[5]]
    tr = dict(spec=dict(wait_rule="B", units=[[.2, "one", False], [12, " two", False]], wait_window=[.2, 12]),
              ids=[1, 105, 7, 108, 106, 102, 9, 104, *after, 106, 108, 110, 8, 102, 4, 104],
              roles=["env"] * 3 + ["model", "env"] + ["model"] * 3
              + ["env" if i == 107 else "model" for i in after]
              + ["env", "model", "env", "env", "model", "model", "model"],
              clock_at=[0, 10, 10, 10, 410, 410, 411, 412, 413, 464 if delayed_now else 413,
                        464, 464, 600, 600, 630, 631, 632], prompt_len=1,
              arrivals=[[10, 0, 0, 1, 0], [600, 0, 1, 1, 590]], clock=633)
    edited = p2.twin(tr, "fixture", SimpleNamespace(encode=lambda *a, **k: [5, 6]), M)
    assert edited["ids"][:5] == [1, 105, 7, 5, 6] and edited["ids"][-3:] == [102, 4, 104]
    assert edited["ids"].count(102) == 1 and edited["clock_at"][-3] == 627
    for field in ("ids", "clock_at"):
        broken = dict(edited)
        broken[field] = edited[field].copy()
        broken[field][-2] += 1
        with pytest.raises(ValueError, match="drift"):
            p2.verify_twin(tr, broken, [5, 6], M)


def test_wording_split_is_global_and_seeded():
    specs = [dict(wait_rule="A", task=task, wait_cat="ask_wait", wait_cue=f"test {i}{suffix}")
             for i in range(50) for task, suffix in (("dolly", "!"), ("gsm8k", "."))]
    cues = build.split_cues(specs)
    assert cues == build.split_cues(reversed(specs))
    assert not cues["train"].keys() & cues["heldout"].keys()
    assert sum(k.startswith("test ") for k in cues["heldout"]) == 10
    tok = SimpleNamespace(decode=lambda ids, **kw: next(iter(cues["heldout"])))
    with pytest.raises(ValueError, match="Held-out"):
        build.wording_gate([dict(id="leak", input_ids=[1])], tok, cues["heldout"], M)


def test_d2_and_repeat_boundaries():
    row = dict(labels=[7, 151670, 3, -100])
    points = [dict(policy="R", prefix_mid_sentence=False, silence=t, r_elapsed=t, index=i, clock=t)
              for i, t in enumerate([24, 25, 26], 1)]
    assert build.mask_d2(row, points) == 1
    assert row["labels"] == [7, 151670, -100, -100]
    assert build.mask_d2(row, points) == 0
    assert repeats(dict(onset=100, stop=1601), [500, 700, 1600, 1601]) == 2
    assert repeats(dict(onset=100, stop=1601), [700]) == 0


def test_atomic_pairs_and_reproducible_hash(tmp_path):
    base = dict(id="a", item="a", input_ids=[3, 2], labels=[2, -100], positions=[], kind="streaming")
    pair = [dict(base, part=p) for p in ("checkin", "twin")]
    replay = [base, dict(base, kind="rollout", labels=[-100, -100])]
    hashes = []
    for i in range(2):
        batches = p2.batches_for([pair], [], replay)
        path = tmp_path / f"mix{i}.jsonl.gz"
        h0.save_positions_manifest(path, batches)
        hashes.append(h0.sha256(path))
        paired = [[r for r in b if "pair" in r] for b in batches if any("pair" in r for r in b)]
        assert list(map(len, paired)) == [2, 2]
        for batch in paired:
            data.collate(batch, 0)
            with pytest.raises(ValueError, match="Split"):
                data.collate(batch[:1], 0)
    assert hashes[0] == hashes[1]


@pytest.mark.skipif(os.getenv("CHECKIN_P2_REAL") != "1", reason="requires phase-2 build")
def test_real_frozen_epoch():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    batches, guard, manifest = p2.load_batches(timing)
    assert len(guard) == 256 and len(batches) == manifest["batches"]
    cues = h0.read_json(timing / "checkin_p2/build/case6_cues.json")
    receipts = {tuple(r["key"]): r for r in rows(timing / "checkin_p2/build/scratch/replay_audit.jsonl.gz")}
    diffs = {r["item"]: r for r in h0.read_json(timing / "checkin_p2/build/twin_diffs.json")}
    excluded = build.Exclusions(timing)
    seen, pairs, kinds = set(), Counter(), Counter()
    for b in batches:
        if any("pair" in r for r in b):
            packed = data.collate(b, 0)
            assert packed.survival is not None
        for r in b:
            part = r.get("part", "replay")
            kinds[part] += 1
            if "cue" in r:
                key = normalize(r["cue"])
                assert key in cues["train"] and key not in cues["heldout"]
                seen.add(key)
            if part == "replay":
                receipt = receipts[r["kind"], r["id"]]
                assert not (receipt["d2"] or receipt["blocked"] or receipt["content"])
            elif part == "checkin":
                pairs[r["pair"]] += 1
                pos = {p[0]: p[2] for p in r["positions"]}
                assert pos[r["checkin_index"]] == h1.WINDOW
                assert r["labels"][r["checkin_index"] - 1] == 151670
                diff = diffs[r["item"]]
                assert 400 <= diff["checkin_clock"] - diff["onset"] <= 500
                twin, = (t for t in b if t.get("part") == "twin" and t["pair"] == r["pair"])
                i, j = diff["answer_indices"]
                assert r["input_ids"][i:] == twin["input_ids"][j:]
            else:
                if part == "null":
                    assert normalize(r["remark"]) not in excluded.null
                pos = {p[0]: p[2] for p in r["positions"]}
                assert all(pos[i] == h1.SURVIVE and r["labels"][i - 1] == -100 for i in r["silence_indices"])
                assert all(r["labels"][i - 1] in (-100, 151670) for i in pos)
    assert len(pairs) == 902 and set(pairs.values()) == {1}
    assert kinds["checkin"] == kinds["twin"] == 902
    assert seen == cues["train"].keys()
    assert manifest["audit"]["d2_remaining"] == 0
    assert manifest["audit"]["residual_13grams"] == 0
