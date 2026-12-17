"""CPU checks for the null v2 splice, including the actual native training handoff."""
from collections import Counter
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.exp02 import checkin_p2_splice as splice, decision_head as h0, decision_head_h1 as h1
from analysis.exp02.rl_eot_calibration import rows
from rtstream.format import Ids, TIMERS
from smodel import joint_head_checkin_p2 as p2, joint_head_data as data, joint_head_restricted as rq
from smodel import train_joint_head as trainer


M = Ids(t=101, r=102, sleep=103, end=104, sleep_k={k: 200+k for k in TIMERS},
        wake_k={k: 300+k for k in TIMERS}, in_d={0: 105}, now_s={})


@pytest.mark.parametrize("due", [False, True])
def test_machine_horizon(due):
    tr = dict(spec=dict(id="fixture"), ids=[1, M.r, 6, M.r, 7, M.end], roles=["env"] + ["model"] * 5,
              clock_at=[0, 1, 2, 3, 4, 5], clock=406, arrivals=[[1, 0, 0, 1], [3, 1, 0, 1]])
    opening = dict(clock=3, index=3, context="D" if due else "A", closed=not due, previous="6", reply="7")
    edited, timers, resume = splice.render(tr, opening, 3, M)
    assert edited["ids"][:3] == tr["ids"][:3]
    assert edited["clock_at"][3] == 3 and edited["ids"][3] == M.sleep_k[timers[0]]
    if due:
        assert edited["clock_at"][resume-1:resume+1] == [403, 403]
        assert edited["ids"][resume-1:] == [M.wake_k[timers[-1]], M.r, 7, M.end]
        with pytest.raises(ValueError, match="No legal continuation"):
            splice.render(dict(tr, clock=405), opening, 3, M)
    else:
        assert edited["clock"] == 403 and resume is None
        assert edited["ids"][-1] == M.sleep_k[timers[-1]]
    with pytest.raises(ValueError, match="trailing"):
        splice.render(dict(tr, arrivals=tr["arrivals"] + [[400, 2, 0, 1]]), opening, 3, M)


def test_protected_open_even_without_ce(monkeypatch):
    tr = dict(ids=[1, M.r], roles=["env", "model"], clock_at=[0, 5], spec={})
    row = dict(part="twin", kind="twin", id="protected", labels=[-100, -100], silence=[5, 6])
    monkeypatch.setattr(splice, "traces", lambda *_: [(1, 2, row, tr)])
    with pytest.raises(ValueError, match="stop for review.*protected"):
        splice.scan(None, [], None, M)


def test_splice_recipe(tmp_path):
    for changes in (dict(calibrate=True), dict(lambda_value=0., tag="control", no_save=True),
                    dict(save_at_step=[100])):
        args = SimpleNamespace(native="checkin_p2", arm=None, prepare=False, init=None, mix="build_b2",
                               trajectory_every=None, max_steps=None, guard_reference=None, query=None,
                               guard_interval=None, ce_log_interval=0, s_cap_ratio=None, lambda_value=None,
                               calibrate=False, tag=None, no_save=False, save_at_step=None)
        vars(args).update(changes)
        options, _, _, _ = trainer.native_options(args, tmp_path)
        assert options == trainer.RunOptions("build_b2", "native", "unrestricted")
        assert args.guard_interval == 10 and args.grad_cap
    trainer.validate_save_steps(args.save_at_step, 204)
    with pytest.raises(ValueError, match="requires --native"):
        trainer.resolve_options("A", "other", "unrestricted", mix="build_b2")


@pytest.mark.skipif(os.getenv("CHECKIN_P2_B2_REAL") != "1", reason="requires the frozen splice")
def test_real_splice():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    root = timing / "checkin_p2/build_b2"
    batches, guard, stats = p2.load_batches(timing, option_b=True, splice=True)
    assert len(guard) == 256 and len(batches) == 204 * 8
    for name, digest in (stats["files"] | stats["splice"]["files"]).items():
        assert h0.sha256(timing / name) == digest
    diff = h0.read_json(root / "manifest_diff.json")
    changes = {(r["batch"], r["slot"]): r for r in diff["changes"]}
    assert len(changes) == 51 and len(diff["unchanged_non_ce"]) == 64
    edited = {(r["batch"], r["slot"]): r["trace"] for r in rows(root / "repairs.jsonl.gz")}
    assert edited.keys() == changes.keys()
    tok, markers, _, positions, _ = rq.position_inputs(timing, checkin_tail=12)
    original = root.with_name("build_b") / "mix.jsonl.gz"
    assert h0.sha256(original) == splice.PARENT
    pairs, resume_ids = Counter(), set()
    for b, (old_batch, batch) in enumerate(zip(rows(original), batches, strict=True)):
        packed = data.collate(batch, 0)
        assert packed.survival is not None and (packed.tokens["labels"] != -100).any()
        for i, (old, new) in enumerate(zip(old_batch, batch, strict=True)):
            if "pair" in new:
                pairs[new["pair"]] += 1
            if (b, i) not in changes:
                assert old == new
                continue
            tr, change = edited[b, i], changes[b, i]
            assert new["kind"] == "streaming" and new["id"] == old["id"] == change["id"]
            cut, resume = change["index"], change["resume_index"]
            assert old["labels"][cut-1] == markers.r
            assert old["input_ids"][:cut] == new["input_ids"][:cut]
            assert old["labels"][:cut-1] == new["labels"][:cut-1]
            assert splice.replay(tr, markers) == change["input_bucket_diffs"]
            assert not splice.detect(new, tr, tok, markers)[1]["v2"]
            assert splice.repack(old, tr, markers, positions, resume)[0] == new
            if resume is not None:
                resume_ids.add(new["id"])
                assert tr["clock_at"][resume] == change["start"] + 400
                assert new["input_ids"][resume:] == old["input_ids"][cut:old["input_ids"].index(markers.end, cut)+1]
                assert dict((p[0], p[2]) for p in new["positions"])[resume] == h1.WINDOW
            else:
                assert tr["clock"] == change["start"] + 400
                assert set(new["labels"][cut-1:]) <= {-100, *markers.sleep_k.values()}
    assert resume_ids == {"null/fr_416", "null/fr_1340", "null/3588"}
    assert len(pairs) == 902 and set(pairs.values()) == {2}
