from collections import Counter
import json
import sys

import pytest

from analysis.exp02 import p3v3_a3
from analysis.exp02.p3v3_a3 import fill_cant_tell, real_partition, reconcile, rescore_path, restated_content, route_real
from analysis.exp02.p3v3_a3_jobs import emit_jobs
from rtstream import arrival, asr_noise


def test_reconciliation_preserves_real_overlays_and_projected_shares():
    # 102 speech episodes, of which two surplus simulated clarification candidates will be screened out.
    levels = ["clean"] * 61 + ["light"] * 20 + ["medium"] * 12 + ["heavy"] * 6 + ["cant_tell"] * 3
    alloc = {str(i): dict(id=str(i), level=level, task="gsm8k", cell="cell") for i, level in enumerate(levels)}
    asr = {"0": {"level": "light"}, "1": {"level": "medium"}, "2": {"level": "heavy"}, "3": {}}
    parts = dict.fromkeys(("0", "1", "2"), "answer") | {"3": "cant_tell"}
    light_passed = {sid for sid, row in alloc.items() if row["level"] == "light"}
    plan, goal = reconcile(alloc, asr, parts, ["3"], ["99", "100", "101"], 1, light_passed, {}, 7)
    assert plan.keys() == alloc.keys()
    assert len({row["id"] for row in plan.values()}) == len(alloc)
    assert goal == dict(clean=60, light=20, medium=13, heavy=5, cant_tell=2)
    actual = Counter(row["level"] for row in plan.values())
    actual["cant_tell"] -= 2
    assert actual == goal
    assert [(plan[sid]["source"], plan[sid]["level"]) for sid in asr] == [
        ("real_asr", "light"), ("real_asr", "medium"), ("real_asr", "heavy"), ("real_asr", "cant_tell")]


def test_real_guard_routes_fixed_transcript_without_a_redraw():
    noise = {"non_key_spans": [dict(before="pears", after="pairs", key_class="content_noise"),
                               dict(before="the", after="a", key_class="function_filler")]}
    hits = restated_content(noise, "count a pairs", "Count the items", "There are two pears.")
    assert hits == ["pears"]
    assert route_real("light", hits, False) == ("regenerate", "content_restatement")
    assert route_real("medium", hits, False) == ("regenerate", "content_restatement")
    assert restated_content(noise, "count a pairs", "Count the items", "There are two pairs.") == []
    assert restated_content(noise, "count a pairs", "", "Two pears.", remarks=["I meant pears."]) == []
    assert route_real("light", [], False) == ("reuse", "content_guard_pass")


def test_medium_fallback_only_changes_guard_passed_medium():
    assert route_real("medium", [], False) == ("reuse", "content_guard_pass")
    assert route_real("medium", [], True) == ("regenerate", "medium_read_fallback")
    assert route_real("light", [], True) == ("reuse", "content_guard_pass")
    assert route_real("heavy", [], True) == ("regenerate", "heavy")


def test_fallback_flag_has_its_own_output_dir(tmp_path, monkeypatch):
    observed = {}

    def run(storage, out, seed, workers, fallback):
        observed.update(storage=storage, out=out, fallback=fallback)

    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["p3v3_a3", "--regenerate-real-medium"])
    monkeypatch.setattr(p3v3_a3, "run", run)
    p3v3_a3.main()
    assert observed == dict(storage=tmp_path, out=tmp_path / "runs/p3v3/a3/medium_fallback", fallback=True)


def test_cant_tell_prioritizes_real_and_sizes_simulated_rows():
    real, sim, projected = fill_cant_tell(["r1", "r2"], ["s1", "s2", "s3", "s4", "s5"], 4, .5)
    assert real == ["r1", "r2"]
    assert sim == ["s1", "s2", "s3", "s4"]
    assert projected == 2
    assert fill_cant_tell(["r1", "r2"], ["s1"], 1, .5) == (["r1"], [], 0)
    assert fill_cant_tell(["r1"], ["s1"], 3, .5) == (["r1"], ["s1"], .5)


def test_latest_rescore_and_math_clarification_scope(tmp_path):
    fix4 = tmp_path / "asr/a2r_20261130T222912Z/rescore_b6fix4"
    fix4.mkdir(parents=True)
    assert rescore_path(tmp_path) == ("B6-fix4", fix4)
    fix5 = tmp_path / "b6fix5/rescore_train"
    fix5.mkdir(parents=True)
    assert rescore_path(tmp_path) == ("B6-fix5", fix5)
    noise = dict(key_changed=False, key_garbled=True, key_spans=[{"key_class": "constraint_word"}])
    assert real_partition(dict(task="corr", asr_noise=noise)) == "constraint_only"
    noise["key_spans"].append({"key_class": "unit_word"})
    assert real_partition(dict(task="corr", asr_noise=noise)) == "cant_tell"
    assert real_partition(dict(task="dolly", asr_noise=noise)) == "garbled_instruction"
    noise["key_changed"] = True
    assert real_partition(dict(task="corr", asr_noise=noise)) == "key_changed"


def test_fixed_transcript_preserves_words_and_projects_source_align():
    units = [arrival.Unit(i, text, True, i == 6, i == 6, i - .3, filler=text == " um", punct="delayed")
             for i, text in enumerate(["She", " bought", " um", " 15", " pears", "."], 1)]
    noise = dict(source="real_asr", heard_text="she bought fit teen pairs", align=[1, 2, 3, 3, 4], delay_s=.4,
                 edits=[dict(kind="substitution", before="pears", after="pairs")], policy="garble1",
                 garbled_span=dict(start=11, end=13, original="15", garbled="fit teen"))
    spec = dict(id="gsm8k/test", text="She bought 15 pears.", asr_noise=noise)
    heard, realized = asr_noise.apply(spec, units)
    assert "".join(u.text for u in heard) == noise["heard_text"]
    assert [u.t for u in heard] == pytest.approx([1.4, 2.4, 4.4, 6.4])
    assert realized["align"]["source_to_unit"] == [0, 1, 1, 2, 3, 3]
    assert realized["transcript_to_source_word"] == noise["align"]
    assert realized["garbled_span"] == noise["garbled_span"]
    assert asr_noise.apply(dict(spec, asr_noise=realized), units) == (heard, realized)


def test_every_spec_goes_to_one_launch_with_its_original_limits(tmp_path):
    cells = {
        ("heavy", "a", "dolly"): [{"id": "a"}],
        ("heavy", "b", "dolly"): [{"id": "b"}],
        ("stub", "a", "dolly"): [{"id": "a"}],
        ("heavy", "c", "dolly"): [{"id": "c"}],
        ("heavy", "d", "dolly"): [{"id": "d"}],
    }

    def settings(arm, cell, task):
        teacher = "models--Qwen--Qwen3-32B" if cell == "c" else "models--Qwen--Qwen3-8B"
        return dict(RT_CANT_TELL=int(cell != "d")), f"/models/{teacher}/model", int(cell != "a"), 0, .95

    summary = emit_jobs(tmp_path, cells, settings, {}, [.02, .05])
    launches = json.loads((tmp_path / "job_manifest.json").read_text())["launches"]
    assert summary["launches"] == 4
    observed = Counter((job["arm"], json.loads(line)["id"]) for job in launches
                       for line in open(job["spec_file"]))
    assert observed == Counter((arm, spec["id"]) for (arm, _, _), specs in cells.items() for spec in specs)
    mixed = next(job for job in launches if len(job["cells"]) == 2)
    assert json.load(open(mixed["resample_limits"])) == {"a": [0, 0], "b": [1, 0]}
    assert sum(job["gpu3_only"] for job in launches) == 1
    assert all(job["gpu"] == 3 if job["gpu3_only"] else job["gpu"] == 3 or job["gpu_mem"] == .5
               for job in launches)
