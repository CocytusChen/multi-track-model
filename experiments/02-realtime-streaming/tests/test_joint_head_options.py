from dataclasses import asdict
from itertools import product
import json
from types import SimpleNamespace

import pytest

from analysis.exp02 import decision_head_check_r as check, decision_head_joint as offline
from analysis.exp02 import decision_head_restricted as rq_gates
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE
from smodel import joint_head_restricted as mix, train_joint_head as joint


@pytest.mark.parametrize(("mix_name", "init", "query"),
                         tuple(product(("b35", "rq"), ("default", "restricted"), ("unrestricted", "restricted"))))
def test_option_matrix_selects_initializer_and_tag_calibration(tmp_path, mix_name, init, query):
    tag = "matrix"
    options = joint.resolve_options("A", tag, query, mix=mix_name, init=init)
    axes = dict(mix=mix_name, init=init, query=query)
    assert asdict(options) == axes
    out, calib, head = joint.run_paths(tmp_path, "A", tag, query, mix=mix_name, init=init, calibrate=True)
    assert out == tmp_path / "b35/A_matrix"
    assert calib == out / "calib.json"
    assert head == (tmp_path / "b35/init_A_restricted/head.pt" if init == "restricted"
                    else tmp_path / "b34/h1b/fit_cap/mlp-hidden/head.pt")
    out.mkdir(parents=True)
    identity = dict(arm="A", tap="last", init_sha256="fixture-head", data_sha256="fixture-mix", **axes)
    calib.write_text(json.dumps({**identity, "lambda": .5}))
    assert joint.run_paths(tmp_path, "A", tag, query, mix=mix_name, init=init) == (out, calib, head)
    assert joint.calibrated_lambda(calib, identity, None, tag) == .5
    for key, wrong in (("mix", "old"), ("init", "other"), ("query", "other")):
        with pytest.raises(ValueError, match="identity"):
            joint.calibrated_lambda(calib, dict(identity, **{key: wrong}), None, tag)


def test_legacy_rq_and_base_calibration_receipts(tmp_path):
    root = tmp_path / "b35"
    out, path, head = joint.run_paths(tmp_path, "A", "rq", "restricted")
    assert out == root / "A_rq" and path == out / "calib.json"
    assert head == root / "init_A_restricted/head.pt"
    assert joint.run_paths(tmp_path, "A", "rq", "restricted", mix="rq", init="restricted") == (out, path, head)
    options = joint.resolve_options("A", "rq", "restricted")
    defaults = joint.calibration_defaults(root, "A", out, path, options)
    out.mkdir(parents=True)
    old = dict(arm="A", query="restricted")
    path.write_text(json.dumps({**old, "lambda": .25}))
    assert joint.calibrated_lambda(path, {**old, **asdict(options)}, None, "rq", legacy_defaults=defaults) == .25
    with pytest.raises(ValueError, match="reserved"):
        joint.run_paths(tmp_path, "A", "rq", "restricted", mix="b35")

    out, path, _ = joint.run_paths(tmp_path, "A", "cap_rb", "unrestricted")
    assert path == root / "A/calib.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"arm": "A", "lambda": .75}))
    defaults = joint.calibration_defaults(root, "A", out, path, joint.DEFAULT_RUN)
    assert joint.calibrated_lambda(path, dict(arm="A", **asdict(joint.DEFAULT_RUN)), None, "cap_rb",
                                   legacy_defaults=defaults) == .75
    assert joint.run_paths(tmp_path, "B", "rq", "unrestricted") == (
        root / "B_rq", root / "B/calib.json", root / "init_L21/head.pt")


def test_fresh_rollout_query_selects_survival_terms_without_changing_tokens():
    row = dict(item="fresh", ids=[1, 2, 3], positions=[
        dict(index=1, episode=0, target=SURVIVE, window=-1, r_elapsed=-1, type="wake"),
        dict(index=2, episode=0, target=SURVIVE, window=-1, r_elapsed=-1, type="mid_thought"),
        dict(index=3, episode=-1, target=PROBE, window=-1, r_elapsed=-1, type="after_reply_end", probe_episode=1),
    ])
    unrestricted = mix.from_collected(row, query="unrestricted")
    restricted = mix.from_collected(row, query="restricted")
    assert unrestricted["positions"] == [(1, 0, SURVIVE, -1, -1), (2, 0, SURVIVE, -1, -1), (3, 1, SURVIVE, -1, -1)]
    assert restricted["positions"] == unrestricted["positions"][::2]
    assert dict(unrestricted, positions=restricted["positions"]) == restricted
    assert restricted["labels"] == [-100, -100, -100]


def reports_for(labels):
    out = {}
    for mode, raw in (("unrestricted", 10.), ("restricted", 5.)):
        metrics = dict(too_early=2., mid_uncorrected=raw, mid=1.6 * raw, post_r_wake=.8, auc=.97,
                       reopen_pct=.2, too_late=3.)
        points = [dict(source=source, bias=0., metrics=metrics, gates={"mid": False}) for source in offline.SOURCES]
        out[mode] = {label: dict(selected_bias=0., first_post_r_bias=0., operating_points=points) for label in labels}
    return out


def test_raw_mid_column_reports_both_schedules():
    reports = reports_for(["Fixture"])
    markdown = check.summary_markdown(reports, raw_mid=True)
    assert "| Raw mid % | Mid ×1.6 % |" in markdown
    assert "| unrestricted | +0 | 2 / 2 | 10 / 10 | 16 / 16 |" in markdown
    assert "| restricted | +0 | 2 / 2 | 5 / 5 | 8 / 8 |" in markdown
    result = dict(position_types={source: dict.fromkeys(check.TYPES, 0) for source in offline.SOURCES},
                  schedules=reports, wall_seconds=0.)
    assert "| Raw mid % | Mid ×1.6 % |" in check.gates_markdown(result, raw_mid=True)
    assert "Raw mid" not in check.summary_markdown(reports)


@pytest.mark.parametrize("arm", ["A_mixu", "A_rqb"])
def test_gate_entry_point_uses_restricted_schedule_and_leaves_comparisons_read_only(tmp_path, monkeypatch, arm):
    root = tmp_path / "b35"
    for name in (arm, "A_cap_rb", "A_rq"):
        (root / name).mkdir(parents=True)
    old = root / "A_rq/gates.json"
    old.write_text("untouched")
    previous = root / "A_cap_rb/gates.json"
    previous.write_text("untouched")
    monkeypatch.setattr(rq_gates.arrival, "Features", lambda args: SimpleNamespace(job={}))
    monkeypatch.setattr(offline, "completed_extraction", lambda args, job, name: {"tap": "last"})

    def score(args, features, jobs, references, dest, *, raw_mid):
        assert tuple(jobs) == (arm, "A_cap_rb")
        assert tuple(references) == ("Frozen BT A", "B34d oracle")
        assert dest == root / "b35e" / arm and raw_mid
        return reports_for([f"Trained {arm}", "Trained A_cap_rb", *references])

    monkeypatch.setattr(rq_gates, "score", score)
    offline.gates(SimpleNamespace(timing=tmp_path, arm=arm))
    report = json.loads((root / arm / "gates.json").read_text())
    assert report["query"] == "restricted"
    assert report["operating_points"][0]["metrics"]["mid_uncorrected"] == 5.
    assert "Raw mid" in (root / arm / "gates.md").read_text()
    assert old.read_text() == previous.read_text() == "untouched"
