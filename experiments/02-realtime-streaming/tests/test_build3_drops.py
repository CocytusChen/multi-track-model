import json
import os
from pathlib import Path

import pytest

from analysis.exp02 import build3_drops as drops


def jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


@pytest.fixture
def run_dir(tmp_path):
    inputs = {
        "direct_read_cont50/read_verdicts.jsonl": [
            dict(id="z-read", part="bank", verdict="REJECT"),
        ],
        "direct_read_cont_rest/read_verdicts.jsonl": [
            dict(id="a-extract", part="partner", verdict="ACCEPT"),
        ],
        "direct_read_harvest/read_verdicts.jsonl": [
            dict(id="b-extract", part="bank", verdict="ACCEPT"),
        ],
        "direct_read_harvest_rest/read_verdicts.jsonl": [
            dict(id="other", part="partner", verdict="ACCEPT"),
        ],
        "gold_post/repair_bad.json": json.dumps([
            dict(id="b-extract", verdict="missing"),
            dict(id="a-extract", verdict="wrong"),
        ]),
        "repair_gold/plan.jsonl": [
            dict(id="z-gold", part="bank", reason="gold_drop_ambiguous"),
            dict(id="other", part="partner", reason="takeup_present"),
            dict(id="m-gold", part="partner", reason="gold_drop_ill_posed"),
        ],
        "repair_gold/still_failing.jsonl": [
            dict(id="b-repair", part="partner", last_reason="gold_wrong"),
            dict(id="a-repair", part="bank", last_reason="uptake_resolve"),
        ],
        "rgfa/partners.jsonl": [
            dict(fix=dict(row_id="other", origin="partner")),
            dict(fix=dict(row_id="a-retry", origin="bank")),
        ],
        "rgfa_harvest2/accepted.jsonl": [
            dict(spec=dict(fix=dict(row_id="other", origin="partner"))),
        ],
    }
    run = tmp_path / "run"
    for name, rows in inputs.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rows if isinstance(rows, str) else jsonl(rows), encoding="utf-8")
    return run


@pytest.mark.parametrize("override_inputs", [False, True], ids=["defaults", "overrides"])
def test_rebuild(run_dir, tmp_path, override_inputs):
    out = tmp_path / "rebuild"
    args = [str(run_dir), str(out)]
    if override_inputs:
        args = [
            str(tmp_path / "unused_run"), str(out),
            "--read-verdicts", *[str(run_dir / path) for path in reversed(drops.READ_VERDICTS)],
            "--extraction-failures", str(run_dir / "gold_post/repair_bad.json"),
            "--repair-plan", str(run_dir / "repair_gold/plan.jsonl"),
            "--repair-failures", str(run_dir / "repair_gold/still_failing.jsonl"),
            "--retry-plan", str(run_dir / "rgfa/partners.jsonl"),
            "--retry-accepted", str(run_dir / "rgfa_harvest2/accepted.jsonl"),
        ]
    drops.main(args)

    assert (out / drops.POST_READ_DROPS).read_bytes() == jsonl([
        dict(row_id="a-extract", origin="partner", why="extract_gold", drop="repair"),
        dict(row_id="b-extract", origin="bank", why="extract_gold", drop="repair"),
        dict(row_id="z-read", origin="bank", why="read_reject", drop="repair"),
    ]).encode("utf-8")
    assert (out / drops.REPAIR_DROPS).read_bytes() == jsonl([
        dict(row_id="m-gold", origin="partner", why="gold_drop_ill_posed", drop="repair"),
        dict(row_id="z-gold", origin="bank", why="gold_drop_ambiguous", drop="repair"),
        dict(row_id="a-repair", origin="bank", why="repair_failed", last_reason="uptake_resolve", drop="repair"),
        dict(row_id="b-repair", origin="partner", why="repair_failed", last_reason="gold_wrong", drop="repair"),
        dict(row_id="a-retry", origin="bank", why="retry_failed", drop="repair"),
    ]).encode("utf-8")


def test_refuses_existing_output_dir(run_dir, capsys):
    original = run_dir / drops.REPAIR_DROPS
    original.write_bytes(b"archived file\n")
    with pytest.raises(SystemExit, match="2"):
        drops.main([str(run_dir), str(run_dir)])
    assert str(run_dir) in capsys.readouterr().err
    assert original.read_bytes() == b"archived file\n"
    assert not (run_dir / drops.POST_READ_DROPS).exists()


def test_refuses_harvest_outside_retry_plan(run_dir, tmp_path, capsys):
    harvested = run_dir / "rgfa_harvest2/accepted.jsonl"
    harvested.write_text(jsonl([dict(spec=dict(fix=dict(row_id="unplanned", origin="bank")))]), encoding="utf-8")
    out = tmp_path / "rebuild"
    with pytest.raises(SystemExit, match="2"):
        drops.main([str(run_dir), str(out)])
    assert "unplanned: harvested accept has no matching stage-a plan row" in capsys.readouterr().err
    assert not out.exists()


def test_real_drop_lists(tmp_path):
    storage = os.environ.get("RTSTREAM_ROOT")
    if not storage or os.environ.get("B3_DROPS_REAL") != "1":
        pytest.skip("set RTSTREAM_ROOT and B3_DROPS_REAL=1 to compare the archived run3 drop lists")
    run = Path(storage) / "runs/timing/build3/fix_dev/run3"
    out = tmp_path / "rebuild"
    drops.main([str(run), str(out)])

    for name in (drops.POST_READ_DROPS, drops.REPAIR_DROPS):
        indexes = []
        for path in (run / name, out / name):
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            indexed = {row["row_id"]: row for row in rows}
            assert len(indexed) == len(rows), f"{name} has duplicate row IDs"
            indexes.append(indexed)
        assert indexes[0] == indexes[1], name
        assert (run / name).read_bytes() == (out / name).read_bytes(), name
