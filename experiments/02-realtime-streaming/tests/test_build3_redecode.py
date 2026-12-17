"""Build 3 amendment 2: r3 re-decode launcher, receipt, side-by-side and run-pooled source (CPU only).
Reads the frozen suite, the r3 proposal and the 14 Dec read; writes only under the pytest basetemp."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from rtstream import paths as rtpaths

from analysis.exp02 import build3_mde as m, build3_redecode as rd

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/build3_reference_redecode.sh"
OLD_OBS = m.TIMING / "build3/mde/inputs/collision_c_rescore/observations.jsonl"
FROZEN = rd.SUITES / "collision_c/specs.jsonl"
R3_SPECS = rd.R3 / "specs_proposed.jsonl"
needs_proposal = pytest.mark.skipif(
    not all(path.is_file() for path in (FROZEN, R3_SPECS, rd.SUITES / "manifest.json", rd.R3 / "manifest.json")),
    reason="requires the unreleased frozen collision suite and r3 proposal",
)
needs_old_read = pytest.mark.skipif(
    not (rd.OLD_READ / "read.json").is_file(), reason="requires the unreleased reference collision read receipt",
)
needs_observations = pytest.mark.skipif(
    not OLD_OBS.is_file(), reason="requires the unreleased reference collision observations",
)


@pytest.fixture
def exact_env(monkeypatch):
    monkeypatch.setenv("RT_EXACT_R", "1")
    monkeypatch.setenv("RT_CONTENT_DRAW", "full")


@pytest.fixture
def fake_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"stub weights")
    (model / "DONE").write_text("stub\n")
    return model


# ---------------------------------------------------------------- receipt

@needs_proposal
def test_check_proposal_pins():
    p = rd.check_proposal()
    assert p["proposed_sha256"] == rd.R3_PROPOSED_SHA and p["frozen_suite_unchanged"] is True
    assert p["frozen_manifest_sha256"] == rd.SUITES_MANIFEST_SHA


@needs_proposal
def test_check_proposal_refuses_changed_r3(tmp_path):
    r3 = tmp_path / "r3"
    shutil.copytree(rd.R3, r3)
    rd.check_proposal(r3=r3)
    with (r3 / "specs_proposed.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="pin"):
        rd.check_proposal(r3=r3)


@needs_proposal
def test_receipt_refuses_wrong_specs(tmp_path, exact_env, fake_model):
    dest = tmp_path / "frozen"
    dest.mkdir()
    shutil.copy(FROZEN, dest / "specs.jsonl")
    with pytest.raises(ValueError, match="differ from the r3 proposal"):
        rd.receipt(dest, fake_model)
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    lines = R3_SPECS.read_text().splitlines(keepends=True)
    (tampered / "specs.jsonl").write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="differ from the r3 proposal"):
        rd.receipt(tampered, fake_model)
    assert not (dest / "read.json").exists() and not (tampered / "read.json").exists()


@needs_proposal
@needs_old_read
def test_receipt_records_proposal(tmp_path, exact_env, fake_model, monkeypatch):
    dest = tmp_path / "r3"
    dest.mkdir()
    shutil.copy(R3_SPECS, dest / "specs.jsonl")
    with pytest.raises(ValueError, match="Seeds"):
        rd.receipt(dest, fake_model, [0, 1])
    monkeypatch.setenv("RT_CONTENT_DRAW", "topk_redraw")
    with pytest.raises(ValueError, match="Decode mode"):
        rd.receipt(dest, fake_model)
    monkeypatch.setenv("RT_CONTENT_DRAW", "full")
    info = rd.receipt(dest, fake_model)
    on_disk = json.loads((dest / "read.json").read_bytes())
    assert on_disk == json.loads(json.dumps(info))
    assert on_disk["specs_sha256"] == rd.R3_PROPOSED_SHA and on_disk["decode"] == "exact_r_full"
    assert on_disk["seeds"] == [0, 1, 2, 3] and on_disk["model_sha256"] == rd.sha(fake_model / "model.safetensors")
    p = on_disk["proposal"]
    assert p["manifest_sha256"] == rd.R3_MANIFEST_SHA and p["frozen_collision_sha256"] == rd.FROZEN_COLLISION_SHA
    rd.check_receipt(on_disk)
    with pytest.raises(FileExistsError):
        rd.receipt(dest, fake_model)                       # write-once
    old = json.loads((rd.OLD_READ / "read.json").read_bytes())
    with pytest.raises(ValueError, match="r3 re-decode receipt"):
        rd.check_receipt(old)


# ---------------------------------------------------------------- launcher

def launcher(*args, **env):
    full = {k: v for k, v in os.environ.items() if not k.startswith("B3_REDEC_")}
    full.update(CUDA_VISIBLE_DEVICES="", **env)
    return subprocess.run(["bash", str(SCRIPT), *map(str, args)], cwd=REPO, env=full, capture_output=True, text=True)


@needs_proposal
def test_launcher_dry_run(tmp_path):
    assert os.access(SCRIPT, os.X_OK)
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    out = tmp_path / "redec"
    result = launcher("--dry-run", out, 3)
    assert result.returncode == 0, result.stderr
    assert not out.exists() and list(tmp_path.iterdir()) == []
    lines = result.stdout.splitlines()
    decodes = [l for l in lines if "rtstream.eval.threshold_eval" in l]
    assert len(decodes) == 4
    for seed, line in enumerate(decodes):
        assert line.startswith("timeout -k 60s 1800s env CUDA_VISIBLE_DEVICES=3 ")
        assert f"--specs {out}/collision_c/specs.jsonl --rule tsample --rule_seed {seed} --seed {seed} " in line
        assert f"--taus 1.0 --gpu_mem 0.5 --out {out}/collision_c/summary_{seed}.json --dump {out}/collision_c/dump" in line
        assert f"--model {rd.MODEL} " in line
    assert any(f"cp -n {R3_SPECS} {out}/collision_c/specs.jsonl" in l for l in lines)
    assert sum("build3_redecode receipt" in l and "--seeds 0 1 2 3" in l for l in lines) == 1
    assert sum("gzip -t" in l for l in lines) == 4
    assert sum("check-collision-dump" in l for l in lines) == 4
    assert sum("Projected GPU hours" in l for l in lines) == 1
    assert sum("df -BG" in l for l in lines) == 1 and sum("nvidia-smi -i 3" in l for l in lines) == 1
    assert "collision decode env matches the gate reference" in lines
    assert any("r3 proposal" in l and "frozen suite unchanged" in l for l in lines)
    assert any("rtstream.decode_mode read" in l for l in lines)
    assert sum(l.startswith("write ") and l.split(":")[0].endswith(".DONE") for l in lines) == 5
    assert lines[-1].startswith(f"write {out}/DONE")
    # Every step carries timeout -k; the only non-timeout lines are the dry-run notes and check output.
    for l in lines:
        assert l.startswith(("timeout -k 60s ", "write ", "df -BG ", "require no compute apps", "r3 proposal",
                             "collision decode env matches")), l
    out.mkdir()
    assert launcher("--dry-run", out, 3).returncode == 2


def test_launcher_refuses_stub_only_env(tmp_path, fake_model):
    result = launcher("--dry-run", tmp_path / "x", 3, B3_REDEC_MODEL=str(fake_model))
    assert result.returncode == 2 and "for --stub only" in result.stderr
    result = launcher("--dry-run", tmp_path / "x", 3, B3_REDEC_STUB_DROP="dump_1")
    assert result.returncode == 2 and "for --stub only" in result.stderr
    assert not (tmp_path / "x").exists()


@needs_proposal
def test_launcher_stub_writes_expected_files(tmp_path, fake_model):
    out = tmp_path / "stub"
    result = launcher("--stub", out, 0, B3_REDEC_MODEL=str(fake_model))
    assert result.returncode == 0, result.stdout + result.stderr
    dest = out / "collision_c"
    expected = [out / "DONE", out / "collision_c.DONE", dest / "decode_mode", dest / "read.json", dest / "specs.jsonl"]
    for seed in range(4):
        expected += [dest / f"summary_{seed}.json", dest / f"summary_{seed}.json.DONE",
                     dest / f"dump/tsample_c0_r1.0_seed{seed}.jsonl.gz"]
    for path in expected:
        assert path.is_file() and path.stat().st_size, path
    assert rd.sha(dest / "specs.jsonl") == rd.R3_PROPOSED_SHA
    info = json.loads((dest / "read.json").read_bytes())
    rd.check_receipt(info)
    assert info["model"] == str(fake_model)
    assert (out / "DONE").read_text().rstrip().endswith("STUB")
    assert "Projected GPU hours" in result.stdout and "stub: no GPU" in result.stdout
    # A stub read is not a reference: run-pooled refuses its model.
    with pytest.raises(ValueError, match="Changed collision inputs"):
        m.collision_c_source(dest, R3_SPECS)


@pytest.mark.parametrize("drop", ["dump_2", "summary_1"])
@needs_proposal
def test_launcher_stub_catches_missing_output(tmp_path, fake_model, drop):
    out = tmp_path / "stub"
    result = launcher("--stub", out, 0, B3_REDEC_MODEL=str(fake_model), B3_REDEC_STUB_DROP=drop)
    assert result.returncode == 2
    assert "Missing output" in result.stderr
    seed = int(drop[-1])
    assert not (out / "DONE").exists() and not (out / "collision_c.DONE").exists()
    assert not (out / f"collision_c/summary_{seed}.json.DONE").exists()
    assert (out / f"collision_c/summary_{seed - 1}.json.DONE").exists()


@needs_proposal
def test_launcher_overall_cap(tmp_path, fake_model):
    out = tmp_path / "stub"
    result = launcher("--stub", out, 0, B3_REDEC_MODEL=str(fake_model), B3_REDEC_CAP_S="30")
    assert result.returncode == 3 and "Overall cap" in result.stderr
    assert not (out / "DONE").exists()


# ---------------------------------------------------------------- side by side

@needs_proposal
@needs_observations
def test_side_by_side_identical_reads_zero():
    result = rd.side_by_side(OLD_OBS, OLD_OBS, FROZEN, R3_SPECS, draws=500)
    assert result["cells"]["unchanged"] + result["cells"]["changed"] == 448
    assert result["cells"]["rollouts_compared"] == 4 * result["cells"]["unchanged"]
    assert all(v["identical"] == v["n"] for v in result["identical_rollouts"].values())
    assert {r["metric"] for r in result["rows"]} == set(rd.METRICS)
    for r in result["rows"]:
        if r["metric"] == "latency_p90_s":
            assert r["diff_s"] == 0 and r["ci95_diff_s"] == [0, 0], r
        else:
            assert r["diff_pt"] == 0 and r["ci95_diff_pt"] == [0, 0] and r["zero_in_ci"], r
            assert r["hits_old"] == r["hits_new"] and r["n_old"] == r["n_new"]


@needs_proposal
@needs_observations
def test_side_by_side_excludes_changed_cells_and_sees_a_difference(tmp_path):
    keep, changed = rd.unchanged_ids(FROZEN, R3_SPECS)
    assert len(changed) == 85 and not keep & changed
    rows = rd.read_rows(OLD_OBS)
    flipped = 0
    with (tmp_path / "new.jsonl").open("w") as f:
        for r in rows:
            if r["kind"] == "backchannel" and r.get("stop_20") is not None and r["task"] == "gsm8k" and flipped < 10:
                r = dict(r, stop_20=not r["stop_20"])
                flipped += 1
            elif r["id"] in changed:
                r = dict(r, exposed=not r["exposed"])       # changed cells never enter the comparison
            f.write(json.dumps(r) + "\n")
    result = rd.side_by_side(OLD_OBS, tmp_path / "new.jsonl", FROZEN, R3_SPECS, draws=500)
    by = {(r["metric"], r["group"]): r for r in result["rows"]}
    assert by["exposed", "all"]["diff_pt"] == 0
    stop = by["stop_20", "gsm8k"]
    assert stop["hits_new"] != stop["hits_old"] and stop["n_new"] == stop["n_old"]
    assert by["stop_20", "dolly"]["diff_pt"] == 0
    assert by["open_at_cue", "all"]["diff_pt"] == 0


@needs_observations
def test_cohorts_match_collision_rows():
    """The side-by-side cohorts reproduce collision_rows' reference counts on the full 14 Dec read."""
    obs = rd.read_rows(OLD_OBS)
    cs = rd.cohorts(obs)
    rows = {r["metric"]: r for r in m.collision_rows(obs, "collision_c", 2000) if "metric" in r}
    for key in ("stop_20", "open_at_cue", "natural"):
        ref = rows[key]["reference"]
        assert (sum(v for _, v in cs[key]), len(cs[key])) == (ref["hits"], ref["n"]), key
    assert rd.p90([v for _, v in cs["latency_p90_s"]]) == rows["latency_p90_s"]["reference"]["value_s"]
    assert len(cs["latency_p90_s"]) == rows["latency_p90_s"]["reference"]["n"]


@needs_proposal
@needs_observations
def test_side_by_side_cli_refuses_existing(tmp_path):
    out = tmp_path / "sbs.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO))
    cmd = [rtpaths.vllm_python(), "-m", "analysis.exp02.build3_redecode", "side-by-side",
           str(OLD_OBS), str(OLD_OBS), "--out", str(out), "--draws", "200"]
    assert subprocess.run(cmd, cwd=REPO, env=env, capture_output=True).returncode == 0
    assert out.exists() and out.with_suffix(".md").exists()
    assert json.loads(subprocess.run(cmd[:-4] + ["--out", str(tmp_path / "b.json"), "--draws", "200"], cwd=REPO,
                                     env=env, capture_output=True, text=True).stdout)["outside"] == []
    assert subprocess.run(cmd, cwd=REPO, env=env, capture_output=True).returncode != 0


# ---------------------------------------------------------------- run-pooled source

def fake_read(root, specs, info):
    root.mkdir()
    shutil.copy(specs, root / "specs.jsonl")
    (root / "read.json").write_text(json.dumps(info))
    (root / "dump").mkdir()
    for s in range(4):
        (root / f"dump/tsample_c0_r1.0_seed{s}.jsonl.gz").write_bytes(b"x")
        (root / f"summary_{s}.json.DONE").write_text("x\n")
    return root


def r3_info():
    old = json.loads((rd.OLD_READ / "read.json").read_bytes())
    return dict(old, specs_sha256=rd.R3_PROPOSED_SHA, proposal=rd.check_proposal())


@needs_proposal
@needs_old_read
def test_run_pooled_refuses_mixed_reference(tmp_path):
    out = tmp_path / "pooled"
    # 14 Dec read with the r3 specs.
    with pytest.raises(ValueError, match="Mixed reference"):
        m.run_pooled(out, collision_c_read=rd.OLD_READ, collision_c_specs=R3_SPECS, dry_check=True)
    # Only one of the two.
    with pytest.raises(ValueError, match="both"):
        m.run_pooled(out, collision_c_read=rd.OLD_READ, dry_check=True)
    # An r3 read scored with the frozen specs.
    new = fake_read(tmp_path / "new", R3_SPECS, r3_info())
    with pytest.raises(ValueError, match="Mixed reference"):
        m.run_pooled(out, collision_c_read=new, collision_c_specs=FROZEN, dry_check=True)
    # Frozen specs in a folder other than the 14 Dec read.
    other = fake_read(tmp_path / "other", FROZEN, json.loads((rd.OLD_READ / "read.json").read_bytes()))
    with pytest.raises(ValueError, match="Mixed reference"):
        m.run_pooled(out, collision_c_read=other, collision_c_specs=FROZEN, dry_check=True)
    # r3 specs without the r3 receipt.
    bare = fake_read(tmp_path / "bare", R3_SPECS, dict(r3_info(), proposal={}))
    with pytest.raises(ValueError, match="r3 re-decode receipt"):
        m.run_pooled(out, collision_c_read=bare, collision_c_specs=R3_SPECS, dry_check=True)
    # Incomplete r3 read.
    (new / "summary_3.json.DONE").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        m.run_pooled(out, collision_c_read=new, collision_c_specs=R3_SPECS, dry_check=True)
    assert not out.exists()


@needs_proposal
@needs_old_read
def test_run_pooled_accepts_matched_sources(tmp_path):
    out = tmp_path / "pooled"
    new = fake_read(tmp_path / "new", R3_SPECS, r3_info())
    plan = m.run_pooled(out, collision_c_read=new, collision_c_specs=R3_SPECS, dry_check=True)
    assert plan["collision_c"]["version"] == "r3" and not plan["collision_c"]["legacy"]
    assert str(out / "inputs/collision_c_rescore") in plan["writes"]
    plan = m.run_pooled(out, collision_c_read=rd.OLD_READ, collision_c_specs=FROZEN, dry_check=True)
    assert plan["collision_c"]["version"] == "frozen"
    legacy = m.run_pooled(m.TIMING / "build3/mde/never_written", dry_check=True)
    assert legacy["collision_c"] == dict(version="frozen", read="(rescore under OUT/../inputs)",
                                         specs_sha256=rd.FROZEN_COLLISION_SHA, legacy=True,
                                         rescore=str(m.TIMING / "build3/mde/inputs/collision_c_rescore"))
    assert not out.exists() and not (m.TIMING / "build3/mde/never_written").exists()
