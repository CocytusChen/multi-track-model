import os
from pathlib import Path
import subprocess


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "timing_bt.sh"


def test_timing_bt_launcher_dry_checks(tmp_path):
    env = dict(os.environ, RTSTREAM_ROOT=str(tmp_path), CUDA_VISIBLE_DEVICES="")
    assert os.access(SCRIPT, os.X_OK)
    subprocess.run(["bash", "-n", str(SCRIPT)], cwd=tmp_path, env=env, check=True)

    missing = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert missing.returncode == 1
    assert "export, sft or eval (includes scoring)" in missing.stderr

    unknown = subprocess.run(
        ["bash", str(SCRIPT), "unknown"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert unknown.returncode == 2
    assert unknown.stderr == "Unknown phase unknown\n"
