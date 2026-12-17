"""gpujob3.sh: the disk is rechecked after the GPU locks are taken (review 28 Nov). Stub nvidia-smi / df on PATH."""
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/gpujob3.sh"


def stub(path, body):
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def setup(tmp_path, df_values):
    bin_ = tmp_path / "bin"; bin_.mkdir()
    # an empty GPU: no compute processes, 0 MiB used
    stub(bin_ / "nvidia-smi", 'case "$*" in *compute-apps*) ;; *uuid*) echo GPU-x;; *memory.used*) echo 0;; esac\n')
    seq = tmp_path / "df_seq"; seq.write_text("\n".join(map(str, df_values)) + "\n")
    # each call pops the next free-space value (the last one repeats)
    stub(bin_ / "df", f'v=$(head -1 {seq}); n=$(wc -l < {seq}); [ "$n" -gt 1 ] && sed -i 1d {seq}\n'
                      'echo Avail; echo " ${v}G"\n')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", GJ_STORAGE=str(tmp_path / "st"),
               GJ_LOCKS=str(tmp_path / "locks"), GJ_VOLUME="/", DISK_MIN="30", GJ_WAIT_S="0", GJ_POLL_S="0")
    return env


def run(tmp_path, df_values):
    env = setup(tmp_path, df_values)
    out = tmp_path / "ran"
    p = subprocess.run(["bash", str(SCRIPT), "t1", "3", "bash", "-c", f"echo $GPUS > {out}"], env=env, timeout=60)
    record = (tmp_path / "st/runs/rt_p3/run_record_p3.md").read_text()
    return p.returncode, out, record


def test_starts_when_disk_ok(tmp_path):
    rc, out, record = run(tmp_path, [50])
    assert rc == 0 and out.read_text().strip() == "3"
    assert "t1 start on GPU 3" in record and "WAITING" not in record
    assert not any((tmp_path / "locks").iterdir())          # lock released after the job


def test_recheck_after_lock_releases_and_waits(tmp_path):
    # queue-time check passes (50), the disk drops before the recheck (10), then the wait sees 10 and recovers (40, 40)
    rc, out, record = run(tmp_path, [50, 10, 10, 40, 40])
    assert rc == 0 and out.read_text().strip() == "3"
    assert "locks released, disk below 30 GB after acquiring GPU 3" in record
    assert "WAITING: disk below 30 GB" in record
    assert record.index("locks released") < record.index("t1 start on GPU 3")
