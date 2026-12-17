"""Round 3b : build3_regen.guard (guard / memguard) stops the child's whole process group after any stop
or child exit, then checks the assigned card by PID and kills what is ours there. Fake children spawn grandchildren;
nvidia-smi is replaced by a fake PID list. CPU only."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from analysis.exp02 import build3_regen as b


def child_code(marker, *, setsid=False, ignore_term=False, child_exits=False, tmpdir=None):
    """A child that spawns one grandchild (sleep 300) and then sleeps (or exits at once). The grandchild writes its
    PID to MARKER once it is set up (after setsid / signal setup)."""
    g = ('import os, signal, time\n'
         + ('os.setsid()\n' if setsid else '')
         + ('signal.signal(signal.SIGTERM, signal.SIG_IGN)\n' if ignore_term else '')
         + f'open({str(marker)!r} + ".tmp", "w").write(str(os.getpid())); os.rename({str(marker)!r} + ".tmp", '
           f'{str(marker)!r})\ntime.sleep(300)\n')
    env = f'dict(os.environ, TMPDIR={tmpdir!r})' if tmpdir else 'dict(os.environ)'
    return (f'import os, subprocess, sys, time\n'
            f'subprocess.Popen([sys.executable, "-c", {g!r}], env={env})\n'
            f'while not os.path.exists({str(marker)!r}): time.sleep(.05)\n'
            + ('' if child_exits else 'time.sleep(300)\n'))


def gone(pid):
    return not b.alive(pid)


def records(dest):
    return [json.loads(x) for x in (Path(dest)/b.HOST_LOG).read_text().splitlines()]


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(b, 'GROUP_TERM_WAIT_S', 2)
    monkeypatch.setattr(b, 'SWEEP_TERM_WAIT_S', 1)


def test_memguard_stop_kills_grandchild(tmp_path, monkeypatch, fast):
    marker = tmp_path/'g.pid'
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0 if not marker.exists() else 10.0)
    dest = tmp_path/'cpu'
    dest.mkdir()
    with pytest.raises(SystemExit) as e:
        b.guard(None, str(dest), [sys.executable, '-c', child_code(marker, ignore_term=True)], gpu_check=False,
                stall_s=None)
    assert e.value.code == b.MEM_LOW_RC
    pid = int(marker.read_text())
    assert gone(pid)
    g = [r for r in records(dest) if r['event'] == 'group_stopped']
    assert len(g) == 1 and pid in g[0]['term'] and pid in g[0]['kill'] and g[0]['left'] == [] and g[0]['why'] == 'stop'


def test_child_exit_leaves_no_orphan(tmp_path, monkeypatch, fast):
    """The child exits 0 while its grandchild (same group, now orphaned) still runs: the group stop removes it."""
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0)
    marker = tmp_path/'g.pid'
    dest = tmp_path/'cpu'
    dest.mkdir()
    b.guard(None, str(dest), [sys.executable, '-c', child_code(marker, child_exits=True)], gpu_check=False,
            stall_s=None)
    pid = int(marker.read_text())
    assert gone(pid)
    g = [r for r in records(dest) if r['event'] == 'group_stopped']
    assert g and g[0]['why'] == 'child_exit' and pid in g[0]['term']


def test_timeout_signal_stops_group(tmp_path, monkeypatch, fast):
    """timeout's SIGTERM reaches the guard (exit 124): the group is still stopped, SIGKILL for a TERM-ignoring one."""
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0)
    marker = tmp_path/'g.pid'
    dest = tmp_path/'cpu'
    dest.mkdir()

    def term():
        while not marker.exists():
            time.sleep(.05)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=term, daemon=True).start()
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as e:
        b.guard(None, str(dest), [sys.executable, '-c', child_code(marker, ignore_term=True)], gpu_check=False,
                stall_s=None)
    assert e.value.code == 124 and gone(int(marker.read_text()))
    assert signal.getsignal(signal.SIGTERM) == before          # the guard restores the handler


def test_foreign_compute_stop_sweeps_card_by_pid(tmp_path, monkeypatch, fast):
    """A grandchild that left the group (setsid, like an orphaned EngineCore) with TMPDIR = the job's scratch is on the
    card: killed by explicit PID (SIGKILL: it ignores SIGTERM) and logged. Our unrelated process on the card and
    another user's (PID 1) are left alone."""
    from analysis.exp02 import collision_guard
    scratch = tmp_path/'job/scratch'
    (scratch/'sub').mkdir(parents=True)
    monkeypatch.setenv(b.SCRATCH_ENV, str(scratch))
    marker = tmp_path/'g.pid'
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'], start_new_session=True,
                             env=dict(os.environ, TMPDIR=str(tmp_path/'elsewhere')))
    try:
        card = []

        def check(gpu, out, child):
            if marker.exists():
                card[:] = [int(marker.read_text()), other.pid, 1]
                raise RuntimeError('Foreign compute on assigned card')
        monkeypatch.setattr(collision_guard, 'check', check)
        monkeypatch.setattr(b, 'compute_pids', lambda gpu: [p for p in card if b.alive(p)])
        dest = tmp_path/'gen'
        dest.mkdir()
        code = child_code(marker, setsid=True, ignore_term=True, tmpdir=str(scratch/'sub'))
        with pytest.raises(RuntimeError, match='Foreign compute'):
            b.guard('7', str(dest), [sys.executable, '-c', code])
        pid = int(marker.read_text())
        assert gone(pid) and other.poll() is None and b.alive(1)
        recs = records(dest)
        killed = [r for r in recs if r['event'] == 'leftover_killed']
        assert [(r['pid'], r['how'], r['signal']) for r in killed] == [(pid, 'tmpdir', 'SIGKILL')]
        clean = [r for r in recs if r['event'] in ('card_clean', 'card_leftover')]
        assert clean[-1]['event'] == 'card_clean' and 1 in clean[-1]['other_on_card']
        assert other.pid in clean[-1]['other_on_card']
    finally:
        other.kill()
        other.wait()


def test_sweep_failure_is_logged_not_fatal(tmp_path, monkeypatch, fast):
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0)
    from analysis.exp02 import collision_guard
    monkeypatch.setattr(collision_guard, 'check', lambda *a: None)

    def broken(gpu):
        raise subprocess.CalledProcessError(9, 'nvidia-smi')
    monkeypatch.setattr(b, 'compute_pids', broken)
    dest = tmp_path/'gen'
    dest.mkdir()
    b.guard('7', str(dest), [sys.executable, '-c', 'pass'])
    assert any(r['event'] == 'card_sweep_failed' for r in records(dest))


def test_job_scratch_ignores_shared_temp(monkeypatch):
    monkeypatch.delenv(b.SCRATCH_ENV, raising=False)
    monkeypatch.setenv('TMPDIR', '/tmp')
    assert b.job_scratch() is None
    monkeypatch.setenv('TMPDIR', '/x/run/scratch/')
    assert b.job_scratch() == '/x/run/scratch'
