"""Fail closed on another session's compute or low disk. Only stop our child group."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time


def descendant(pid, root):
    while pid > 1:
        if pid == root:
            return True
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
        except FileNotFoundError:
            return True  # finished between nvidia-smi and /proc
    return False


def check(gpu, out, child):
    free = subprocess.check_output(['df', '-BG', '--output=avail', out], text=True)
    if int(free.splitlines()[-1].strip().rstrip('G')) < 30:
        raise RuntimeError('Less than 30 GiB free')
    pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True)
    if any(not descendant(int(pid), child) for pid in pids.split()):
        raise RuntimeError('Foreign compute on assigned card')


def preflight(phase, plan=None):
    from analysis.exp02.collision_fix import ROOT, TIMING, read, load_specs, latest_pilot
    from analysis.exp02.collision_rows import validate
    from analysis.exp02.mix_export_eval import read_rows
    if phase == 'regen' and plan != 'plan_v2b':
        raise ValueError('regen requires --plan plan_v2b')
    data = load_specs(plan='plan' if phase == 'pilot' else 'plan_v2b')
    if len(data) != 3000 or len(load_specs(True)) != 896:
        raise ValueError('Wrong plan size')
    dry = read(ROOT/'dry/dry.json')
    count = 0
    for row in read_rows(ROOT/'dry/train.jsonl'):
        validate(row)
        count += 'branch' in row
    if count != dry['recovery'] or not count or dry['dropped']:
        raise ValueError('Bad recovery preflight')
    if phase == 'regen':
        _, cost = latest_pilot(plan)
        if cost['alert_main']:
            print(f"projected cost {cost['total_gpu_hours']:.2f} GPU-h exceeds 8")
    if phase.startswith('gate'):
        candidate = TIMING/'b38/N1d160' if phase == 'gate_n1d160' else ROOT/phase.replace('gate','topup')
        if not (candidate/'final/DONE').is_file():
            raise ValueError('Missing candidate')


def supervise(gpu, out, cmd):
    from analysis.exp02.collision_fix import read, write, ROOT
    def interrupted(*_):
        raise SystemExit(124)
    signal.signal(signal.SIGTERM, interrupted)
    with (out/'job.log').open('x') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                check(gpu, out, proc.pid)
                if time.time()-max(p.stat().st_mtime for p in out.iterdir()) > 1200:
                    raise TimeoutError('No progress for 20 minutes')
                if out.name.startswith('topup') and not (out/'projection.json').exists():
                    path = out/'train_log.jsonl'
                    if path.exists():
                        import json
                        steps = read(out/'run_info.json')['steps']
                        entries = path.read_text().splitlines(keepends=True)
                        complete = [json.loads(line) for line in entries if line.endswith('\n')]
                        if complete and complete[-1]['step'] >= steps*.1:
                            last = complete[-1]
                            cost = read(ROOT/'regen/generation.json')['projection']
                            hours = last['wall']/last['step']*steps/3600
                            total = cost['total_gpu_hours'] - cost['gpu_hours']['topup'] + hours
                            write(out/'projection.json', dict(step=last['step'], hours=hours, total=total))
                            if total > 24 or hours > 3:
                                raise TimeoutError('Top-up exceeds projection ceiling')
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                # The child logs to job.log. Surface a measured refusal to
                # the launcher too, even though its success path won't run.
                if out.name in ('pilot2', 'pilot2_mini') and (out/'projection.json').is_file():
                    cost = read(out/'projection.json')
                    print(f"{out.name} refused, projected GPU-h {cost['total_gpu_hours']}, "
                          f"unestimated kinds {cost['unestimated_kinds']}. See {out/'projection.json'}",
                          file=sys.stderr)
                raise SystemExit(proc.returncode)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == '__main__':
    if sys.argv[1] == 'preflight':
        preflight(*sys.argv[2:])
    else:
        supervise(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
