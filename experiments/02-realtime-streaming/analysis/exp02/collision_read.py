"""Decode the training-cut sample or the paired gate. Each engine runs in a fresh process."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from analysis.exp02 import collision_fix as fix, collision_gate, collision_rows as rows
from analysis.exp02.collision_metrics import lines
from analysis.exp02.collision_phase2 import configure, verified, PANEL_SHA, V2_SHA
from analysis.exp02.dolly_panel_audit import records
from analysis.exp02.dolly_panel_read import sha
from analysis.exp02.collision_fix import ROOT, TIMING, STORAGE, read, write


def decode(model, out, data, seeds, expected_sha=None):
    from rtstream import decode_mode
    decode_mode.check_read(out, create=True)
    file = out/'specs.jsonl'
    lines(file, data)
    if expected_sha is not None and sha(file) != expected_sha:
        raise ValueError('Gate specs SHA differs from gate_half')
    write(out/'read.json', dict(model=str(model), model_sha256=sha(model/'model.safetensors'),
          seeds=seeds, specs_sha256=sha(file), forms=fix.specs.heldout(), decode='exact_r_full'))
    start = time.monotonic()
    for seed in seeds:
        summary = out/f'summary_{seed}.json'
        subprocess.run([sys.executable, '-m', 'rtstream.eval.threshold_eval', '--model', model,
                        '--specs', file, '--rule', 'tsample', '--rule_seed', str(seed),
                        '--seed', str(seed), '--taus', '1.0', '--gpu_mem', '0.5',
                        '--out', summary, '--dump', out/'dump'], check=True)
        if read(summary)['runs'][f'tsample_c0_r1.0_seed{seed}']['rule_misses']:
            raise ValueError('Missing split logits')
        if seed == seeds[0]:
            projected = (time.monotonic()-start)*len(seeds)
            write(out/'decode_projection.json', dict(projected_s=projected))
            if projected > 7200:
                raise TimeoutError('Projected decode exceeds 2 h')


def traces(out, data, seeds):
    for seed in seeds:
        dump = out/'dump'/f'tsample_c0_r1.0_seed{seed}.jsonl.gz'
        for d, s in zip(records(dump), data, strict=True):
            log = d['rule_log']
            if (d['spec'] != s or not d['done'] or not log.get('exact_r') or log['misses']
                    or log.get('content_draw') != 'full' or d['clock_at'] != sorted(d['clock_at'])):
                raise ValueError(f"Bad rollout {s['id']}")
            yield seed, d


def retention_inputs(out):
    from rtstream import rl_native as rl, rl_native_paired as paired, rl_v2_data, rl_v2_monitor as monitor
    root = TIMING/'rl_n1d160'
    base = root/'main_v2_amend'
    args = SimpleNamespace(**read(base/'run_info.json')['args'])
    args.out = out
    lock = root/'train_code4/lock/heldout.jsonl'
    if sha(lock) != paired.HELDOUT or args.init != str(TIMING/'b38/N1d160/final'):
        raise ValueError('Changed retention reference')
    hold = list(rl.data.rows(lock))
    panel = rl.data.monitor_sample(hold, args.seed)
    waits = {s['id']: s for s in read(STORAGE/'runs/rt_p3/wait_scale2/specs_all.json')}
    selected = [dict(waits[k], streams='A') for k in read(root/'train_code9/wait_proposal.json')['wait_ids']]
    specs = {s['id']: s for s in [*panel, *selected, *map(rl_v2_data.after_wait, selected)]}
    plan = monitor.schedule(panel, selected, args)
    draws = base/'monitor_0/draws.json'
    registry = read(base/'prereg_limits.json')
    if sha(draws) != registry['baseline_sha']:
        raise ValueError('Changed step 0')
    before = read(draws)
    monitor.validate(before, plan)
    greedy_base = list(records(base/'monitor_0/greedy.jsonl'))
    by_id = {s['id']:s for s in hold}
    greedy = [dict(by_id[g['id']], streams='G') for g in greedy_base]
    return args, specs, plan, before, registry['looks']['20'], greedy, greedy_base


def retention(model, out):
    from rtstream import rl_native as rl, rl_v2_monitor as monitor
    args, specs, plan, before, limits, greedy, baseline = retention_inputs(out)
    engine = rl.Engine(args)
    reader = rl.Sampler(args, engine, rl.p4_grpo.load_tokenizer(args.init), model)
    # rl.Engine starts its own process group. Unwind through close on a guard stop.
    def interrupted(*_):
        raise SystemExit(124)
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        g = list(reader.sample(greedy, 'greedy'))
        draws = {k:monitor.read(reader, specs, p, full=False)[0] for k,p in plan.items()}
    finally:
        engine.close()
        signal.signal(signal.SIGTERM, previous)
    monitor.validate(draws, plan)
    write(out/'draws.json', draws)
    lines(out/'greedy.jsonl', g)
    stats = rl.monitor.greedy_stats(g, baseline)
    stats['failed'] = stats['greedy_delta_pp'] < -3
    rates = {k:monitor.stats.compare(monitor.metric(before,k), monitor.metric(draws,k), m)
             for k,m in limits.items()}
    return dict(greedy=stats, rates=rates)


def gate_tokenizer():
    from rtstream.p4_grpo import load_tokenizer
    return load_tokenizer(STORAGE/'runs/rt_base_markers')


def write_scores(out, scores, **metadata):
    write(out/'metrics.json', dict(scores, **metadata))
    collision_gate.check_failures(scores)


def rescore(gate, version, *, phase2=False):
    panel = gate.parent if phase2 else gate
    out = panel/f'rescore_{version}'
    if out.is_symlink() or (out.exists() and any(out.iterdir())):
        raise FileExistsError(out)
    info = read(gate/'read.json')
    seeds = info['seeds']
    file = panel/'specs.jsonl'
    if phase2:
        if gate.name != 'run' or version not in ('v2', 'v3'):
            raise ValueError('Expected phase-2 run directory and judge v2 or v3')
        digest = sha(panel/'panel_manifest.json')
        if (digest not in (PANEL_SHA, V2_SHA) or digest != info['manifest_sha256']
                or read(panel/'panel_manifest.json')['specs_sha256'] != info['specs_sha256']):
            raise ValueError('Changed phase-2 panel')
    if seeds != list(range(2 if phase2 else 4)) or info['decode'] != 'exact_r_full' or sha(file) != info['specs_sha256']:
        raise ValueError('Changed gate inputs')
    dumps = [gate/'dump'/f'tsample_c0_r1.0_seed{seed}.jsonl.gz' for seed in seeds]
    if phase2:
        info['archived_judge'] = info.pop('judge')
    receipt = dict(info, **collision_gate.manifest(version), dumps={p.name: sha(p) for p in dumps})
    data = list(records(file))
    extra = {}
    if gate.name == 'gate_half' and version != 'none':
        extra['retention'] = read(gate/'metrics.json')['retention']
    out.mkdir(exist_ok=True)
    write(out/'receipt.json', receipt)
    scores = collision_gate.score(out, traces(gate, data, seeds), gate_tokenizer(), version, phase2=phase2)
    write_scores(out, scores, model=info['model'], model_sha256=info['model_sha256'], **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['policy', 'gate', 'retention', 'rescore', 'rescore-phase2'])
    parser.add_argument('gate_dir', type=Path, nargs='?')
    parser.add_argument('--baseline', choices=['n1d160'])
    parser.add_argument('--judge', choices=[*collision_gate.VERSIONS, 'none'])
    parser.add_argument('--half-share', action='store_true')
    parser.add_argument('--tag', choices=['r2'])
    a = parser.parse_args()
    if a.baseline and (a.action != 'gate' or a.half_share or a.tag or a.judge):
        parser.error('--baseline requires plain gate')
    if a.action in ('rescore', 'rescore-phase2'):
        if not a.gate_dir or a.half_share or a.tag:
            parser.error('rescore requires a source directory')
        rescore(a.gate_dir, a.judge or 'v3', phase2=a.action == 'rescore-phase2')
        return
    if a.judge == 'none' or a.gate_dir or (a.judge and a.action != 'gate'):
        parser.error('unexpected gate directory or judge')
    if a.tag and a.action == 'policy':
        parser.error('--tag requires gate or retention')
    suffix = fix.run_suffix(a.half_share, a.tag)
    out = ROOT/(a.action+suffix)
    ref = configure(STORAGE)
    model = ROOT/('topup'+suffix)/'final'
    if a.action == 'retention':
        os.environ['RL_SPLIT_FROM'] = 'raw'
        write(out/'retention.json', retention(model, out))
        return
    tok = gate_tokenizer() if a.baseline else fix.tokenizer()
    if a.action == 'policy':
        data = [s for s in fix.effective_plan() if s['recovery']]
        decode(TIMING/'b38/N1d160/final', out, data, [0])
        engine = fix.teacher(tok)
        samples = rows.policy_rows((d for _,d in traces(out, data, [0])), tok, engine)
        lines(out/'recovery.jsonl', samples)
    else:
        data = fix.load_specs(True)
        base = verified(TIMING/'collision/phase2/v2', tok, V2_SHA)
        if data[:len(base)] != base or ref['decode'] != 'exact_r_full':
            raise ValueError('Changed v2 prefix or decoder')
        seeds = [0,1,2,3]
        if a.baseline:
            decode(TIMING/'b38/N1d160/final', ROOT/'gate_n1d160', data, seeds,
                   read(ROOT/'gate_half/read.json')['specs_sha256'])
            return
        decode(model, out, data, seeds)
        scores = collision_gate.score(out, traces(out, data, seeds), tok, a.judge or 'v1')
        receipt = read(out/'read.json')
        write_scores(out, scores, model=receipt['model'], model_sha256=receipt['model_sha256'],
                     retention=read(ROOT/('retention'+suffix)/'retention.json'))


if __name__ == '__main__':
    main()
