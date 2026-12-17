import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from analysis.exp02 import dolly_panel, dolly_panel_read as read


@pytest.fixture
def run(tmp_path, monkeypatch):
    from analysis.exp02 import timing_b38_report, timing_eval, timing_prepare
    from rtstream import p4_sem

    timing = tmp_path/'runs/timing'
    ref = timing/'b38/N1d160/final'
    cand = tmp_path/'candidate_model'
    panel = timing/'dolly_panel'
    for d in (ref, cand, panel):
        d.mkdir(parents=True)
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
        (ref/name).write_text(name)
    (cand/'config.json').write_text('{}')
    specs = [dict(id=i, src=f'dolly/{i}') for i in range(2)]
    dolly_panel.lock(panel, specs, dict(source_indices=[0, 1], inputs={'mid.jsonl': 'fixture'}))
    paths = dict(panel=panel/'panel_specs.jsonl', v2=tmp_path/'mid.jsonl')
    paths['v2'].write_bytes(paths['panel'].read_bytes())
    contexts = {(suite, i): {} for suite in paths for i in range(2)}
    monkeypatch.setattr(read, 'LOCK', dict(panel_sha256=read.sha(paths['panel']),
                                          manifest_sha256=read.sha(panel/'panel_manifest.json')))
    monkeypatch.setattr(read, 'prepare', lambda *args: (paths, contexts))
    monkeypatch.setattr(p4_sem, '_setup', lambda: (None,))
    monkeypatch.setattr(timing_prepare, 'label_cache', lambda *args, **kw: ({}, 0))
    monkeypatch.setattr(timing_eval, 'score', lambda trace, *args, **kw:
                        dict(strict=trace['passed'], mid_sentence=not trace['passed']))
    monkeypatch.setattr(timing_eval, 'aggregate', lambda rows: sum(r['mid_sentence'] for r in rows))
    monkeypatch.setattr(timing_b38_report, 'metrics', lambda n, *_: dict(failed=['mid'] if n else []))
    monkeypatch.setattr(read, 'version', lambda pkg: pkg+'-1')
    code = tmp_path/'snapshot'
    source = code/'rtstream/drivers/steprule.py'
    source.parent.mkdir(parents=True)
    source.write_text('# rule')
    (code/'COMMIT').write_text('abc123\n')
    monkeypatch.setattr(read, 'ROOT', code)
    job = SimpleNamespace(ref=ref, cand=cand, panel=panel, source=source, calls=[], bad=None,
                          out=tmp_path/'reference_run')

    def worker(cmd, check, env=None):
        assert check
        if cmd[0] == 'nvidia-smi':
            return
        assert cmd[2] == 'rtstream.eval.threshold_eval'
        model = cmd[cmd.index('--model')+1]
        seed = int(cmd[cmd.index('--seed')+1])
        assert cmd[cmd.index('--rule_seed')+1] == str(seed)
        assert cmd[cmd.index('--gpu_mem')+1] == '0.5'
        job.calls.append((model, env))
        dest = cmd[cmd.index('--dump')+1]
        dest.mkdir(exist_ok=True)
        log = dict(exact_r=True, misses=0, content_draw='full')
        if job.bad in log:
            log[job.bad] = {'exact_r': False, 'misses': 1, 'content_draw': 'topk'}[job.bad]
        items = dict(order=specs[::-1], duplicate=specs[:1]*2, missing=specs[:1],
                     extra=specs+specs[:1], changed=[dict(id=8), specs[1]]).get(job.bad, specs)
        with gzip.open(dest/f'tsample_c0_r1.0_seed{seed}.jsonl.gz', 'wt') as f:
            for sp in items:
                print(json.dumps(dict(spec=sp, rule_log=log, passed=model == cand or seed == sp['id'])), file=f)

    def invoke(*args):
        with patch.dict(os.environ, RTSTREAM_ROOT=str(tmp_path), GPUS='3', RT_STALE='1'), \
             patch.object(sys, 'argv', ['read', *map(str, args)]), patch.object(read.subprocess, 'run', worker):
            read.main()

    job.invoke = invoke
    job.reference = lambda: invoke('--reference_only', '--reference', job.ref, '--out', job.out)
    job.candidate = lambda: invoke('--reference_run', job.out, '--candidate', cand, '--out', tmp_path/'split')
    return job


def test_split_matches_combined(run, tmp_path):
    run.reference()
    receipt = run.out/'read.json'
    r = json.loads(receipt.read_bytes())
    assert r['seeds'] == [0, 1] and r['commit'] == 'abc123' and r['gpu_mem'] == .5
    assert r['versions'] == dict(torch='torch-1', vllm='vllm-1')
    assert r['model_sha256'] == {p.name: read.sha(p) for p in run.ref.iterdir()}
    assert r['code_sha256']['rtstream/drivers/steprule.py'] == read.sha(run.source)
    assert r['panel_sha256'] == read.LOCK['panel_sha256'] and r['manifest_sha256'] == read.LOCK['manifest_sha256']
    assert len(r['dumps_sha256']) == 4 and len(run.calls) == 4
    for model, env in run.calls:
        assert model == run.ref and 'RT_STALE' not in env and env['KEEP_RULE_ROUNDED'] == '0'
        assert r['environment'] == {k: v for k, v in env.items() if k.startswith('RT_') or k == 'KEEP_RULE_ROUNDED'}
    run.candidate()
    assert [m for m, _ in run.calls[4:]] == [run.cand]*4
    run.invoke('--candidate', run.cand, '--reference', run.ref, '--out', tmp_path/'combined')
    report = json.loads((tmp_path/'split/report.json').read_bytes())
    assert report.pop('reference_receipt') == str(receipt)
    assert report.pop('reference_receipt_sha256') == read.sha(receipt)
    assert report == json.loads((tmp_path/'combined/report.json').read_bytes())
    assert report['cleared'] and report['reference_gate']['failed']


@pytest.mark.parametrize('key', ['panel_sha256', 'manifest_sha256', 'environment', 'code_sha256', 'model_sha256',
                                 'versions', 'seeds', 'gpu_mem', 'commit', 'dumps_sha256', 'outcomes_sha256',
                                 'inputs_sha256'])
def test_drift_before_decode(run, monkeypatch, key):
    run.reference()
    files = dict(inputs_sha256=run.panel.parents[2]/'mid.jsonl',
                 panel_sha256=run.panel/'panel_specs.jsonl', manifest_sha256=run.panel/'panel_manifest.json',
                 code_sha256=run.source, model_sha256=run.ref/'model.safetensors',
                 commit=read.ROOT/'COMMIT', dumps_sha256=next(run.out.rglob('*.gz')),
                 outcomes_sha256=run.out/'reference_outcomes.json')
    if key in files:
        files[key].write_bytes(b'changed')
    elif key == 'versions':
        monkeypatch.setattr(read, 'version', lambda pkg: 'torch-2' if pkg == 'torch' else 'vllm-1')
    elif key == 'environment':
        original = read.worker_env
        monkeypatch.setattr(read, 'worker_env', lambda head: dict(original(head), RT_CONTENT_T='1'))
    else:
        monkeypatch.setattr(read, key.upper(), (1, 2) if key == 'seeds' else .6)
    with pytest.raises(ValueError, match=key):
        run.candidate()
    assert len(run.calls) == 4


def test_head_and_multiple_differences(run):
    arm = run.ref.parents[2]/'b35/A_rqb'
    run.ref = arm/'final'
    run.ref.mkdir(parents=True)
    (run.ref/'config.json').write_text('{}')
    head = arm/'head_folded_restricted.pt'
    head.write_text('weights')
    (arm/'read_restricted').mkdir()
    read.write_json(arm/'read_restricted/prediction.json', dict(head_sha256=read.sha(head)))
    run.reference()
    r = json.loads((run.out/'read.json').read_bytes())
    assert r['head'] == r['environment']['RT_DECISION_HEAD'] == str(head)
    assert r['head_sha256'] == read.sha(head) and r['environment']['RT_DECISION_QUERY'] == 'restricted'
    head.write_text('other')
    run.source.write_text('changed')
    with pytest.raises(ValueError, match='steprule.py.*head_sha256'):
        run.candidate()
    assert len(run.calls) == 4


@pytest.mark.parametrize('bad', ['exact_r', 'misses', 'content_draw', 'order', 'duplicate', 'missing', 'extra', 'changed'])
def test_invalid_reference_never_publishes_receipt(run, bad):
    run.bad = bad
    with pytest.raises(ValueError):
        run.reference()
    assert not (run.out/'read.json').exists()


def test_real_source_coverage(monkeypatch, tmp_path):
    monkeypatch.setenv('GPUS', '')
    monkeypatch.setattr(read, 'version', lambda pkg: 'test')
    sources = read.bindings(tmp_path, tmp_path, None)['code_sha256']
    for path in ('analysis/exp02/dolly_panel_read.py', 'analysis/exp02/timing_eval.py',
                 'analysis/exp02/timing_prepare.py', 'analysis/exp02/timing_b38_report.py',
                 'rtstream/eval/threshold_eval.py', 'rtstream/drivers/steprule.py',
                 'rtstream/drivers/common.py', 'scripts/timing_rl_gate.py'):
        assert sources[path] == read.sha(read.ROOT/path)
