"""One fixed paired read. No resumption, seed selection or partial inference."""
from rtstream import paths as rtpaths

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from analysis.exp02.dolly_panel import digest, verified
from analysis.exp02.dolly_panel_audit import records

SEEDS = (0, 1)
Z = 1.644854
GPU_MEM = 0.5
ROOT = Path(__file__).resolve().parents[2]
#
LOCK = dict(panel_sha256='64aca7e594a2985d0d9faa7d604f2e5a6fc3b7da0ca4ee5cbc7dc4c5662facfa',
            manifest_sha256='7c3f365f9f1037c2907a6e750f6db0ace817ec6f4ef940af36b7e7519de8c529')


def paired(expected, candidate, reference):
    """Keys are (suite, id, seed). Each value is one binary outcome."""
    keys = {(suite, sid, s) for suite, sid in expected for s in SEEDS}
    for arm in (candidate, reference):
        if arm.keys() != keys or any(type(v) is not bool for v in arm.values()):
            raise ValueError('Invalid or missing paired outcomes')
    result = {}
    for name in ('dolly', 'mid'):
        items = sorted(k for k in expected if (k[0] == 'panel') == (name == 'dolly'))
        delta = [mean(candidate[suite, sid, s] - reference[suite, sid, s] for s in SEEDS)
                 for suite, sid in items]
        d = mean(delta)
        se = stdev(delta) / math.sqrt(len(items))
        lower, upper = d-Z*se, d+Z*se
        result[name] = dict(n=len(items), d=d, se=se, lower=lower, upper=upper,
                            noninferior=lower > -.03 if name == 'dolly' else upper < .01,
                            regression=upper < 0 if name == 'dolly' else lower > 0)
    return dict(endpoints=result, noninferior=all(x['noninferior'] for x in result.values()),
                regression=any(x['regression'] for x in result.values()))


def prepare(storage, panel, setup):
    from analysis.exp02.timing_prepare import eval_paths, render
    manifest = json.loads((panel/'panel_manifest.json').read_bytes())
    specs = verified(panel)
    for name, sha in manifest['inputs'].items():
        if digest((storage/name).read_bytes()) != sha:
            raise ValueError(f'Changed input {name}')
    paths = eval_paths(storage)
    paths['panel'] = panel/'panel_specs.jsonl'
    contexts = {}
    for row in records(storage/'runs/timing/b18/replanned/eval_context.jsonl'):
        key = row['dataset'], row['spec']['id']
        if key in contexts:
            raise ValueError(f'Duplicate mid cluster {key}')
        contexts[key] = row
    if len(contexts) != 3067 or len(specs) != 1650:
        raise ValueError('Incomplete locked panels')
    for sp in specs:
        rendered, arrivals, end = render(sp, setup)
        contexts['panel', sp['id']] = dict(spec=rendered, arrivals=list(map(list, arrivals)), clock=end)
    if len(contexts) != 3067+len(specs):
        raise ValueError('Duplicate panel IDs')
    if any(not sp['constraints'] or sp['kind'] != 'speech' for sp in specs):
        raise ValueError('Expected constrained speech specs')
    return paths, contexts


def worker_env(head):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ['GPUS'])
    if head:
        env.update(RT_DECISION_HEAD=str(head), RT_DECISION_QUERY='restricted')
    return env


def decode(model, paths, root, head=None):
    env = worker_env(head)
    for suite, path in paths.items():
        dest = root/suite
        dest.mkdir(parents=True)
        for s in SEEDS:
            extra = ['--sweep', '--tasks', 'gsm8k,corr'] if suite == 'content' else []
            subprocess.run([sys.executable, '-m', 'rtstream.eval.threshold_eval', '--model', model,
                            '--specs', path, *extra, '--rule', 'tsample', '--rule_seed', str(s),
                            '--seed', str(s), '--taus', '1.0', '--gpu_mem', str(GPU_MEM),
                            '--out', dest/f'summary_{s}.json', '--dump', dest/'dump'], check=True, env=env)


def outcomes(root, paths, contexts, labels, tok):
    from analysis.exp02 import timing_eval
    from analysis.exp02.timing_b38_report import metrics
    scores, old = {}, []
    with (root/'scores.jsonl').open('x') as out:
        for suite, path in paths.items():
            # Position determines the split RNG. Check order as well as IDs.
            ordered = [sp for sp in records(path) if suite != 'content' or
                       (sp.get('sweep') and sp['task'] in ('gsm8k', 'corr'))]
            for seed in SEEDS:
                dump = root/suite/'dump'/f'tsample_c0_r1.0_seed{seed}.jsonl.gz'
                for trace, sp in zip(records(dump), ordered, strict=True):
                    key = suite, sp['id'], seed
                    log = trace['rule_log']
                    if (key in scores or trace['spec'] != sp or not log.get('exact_r') or log['misses']
                            or log.get('content_draw') != 'full'):
                        raise ValueError(f'Invalid episode {key}')
                    row = timing_eval.score(trace, contexts[key[:2]], labels, tok, threshold=.5, detector='v2')
                    row.update(suite=suite, id=sp['id'], seed=seed)
                    scores[key] = row['strict' if suite == 'panel' else 'mid_sentence']
                    if suite != 'panel':
                        old.append(row)
                    out.write(json.dumps(row)+'\n')
    return scores, metrics(timing_eval.aggregate(old), old, contexts)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def file_hash(path):
    # A missing input should not mask other differences during preflight.
    return sha(path) if path.is_file() else None


def worker_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def hashes(root, files):
    return {str(p.relative_to(root)): sha(p) for p in sorted(files) if p.is_file()}


def bindings(panel, ref, head):
    # Cover lazy imports in both the driver and worker, including scripts.timing_rl_gate.
    sources = (p for name in ('analysis', 'rtstream', 'smodel', 'scripts', 'tasks_lmeval')
               for p in (ROOT/name).rglob('*.py'))
    snapshot = ROOT/'COMMIT'
    commit = (snapshot.read_text() if snapshot.is_file() else
              subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True)).strip()
    if not commit:
        raise ValueError('Missing commit')
    manifest = panel/'panel_manifest.json'
    manifest_sha = file_hash(manifest)
    inputs = {}
    if manifest_sha == LOCK['manifest_sha256']:
        storage = panel.parents[2]
        inputs = {name: file_hash(storage/name) for name in json.loads(manifest.read_bytes())['inputs']}
    env = worker_env(head)
    return dict(reference=str(ref), head=str(head) if head else None,
                head_sha256=file_hash(head) if head else None,
                model_sha256=hashes(ref, ref.rglob('*')), code_sha256=hashes(ROOT, sources),
                panel_sha256=file_hash(panel/'panel_specs.jsonl'), manifest_sha256=manifest_sha,
                inputs_sha256=inputs,
                environment={k: v for k, v in env.items() if k.startswith('RT_') or k == 'KEEP_RULE_ROUNDED'},
                versions={pkg: worker_version(pkg) for pkg in ('vllm', 'torch')}, commit=commit,
                seeds=list(SEEDS), gpu_mem=GPU_MEM, decode='exact_r_full', detector='v2')


def artifacts(root):
    return dict(dumps_sha256=hashes(root, (root/'reference').glob('*/dump/*')),
                outcomes_sha256=file_hash(root/'reference_outcomes.json'))


def differences(saved, current, prefix=''):
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() | current.keys()):
            if key not in saved or key not in current:
                yield prefix + key
            else:
                yield from differences(saved[key], current[key], prefix + key + '.')
    elif json.dumps(saved) != json.dumps(current):
        yield prefix.rstrip('.')


def check_bindings(saved, current):
    changed = list(differences(saved, current))
    if changed:
        raise ValueError('Reference mismatch: ' + ', '.join(changed))


def validate_scores(scores, contexts):
    keys = {(*key, seed) for key in contexts for seed in SEEDS}
    if scores.keys() != keys or any(type(v) is not bool for v in scores.values()):
        raise ValueError('Invalid reference outcomes')


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)


def reference_preflight(panel, ref, head, directory, saved):
    bound = bindings(panel, ref, head)
    if directory:
        check_bindings(saved, dict(bound, **artifacts(directory)))
    check_bindings(LOCK, {key: bound[key] for key in LOCK})
    missing = [name for name, value in bound['versions'].items() if not value]
    if missing:
        raise ValueError('Missing worker packages: ' + ', '.join(missing))
    return bound


def load_control(directory, saved, contexts):
    data = (directory/'reference_outcomes.json').read_bytes()
    if digest(data) != saved['outcomes_sha256']:
        raise ValueError('Reference outcomes changed')
    result = json.loads(data)
    scores = {(suite, sid, seed): value for suite, sid, seed, value in result['scores']}
    if len(scores) != len(result['scores']):
        raise ValueError('Duplicate reference outcomes')
    validate_scores(scores, contexts)
    return scores, result['gate']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--reference', type=Path)
    modes.add_argument('--reference_run', type=Path)
    parser.add_argument('--reference_only', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    a = parser.parse_args()
    if a.reference_only and (a.candidate or a.reference_run):
        parser.error('--reference_only requires --reference and no candidate')
    if not a.reference_only and not a.candidate:
        parser.error('--candidate required unless --reference_only')
    storage = Path(rtpaths.root())
    timing = storage/'runs/timing'
    saved = None
    if a.reference_run:
        receipt_path = a.reference_run.resolve(strict=True)/'read.json'
        raw = receipt_path.read_bytes()
        saved = json.loads(raw)
        a.reference = Path(saved['reference'])
    ref = a.reference.resolve(strict=True)
    head = None
    if ref == (timing/'b35/A_rqb/final').resolve():
        head = (ref.parent/'head_folded_restricted.pt').resolve()
    elif ref != (timing/'b38/N1d160/final').resolve():
        parser.error('Expected the N1d160 or A_rqb final checkpoint path')
    candidate = a.candidate.resolve(strict=True) if a.candidate else None
    if candidate and (candidate == ref or not (candidate/'config.json').is_file()):
        parser.error('Expected a distinct candidate checkpoint')
    gpu = os.environ['GPUS']
    if not gpu.isdecimal():
        parser.error('One assigned GPU required')
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(a.out)
    panel = timing/'dolly_panel'
    for key in list(os.environ):
        if key.startswith('RT_'):
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES='', KEEP_RULE_ROUNDED='0', RT_ARM='A', RT_SYS4='short',
                      RT_SENT='punkt', RT_STEP_TOPK='20', RT_EXACT_R='1', RT_CONTENT_DRAW='full',
                      RT_CONTENT_T='0', RT_THINK_AFTER='0', RT_META4='0', RT_FMT='0',
                      NLTK_DATA=str(storage/'nltk_data'), HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
    for key in ('V3 V4 V46 REPLY_CUE BUDGET LIVE_LABEL CLEAN5 RELAYOUT2 EARLYCUE FINALREPLY JOIN_DIGIT '
                'JOIN_LETTER STRIP_BOX STRIP_BOX_ALL STRIP_BOX_THINK NOW_THINK').split():
        os.environ['RT_'+key] = '1'
    if a.reference_only or a.reference_run:
        bound = reference_preflight(panel, ref, head, a.reference_run, saved)
    if head:
        prediction = json.loads((ref.parent/'read_restricted/prediction.json').read_bytes())
        if digest(head.read_bytes()) != prediction['head_sha256']:
            raise ValueError('A_rqb folded head changed')
    verified(panel)
    subprocess.run(['nvidia-smi', '-i', gpu], check=True)
    a.out.mkdir(parents=True, exist_ok=False)
    from langdetect import DetectorFactory
    from analysis.exp02.timing_prepare import label_cache
    from rtstream.p4_sem import _setup
    DetectorFactory.seed = 0
    setup = _setup()
    paths, contexts = prepare(storage, panel, setup)
    labels, _ = label_cache(storage, [timing/'b18/strict.json'], threshold=.5)
    if a.reference_only:
        verified(panel)
        decode(ref, paths, a.out/'reference', head)
        verified(panel)
        control, ref_gate = outcomes(a.out/'reference', paths, contexts, labels, setup[0])
        validate_scores(control, contexts)
        write_json(a.out/'reference_outcomes.json',
                   dict(scores=[[*key, value] for key, value in control.items()], gate=ref_gate))
        # Publish the receipt last, only after a complete, stable read.
        check_bindings(bound, bindings(panel, ref, head))
        write_json(a.out/'read.json', dict(bound, **artifacts(a.out)))
        return

    receipt = dict(candidate=str(candidate), reference=str(ref), head=str(head) if head else None,
                   seeds=SEEDS, decode='exact_r_full', detector='v2', panel_sha256=digest(paths['panel'].read_bytes()))
    provenance = {}
    if a.reference_run:
        control, ref_gate = load_control(a.reference_run, saved, contexts)
        provenance = dict(reference_receipt=str(receipt_path), reference_receipt_sha256=digest(raw))
    write_json(a.out/'read.json', dict(receipt, **provenance))
    verified(panel)
    decode(candidate, paths, a.out/'candidate')
    if not a.reference_run:
        verified(panel)
        decode(ref, paths, a.out/'reference', head)
    verified(panel)
    cand, gate = outcomes(a.out/'candidate', paths, contexts, labels, setup[0])
    if not a.reference_run:
        control, ref_gate = outcomes(a.out/'reference', paths, contexts, labels, setup[0])
    report = paired(contexts, cand, control)
    report.update(candidate_gate=gate, reference_gate=ref_gate, cleared=report['noninferior'] and not gate['failed'],
                  **provenance)
    write_json(a.out/'report.json', report)


if __name__ == '__main__':
    main()
