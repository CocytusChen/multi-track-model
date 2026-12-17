"""Build, verify or rescore the fixed collision panel on CPU. Run only via scripts/collision_phase2.sh on one GPU."""
from rtstream import paths as rtpaths

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from analysis.exp02.dolly_panel_read import ROOT, SEEDS, GPU_MEM, check_bindings, hashes, sha
from rtstream import decode_mode

PANEL_SHA = 'b52a52bbb13fc41391c9a81ccbe6f36bbf6802b76b52b83f8a208accb20caa2a'
MATH_RECEIPT = '27695f74e1949440184f0bda75008ab750f32177f74ed4ae50c5e3c3e30b5065'
REFERENCE = '4587f5c9a249cc0813b933eaead1e65959a1568486fe4124fcfc0ecc81330961'
# Reviewed changes since the reference: progress callback and optional rng_keys (unused).
REVIEWED = {
    'rtstream/drivers/steprule.py': 'dd1fbd0ed202c92af3f198551efe9c43ece7423f1cc4755fa74aba1101f77977',
    'rtstream/eval/threshold_eval.py': '67ccca4a23eee56e1dea9c08fbffd2ca382fbd3a5d6008daeb82e99716db8af0',
}
V2_SHA = '39e1f9497381bdbb76da039e437c3e795090dc18bf5446eda98fd72c842d91f2'
JUDGE_RESERVE = 300
V2_RESERVE = 480
V2_LIMIT = 2510


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2)
        f.write('\n')


def configure(storage):
    timing = storage/'runs/timing'
    ref = timing/'n1d160_refs/panel/read.json'
    if sha(ref) != REFERENCE:
        raise ValueError('Panel receipt changed')
    settings = json.loads(ref.read_bytes())
    for k in list(os.environ):
        if k.startswith('RT_'):
            del os.environ[k]
    os.environ.update(settings['environment'], NLTK_DATA=str(storage/'nltk_data'), HF_HUB_OFFLINE='1')
    decode_mode.check_mode(ref, settings['decode'])
    if (settings['seeds'] != list(SEEDS) or settings['gpu_mem'] != GPU_MEM or settings['head'] or
            Path(settings['reference']) != timing/'b38/N1d160/final'):
        raise ValueError('Unexpected reference')
    return settings


def identity(storage, ref):
    from analysis.exp02.math500_ref import model_hash, judge
    model = Path(ref['reference'])
    math_path = storage/'runs/timing/n1d160_refs/math500/receipt.json'
    if sha(math_path) != MATH_RECEIPT:
        raise ValueError('MATH500 receipt changed')
    math = json.loads(math_path.read_bytes())['settings']
    files = ('arrival stable_tok sentsplit p2_build format machine checkpoint rl_sampler drivers/common '
             'drivers/event drivers/steprule drivers/threshold eval/threshold_eval').split()
    code = {f'rtstream/{f}.py': ref['code_sha256'][f'rtstream/{f}.py'] for f in files}
    code.update(REVIEWED)
    code['analysis/exp02/retention_r1_judge.py'] = math['code']['analysis/exp02/retention_r1_judge.py']
    current = dict(model_sha256=hashes(model, model.rglob('*')), versions={p: version(p) for p in ref['versions']},
                   code={p: sha(ROOT/p) for p in code}, judge_sha256=model_hash(Path(rtpaths.model_snapshot(judge.T8))),
                   tokenizer_sha256=model_hash(storage/'runs/rt_base_markers', weights=False))
    check_bindings(dict(model_sha256=ref['model_sha256'], versions=ref['versions'], code=code,
                        judge_sha256=math['judge_sha256'], tokenizer_sha256=math['tokenizer_sha256']), current)
    return dict(current, model=str(model), judge=judge.T8, environment=ref['environment'], seeds=SEEDS,
                decode=ref['decode'], reference_sha256=REFERENCE, math_sha256=MATH_RECEIPT, gpu_mem=GPU_MEM, tau=1.,
                analysis=hashes(ROOT, (ROOT/'analysis/exp02').glob('collision*.py')))


def verified(out, tok, digest=PANEL_SHA):
    from analysis.exp02.collision_panel import render
    if sha(out/'panel_manifest.json') != digest:
        raise ValueError('Panel manifest mismatch')
    manifest = json.loads((out/'panel_manifest.json').read_bytes())
    path = out/'specs.jsonl'
    if manifest['reference_sha256'] != REFERENCE or sha(path) != manifest['specs_sha256']:
        raise ValueError('Changed panel')
    specs = list(map(json.loads, path.read_bytes().splitlines()))
    check_bindings(manifest['dry_render'], json.loads(json.dumps(render(specs, tok))))
    return specs


def decode(out, ref, seed, start, v2):
    run = out/'run'
    cmd = [sys.executable, '-m', 'analysis.exp02.collision_stream', str(run), str(start),
           '--model', ref['reference'], '--specs', str(out/'specs.jsonl'), '--rule', 'tsample',
           '--rule_seed', str(seed), '--seed', str(seed), '--taus', '1.0', '--gpu_mem', str(GPU_MEM),
           '--out', str(run/f'summary_{seed}.json'), '--dump', str(run/'dump')]
    if v2:
        cmd.insert(5, "--v2")
    subprocess.run(cmd, check=True)
    projection = run/f'projection_{seed}.json'
    summary = json.loads((run/f'summary_{seed}.json').read_bytes())
    stats = summary['runs'][f'tsample_c0_r1.0_seed{seed}']
    if (not projection.is_file() or summary['model'] != ref['reference'] or summary['seed'] != seed
            or stats['rule_misses'] or any(stats[t]['n'] != (224 if v2 else 128) for t in ('gsm8k', 'dolly'))):
        raise ValueError('Incomplete decode')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify', 'run', 'rescore'))
    parser.add_argument('--run', type=Path, help='existing run directory for CPU rescore')
    parser.add_argument('--out', type=Path, help='separate output directory for CPU rescore')
    parser.add_argument("--v2", action="store_true", help="include all three middle-offset additions")
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    timing = storage/'runs/timing'
    out = timing/'collision/phase2'
    digest, limit, reserve = PANEL_SHA, 1790, JUDGE_RESERVE
    if args.v2:
        out = out/'v2'
        digest, limit, reserve = V2_SHA, V2_LIMIT, V2_RESERVE
    if args.action == 'rescore':
        if not args.run or not args.out:
            parser.error('rescore requires --run and --out')
        if args.out.resolve().is_relative_to(args.run.resolve()):
            parser.error('rescore output must be outside the input run')
        out = args.run.parent
    elif args.run or args.out:
        parser.error('--run and --out require rescore')
    if args.action == 'run':
        gpu = os.environ['GPUS']
        if not gpu.isdecimal() or os.environ['CUDA_VISIBLE_DEVICES'] != gpu:
            parser.error('One assigned GPU required')
        start = float(os.environ['COLLISION_START'])
        run = out/'run'
        if any((out/f).exists() for f in ('metrics.json', 'examples.jsonl')):
            raise FileExistsError(out)
        run.mkdir()
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    ref = configure(storage)
    from transformers import AutoTokenizer
    from rtstream.format import extend_tokenizer
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(storage/'runs/rt_base_markers', local_files_only=True))
    if args.action == 'build':
        from analysis.exp02.collision_panel import build, build_v2
        out.mkdir(exist_ok=True, parents=True)
        if any((out/f).exists() for f in ('panel_manifest.json', 'specs.jsonl')):
            raise FileExistsError(out)
        (build_v2 if args.v2 else build)(storage, timing, ref, out, tok)
        return
    specs = verified(out, tok, digest)
    if args.action == 'rescore':
        from analysis.exp02.collision_metrics import score
        run = args.run
        receipt = json.loads((run/'read.json').read_bytes())
        if receipt['manifest_sha256'] != digest or receipt['specs_sha256'] != sha(out/'specs.jsonl'):
            raise ValueError('Run does not match panel')
        args.out.mkdir(parents=True, exist_ok=True)
        metrics, strict = score(run, specs, tok, rescore_out=args.out)
        inputs = dict(receipt_sha256=sha(run/'read.json'), judged_sha256=sha(run/'judged.jsonl'),
                      dumps_sha256=hashes(run, (run/'dump').glob('*')))
        write(args.out/'metrics_strict_only.json', dict(strict, **inputs))
        write(args.out/'metrics.json', dict(metrics, **inputs, examples_sha256=sha(args.out/'examples.jsonl')))
        return
    bound = identity(storage, ref)
    print('Verified plans and decode identity', len(specs), flush=True)
    if args.action == 'verify':
        return
    decode_mode.check_read(run, create=True)
    bound.update(specs_sha256=sha(out/'specs.jsonl'), manifest_sha256=sha(out/'panel_manifest.json'))
    write(run/'read.json', bound)
    for seed in SEEDS:
        decode(out, ref, seed, start, args.v2)
        elapsed = time.time() - start
        projected = (2-seed)*elapsed + reserve
        if projected > limit:
            raise TimeoutError(f'After seed {seed}, projected {projected:.1f} s including judge')
    if sha(out/'specs.jsonl') != bound['specs_sha256'] or sha(out/'panel_manifest.json') != digest:
        raise ValueError('Specs changed during decode')
    from analysis.exp02.collision_metrics import score
    metrics = score(run, specs, tok)
    metrics.update(elapsed_s=time.time()-start, receipt_sha256=sha(run/'read.json'),
                   dumps_sha256=hashes(run, (run/'dump').glob('*')), examples_sha256=sha(out/'examples.jsonl'))
    write(out/'metrics.json', metrics)


if __name__ == '__main__':
    main()
