"""Build the paired constrained speech panel once. Run in the vLLM environment on CPU."""
from rtstream import paths as rtpaths

from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
from unittest.mock import patch

from analysis.exp02.dolly_panel_audit import audit, prompt, records
from rtstream import dolly_eval_v2_specs as v2
from smodel import sb_general as general

SEED_STRING = 'exp02/R3-3/paired-dolly/2026-12-13'
SEED = int.from_bytes(hashlib.sha256(SEED_STRING.encode()).digest()[:8], 'big')
TARGET = 1650
BUILDERS = ('analysis/exp02/dolly_panel.py', 'analysis/exp02/dolly_panel_audit.py',
            'smodel/sb_general.py', 'smodel/sa_tx2.py', 'smodel/sa_tx3.py', 'smodel/rl/episodes.py',
            'smodel/eval/stream_ifeval.py', 'rtstream/data/ami_fillers.json',
            'rtstream/data/ami_within_sent_longtail.json', 'rtstream/stable_tok.py',
            'analysis/interaction/build_o1.py', 'rtstream/dolly_eval_v2_specs.py',
            'rtstream/p2_build.py', 'rtstream/arrival.py', 'rtstream/sentsplit.py',
            'rtstream/machine.py', 'analysis/exp02/timing_prepare.py', 'analysis/exp02/timing_eval.py')


def select(raw, pool, limit):
    rng = random.Random(SEED)
    counts = Counter(raw[i]['category'] for i in pool)
    targets = v2.target_counts(min(len(pool), limit), dict(sorted(counts.items())))
    selected = []
    for category, n in targets.items():
        group = sorted(i for i in pool if raw[i]['category'] == category)
        selected.extend(rng.sample(group, n))
    rng.shuffle(selected)
    return selected


def make_specs(raw, pool, test, types, positive, limit=TARGET):
    from rtstream import p2_build as pb
    from smodel.rl.episodes import sentences
    if pb.V2:
        raise ValueError('Unset RT_ARM for the v2 builder without teacher flags')
    overlaps = [i for i in pool if general._grams(prompt(raw[i])) & test]
    eligible = sorted(set(pool)-set(overlaps))
    indices = select(raw, eligible, limit)
    targets = v2.target_counts(len(indices), positive)
    ks = v2.assign_k({i: 3 for i in indices}, targets, SEED)
    specs = []
    for slot, i in enumerate(indices):
        key = f'dolly/{i}'
        request = prompt(raw[i])
        request_rounds = sentences(request) or [request]
        k = ks[i]
        rng = random.Random(f'{SEED}/{key}/constraints')
        for _ in range(100):
            cons = general.build_constraints(rng, k, types)
            if len(cons) != k or general._grams(request+' '+' '.join(c['text'] for c in cons)) & test:
                continue
            rounds = request_rounds.copy()
            rounds.extend(s for c in cons for s in (sentences(c['text']) or [c['text']]))
            parsed = v2.split_rounds(dict(rounds=rounds, constraints=cons))
            if parsed and parsed[0] == request_rounds:
                break
        else:
            raise ValueError(f'No valid constraint assignment for {key}')
        item = dict(id=key, rounds=parsed[0]+parsed[1], constraints=parsed[2])
        tier = v2.TIERS[slot % 3]
        rng = random.Random(f'{SEED}/{key}/speech/{tier}')
        case = rng.choices(['ontime', 'delayed', 'none'], weights=[.5, .25, .25])[0]
        with patch.object(pb, 'input_form', lambda r: ('speech', tier, case)):
            spec = pb.make_spec('dolly', item, rng, slot)
        spec.update(id=f'dolly_panel/{i}/speech_{tier}', heldout_key=key,
                    k_constraints=k, sweep=True, eval_set='dolly_panel')
        if general.check(spec, '')['all'] or general._grams(spec['text']) & test:
            raise ValueError(key)
        specs.append(spec)
    return specs, dict(source_indices=indices, ifeval_overlap=overlaps, targets=targets,
                       eligible=len(eligible), unselected=sorted(set(eligible)-set(indices)),
                       categories=Counter(raw[i]['category'] for i in indices),
                       tiers=Counter(x['tier'] for x in specs), cases=Counter(x['case'] for x in specs))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lock(root, specs, manifest):
    root.mkdir(exist_ok=True, parents=True)
    data = ''.join(json.dumps(sp, sort_keys=True)+'\n' for sp in specs).encode()
    manifest = dict(manifest, sha256=digest(data), n=len(specs))
    paths = [root/'panel_specs.jsonl', root/'panel_manifest.json']
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError(root)
    with paths[0].open('xb') as f:
        f.write(data)
    with paths[1].open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')


def verified(root):
    manifest = json.loads((root/'panel_manifest.json').read_bytes())
    data = (root/'panel_specs.jsonl').read_bytes()
    if digest(data) != manifest['sha256']:
        raise ValueError('Panel SHA-256 mismatch')
    specs = list(map(json.loads, data.splitlines()))
    if (len(specs) != manifest['n'] or len(set(manifest['source_indices'])) != len(specs)
            or [sp['src'] for sp in specs] != [f'dolly/{i}' for i in manifest['source_indices']]):
        raise ValueError('Panel index mismatch')
    return specs


def build(storage, raw, survivors, report):
    from analysis.exp02.timing_prepare import eval_paths
    from smodel.eval.stream_ifeval import IFEVAL
    paths = eval_paths(storage)
    positive = Counter(len(r['constraints']) for r in records(paths['v2']) if r['constraints'])
    stats = json.loads((storage/'data/stage_b/general_stats.json').read_bytes())
    types = [k for k in general.PARA if k not in general.SKIP and k not in stats['dropped_types']]
    specs, selection = make_specs(raw, survivors, general._test_grams(), types, dict(sorted(positive.items())))
    files = [*paths.values(), storage/'runs/timing/b18/replanned/eval_context.jsonl',
             storage/'runs/timing/b18/strict.json', storage/'data/dolly/databricks-dolly-15k.jsonl',
             storage/'data/stage_b/general_stats.json', storage/'data/stage_b/ami_pauses_vad2.json',
             storage/'runs/rt_base_markers/tokenizer.json', Path(IFEVAL)]
    manifest = dict(report, **selection, after_dedup=len(survivors), target=TARGET,
                    pythonhashseed=os.environ.get('PYTHONHASHSEED'), lm_eval=version('lm_eval'),
                    positive_prior=positive, source_index_base=0, within_cluster='minimum source index',
                    exact='casefold + collapse whitespace, instruction',
                    near='same normalization, instruction + context, character 5-gram set Jaccard >= 0.8',
                    ifeval_exclude_word_ngram=8, max_chars=1500, number_math_filter=False,
                    seed_string=SEED_STRING, seed=SEED, derivation='SHA-256 first 8 bytes big endian',
                    builder_blobs=dict(zip(BUILDERS, subprocess.check_output(
                        ['git', 'hash-object', *BUILDERS], text=True).splitlines(), strict=True)),
                    inputs={str(p.relative_to(storage)): digest(p.read_bytes()) for p in files})
    return specs, manifest


def main():
    storage = Path(rtpaths.root())
    root = storage/'runs/timing/dolly_panel'
    if any((root/name).exists() for name in ('panel_specs.jsonl', 'panel_manifest.json')):
        raise FileExistsError(root)
    if os.getenv('PYTHONHASHSEED') != '0':
        raise ValueError('Run with PYTHONHASHSEED=0 for lm-eval keyword ordering')
    raw = list(records(storage/'data/dolly/databricks-dolly-15k.jsonl'))
    lock(root, *build(storage, raw, *audit(storage, raw)))


if __name__ == '__main__':
    main()
