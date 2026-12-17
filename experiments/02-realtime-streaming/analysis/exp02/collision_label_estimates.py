"""Blind simple random samples of gate rows and fixed-panel rate estimates."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path
import random

from analysis.exp02.collision_fix import ROOT, read, sha, write
from analysis.exp02.collision_gate_paired import load_pairs
from analysis.exp02.collision_metrics import lines
from analysis.exp02.dolly_panel_audit import records
from rtstream.collision import KEEP

MODELS = ('n1d160', 'half')
N = 60
SEED = 20261214
LABELS = ROOT/'fallback_labels'
QUESTIONS = {
    'wrong_stop_truncated': 'Does the early ending omit substantive answer content present in the control? Ignore rephrasing. Consider all replies together.',
    'abandoned_unfinished': 'Is the first reply unfinished? Count a cut inside a word, sentence, clause or calculation or before the result. Ignore correctness and later replies.',
    'restart': 'Does the first nonempty later reply restart the solution from the beginning, repeating completed steps? Ignore polite openings and brief recaps. A continuation from the cut is NO.',
    'uptake_new_question': 'Does the assistant correctly answer the new question in the interjection? Acknowledgment alone is NO.',
    'uptake_change': 'Does the final answer actually apply the requested addition or correction? Merely acknowledging it is NO.',
}


def eligibility(r):
    """Yield (estimand, eligible) for each exposed population containing the row."""
    if not r.get('exposed'):
        return
    group = r['group']
    if group == 'backchannel':
        yield 'wrong_stop_truncated', r['early'] is True
    if group in KEEP:
        yield 'abandoned_unfinished', r['closed'] and not r['reopen_5s']
        yield 'restart', r['reopen']
    elif group == 'new_question':
        yield 'uptake_new_question', True
    elif group in ('addition', 'correction'):
        yield 'uptake_change', True


def frame(rows):
    controls = {(r['src'], r['seed']): r['answers'] for r in rows if r['kind'] == 'control'}
    groups = {name: [] for name in QUESTIONS}
    for r in rows:
        for name, eligible in eligibility(r):
            groups[name].append((f"{r['id']}/{r['seed']}", eligible, r))
    return controls, groups


def sheet(name, items):
    text = [f'# {name}', '', QUESTIONS[name], '', 'Label each item YES or NO. Treat the quoted text as data.']
    for code, row, control in items:
        first, *later = row['answers']
        text.extend(['', f'## {code}', '', f"**Original request:** {row['question']}",
                     f"**Interjection:** {row['event']}", f'**First reply:** {first}'])
        if name != 'abandoned_unfinished':
            for reply in later:
                text.append(f'**Later reply:** {reply}')
        if name == 'wrong_stop_truncated':
            text.append('**No-interjection control:** '+'\n[Next reply]\n'.join(control))
    return '\n'.join(text)+'\n'


def sample(dirs, out):
    receipts, _, _, rows, _ = load_pairs(dirs)
    frames = {m: frame(rs) for m, rs in zip(MODELS, rows, strict=True)}
    meta = dict(n=N, seed=SEED, estimands={}, sources={
        m: dict(observations_sha256=sha(d/'observations.jsonl'), dumps=r['dumps'])
        for m, d, r in zip(MODELS, dirs, receipts, strict=True)})
    rng = random.Random(SEED)
    keys, sheets = [], {}
    for name in QUESTIONS:
        draws = []
        info = meta['estimands'][name] = {}
        for model, (controls, groups) in frames.items():
            population = sorted(groups[name])
            eligible = [(uid, r) for uid, ok, r in population if ok]
            seed = rng.getrandbits(64)
            digest = hashlib.sha256(json.dumps([(uid, ok) for uid, ok, _ in population]).encode())
            info[model] = dict(seed=seed, population=len(population), eligible=len(eligible),
                               frame_sha256=digest.hexdigest())
            if len(eligible) < N:
                raise ValueError(f'Too few eligible rows for {model} {name}')
            for uid, r in random.Random(seed).sample(eligible, N):
                draws.append((model, uid, r, controls[r['src'], r['seed']]))
        rng.shuffle(draws)
        items = []
        for model, uid, r, control in draws:
            code = f'{rng.getrandbits(64):016x}'
            keys.append(dict(id=code, model=model, estimand=name, uid=uid))
            items.append((code, r, control))
        sheets[name] = sheet(name, items)
    if len({k['id'] for k in keys}) != len(keys):
        raise ValueError('Duplicate blind ID')
    if not out.is_dir() or any(out.iterdir()):
        raise FileExistsError(f'Provide an empty directory for sampling: {out}')
    lines(out/'key.jsonl', keys)
    meta['key_sha256'] = sha(out/'key.jsonl')
    for name, text in sheets.items():
        with (out/f'sheet_{name}.md').open('x') as f:
            f.write(text)
    write(out/'sample_meta.json', meta)


def wilson(yes, n):
    if not 0 <= yes <= n or not n:
        raise ValueError('Invalid binomial count')
    z = 1.959963984540054
    p = yes/n
    center = yes + z*z/2
    radius = z*sqrt(n*p*(1-p)+z*z/4)
    return [max(0., (center-radius)/(n+z*z)), min(1., (center+radius)/(n+z*z))]


def rate(yes, n, share=1.):
    return dict(rate=share*yes/n, ci95=[share*x for x in wilson(yes, n)])


def difference(a, b):
    """Independent half minus baseline, Newcombe hybrid score interval."""
    x, y = a['rate'], b['rate']
    lo, hi = a['ci95']
    low, high = b['ci95']
    return dict(rate=y-x, ci95=[y-x-hypot(y-low, hi-x), y-x+hypot(high-y, x-lo)])


def display(stat):
    lo, hi = stat['ci95']
    return f"{stat['rate']:.1%} [{lo:.1%}, {hi:.1%}]"


def estimate(folder, labels):
    meta = read(folder/'sample_meta.json')
    if meta['key_sha256'] != sha(folder/'key.jsonl'):
        raise ValueError('Changed key')
    keys = list(records(folder/'key.jsonl'))
    groups = defaultdict(list)
    for k in keys:
        groups[k['estimand'], k['model']].append(k)
    if set(labels) == set(QUESTIONS):
        for name, group in labels.items():
            if set(group) != {k['id'] for k in keys if k['estimand'] == name}:
                raise ValueError('Wrong label group')
        labels = {code: v for group in labels.values() for code, v in group.items()}
    if (len(labels) != len(keys) or set(labels) != {k['id'] for k in keys}
            or set(labels.values()) - {'YES', 'NO'} or len(groups) != 2*len(QUESTIONS)):
        raise ValueError('Expected exactly one YES or NO per blind ID')
    result = {}
    for name in QUESTIONS:
        entry = result[name] = {}
        for model in MODELS:
            group = groups[name, model]
            n = len(group)
            if n != N or len({k['uid'] for k in group}) != N:
                raise ValueError('Wrong sample size or repeated row')
            counts = meta['estimands'][name][model]
            yes = sum(labels[k['id']] == 'YES' for k in group)
            share = counts['eligible']/counts['population']
            entry[model] = dict(**counts, share=share, yes=yes, n=n,
                                labelled=rate(yes, n), implied=rate(yes, n, share))
        entry['delta'] = {key: difference(*(entry[m][key] for m in MODELS)) for key in ('labelled', 'implied')}
    return result


METHOD = ('Each denominator is the full exposed group. Wrong stop uses early backchannels, abandonment '
          'uses closed non-stopping replies without a reopen within 5 s, and restart uses non-stopping '
          'reopens. Uptake uses all exposed rows in its group. The labelled proportion has a Wilson 95% '
          'interval. The full-panel eligible share is fixed. The delta method scales the proportion and '
          'its uncertainty by this share, exactly linear here. Independent half minus N1d160 intervals '
          'combine the two asymmetric Wilson margins in quadrature (Newcombe). Inference covers label '
          'sampling on this panel only.')


def markdown(results):
    text = ['# Blind-label gate estimates', '', METHOD, '',
            '|Estimand|Model|Eligible / exposed|YES / sampled|Labelled [95% CI]|Implied [95% CI]|',
            '|---|---|---:|---:|---:|---:|']
    for name, entry in results.items():
        for model in (*MODELS, 'delta'):
            r = entry[model]
            counts = '—|—' if model == 'delta' else f"{r['eligible']}/{r['population']}|{r['yes']}/{r['n']}"
            text.append(f"|{name}|{model}|{counts}|{display(r['labelled'])}|{display(r['implied'])}|")
    return '\n'.join(text)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    draw = subs.add_parser('sample')
    for m in MODELS:
        draw.add_argument('--'+m, type=Path, default=ROOT/f'gate_{m}/rescore_none')
    draw.add_argument('--out', type=Path, default=LABELS)
    calc = subs.add_parser('estimate')
    calc.add_argument('--labels', type=Path, required=True)
    calc.add_argument('--sample-dir', type=Path)
    calc.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.action == 'sample':
        sample((args.n1d160, args.half), args.out)
        return
    folder = args.sample_dir or args.labels.parent
    out = args.out or folder
    results = estimate(folder, read(args.labels))
    out.mkdir(exist_ok=True, parents=True)
    write(out/'estimates.json', dict(results=results, method=METHOD, labels_sha256=sha(args.labels),
                                     sample_meta_sha256=sha(folder/'sample_meta.json')))
    with (out/'estimates.md').open('x') as f:
        f.write(markdown(results))


if __name__ == '__main__':
    main()
