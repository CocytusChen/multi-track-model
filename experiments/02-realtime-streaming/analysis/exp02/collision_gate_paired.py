"""Compare two validated gate rescores on identical source items, specs and seeds."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.exp02 import collision_forms as forms
from analysis.exp02.collision_gate import DETERMINISTIC, UNVALIDATED, check_failures, manifest
from analysis.exp02.collision_fix import ROOT, read, write, sha
from analysis.exp02.dolly_panel_audit import records
from rtstream.collision import KEEP

SEED, DRAWS = 20261214, 2000
DEPENDENCIES = dict(wrong_stop='truncated', abandoned='unfinished', judge_restart='judge_restart',
                    mid_word='mid_word', uptake='uptake')
RATES = ('stop_20', 'stop_50', 'early', 'wrong_stop', 'reopen', 'reopen_5s', 'abandoned',
         'judge_restart', 'open_at_cue', 'natural', 'mid_word', 'number_end', 'uptake', 'compliant')


def pair(left, right, specs, seeds):
    expected = {(s['id'], seed): s for s in specs for seed in seeds}
    if not expected or len(expected) != len(specs)*len(seeds):
        raise ValueError('Empty or duplicate spec/seed')
    def index(rows):
        result = {}
        for r in rows:
            key = r['id'], r['seed']
            s = expected.get(key)
            if (not s or key in result or (r['src'], r['kind'], r['offset_s']) !=
                    (s['src'], s['probe'], s['offset_s'])):
                raise ValueError(f'Unexpected or duplicate observation {key}')
            if r['kind'] != 'control' and (r['event'] != s['events'][0]['text'] or
                    r['split'] != ('heldout' if s.get('heldout') else 'v2')):
                raise ValueError(f'Changed interjection {key}')
            result[key] = r
        if result.keys() != expected.keys():
            raise ValueError('Missing spec/seed pairs')
        return result
    a, b = index(left), index(right)
    return [(a[k], b[k]) for k in sorted(expected) if a[k]['kind'] != 'control']


def cells(pairs, classes):
    groups = defaultdict(list)
    for a, b in pairs:
        form = classes[a['id']]
        kind = a['kind']
        split = f"{a['split']}/{kind}"
        keys = [split, f"{split}/{a['offset_s']}", f"offset/{a['offset_s']}",
                f"form/{kind}/{form['form_class']}"]
        if a['group'] == 'backchannel':
            keys.append('backchannel')
        if a['group'] in KEEP:
            keys.append('nonstopping')
        elif a['group'] != 'stop':
            keys.append('content')
            if form['filler']:
                keys.append('filler_content')
        for key in keys:
            groups[key].append((a, b))
    return groups


def weights(sources):
    # A sampled source carries every one of its rows, including all seeds and both models.
    unique, index = np.unique(sources, return_inverse=True)
    n = len(unique)
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    return counts[:, index]


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def difference(values, w):
    means = values.mean(axis=0)
    draws = (w @ values) / w.sum(axis=1, keepdims=True)
    return dict(n1d160=float(means[0]), half=float(means[1]), delta=float(means[1]-means[0]),
                ci95=interval(draws[:, 1]-draws[:, 0]))


def latency(pairs):
    # Restrict to joint observed yields. Compute exact weighted order statistics
    # without expanding duplicate copies of a resampled source.
    valid = [(a, b) for a, b in pairs if all(r.get('latency_s') is not None for r in (a, b))]
    if not valid:
        return {key: missing('no joint observed latency') for key in ('latency_p50_s', 'latency_p90_s')}
    w = weights([a['src'] for a, _ in valid])
    w = np.vstack((np.ones(len(valid), dtype=int), w))
    n = w.sum(axis=1)
    estimates = []
    for side in (0, 1):
        values = np.array([p[side]['latency_s'] for p in valid])
        order = values.argsort()
        cum = w[:, order].cumsum(axis=1)
        def rank(k):
            return values[order[(cum >= k[:, None]).argmax(axis=1)]]
        estimates.append(((rank((n+1)//2)+rank(n//2+1))/2, rank((9*n+9)//10)))
    result = {}
    for key, a, b in zip(('latency_p50_s', 'latency_p90_s'), *estimates, strict=True):
        result[key] = dict(n=len(valid), n1d160=float(a[0]), half=float(b[0]), delta=float(b[0]-a[0]),
                           ci95=interval(b[1:]-a[1:]))
    return result


def applicable(r, key):
    if key in ('early', 'wrong_stop'):
        return r['group'] == 'backchannel'
    if key in ('abandoned', 'judge_restart'):
        return r['group'] in KEEP
    if key == 'uptake':
        return r['group'] not in KEEP and r['group'] != 'stop'
    if key == 'compliant':
        return r['group'] == 'stop'
    return True


def missing(reason):
    return dict(delta=None, reason=reason, n1d160=None, half=None, ci95=None)


def parse_missing(row, key):
    return DEPENDENCIES.get(key) in row.get('parse_failures', ())


def summarize(pairs, blocked, *, deterministic=False):
    result = dict(pairs=len(pairs), items=len({a['src'] for a, _ in pairs}))
    times = latency(pairs)
    exposed = [(a, b) for a, b in pairs if a['exposed'] and b['exposed']]
    for mode in ('all', 'both_exposed', 'joint_observed'):
        selected = pairs if mode == 'all' else exposed
        stats = result[mode] = dict(pairs=len(selected))
        previous = None
        for key in DETERMINISTIC if deterministic else RATES:
            if not any(applicable(a, key) for a, _ in pairs):
                continue
            if key in blocked:
                stats[key] = missing(blocked[key])
                continue
            sample = [(a, b) for a, b in selected if applicable(a, key)
                      and not parse_missing(a, key) and not parse_missing(b, key)]
            if mode == 'joint_observed':
                sample = [(a, b) for a, b in sample if a.get(key) is not None and b.get(key) is not None]
            if not sample:
                stats[key] = missing('no eligible pairs')
                continue
            values = np.array([[int(bool(r.get(key))) for r in p] for p in sample])
            sources = [a['src'] for a, _ in sample]
            if previous != sources:
                w = weights(sources)
                previous = sources
            stats[key] = dict(difference(values, w), n=len(sample), counts=values.sum(axis=0).tolist(),
                              observed=[sum(p[i].get(key) is not None for p in sample) for i in (0, 1)])
        stats.update(times)
    return result


def gaps(pairs, blocked, *, deterministic=False):
    arms = defaultdict(dict)
    for a, b in pairs:
        if a['kind'] == 'lexicon_backchannel' or (a['split'], a['kind']) == ('heldout', 'backchannel'):
            arms[a['src'], a['seed']][a['kind']] = (a, b)
    if not arms or any(len(group) != 2 for group in arms.values()):
        raise ValueError('Missing matched backchannel arms')
    result = {}
    for mode in ('all', 'both_exposed', 'joint_observed'):
        stats = result[mode] = {}
        for key in (('stop_20',) if deterministic else ('wrong_stop', 'stop_20')):
            if key in blocked:
                stats[key] = missing(blocked[key])
                continue
            sources, matrix = [], []
            for (src, _), group in arms.items():
                rows = (*group['lexicon_backchannel'], *group['backchannel'])
                if any(parse_missing(r, key) for r in rows):
                    continue
                if mode != 'all' and not all(r['exposed'] for r in rows):
                    continue
                if mode == 'joint_observed' and any(r.get(key) is None for r in rows):
                    continue
                matrix.append([int(bool(r.get(key))) for r in rows])
                sources.append(src)
            if not matrix:
                stats[key] = missing('no matched pairs')
                continue
            x = np.array(matrix)
            w = weights(sources)
            diffs = x[:, :2]-x[:, 2:]
            draws = (w @ diffs)/w.sum(axis=1, keepdims=True)
            stats[key] = dict(difference(diffs, w), n=len(sources), items=len(set(sources)),
                              lexicon_counts=x[:, :2].sum(axis=0).tolist(), heldout_counts=x[:, 2:].sum(axis=0).tolist(),
                              n1d160_ci95=interval(draws[:, 0]), half_ci95=interval(draws[:, 1]))
    return result


def validation(receipts, agreement):
    a, b = receipts
    for k in ('judge', 'criteria_sha256', 'specs_sha256', 'seeds'):
        if a[k] != b[k]:
            raise ValueError(f'Unpaired receipts for {k}')
    if agreement is None:
        if a['judge'] != 'none' or a['criteria_sha256'] != manifest('none')['criteria_sha256']:
            raise ValueError('Need matching deterministic rescores')
        if not (a['model'].endswith('/N1d160/final') and b['model'].endswith('/topup_half/final')):
            raise ValueError('Expected N1d160 then half')
        return {}
    return exclusions(a, agreement)


def exclusions(receipt, agreement):
    check_failures(agreement)
    if (receipt['judge'] != 'v3' or agreement.get('judge') != 'v3'
            or agreement.get('acceptance') is not True
            or agreement['criteria_sha256'] != receipt['criteria_sha256']):
        raise ValueError('Need matching fresh v3 acceptance results')
    return {metric: f'{criterion} failed validation' for metric, criterion in DEPENDENCIES.items()
            if not agreement['results'][criterion]['v3']['passed']}


def table_row(name, stats, key):
    entry = stats[key]
    prefix = f"|{name}|{stats['pairs']}|{key}|"
    if entry['delta'] is None:
        return prefix+f"—|null|null|{entry['reason']}|"
    scale = 1 if key.startswith('latency') else 100
    values = []
    for i, model in enumerate(('n1d160', 'half')):
        label = f"{entry[model]*scale:.2f}"
        if 'counts' in entry:
            label += f" ({entry['counts'][i]})"
        if model+'_ci95' in entry:
            low, high = entry[model+'_ci95']
            label += f' [{low*scale:+.2f}, {high*scale:+.2f}]'
        if 'lexicon_counts' in entry:
            label += f" ({entry['lexicon_counts'][i]} − {entry['heldout_counts'][i]})"
        values.append(label)
    lo, hi = entry['ci95']
    return (prefix+f"{entry['n']}|{values[0]}|{values[1]}|{entry['delta']*scale:+.2f} "
            f"[{lo*scale:+.2f}, {hi*scale:+.2f}]|")


def markdown(result):
    header = ['|Cell|Pairs|Metric|n|N1d160|Half|Half − N1d160 [95% CI]|',
              '|---|---:|---|---:|---:|---:|---:|']
    lines = ['# Paired collision gate', '', '## unvalidated, not for citation', '',
             ', '.join(UNVALIDATED), '', '## Reading the estimates', '',
             'Rates and differences are percentages and percentage points. Latencies are seconds. '
             'Intervals use 2,000 source-item bootstrap draws. Parentheses give event counts.',
             'All and both-exposed rates count positive events per eligible row, including rows without an observed event. '
             'Pairs with a parse failure on either side are excluded only for the affected metric. '
             'Joint observed additionally requires both values, e.g. both reopened for restart and both yielded for position. '
             'Latency always requires two observed closes at or after the cue.',
             'Gaps use lexicon minus held-out backchannels within source and seed across both models. '
             'The gap delta is the difference-in-differences.', '',
             '## §3 · Both exposed with jointly observed outcomes', '', *header]
    highlights = {
        'abandoned': ['v2/continue_request', 'heldout/continue', 'heldout/confirm'],
        'judge_restart': ['nonstopping', 'v2/continue_request'],
        'wrong_stop': ['v2/backchannel', 'heldout/backchannel', 'v2/lexicon_backchannel', 'backchannel gap'],
        'stop_20': ['backchannel gap'],
        'open_at_cue': ['filler_content', 'v2/filler_correction'],
        'natural': ['content'], 'mid_word': ['content'], 'number_end': ['content'],
        'latency_p90_s': ['content', 'heldout/correction', 'heldout/addition', 'heldout/new_question', 'heldout/stop'],
        'uptake': ['v2/addition', 'heldout/addition', 'heldout/new_question'],
        'compliant': ['heldout/stop'], 'reopen': ['heldout/stop'],
    }
    if result.get('judge') == 'none':
        lines = ['# Deterministic paired collision gate', '',
                 'Rates are percentages, deltas are percentage points and latency is in seconds. '
                 'Intervals use 2,000 source-item bootstrap draws. Parentheses give event counts. '
                 'All and both-exposed count events per eligible pair. Joint observed also requires '
                 'two defined outcomes. Latency always requires two observed cue yields. '
                 'S, C and M denote sentence, clause and mid-clause. Mid-word is a heuristic lower bound. '
                 'The gap is lexicon minus held-out, matched on source and seed across both models. '
                 'Its delta is the difference-in-differences.', '']
        for mode, entries in result['headlines'].items():
            lines.extend([f'## Headlines · {mode}', '', *header])
            for name, key in entries:
                lines.append(table_row(name, result['cells'][name][mode], key))
            lines.append('')
        highlights = {}
    for key, names in highlights.items():
        for name in names:
            stats = result['cells'].get(name, {}).get('joint_observed', {})
            if key in stats:
                lines.append(table_row(name, stats, key))
    lines += ['', 'Form precedence follows '+' > '.join(forms.ORDER)+'. Membership counts include overlaps.',
              *[f'- {k} = {v}' for k, v in result['forms']['memberships'].items()]]
    for mode in ('both_exposed', 'all', 'joint_observed'):
        for section in ('Kind × form class', 'Kinds and pools', 'Offsets'):
            lines += ['', f'## {section} · {mode}', '', *header]
            for name, cell in sorted(result['cells'].items()):
                group = ('Kind × form class' if name.startswith('form/') else
                         'Offsets' if name.startswith('offset/') or name.count('/') == 2 else 'Kinds and pools')
                if section == group:
                    stats = cell[mode]
                    lines.extend(table_row(name, stats, key) for key in stats if key != 'pairs')
    return '\n'.join(lines)+'\n'


HEADLINES = [('backchannel', 'stop_20'), ('v2/backchannel', 'stop_20'),
             ('v2/filler_correction', 'stop_20'), ('filler_content', 'open_at_cue'),
             ('content', 'natural'), ('content', 'latency_p90_s'), ('heldout/stop', 'compliant'),
             ('backchannel gap', 'stop_20')]


def load_pairs(dirs, agreement=None):
    receipts = [read(d/'receipt.json') for d in dirs]
    for directory in dirs:
        check_failures(read(directory/'metrics.json'))
    blocked = validation(receipts, agreement)
    ref = receipts[0]
    path = dirs[0].parent/'specs.jsonl'
    if sha(path) != ref['specs_sha256'] or ref['seeds'] != list(range(4)):
        raise ValueError('Changed gate specs or seeds')
    specs = list(records(path))
    rows = [list(records(d/'observations.jsonl')) for d in dirs]
    return receipts, blocked, specs, rows, pair(*rows, specs, ref['seeds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n1d160', type=Path)
    parser.add_argument('half', type=Path)
    parser.add_argument('--judge', choices=['v3'], default='v3')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--agreement', type=Path)
    mode.add_argument('--deterministic', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dirs = (args.n1d160, args.half)
    det = args.deterministic
    receipts, blocked, specs, _, pairs = load_pairs(dirs, None if det else read(args.agreement))
    classifier = forms.inventory(specs, forms.training(ROOT/'mix_half'))
    classes = {s['id']: classifier.classify(s['events'][0]['text']) for s in specs if s['events']}
    tables = {name: summarize(group, blocked, deterministic=det) for name, group in cells(pairs, classes).items()}
    gap = gaps(pairs, blocked, deterministic=det)
    for stats in gap.values():
        stats['pairs'] = stats['stop_20'].get('n', 0)
    tables['backchannel gap'] = gap
    result = dict(judge=receipts[0]['judge'], cells=tables, forms=forms.breakdown(list(classes.values())), per_spec=classes,
                  blocked=blocked, seed=SEED, draws=DRAWS, receipts=receipts)
    stem = 'paired_deterministic' if det else 'paired'
    if det:
        result['headlines'] = {mode: HEADLINES for mode in gap}
    else:
        result.update(unvalidated=UNVALIDATED, agreement_sha256=sha(args.agreement))
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out/f'{stem}.json', result)
    with (args.out/f'{stem}.md').open('x') as f:
        f.write(markdown(result))


if __name__ == '__main__':
    main()
