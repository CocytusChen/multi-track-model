"""Build 3 collision fix, round 2 : the direct-read filter after the fix regen (tooling only; CPU).

Every content row (new_question, addition, correction) that passes the rule (build3_uptake.judge on the final regen
output: `build3_uptake detect OUT --fix <fix accepted.jsonl> ...`) is read once by a blind labeller with the
sheet's written definition (build3_uptake.INSTRUCTIONS, plus: doubtful means REJECT). A second labeller reads a
seeded random 20%, placed in other batches than the item's first read, so no labeller reads an item twice. Labels
are ACCEPT or REJECT only; only verdicts enter the data.

  build3_uptake read-sheets OUT --verdicts V [--batch 150] [--seed S] [--second .2]
        OUT/sheets/batch_XX/{sheet.md, sheet.jsonl}, OUT/key/key.json (item -> row, read, stratum), manifest.json
  build3_uptake read-merge OUT --labels DIR      DIR/batch_XX.json per batch ({item: ACCEPT|REJECT}), exact cover;
        OUT/read_verdicts.jsonl (one row per read row: first, second, verdict = ACCEPT only if every read accepts)
  build3_uptake read-report OUT                  OUT/read_report.json: per stratum (source x kind) reject counts and
        the share of first-read accepts the second labeller rejects (double-read rows), Wilson 95% upper bound,
        bar <= 8%
  build3_uptake retry-plan OUT                   OUT/retry_plan/: one more regen spec per rejected row (same item,
        offset and arrival schedule; new seed family 'b3fix-retry1'), build3_regen.write_fix_plan format
  build3_uptake drop-plan OUT --reads R1 R2 [--mix MIX]   OUT/drop_plan.json: rows rejected by R1 and not accepted
        by R2 (the read after the retry), with their derived rows in MIX (build3_build.closure); counts per kind x
        source
"""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import random

from analysis.exp02.build3_uptake import INSTRUCTIONS, read_rows, sha, tail

LABELS = ('ACCEPT', 'REJECT')
BAR = .08
READ_NOTE = 'Doubtful means REJECT. Labels are ACCEPT or REJECT only; write nothing else.'


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')


def write_rows(path, rows):
    with Path(path).open('w') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def wilson_upper(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    return (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)


def stratum(r):
    return f"{r['part']}/{r['kind']}"


def visible(r):
    v = r['view']
    return dict(request_tail=tail(v['request'], 300), assistant_before_tail=tail(v['before'], 300),
                interjection=v['interjection'], reply_after=v['reply'])


def read_sheets(out, verdicts, batch=150, seed='0', second=.2):
    out = Path(out)
    if (out/'key').exists() or (out/'sheets').exists():
        raise ValueError(f'{out} already has read sheets')
    rows = [r for r in read_rows(verdicts) if r['verdict'] == 'accept']
    if not rows:
        raise ValueError('No rule-passing rows')
    rng = random.Random(f'build3_read/{seed}')
    rows.sort(key=lambda r: r['id'])
    rng.shuffle(rows)                                   # random order across strata
    nb = max(2, math.ceil(len(rows) / batch))
    batches = [rows[i::nb] for i in range(nb)]          # balanced sizes
    first_of = {r['id']: b for b, rs in enumerate(batches) for r in rs}
    pool = sorted(first_of)
    rng.shuffle(pool)
    twice = sorted(pool[:round(second * len(pool))])
    rng.shuffle(twice)
    seconds = defaultdict(list)
    by_id = {r['id']: r for r in rows}
    for i, rid in enumerate(twice):
        b0 = first_of[rid]
        b1 = (b0 + 1 + i % (nb - 1)) % nb               # never the item's first batch
        seconds[b1].append(by_id[rid])
    key, manifest = {}, dict(batches={}, verdicts=str(verdicts), verdicts_sha256=sha(verdicts), seed=seed,
                             batch=batch, second=second, rows=len(rows), second_reads=len(twice),
                             strata=dict(Counter(stratum(r) for r in rows)))
    for b in range(nb):
        items = [(r, 'first') for r in batches[b]] + [(r, 'second') for r in seconds[b]]
        rng.shuffle(items)
        d = out/'sheets'/f'batch_{b:02d}'
        d.mkdir(parents=True)
        sheet, md = [], [INSTRUCTIONS.split('Reply with one line per item')[0].rstrip(), READ_NOTE,
                         'Reply with one JSON object {"<item>": "ACCEPT"|"REJECT", ...} covering every item.', '']
        for i, (r, read) in enumerate(items, 1):
            item = f'B{b:02d}-{i:03d}'
            key[item] = dict(id=r['id'], part=r['part'], kind=r['kind'], read=read, batch=b)
            vis = visible(r)
            sheet.append(dict(item=item, **vis))
            md += [f'## {item}', f"**Request (tail):** {vis['request_tail']}",
                   f"**Assistant before the interjection (tail):** {vis['assistant_before_tail']}",
                   f"**User interjection:** {vis['interjection']}",
                   f"**Assistant's full reply after it:** {vis['reply_after']}", '']
        write_rows(d/'sheet.jsonl', sheet)
        (d/'sheet.md').write_text('\n'.join(md) + '\n')
        manifest['batches'][f'batch_{b:02d}'] = dict(items=len(items), first=len(batches[b]), second=len(seconds[b]),
                                                     sheet_sha256=sha(d/'sheet.jsonl'))
    (out/'key').mkdir()
    write_json(out/'key/key.json', key)
    manifest['key_sha256'] = sha(out/'key/key.json')
    write_json(out/'manifest.json', manifest)
    return {k: v for k, v in manifest.items() if k != 'batches'} | dict(n_batches=nb)


def read_merge(out, labels):
    out, labels = Path(out), Path(labels)
    rows, files = merge_reads(out, labels)
    write_rows(out/'read_verdicts.jsonl', rows)
    result = dict(rows=len(rows), rejects=sum(r['verdict'] == 'REJECT' for r in rows),
                  labels_sha256={n: sha(p) for n, p in sorted(files.items())},
                  read_verdicts_sha256=sha(out/'read_verdicts.jsonl'))
    write_json(out/'merge.json', result)
    return result


def merge_reads(out, labels):
    """The read rows of a read directory OUT (key/key.json, manifest.json) and its label folder (one batch_XX.json per
    batch, exact cover), without writing anything: (rows, label files). A row's verdict is ACCEPT only if every read
    accepts (a second read's REJECT rejects the row). read-merge writes these rows; build3_repair reads them."""
    out, labels = Path(out), Path(labels)
    key = json.loads((out/'key/key.json').read_text())
    manifest = json.loads((out/'manifest.json').read_text())
    if sha(out/'key/key.json') != manifest['key_sha256']:
        raise ValueError('key.json changed')
    files = {p.stem: p for p in labels.glob('*.json')}
    if set(files) != set(manifest['batches']):
        raise ValueError(f'Label files {sorted(files)} != batches {sorted(manifest["batches"])}')
    reads = defaultdict(dict)
    for name, path in sorted(files.items()):
        b = int(name.split('_')[1])
        data = json.loads(path.read_text())
        want = {i for i, k in key.items() if k['batch'] == b}
        if set(data) != want:
            raise ValueError(f'{path}: covers {len(set(data) & want)} of {len(want)} items, '
                             f'{len(set(data) - want)} unexpected')
        for item, lab in data.items():
            if lab not in LABELS:
                raise ValueError(f'{path}: {item} label {lab!r} is not ACCEPT or REJECT')
            k = key[item]
            reads[k['id']][k['read']] = lab
            reads[k['id']].update(part=k['part'], kind=k['kind'])
    rows = []
    for rid in sorted(reads):
        r = reads[rid]
        if 'first' not in r:
            raise ValueError(f'{rid}: no first read')
        labs = [r['first']] + ([r['second']] if 'second' in r else [])
        rows.append(dict(id=rid, part=r['part'], kind=r['kind'], first=r['first'], second=r.get('second'),
                         verdict='ACCEPT' if all(x == 'ACCEPT' for x in labs) else 'REJECT'))
    return rows, files


def read_report(out):
    out = Path(out)
    rows = list(read_rows(out/'read_verdicts.jsonl'))
    cells = defaultdict(Counter)
    for r in rows:
        c = cells[stratum(r)]
        c['rows'] += 1
        c['first_reject'] += r['first'] == 'REJECT'
        c['reject'] += r['verdict'] == 'REJECT'
        if r['second'] is not None:
            c['double'] += 1
            if r['first'] == 'ACCEPT':
                c['double_first_accept'] += 1
                c['second_rejects_first_accept'] += r['second'] == 'REJECT'
            c['agree'] += r['first'] == r['second']
    report = {}
    for name, c in sorted(cells.items()):
        n, k = c['double_first_accept'], c['second_rejects_first_accept']
        up = wilson_upper(k, n)
        report[name] = dict(c, share=k / n if n else None, wilson95_upper=up,
                            share_within_bar=(k / n <= BAR) if n else None,
                            upper_within_bar=(up <= BAR) if up is not None else None)
    result = dict(strata=report, bar=BAR, rows=len(rows), rejects=sum(r['verdict'] == 'REJECT' for r in rows),
                  rule='share = second-read REJECT among double-read rows the first labeller accepted; Wilson 95% '
                       'upper bound; bar <= 8% per stratum (reported for the share and for the upper bound)')
    write_json(out/'read_report.json', result)
    return result


def retry_plan(out):
    """One more regen spec per rejected row: same item, offset and arrival schedule (the row's spec), the uptake
    cue, a new seed family (fix.retry = 1). Written as a build3_regen fix plan (OUT/retry_plan/)."""
    from analysis.exp02 import build3_regen as b3r
    out = Path(out)
    manifest = json.loads((out/'manifest.json').read_text())
    verdicts = Path(manifest['verdicts'])
    if sha(verdicts) != manifest['verdicts_sha256']:
        raise ValueError('verdicts.jsonl changed since the sheets')
    rejected = {r['id'] for r in read_rows(out/'read_verdicts.jsonl') if r['verdict'] == 'REJECT'}
    specs, report = [], defaultdict(Counter)
    for v in read_rows(verdicts):
        if v['id'] not in rejected:
            continue
        if 'spec' not in v:
            raise ValueError('verdicts.jsonl has no specs (run build3_uptake detect from round 2 on)')
        s = b3r.fix_spec(v['spec'], v['part'], dict(verdict='reject', reasons=['direct_read']))
        s['fix'].update(retry=1, row_id=v['spec'].get('fix', {}).get('row_id', v['spec']['id']))
        specs.append(s)
        report[stratum(v)]['retry'] += 1
    if len(specs) != len(rejected):
        raise ValueError(f'{len(rejected) - len(specs)} rejected rows not in the verdicts')
    plan = b3r.write_fix_plan(out/'retry_plan', specs, [], dict(by_cell={k: dict(c) for k, c in report.items()}),
                              verdicts.parent, extra=dict(read=str(out), rule='direct-read retry: one more regen '
                                                                              'spec per rejected row'))
    return dict(retry=len(specs), by_cell={k: dict(c) for k, c in sorted(report.items())},
                gpu_h=plan['projection']['full_regen_gpu_h'])


def drop_plan(out, reads, mix=None):
    """Rows rejected by the first read and not accepted by the read after the retry (a retried row missing from the
    later read failed its retry); with MIX, their derived rows (build3_build.closure)."""
    import gzip
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    first = {r['id']: r for r in read_rows(Path(reads[0])/'read_verdicts.jsonl')}
    later = {}
    for d in reads[1:]:
        later.update({r['id']: r for r in read_rows(Path(d)/'read_verdicts.jsonl')})
    fail = {i: r for i, r in first.items() if r['verdict'] == 'REJECT'
            and later.get(i, {}).get('verdict') != 'ACCEPT'}
    counts = defaultdict(Counter)
    for r in first.values():
        c = counts[stratum(r)]
        c['read'] += 1
        c['rejected_first'] += r['verdict'] == 'REJECT'
        c['retried_accepted'] += r['verdict'] == 'REJECT' and later.get(r['id'], {}).get('verdict') == 'ACCEPT'
        c['dropped'] += r['id'] in fail
    result = dict(direct=sorted(fail), by_cell={k: dict(c) for k, c in sorted(counts.items())},
                  reads=[str(x) for x in reads])
    if mix:
        from analysis.exp02.build3_build import closure
        rows = {}
        with gzip.open(mix, 'rt') as f:
            for line in f:
                for r in json.loads(line):
                    rows.setdefault((r['kind'], r['id']), r)
        rows = list(rows.values())
        seeds = {(r['kind'], r['id']) for r in rows if r.get('part') in ('bank', 'partner') and r['id'] in fail}
        dropped = closure(rows, seeds)
        derived = Counter(w.split(' of ')[0].split(' from ')[0] for w in dropped.values() if w != 'direct')
        result['mix'] = dict(path=str(mix), distinct_rows=len(rows), direct=len(seeds),
                             derived=sum(derived.values()), derived_by_reason=dict(derived),
                             rows=sorted(f'{k[0]}/{k[1]}' for k in dropped))
    write_json(out/'drop_plan.json', result)
    result['sha256'] = hashlib.sha256((out/'drop_plan.json').read_bytes()).hexdigest()
    return result


def cli(a):
    if a.action == 'read-sheets':
        if not a.verdicts:
            raise SystemExit('read-sheets needs --verdicts')
        return read_sheets(a.out, a.verdicts, a.batch, a.seed, a.second)
    if a.action == 'read-merge':
        if not a.labels:
            raise SystemExit('read-merge needs --labels')
        return read_merge(a.out, a.labels)
    if a.action == 'read-report':
        return read_report(a.out)
    if a.action == 'retry-plan':
        return retry_plan(a.out)
    if not a.reads:
        raise SystemExit('drop-plan needs --reads R1 [R2 ...]')
    r = drop_plan(a.out, a.reads, a.mix)
    return {k: v for k, v in r.items() if k != 'mix'} | ({'mix': {k: v for k, v in r['mix'].items() if k != 'rows'}}
                                                         if 'mix' in r else {})
