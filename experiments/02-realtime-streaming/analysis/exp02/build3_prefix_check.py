"""Build 3 contrast pairs: per-branch prefix statistics (CPU, report-only).

Usage: python -m analysis.exp02.build3_prefix_check PLAN_DIR STAGE OUT_JSON [--all]
                                                    [--fix FILE... --fix-drop FILE...]

Compares each partner (content branch) with its source row (non-stopping branch) on the tokens before
the first interjection payload: prefix length, tokens before the reply, reply tokens before the
interjection, per-role token shares (paired bootstrap mean difference, seed 160) and the first
divergence position. Default: accepted partners (the training data). --all: every attempt-0 episode
regardless of acceptance (the prefix is drawn before the interjection exists, so this isolates
run/batch effects from selection by the acceptance filter).
Collision fix (accepted only): --fix / --fix-drop as build3_build; a fixed partner is measured on its fix
attempt's raw dump (build3_collision.fix_raw_dumps), a drop-listed one leaves, a fixed one without its raw dump
leaves too (counted under "fix")."""
import gzip, json, math, random, re, sys
from collections import Counter
from pathlib import Path
from analysis.exp02 import build3_regen as b

def opts(argv):
    o, cur = dict(all=False, fix=[], drop=[]), None
    for x in argv:
        if x == '--all':
            o['all'], cur = True, None
        elif x in ('--fix', '--fix-drop'):
            cur = 'fix' if x == '--fix' else 'drop'
        elif cur and not x.startswith('--'):
            o[cur].append(x)
        else:
            raise SystemExit(f'unknown argument {x}')
    if o['all'] and (o['fix'] or o['drop']):
        raise SystemExit('--fix / --fix-drop apply to the accepted check only')
    return o


OPT = opts(sys.argv[4:])
ALL = OPT['all']
out, stage, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
plan = b.load_plan(out); by = {p['id']: p for p in plan['partners']}
acc = {}
for path in sorted((out/stage/'shards').glob('*/raw.jsonl.gz')):
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        if (r['attempt'] == 0 and not r['dump'].get('early_miss')) if ALL else r['reason'] is None:
            acc[r['id']] = r
if stage == 'regen':   # pilot successes are imported into the regen
    for line in gzip.open(out/'pilot/shards/000/raw.jsonl.gz', 'rt'):
        r = json.loads(line)
        if not ALL and r['reason'] is None:
            acc.setdefault(r['id'], r)
FIX = None
if OPT['fix'] or OPT['drop']:
    from analysis.exp02 import build3_collision as bc
    fx = bc.load_fix_set(OPT['fix'], OPT['drop'])
    removed = [i for i in acc if i in fx['drops']]
    for i in removed:
        del acc[i]
    ids = [i for i in fx['dumps'] if i in acc]
    raw, raw_rep = bc.fix_raw_dumps(fx, ids)
    for i in ids:
        if i in raw:
            acc[i] = dict(acc[i], dump=raw[i], fixed=True)
        else:
            del acc[i]
    FIX = dict(sha256=fx['sha256'], removed_drop_listed=len(removed), fixed_measured=sum(i in raw for i in ids),
               removed_fixed_no_raw=sum(i not in raw for i in ids), raw_lookup=raw_rep)
want = {(by[i]['partner']['source_id'], by[i]['partner']['source_sample_seed']): i for i in acc}
head = re.compile(r'^\{"id":"([^"]+)","attempt":(\d+),"sample_seed":(\d+),"reason":null,')
src = {}
for path in b.SOURCE_RAW:
    for line in gzip.open(path, 'rt'):
        m = head.match(line)
        if m and (m[1], int(m[3])) in want:
            src[want[m[1], int(m[3])]] = json.loads(line)['dump']

def stats(d):
    i = b.first_payload(d)
    if i is None:
        return None
    roles = Counter(d['roles'][:i]); n = i
    rs = d['reply_start'] if d['reply_start'] is not None and d['reply_start'] < i else i
    return dict(prefix=n, pre_reply=rs, reply_before=i-rs, **{f'share_{k}': v/n for k, v in roles.items()})

pairs = []
for pid, r in acc.items():
    if pid not in src:
        continue
    a, s = stats(r['dump']), stats(src[pid])
    if a and s:
        x, y = r['dump']['ids'][:a['prefix']], src[pid]['ids'][:s['prefix']]
        c = 0
        while c < min(len(x), len(y)) and x[c] == y[c]:
            c += 1
        pairs.append(dict(id=pid, kind=by[pid]['probe'], partner=a, source=s, diverge=c, diverge_frac=c/max(1, s['prefix']),
                          fixed=bool(r.get('fixed'))))

def boot(vals, n=4000, seed=160):
    rnd = random.Random(seed); m = sum(vals)/len(vals)
    bs = sorted(sum(rnd.choice(vals) for _ in vals)/len(vals) for _ in range(n))
    return dict(mean=m, lo=bs[int(.025*n)], hi=bs[int(.975*n)])

keys = sorted(set().union(*[set(p['partner']) | set(p['source']) for p in pairs]))
res = dict(selection='all attempt-0' if ALL else 'accepted', n_pairs=len(pairs), by_kind=dict(Counter(p['kind'] for p in pairs)), metrics={})
if FIX is not None:
    fp = [p for p in pairs if p['fixed']]
    FIX.update(pairs_fixed=len(fp), fixed_identical_prefix=sum(p['diverge'] == p['source']['prefix'] == p['partner']['prefix'] for p in fp))
    res['fix'] = FIX
for k in keys:
    pa = [p['partner'].get(k, 0.) for p in pairs]; so = [p['source'].get(k, 0.) for p in pairs]
    res['metrics'][k] = dict(partner_mean=sum(pa)/len(pa), source_mean=sum(so)/len(so),
                             paired_diff=boot([u-v for u, v in zip(pa, so)]))
dv = sorted(p['diverge_frac'] for p in pairs)
res['diverge_frac'] = dict(median=dv[len(dv)//2], p25=dv[len(dv)//4], p75=dv[3*len(dv)//4],
                           in_pre_reply=sum(p['diverge'] < p['source']['pre_reply'] for p in pairs))
dest.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
