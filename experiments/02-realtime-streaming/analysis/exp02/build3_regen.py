"""Build 3 step 4: content partners for the collision bank's non-stopping rows (teacher regen).

Every non-stopping row of collision/fix/export/train.jsonl (provenance.probe backchannel, continue
or confirm: 3 x 429 = 1,287) gets one content partner:
  - the same item: the source row's effective teacher spec (collision/fix/regen/effective.jsonl),
    with its seed, so the main-input arrival schedule is the same;
  - the same filler prefix (BANK prefix or none) and the same interjection offset;
  - the interjection replaced by a content kind (new_question, addition, correction) with a
    wordings_v4 *train* form, first letter lowercased after a prefix (build3_suites.joined);
  - attempt 0 reuses the source's accepted teacher sample seed, so the teacher's own reply prefix
    up to the interjection can coincide with the source episode (measured, report-only, by
    pilot-check); retries use collision_fix's seed rule on the partner id.
The teacher regenerates the episode under collision_fix's rule, environment, sampling parameters
and acceptance filter (collision_rows.clean_attempt). There is no donor refill: a refill would
change the item. A partner that fails MAX_ATTEMPTS times is recorded in exhausted.jsonl.

Subcommands
  plan OUT              CPU. OUT/partners.jsonl, links.jsonl, pilot.json, manifest.json
  project OUT           CPU. OUT/projection_planned.json from the collision regen's measured rates
  preflight STAGE OUT   CPU, read-only. Used by scripts/build3_regen.sh (also under --dry-run)
  run STAGE OUT         Teacher (GPU). OUT/STAGE/shards/NNN, resumable; regen has an in-run
                        budget kill after every shard
  pilot-check OUT       CPU. OUT/pilot/projection.json (gates the regen)
  guard GPU DEST CMD..  Supervisor: collision_guard.check (disk, foreign compute) on a resumable dir

Stable ids and links (step 5 reads these):
  partner id     b3cp/<source spec id>/<content kind>, e.g. b3cp/fix/12/confirm/new_question
  links.jsonl    one row per source row, in export order: source_id, source_index (0-based line of
                 export/train.jsonl), source_kind, source_provenance (teacher|synthetic|on_policy),
                 source_src, partner_id, content_kind, pilot
  partner spec   the source's effective spec with id, probe, events and recovery (False) changed;
                 correction partners add the bank's slot fields (old/new/N/N2/gold/gold_old/
                 corrected_gold); everything else is the source's, plus a 'partner' dict with the
                 link, form, prefix, surface and source sample seed
  accepted       OUT/<stage>/accepted.jsonl: cleaned dumps (spec.id = partner id);
                 OUT/regen/effective.jsonl: accepted partner specs in plan order (pilot imports
                 included); OUT/regen/exhausted.jsonl: partners without an accepted episode
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import zlib

from analysis.exp02 import collision_fix as fix, collision_rows as rows, collision_specs as specs
from analysis.exp02.build3_suites import joined
from analysis.exp02.collision_metrics import lines
from analysis.exp02.collision_phase2 import write
from analysis.exp02.dolly_panel_read import sha
from analysis.exp02.mix_export_eval import normalize
from analysis.exp02.null_definitions import template
from rtstream.collision import CONTENT, KEEP, decisive

STORAGE = fix.STORAGE
TIMING = fix.TIMING
FIX = TIMING/'collision/fix'
REPO = Path(__file__).resolve().parents[2]

# Pinned inputs. Any change fails closed.
EXPORT = FIX/'export/train.jsonl'
EXPORT_SHA = '6eb0832a5e38d62586d90be005c1a83280b9371b43c886bf213e3ead6d962ff7'
EFFECTIVE = FIX/'regen/effective.jsonl'
EFFECTIVE_SHA = '1f871e50905b078ebc2b74f4a4e0c545734c115a7f1f1fc6d4d298dc31dea384'
REGEN_ATTEMPTS = FIX/'regen/attempts.jsonl'
REGEN_ATTEMPTS_SHA = 'af9090788c85080badb07e02061c22b9d1d8a0082060b232e97632d2755b09a9'
REGEN_GENERATION = FIX/'regen/generation.json'
REGEN_GENERATION_SHA = 'ae7b12246176f15a4c0e759aef76089670e87199d07814ceda03777e62bc4df3'
PILOT2_ATTEMPTS = FIX/'pilot2/attempts.jsonl'
PILOT2_ATTEMPTS_SHA = 'd37b938cc0af94a07f1edc71babb8a6ff053c2e845e6d69db9712e034fc8143b'
SOURCE_RAW = (FIX/'regen/raw.jsonl.gz', FIX/'pilot2/raw.jsonl.gz')     # report-only prefix check
WORDINGS = TIMING/'build3/wordings_r2/frozen/wordings_v4.json'
WORDINGS_SHA = '3fd8867bf6180f849bf83d34aa2c0ead98d08caac8b3f0a6dd6178b4f2d01fc1'
HELDOUT = TIMING/'build3/suites/heldout_phrases.json'
HELDOUT_SHA = '9c283d075e3e574778030fd5edf239470c8a6777b040666c93492fa1a27aae17'
V2B = FIX/'plan_v2b'

COUNT_PER_KIND = 429
WEIGHTS = {'new_question': 4, 'addition': 3, 'correction': 3}   # 40 / 30 / 30 within each source kind
PILOT_SHARE = 10                                                 # ceil(cell / 10) per cell
MAX_ATTEMPTS = 8
SHARD = 200
BUDGET_H = 3.0
SLOTS = re.compile(r'\{(old|new|value)\}')
FILES = ('partners.jsonl', 'links.jsonl', 'pilot.json')


def read(path):
    return json.loads(Path(path).read_bytes())


def read_rows(path):
    return specs.audit.read_rows(Path(path))


def pinned(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Changed input {path}')
    return path


def key(tag, ident):
    return hashlib.sha256(f'build3_regen/{tag}/{ident}'.encode()).hexdigest()


def spec_hash(s):
    return fix.spec_hash(s)


# ---------------------------------------------------------------- inputs

def accepted_seeds():
    """id -> (origin, attempt, sample_seed) of the attempt the bank kept.

    A regen success is the accepted episode. Ids with no regen success were imported from pilot2."""
    seeds = {}
    for a in read_rows(pinned(REGEN_ATTEMPTS, REGEN_ATTEMPTS_SHA)):
        if not a['reason']:
            if a['id'] in seeds:
                raise ValueError(f"Two regen successes {a['id']}")
            seeds[a['id']] = ('regen', a['attempt'], a['sample_seed'])
    for a in read_rows(pinned(PILOT2_ATTEMPTS, PILOT2_ATTEMPTS_SHA)):
        if not a['reason'] and a['id'] not in seeds:
            seeds[a['id']] = ('pilot2', a['attempt'], a['sample_seed'])
    return seeds


def sources():
    """Non-stopping export rows joined to the spec the teacher ran and its accepted sample seed."""
    effective = {s['id']: s for s in read_rows(pinned(EFFECTIVE, EFFECTIVE_SHA))}
    seeds = accepted_seeds()
    out = []
    for i, row in enumerate(read_rows(pinned(EXPORT, EXPORT_SHA))):
        p = row['provenance']
        if p['probe'] not in KEEP:
            continue
        s = effective[p['spec_id']]
        if row['id'] != p['spec_id'] or s['probe'] != p['probe'] or s['src'] != p['src']:
            raise ValueError(f"Export/effective mismatch {row['id']}")
        origin, attempt, seed = seeds[s['id']]
        out.append(dict(index=i, provenance=p['source'], spec=s, seed_origin=origin, seed_attempt=attempt,
                        sample_seed=seed))
    counts = Counter(x['spec']['probe'] for x in out)
    if counts != Counter({k: COUNT_PER_KIND for k in KEEP}):
        raise ValueError(f'Unexpected non-stopping counts {counts}')
    return out


def load_wordings():
    data = read(pinned(WORDINGS, WORDINGS_SHA))
    if set(data) != {'train', 'heldout_eval'}:
        raise ValueError('Unexpected wordings layout')
    return data


@lru_cache(maxsize=1)
def gsm8k_train():
    import pyarrow.ipc as ipc
    arrow, = (rtpaths.datasets_cache(STORAGE) / 'openai___gsm8k/main').glob('*/*/gsm8k-train.arrow')
    with ipc.open_stream(str(arrow)) as stream:
        return str(arrow), sha(arrow), stream.read_all().to_pylist()


def correction_fill(spec, raw=None):
    """The bank's correction slots for this item, or None.

    The bank's corrections come from Exp 01 GSM8K-train event groups (o1_mid / o1_endq), which
    analysis.interaction.build_o1.build generates (it reproduces their N/N2 on 3,618 of 3,939
    groups). No non-stopping item has such a group (their pool excluded edit items), so the same
    generator is applied to the item itself. Dolly items have no correction rule."""
    from analysis.interaction.build_o1 import build
    if spec['task'] != 'gsm8k' or not spec['src'].startswith('gsm8k_train/'):
        return None
    if raw is None:
        raw = gsm8k_train()[2]
    edit = build(raw[int(spec['src'].split('/')[1])])
    if edit is None:
        return None
    if edit['gold_orig'] != spec['gold']:
        raise ValueError(f"Gold mismatch {spec['id']}")
    return dict(old=edit['N'], new=edit['N2'], corrected_gold=edit['gold_new'])


# ---------------------------------------------------------------- exclusions

def zero_slots(text):
    return SLOTS.sub('0', text)


def numeric(text):
    return re.sub(r'\d+', '#', normalize(zero_slots(text)))


def exclusions(words, extra=()):
    """Inherited v2b phrases (collision_specs.surface normalization) and every held-out phrase
    (mix_export_eval.normalize, exact and with digits/slots masked). extra: further held-out texts (the final eval
    confirm forms of build3_uptake.load_confirm_pool, round 2)."""
    raw, digest = specs.load_exclusion(V2B)
    if digest != specs.V2B_EXCLUSION_SHA:
        raise ValueError('v2b exclusion changed')
    v2b = set(json.loads(raw)['phrases'])
    held = read(pinned(HELDOUT, HELDOUT_SHA))
    texts = []
    for entry in held['classes'].values():
        texts += [f['raw'] for f in entry['forms']] + [f['raw'] for f in entry.get('surfaces', [])]
    for forms in words['heldout_eval'].values():
        texts += forms
    texts += list(extra)
    return dict(v2b=v2b, exact={normalize(t) for t in texts if not SLOTS.search(t)},
                masked={numeric(t) for t in texts}, n_heldout_texts=len(texts), n_extra=len(extra),
                v2b_sha256=digest, heldout_sha256=HELDOUT_SHA)


def violations(text, surface, ex):
    """Normalize-then-compare on the final event text and on the surface without its prefix."""
    found = []
    if specs.surface(text) in ex['v2b'] or template(surface) in ex['v2b']:
        found.append('v2b')
    if normalize(text) in ex['exact'] or normalize(surface) in ex['exact']:
        found.append('heldout_exact')
    if numeric(text) in ex['masked'] or numeric(surface) in ex['masked']:
        found.append('heldout_masked')
    return found


def form_blocked(form, ex):
    return template(zero_slots(form)) in ex['v2b'] or numeric(form) in ex['masked']


# ---------------------------------------------------------------- plan

def split_prefix(event):
    hits = [p for p in specs.BANK['prefixes'] if event['text'].startswith(p)]
    prefix = hits[0] if hits else ''
    if bool(prefix) != bool(event['filler']):
        raise ValueError(f"Filler flag mismatch {event['text']!r}")
    return prefix


def proportional(n, k):
    """Positions 0..n-1 get True for k of them, spread evenly (Bresenham), first position True."""
    return [math.floor((i+1)*k/n) > math.floor(i*k/n) if n else False for i in range(n)]


def assign_kinds(srcs, eligible):
    """Deterministic content kind per source id.

    Per source kind: correction gets min(30%, eligible items); the rest is split new_question :
    addition = 4 : 3, interleaved over (task, offset, provenance) strata."""
    out = {}
    w = WEIGHTS
    for kind in KEEP:
        group = [x for x in srcs if x['spec']['probe'] == kind]
        n = len(group)
        el = sorted((x for x in group if x['spec']['id'] in eligible), key=lambda x: key('corr', x['spec']['id']))
        corr = el[:min(round(n*w['correction']/sum(w.values())), len(el))]
        for x in corr:
            out[x['spec']['id']] = 'correction'
        taken = {x['spec']['id'] for x in corr}
        rest = sorted((x for x in group if x['spec']['id'] not in taken),
                      key=lambda x: (x['spec']['task'], x['spec']['offset_s'], x['provenance'],
                                     key('rest', x['spec']['id'])))
        k = round(len(rest)*w['new_question']/(w['new_question']+w['addition']))
        for x, nq in zip(rest, proportional(len(rest), k), strict=True):
            out[x['spec']['id']] = 'new_question' if nq else 'addition'
    return out


def build_partners(srcs, words, ex, fills):
    """fills: source id -> correction slots for eligible items."""
    from rtstream.p2_build import collision_event
    kinds = assign_kinds(srcs, set(fills))
    pools, blocked = {}, {}
    for c in CONTENT:
        forms = list(words['train'][c])
        blocked[c] = [f for f in forms if form_blocked(f, ex)]
        pool = [f for f in forms if f not in blocked[c]]
        random.Random(f'build3_regen/forms/{c}').shuffle(pool)
        pools[c] = pool
    cursor = Counter()
    order = sorted(srcs, key=lambda x: key('form', x['spec']['id']))
    made, skipped = {}, Counter()
    for x in order:
        s = x['spec']
        c = kinds[s['id']]
        old, = s['events']
        prefix = split_prefix(old)
        fill = dict(fills.get(s['id']) or {}, value=s.get('value'))
        pool = pools[c]
        for _ in range(len(pool)):
            form = pool[cursor[c] % len(pool)]
            cursor[c] += 1
            if SLOTS.search(form) and any(fill.get(m) is None for m in SLOTS.findall(form)):
                skipped[c, 'no_slot_value'] += 1
                continue
            surface = joined(prefix, SLOTS.sub(lambda m: str(fill[m.group(1)]), form))
            text = prefix + surface
            if violations(text, surface, ex):
                skipped[c, 'excluded_surface'] += 1
                continue
            break
        else:
            raise ValueError(f"No eligible {c} form for {s['id']}")
        ev = collision_event(c, text, old['offset_s'], filler=bool(prefix))
        if dict(ev, kind=old['kind'], label=old['label'], text=old['text']) != old:
            raise ValueError(f"Event fields changed {s['id']}")
        if decisive(text, True) is None:
            raise ValueError(f'No decisive word in {text!r}')
        spec = dict(s, id=f"b3cp/{s['id']}/{c}", probe=c, events=[ev], recovery=False)
        if c == 'correction':
            f = fills[s['id']]
            # As collision_specs.build for the bank's correction items.
            spec.update(old=f['old'], new=f['new'], corrected_gold=f['corrected_gold'], gold_old=s['gold'],
                        gold=f['corrected_gold'], N=f['old'], N2=f['new'])
        spec['partner'] = dict(source_id=s['id'], source_kind=s['probe'], source_index=x['index'],
                               source_provenance=x['provenance'], source_text=old['text'],
                               source_seed_origin=x['seed_origin'], source_attempt=x['seed_attempt'],
                               source_sample_seed=x['sample_seed'], content_kind=c, form=form,
                               prefix=prefix, surface=surface)
        made[s['id']] = spec
    partners = [made[x['spec']['id']] for x in srcs]
    return partners, dict(pools={c: len(p) for c, p in pools.items()}, blocked_forms=blocked,
                          skipped={f'{c}/{why}': n for (c, why), n in sorted(skipped.items())})


def pilot_ids(partners):
    cells = defaultdict(list)
    for p in partners:
        cells[p['partner']['source_kind'], p['probe']].append(p['id'])
    chosen = set()
    for ids in cells.values():
        ids = sorted(ids, key=lambda i: key('pilot', i))
        chosen.update(ids[:-(-len(ids)//PILOT_SHARE)])
    return [p['id'] for p in partners if p['id'] in chosen]


def check_partner(p, source):
    """Fields that differ from the source spec, other than the interjection's kind/label/text."""
    allowed = {'id', 'probe', 'events', 'recovery', 'partner'}
    if p['probe'] == 'correction':
        allowed |= {'old', 'new', 'N', 'N2', 'gold', 'gold_old', 'corrected_gold'}
    diff = {k for k in p.keys() | source.keys() if p.get(k) != source.get(k)}
    (e,), (f,) = p['events'], source['events']
    same_event = dict(e, kind=None, label=None, text=None) == dict(f, kind=None, label=None, text=None)
    return sorted(diff - allowed) + ([] if same_event else ['event_fields'])


def checks(partners, srcs, ex):
    by_src = {x['spec']['id']: x['spec'] for x in srcs}
    surfaces = [violations(p['events'][0]['text'], p['partner']['surface'], ex) for p in partners]
    cells = Counter((p['partner']['source_kind'], p['probe']) for p in partners)
    per_kind = {k: Counter(p['probe'] for p in partners if p['partner']['source_kind'] == k) for k in KEEP}
    lower = [p for p in partners if p['partner']['prefix']]
    result = dict(
        one_partner_per_source=sorted(p['partner']['source_id'] for p in partners) == sorted(by_src),
        unique_ids=len({p['id'] for p in partners}) == len(partners),
        surfaces_checked=len(surfaces),
        surface_violations=sum(bool(v) for v in surfaces),
        violation_kinds=dict(Counter(v for vs in surfaces for v in vs)),
        pair_coverage=all(cells[k, c] > 0 for k in KEEP for c in CONTENT),
        new_question_weight=all(per_kind[k]['new_question'] >= per_kind[k][c] for k in KEEP for c in CONTENT),
        fields_identical_except_interjection=all(
            not check_partner(p, by_src[p['partner']['source_id']]) for p in partners),
        lowercase_after_prefix=all(p['partner']['surface'] == joined(p['partner']['prefix'], p['partner']['surface'])
                                   for p in lower),
        prefixes_kept=all(p['events'][0]['text'].startswith(p['partner']['prefix'])
                          and p['events'][0]['filler'] == bool(p['partner']['prefix']) for p in partners),
        slots_filled=not any('{' in p['events'][0]['text'] for p in partners),
    )
    required = [k for k in result if k not in ('surfaces_checked', 'violation_kinds')]
    result['ok'] = all(result[k] if k != 'surface_violations' else result[k] == 0 for k in required)
    return result


def make_plan():
    srcs = sources()
    words = load_wordings()
    ex = exclusions(words)
    arrow, arrow_sha, raw = gsm8k_train()
    fills = {}
    for x in srcs:
        f = correction_fill(x['spec'], raw)
        if f:
            fills[x['spec']['id']] = f
    partners, stats = build_partners(srcs, words, ex, fills)
    pilot = pilot_ids(partners)
    return srcs, words, ex, fills, partners, pilot, stats, (arrow, arrow_sha)


def plan(out):
    out = Path(out)
    srcs, words, ex, fills, partners, pilot, stats, (arrow, arrow_sha) = make_plan()
    result = checks(partners, srcs, ex)
    if not result['ok']:
        raise ValueError(f'Plan checks failed {result}')
    links = [dict(source_id=p['partner']['source_id'], source_index=p['partner']['source_index'],
                  source_kind=p['partner']['source_kind'], source_provenance=p['partner']['source_provenance'],
                  source_src=p['src'], partner_id=p['id'], content_kind=p['probe'], pilot=p['id'] in set(pilot))
             for p in partners]
    cells = Counter(f"{p['partner']['source_kind']}/{p['probe']}" for p in partners)
    pilot_cells = Counter(f"{p['partner']['source_kind']}/{p['probe']}" for p in partners if p['id'] in set(pilot))
    usage = {c: Counter(p['partner']['form'] for p in partners if p['probe'] == c) for c in CONTENT}
    eligible = Counter(x['spec']['probe'] for x in srcs if x['spec']['id'] in fills)
    out.mkdir(parents=True)
    lines(out/'partners.jsonl', partners)
    lines(out/'links.jsonl', links)
    write(out/'pilot.json', dict(ids=pilot, cells=dict(sorted(pilot_cells.items())),
                                 rule=f'ceil(cell/{PILOT_SHARE}) per (source kind x content kind), '
                                      'ordered by sha256(build3_regen/pilot/<partner id>)'))
    pools = {c: [f for f in words['train'][c] if f not in stats['blocked_forms'][c]] for c in CONTENT}
    manifest = dict(
        version=1, created_by='analysis.exp02.build3_regen plan',
        files={name: sha(out/name) for name in FILES},
        counts=dict(partners=len(partners), pilot=len(pilot), cells=dict(sorted(cells.items())),
                    content=dict(Counter(p['probe'] for p in partners)),
                    by_source_kind={k: dict(Counter(p['probe'] for p in partners
                                                    if p['partner']['source_kind'] == k)) for k in KEEP},
                    by_task=dict(Counter(f"{p['task']}/{p['probe']}" for p in partners)),
                    by_offset=dict(Counter(f"{p['offset_s']}/{p['probe']}" for p in partners)),
                    by_provenance=dict(Counter(f"{p['partner']['source_provenance']}/{p['probe']}"
                                               for p in partners)),
                    filler=dict(Counter(f"{bool(p['partner']['prefix'])}/{p['probe']}" for p in partners)),
                    seed_origin=dict(Counter(p['partner']['source_seed_origin'] for p in partners))),
        correction=dict(rule='analysis.interaction.build_o1.build on the GSM8K-train item (the generator of '
                             "the bank's Exp 01 correction groups); none of the non-stopping items has a bank "
                             'correction group, Dolly items have no correction rule',
                        eligible_by_source_kind=dict(eligible), eligible=len(fills),
                        assigned=sum(p['probe'] == 'correction' for p in partners),
                        target_share=WEIGHTS['correction']/sum(WEIGHTS.values()),
                        corrected_gold_verified=False),
        weights=dict(target=WEIGHTS, rule='per source kind: correction = min(round(30%), eligible); the rest '
                                          'new_question : addition = 4 : 3 (Bresenham over task/offset/provenance)'),
        form_usage={c: dict(sorted(u.items())) for c, u in usage.items()},
        form_usage_range={c: [min((u[f] for f in pools[c]), default=0), max((u[f] for f in pools[c]), default=0)]
                          for c, u in usage.items()},
        forms_unused={c: sorted(f for f in pools[c] if not usage[c][f]) for c in CONTENT},
        form_pools=dict(train_forms={c: len(words['train'][c]) for c in CONTENT}, eligible=stats['pools'],
                        blocked=stats['blocked_forms'], skipped=stats['skipped'],
                        rule='seeded shuffle build3_regen/forms/<kind>, round-robin over partners ordered by '
                             'sha256(build3_regen/form/<source id>); a form whose surface fails a check is '
                             'skipped and the cursor moves on'),
        exclusion=dict(checks=result, v2b_sha256=ex['v2b_sha256'], v2b_phrases=len(ex['v2b']),
                       heldout_sha256=ex['heldout_sha256'], heldout_texts=ex['n_heldout_texts'],
                       normalization=['collision_specs.surface (v2b) on the event text and null_definitions.template '
                                      'on the surface', 'mix_export_eval.normalize exact (held-out)',
                                      'normalize with digits and {old}/{new}/{value} masked (held-out)'],
                       sources=['plan_v2b/phrase_exclusion.json', 'build3/suites/heldout_phrases.json',
                                'wordings_v4.json heldout_eval (every class)']),
        partner_rule=dict(item='source effective spec (seed, text, task, offset, tsample_seed_slot kept)',
                          prefix='source BANK filler prefix kept; first letter lowercased after it '
                                 '(build3_suites.joined)',
                          recovery=False, id='b3cp/<source spec id>/<content kind>',
                          seed='attempt 0: source accepted sample_seed; attempt r>0: '
                               'crc32("<partner id>|13|r|0") mod 2^30',
                          refill='none (same item); at most %d attempts per partner' % MAX_ATTEMPTS),
        inputs={str(p): d for p, d in ((EXPORT, EXPORT_SHA), (EFFECTIVE, EFFECTIVE_SHA),
                                         (REGEN_ATTEMPTS, REGEN_ATTEMPTS_SHA), (PILOT2_ATTEMPTS, PILOT2_ATTEMPTS_SHA),
                                         (WORDINGS, WORDINGS_SHA), (HELDOUT, HELDOUT_SHA),
                                         (V2B/'phrase_exclusion.json', ex['v2b_sha256']),
                                         (specs.FORMS, sha(specs.FORMS)), (arrow, arrow_sha))},
        code=dict(module_sha256=sha(Path(__file__)), git_head=git_head()),
    )
    write(out/'manifest.json', manifest)
    return manifest


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_plan(out):
    out = Path(out)
    m = read(out/'manifest.json')
    for name in FILES:
        if sha(out/name) != m['files'][name]:
            raise ValueError(f'Plan file changed {name}')
    partners = list(read_rows(out/'partners.jsonl'))
    pilot = read(out/'pilot.json')['ids']
    if len(partners) != m['counts']['partners'] or len(pilot) != m['counts']['pilot']:
        raise ValueError('Plan counts changed')
    return dict(manifest=m, partners=partners, pilot=pilot, plan_sha256=m['files']['partners.jsonl'])


# ---------------------------------------------------------------- projections

def expected_attempts(p_first, p_retry, cap):
    """Expected attempts and success probability with at most cap attempts."""
    e, alive = 0., 1.
    if cap <= 0:
        return 0., 0.
    for p in [p_first] + [p_retry]*(cap-1):
        e += alive
        alive *= 1-p
    return e, 1-alive


def collision_rates():
    """The collision regen's measured attempts per accepted row and seconds per attempt, per kind."""
    attempts = list(read_rows(pinned(REGEN_ATTEMPTS, REGEN_ATTEMPTS_SHA)))
    gen = read(pinned(REGEN_GENERATION, REGEN_GENERATION_SHA))
    tries = Counter(a['kind'] for a in attempts)
    wins = Counter(a['kind'] for a in attempts if not a['reason'])
    rows_per_hour = gen['accepted']/(gen['elapsed']/3600)
    return dict(seconds_per_attempt=gen['elapsed']/len(attempts), attempts=len(attempts),
                elapsed_s=gen['elapsed'], accepted=gen['accepted'], rows_per_gpu_h=rows_per_hour,
                by_kind={k: dict(attempts=tries[k], accepted=wins[k], attempts_per_accepted=tries[k]/wins[k],
                                 acceptance=wins[k]/tries[k]) for k in sorted(tries)},
                section8_multiplier=gen['projection']['attempt_multiplier'],
                pilot2_seconds_per_attempt=gen['projection']['pilot_wall_s']/200)


def planned_projection(counts, pilot_n, rates):
    """counts: content kind -> partners. Three estimates; the headline is the largest."""
    s = rates['seconds_per_attempt']
    kinds = {}
    for k, n in sorted(counts.items()):
        measured = rates['by_kind'][k]['attempts_per_accepted']
        section8 = rates['section8_multiplier'][k]
        kinds[k] = dict(partners=n, attempts_per_accepted=measured, section8_multiplier=section8,
                        gpu_h_measured=n*measured*s/3600, gpu_h_section8=n*section8*s/3600,
                        gpu_h_flat=n/rates['rows_per_gpu_h'])
    variants = {v: sum(x[f'gpu_h_{v}'] for x in kinds.values()) for v in ('measured', 'section8', 'flat')}
    regen = max(variants.values())
    pilot = pilot_n*rates['pilot2_seconds_per_attempt']/3600
    return dict(by_kind=kinds, regen_gpu_h=variants, regen_gpu_h_headline=regen, headline_rule='max of the three',
                pilot_attempts=pilot_n, pilot_gpu_h=pilot, total_gpu_h=pilot+regen,
                rates=dict(seconds_per_attempt=s, rows_per_gpu_h=rates['rows_per_gpu_h'],
                           pilot2_seconds_per_attempt=rates['pilot2_seconds_per_attempt']),
                formula='measured: n_k x (collision regen attempts/accepted for kind k) x (regen elapsed / regen '
                        'attempts); section8: n_k x fix proposal section 8 multiplier x the same seconds; flat: '
                        'n_k / (3000 accepted / regen GPU-h)')


def project(out):
    out = Path(out)
    p = load_plan(out)
    counts = Counter(x['probe'] for x in p['partners'])
    rates = collision_rates()
    cost = planned_projection(counts, len(p['pilot']), rates)
    cost.update(plan_sha256=p['plan_sha256'], collision_rates=rates,
                inputs={str(REGEN_ATTEMPTS): REGEN_ATTEMPTS_SHA, str(REGEN_GENERATION): REGEN_GENERATION_SHA})
    write(out/'projection_planned.json', cost)
    return cost


def pilot_projection(partners, pilot, attempts, wall_s, rates, *, cap=MAX_ATTEMPTS, budget_h=BUDGET_H):
    """Re-project the full regen from the pilot's measured wall time and acceptance per kind.

    The pilot makes one attempt (attempt 0, source seed) per pilot partner. Per content kind:
      p0 = pilot acceptance; p_r = min(p0, collision regen acceptance) for retries (new seeds);
      non-pilot partner: expected_attempts(p0, p_r, cap); failed pilot partner: expected_attempts(p_r, p_r, cap-1).
    Seconds per attempt = pilot wall (including teacher load) / pilot attempts.
    Full regen = pilot wall + remaining attempts x seconds per attempt. A kind with zero pilot
    acceptance is charged cap attempts per partner (bounded) and listed."""
    s = wall_s/len(attempts)
    tried = Counter(a['kind'] for a in attempts)
    won = Counter(a['kind'] for a in attempts if not a['reason'])
    attempted = {a['id'] for a in attempts}
    accepted_ids = {a['id'] for a in attempts if not a['reason']}
    kinds, zero = {}, []
    remaining_total, expected_ok = 0., 0.
    for k in sorted({p['probe'] for p in partners}):
        group = [p['id'] for p in partners if p['probe'] == k]
        fresh = sum(i not in attempted for i in group)
        failed = sum(i in attempted and i not in accepted_ids for i in group)
        p0 = won[k]/tried[k] if tried[k] else 0.
        pr = min(p0, rates['by_kind'][k]['acceptance'])
        if p0 == 0:
            zero.append(k)
            e_new, ok_new, e_fail, ok_fail = cap, 0., cap-1, 0.
        else:
            e_new, ok_new = expected_attempts(p0, pr, cap)
            e_fail, ok_fail = expected_attempts(pr, pr, cap-1)
        remaining = fresh*e_new + failed*e_fail
        ok = won[k] + fresh*ok_new + failed*ok_fail
        kinds[k] = dict(partners=len(group), pilot_attempts=tried[k], pilot_accepted=won[k], p0=p0, p_retry=pr,
                        fresh=fresh, failed_pilot=failed, expected_attempts=remaining, expected_accepted=ok,
                        gpu_h=remaining*s/3600)
        remaining_total += remaining
        expected_ok += ok
    regen_s = remaining_total*s
    full = (wall_s+regen_s)/3600
    return dict(seconds_per_attempt=s, pilot_wall_s=wall_s, pilot_gpu_h=wall_s/3600,
                pilot_attempts=len(attempts), pilot_accepted=sum(won.values()),
                regen_expected_attempts=remaining_total, regen_gpu_h=regen_s/3600, full_regen_gpu_h=full,
                expected_accepted=expected_ok, by_kind=kinds, zero_yield_kinds=zero, cap=cap,
                budget_h=budget_h, within_budget=full <= budget_h)


def budget_env():
    raw = os.environ.get('B3_REGEN_BUDGET_H', str(BUDGET_H))
    value = float(raw)
    if not value > 0:
        raise ValueError('B3_REGEN_BUDGET_H must be positive')
    return value


def by(rows_, field):
    groups = defaultdict(list)
    for a in rows_:
        groups[str(a[field])].append(a)
    return {k: dict(attempts=len(v), accepted=sum(not a['reason'] for a in v),
                    acceptance=sum(not a['reason'] for a in v)/len(v),
                    outcomes=dict(Counter(a['reason'] or 'ok' for a in v))) for k, v in sorted(groups.items())}


def first_payload(d):
    from analysis.exp02.collision_metrics import payload_indices
    return next(payload_indices(d), None)


def source_prefixes(wanted):
    """(id, sample_seed) -> token ids before the first interjection payload, from the bank's raw dumps."""
    head = re.compile(r'^\{"id":"([^"]+)","attempt":(\d+),"sample_seed":(\d+),"reason":null,')
    found = {}
    for path in SOURCE_RAW:
        if not path.is_file():
            continue
        with gzip.open(path, 'rt') as f:
            for line in f:
                m = head.match(line)
                if not m or (m[1], int(m[3])) not in wanted:
                    continue
                d = json.loads(line)['dump']
                i = first_payload(d)
                if i is not None:
                    found[m[1], int(m[3])] = d['ids'][:i]
    return found


def prefix_report(out, partners_by_id, attempts):
    """Report-only: does the partner's attempt-0 episode share the source's token prefix?
    Never fails pilot-check: an error is recorded instead."""
    try:
        return shared_prefixes(out, partners_by_id, attempts)
    except Exception as err:  # noqa: BLE001 (report-only)
        return dict(error=repr(err))


def shared_prefixes(out, partners_by_id, attempts):
    wanted = {}
    for a in attempts:
        p = partners_by_id[a['id']]['partner']
        if a['attempt'] == 0 and a['sample_seed'] == p['source_sample_seed']:
            wanted[p['source_id'], p['source_sample_seed']] = a['id'], a['sample_seed']
    source = source_prefixes(set(wanted))
    shared, compared = Counter(), Counter()
    targets = {v: k for k, v in wanted.items()}
    for path in sorted((out/'pilot/shards').glob('*/raw.jsonl.gz')):
        with gzip.open(path, 'rt') as f:
            for line in f:
                r = json.loads(line)
                k = targets.get((r['id'], r['sample_seed']))
                if k is None or k not in source or r['dump'].get('early_miss'):
                    continue
                i = first_payload(r['dump'])
                if i is None:
                    continue
                kind = partners_by_id[r['id']]['probe']
                compared[kind] += 1
                shared[kind] += r['dump']['ids'][:i] == source[k]
    return dict(compared=dict(compared), identical=dict(shared),
                rate=sum(shared.values())/sum(compared.values()) if compared else None,
                rule='token ids before the first interjection payload, partner attempt 0 vs the source accepted '
                     'raw dump (same sample seed); report-only')


def pilot_check(out, budget_h=None):
    out = Path(out)
    p = load_plan(out)
    budget_h = budget_env() if budget_h is None else budget_h
    gen = read(out/'pilot/generation.json')
    if gen['plan_sha256'] != p['plan_sha256'] or gen['stage'] != 'pilot':
        raise ValueError('Pilot ran on another plan')
    attempts = list(read_rows(out/'pilot/attempts.jsonl'))
    ids = [a['id'] for a in attempts]
    if sorted(ids) != sorted(p['pilot']) or any(a['attempt'] for a in attempts):
        raise ValueError('Incomplete pilot or a retried pilot partner')
    accepted = [d['spec']['id'] for d in read_rows(out/'pilot/accepted.jsonl')]
    if sorted(accepted) != sorted(a['id'] for a in attempts if not a['reason']):
        raise ValueError('Pilot accepted rows do not match attempts')
    partners_by_id = {x['id']: x for x in p['partners']}
    for a in attempts:
        a['cell'] = f"{partners_by_id[a['id']]['partner']['source_kind']}/{a['kind']}"
    rates = collision_rates()
    cost = pilot_projection(p['partners'], p['pilot'], attempts, gen['wall_s'], rates, budget_h=budget_h)
    batch_s = gen['wall_s'] - gen['load_s']
    cost.update(
        stage='pilot', plan_sha256=p['plan_sha256'],
        attempts_sha256=sha(out/'pilot/attempts.jsonl'), accepted_sha256=sha(out/'pilot/accepted.jsonl'),
        by_cell=by(attempts, 'cell'), by_kind=dict(cost['by_kind']), by_offset=by(attempts, 'offset_s'),
        by_task=by(attempts, 'task'), outcomes=dict(Counter(a['reason'] or 'ok' for a in attempts)),
        exposure=sum(a['exposed'] for a in attempts)/len(attempts),
        markdown_alert=any(a['reason'] == 'markdown_latex' for a in attempts),
        load_s=gen['load_s'],
        info_without_load=dict(seconds_per_attempt=batch_s/len(attempts),
                               full_regen_gpu_h=(gen['wall_s'] + gen['load_s']
                                                 + cost['regen_expected_attempts']*batch_s/len(attempts))/3600,
                               rule='one teacher load for the regen plus the pilot batch rate; not used for the gate'),
        prefix_shared=prefix_report(out, partners_by_id, attempts),
        collision_rates=dict(by_kind={k: rates['by_kind'][k] for k in CONTENT},
                             seconds_per_attempt=rates['seconds_per_attempt']))
    cost['alert_main'] = not cost['within_budget'] or bool(cost['zero_yield_kinds'])
    write(out/'pilot/projection.json', cost)
    return cost


def regen_gate(out, budget_h, plan_sha):
    path = Path(out)/'pilot/projection.json'
    if not path.is_file():
        raise ValueError(f'No pilot projection {path}')
    cost = read(path)
    if cost.get('plan_sha256') != plan_sha:
        raise ValueError('Pilot projection is for another plan')
    if not cost['full_regen_gpu_h'] <= budget_h:
        raise ValueError(f"Projected full regen {cost['full_regen_gpu_h']:.2f} GPU-h exceeds budget {budget_h}")
    return cost


def budget_stops(dest, budget_h):
    """A budget stop blocks a resume unless the budget was raised above the stopped projection."""
    for path in sorted(Path(dest).glob('STOPPED_BUDGET_*.json')):
        if not read(path)['full_regen_gpu_h'] <= budget_h:
            raise ValueError(f'{path.name}: projected {read(path)["full_regen_gpu_h"]:.2f} GPU-h > budget {budget_h}')


def preflight(stage, out):
    out = Path(out)
    p = load_plan(out)
    dest = out/stage
    if (dest/'DONE').exists() or (dest/'generation.json').exists():
        raise ValueError(f'{dest} already complete')
    if stage == 'pilot':
        if dest.exists():
            raise ValueError(f'{dest} exists; the pilot needs a fresh directory')
    elif stage == 'regen':
        budget = budget_env()
        cost = regen_gate(out, budget, p['plan_sha256'])
        budget_stops(dest, budget)
        if not (out/'pilot/DONE').is_file():
            raise ValueError('Pilot not complete')
        print(f"pilot projection: full regen {cost['full_regen_gpu_h']:.3f} GPU-h <= budget {budget}")
        if cost.get('zero_yield_kinds'):
            print(f"zero-yield kinds in the pilot {cost['zero_yield_kinds']}")
    elif stage == 'fix':
        budget = budget_env()
        cost = fix_gate(out, budget, p['plan_sha256'])
        budget_stops(dest, budget)
        print(f"fix projection: {cost['full_regen_gpu_h']:.3f} GPU-h <= budget {budget}")
    else:
        raise ValueError(stage)
    print(f"plan ok: {len(p['partners'])} partners, pilot {len(p['pilot'])}, sha {p['plan_sha256'][:12]}")


# ---------------------------------------------------------------- teacher shards

def check_env():
    from rtstream import p2_clean, p2_filter, teacher as rules
    if not (rules.COLLIDE and rules.V46 and rules.ARM == 'A' and p2_clean.CLEAN5 and p2_clean.RELAYOUT2
            and p2_clean.HALFSENT and p2_clean.HALFSENT_JOINS == 'all' and p2_filter.FINALREPLY
            and p2_clean.STRIP_BOX and p2_clean.STRIP_ALL and os.environ.get('RT_STRIP_BOX_THINK') == '1'
            and os.environ.get('RT_CORRVAL') == '1' and os.environ.get('RT_CORR_DIRECT') == '3'):
        raise ValueError('Missing P2 collision environment')


def sample_seed(p, rnd):
    if 'fix' in p:
        # Collision fix regen (14 Dec): a new seed from attempt 0 on, never the accepted sample's seed. A direct-read
        # retry (round 2) has its own seed family.
        retry = p['fix'].get('retry')
        tag = f'b3fix-retry{retry}' if retry else 'b3fix'
        return zlib.crc32(f"{p['id']}|{tag}|{rnd}".encode()) % (1 << 30)
    if rnd == 0:
        return p['partner']['source_sample_seed']
    return zlib.crc32(f"{p['id']}|13|{rnd}|0".encode()) % (1 << 30)


def strip(spec):
    # P2 adds arrival metadata after scheduling the teacher spec.
    return {k: v for k, v in spec.items() if k not in ('units', 'input_s')}


def run_shard(sd, jobs, t, tok, stok, *, single, cap, accept=None):
    """jobs: [(partner, first attempt)]. Mirrors collision_fix.generate's batch loop.

    accept: optional extra acceptance (cleaned dump -> reason or None) after collision_rows.clean_attempt; the
    collision fix stage passes fix_reason (the content-acceptance detector)."""
    from rtstream import p2_build
    start = time.monotonic()
    pending = deque(jobs)
    counts, accepted, exhausted, n = Counter(), [], [], 0
    with ((sd/'accepted.jsonl').open('x') as f, (sd/'attempts.jsonl').open('x') as log,
          (sd/'exhausted.jsonl').open('x') as lost,
          gzip.open(sd/'raw.jsonl.gz', 'xt', compresslevel=4) as raw_file,
          gzip.open(sd/'cleaned.jsonl.gz', 'xt', compresslevel=4) as clean_file):
        while pending:
            batch_jobs = [pending.popleft() for _ in range(min(SHARD, len(pending)))]
            specs_ = [fix.teacher_spec(p) for p, _ in batch_jobs]
            batch = []
            for s, (p, rnd) in zip(specs_, batch_jobs, strict=True):
                e = p2_build.episode(s, tok, t.I, stok)
                e.sample_seed = sample_seed(p, rnd)
                batch.append(e)
            t.run(batch, dict(temperature=.6, top_p=.95, top_k=20), dict(temperature=.7, top_p=.8, top_k=20))
            for (p, rnd), s, e in zip(batch_jobs, specs_, batch, strict=True):
                raw = p2_build.dump(e, tok)
                d, reason = rows.clean_attempt(raw, tok, t.I, stok)
                if not reason and accept is not None:
                    reason = accept(d, tok)
                k = dict(id=p['id'], attempt=rnd, sample_seed=e.sample_seed, reason=reason)
                fix.emit(raw_file, dict(k, dump=raw))
                fix.emit(clean_file, dict(k, dump=d))
                fix.emit(log, dict(k, kind=s['probe'], source_kind=p.get('partner', {}).get('source_kind'),
                                   offset_s=s['offset_s'], task=s['task'],
                                   exposed=any(r['in_reply'] for r in raw.get('decisions', [])),
                                   early_miss=raw.get('early_miss', False), decisions=raw.get('decisions')))
                counts[reason or 'ok'] += 1
                n += 1
                if not reason:
                    accepted.append(p['id'])
                    fix.emit(f, d)
                elif not single and rnd+1 < cap:
                    pending.append((p, rnd+1))
                elif not single:
                    exhausted.append(p['id'])
                    fix.emit(lost, dict(id=p['id'], attempts=rnd+1, last_reason=reason))
            for file in (raw_file, clean_file, log, f, lost):
                file.flush()
            progress(sd, dict(wall_s=time.monotonic()-start, attempts=n, accepted=len(accepted),
                              remaining=len(pending), counts=counts, host=host_snapshot()))
            print('shard', sd.name, 'attempts', n, 'remaining', len(pending), dict(counts), flush=True)
    done = dict(ids=[p['id'] for p, _ in jobs], attempts=n, accepted=accepted, exhausted=exhausted,
                counts=counts, wall_s=time.monotonic()-start)
    write(sd/'DONE.json', done)
    return done


def progress(sd, record):
    tmp = sd/'progress.json.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(sd/'progress.json')


def spent(dest):
    """Wall time of every earlier teacher load and shard, including incomplete shards."""
    total = 0.
    if (dest/'loads.jsonl').is_file():
        total += sum(r['load_s'] for r in read_rows(dest/'loads.jsonl'))
    for sd in (dest/'shards').glob('*'):
        if (sd/'DONE.json').is_file():
            total += read(sd/'DONE.json')['wall_s']
        elif (sd/'progress.json').is_file():
            total += read(sd/'progress.json')['wall_s']
    return total


def regen_projection(dest, shards, by_id, cost, cap):
    """In-run re-projection: measured regen seconds per attempt and per-kind acceptance so far."""
    tries, wins, done = Counter(), Counter(), set()
    for k, ids in enumerate(shards):
        sd = dest/'shards'/f'{k:03d}'
        if (sd/'DONE.json').is_file():
            done.update(ids)
            for a in read_rows(sd/'attempts.jsonl'):
                tries[a['kind']] += 1
                wins[a['kind']] += not a['reason']
    wall = spent(dest)
    n = sum(tries.values())
    s = wall/n if n else cost['seconds_per_attempt']
    remaining = 0.
    for k in {by_id[i]['probe'] for ids in shards for i in ids}:
        left = sum(1 for ids in shards for i in ids if i not in done and by_id[i]['probe'] == k)
        if tries[k] and wins[k]:
            p = wins[k]/tries[k]
            remaining += left*expected_attempts(p, p, cap)[0]
        elif tries[k]:
            remaining += left*cap
        else:
            b = cost['by_kind'][k]
            remaining += left*expected_attempts(b['p0'], b['p_retry'], cap)[0] if b['p0'] else left*cap
    hours = (cost['pilot_wall_s'] + wall + remaining*s)/3600
    return dict(spent_s=wall, attempts=n, seconds_per_attempt=s, remaining_attempts=remaining,
                full_regen_gpu_h=hours, by_kind={k: dict(attempts=tries[k], accepted=wins[k]) for k in tries})


def pilot_import(out, partners):
    """Pilot successes whose spec is unchanged in the plan; the failed pilot partners retry from attempt 1."""
    planned = {p['id']: spec_hash(fix.teacher_spec(p)) for p in partners}
    attempts = list(read_rows(out/'pilot/attempts.jsonl'))
    ok = {a['id'] for a in attempts if not a['reason']}
    imported = []
    for d in read_rows(out/'pilot/accepted.jsonl'):
        s = strip(d['spec'])
        if s['id'] not in ok or spec_hash(s) != planned.get(s['id']):
            raise ValueError(f"Pilot membership or spec mismatch {s['id']}")
        ok.discard(s['id'])
        imported.append(d)
    if ok:
        raise ValueError('Incomplete pilot successes')
    failed = {a['id'] for a in attempts if a['reason']}
    return imported, failed


def run(out, stage, *, budget_h=None, cap=MAX_ATTEMPTS, shard_size=SHARD):
    out = Path(out)
    check_env()
    p = load_plan(out)
    partners = p['partners']
    by_id = {x['id']: x for x in partners}
    dest = out/stage
    if (dest/'generation.json').exists():
        raise ValueError(f'{dest} already complete')
    imported, cost = [], None
    if stage == 'pilot':
        pilot = set(p['pilot'])
        wanted = [(x, 0) for x in partners if x['id'] in pilot]
        single = True
    elif stage == 'regen':
        budget_h = budget_env() if budget_h is None else budget_h
        cost = regen_gate(out, budget_h, p['plan_sha256'])
        budget_stops(dest, budget_h)
        imported, failed = pilot_import(out, partners)
        done = {d['spec']['id'] for d in imported}
        wanted = [(x, int(x['id'] in failed)) for x in partners if x['id'] not in done]
        single = False
    elif stage == 'fix':
        budget_h = budget_env() if budget_h is None else budget_h
        cost = fix_gate(out, budget_h, p['plan_sha256'])
        budget_stops(dest, budget_h)
        wanted = [(x, 0) for x in partners]
        single = False
    else:
        raise ValueError(stage)
    accept = None
    if stage == 'fix':
        from analysis.exp02.build3_uptake import fix_reason
        accept = fix_reason
    shards = [[x['id'] for x, _ in wanted[i:i+shard_size]] for i in range(0, len(wanted), shard_size)]
    layout = dict(plan_sha256=p['plan_sha256'], stage=stage, cap=cap, shard_size=shard_size, shards=shards)
    dest.mkdir(exist_ok=True)
    if (dest/'shards.json').is_file():
        if read(dest/'shards.json') != layout:
            raise ValueError('Shard layout changed; refuse to resume')
    else:
        write(dest/'shards.json', layout)
    first = {x['id']: rnd for x, rnd in wanted}
    tok = fix.tokenizer()
    from rtstream.stable_tok import StableTokenizer
    stok = StableTokenizer(tok)
    t = None
    (dest/'shards').mkdir(exist_ok=True)
    for k, ids in enumerate(shards):
        sd = dest/'shards'/f'{k:03d}'
        if (sd/'DONE.json').is_file():
            if read(sd/'DONE.json')['ids'] != ids:
                raise ValueError(f'Shard {k} membership changed')
            continue
        if sd.exists():
            n = 0
            while (aside := sd.with_name(f'{sd.name}.incomplete{n}')).exists():
                n += 1
            sd.rename(aside)   # kept for the record; its wall counts in spent()
        if t is None:
            began = time.monotonic()
            t = fix.teacher(tok)
            with (dest/'loads.jsonl').open('a') as f:
                fix.emit(f, dict(load_s=time.monotonic()-began, at=time.time()))
        sd.mkdir()
        run_shard(sd, [(by_id[i], first[i]) for i in ids], t, tok, stok, single=single, cap=cap, accept=accept)
        if stage in ('regen', 'fix'):
            check = regen_projection(dest, shards, by_id, cost, cap)
            with (dest/'budget.jsonl').open('a') as f:
                fix.emit(f, dict(check, shard=k, budget_h=budget_h))
            print(f"after shard {k}: projected full regen {check['full_regen_gpu_h']:.3f} GPU-h", flush=True)
            if check['full_regen_gpu_h'] > budget_h:
                write(dest/f'STOPPED_BUDGET_{k:03d}.json', dict(check, shard=k, budget_h=budget_h))
                raise TimeoutError(f"Projected full regen {check['full_regen_gpu_h']:.2f} GPU-h exceeds {budget_h}")
    return merge(dest, stage, shards, imported, partners, p['plan_sha256'], cost)


def merge(dest, stage, shards, imported, partners, plan_sha, cost):
    accepted, counts, exhausted, attempts_n = set(), Counter(), [], 0
    with ((dest/'attempts.jsonl').open('x') as log, (dest/'accepted.jsonl').open('x') as f,
          (dest/'exhausted.jsonl').open('x') as lost):
        for d in imported:
            fix.emit(f, d)
            accepted.add(d['spec']['id'])
        for k in range(len(shards)):
            sd = dest/'shards'/f'{k:03d}'
            done = read(sd/'DONE.json')
            for name, file in (('attempts.jsonl', log), ('accepted.jsonl', f), ('exhausted.jsonl', lost)):
                with (sd/name).open() as part:
                    for line in part:
                        file.write(line)
            accepted.update(done['accepted'])
            exhausted += done['exhausted']
            counts.update(done['counts'])
            attempts_n += done['attempts']
    wanted = {i for ids in shards for i in ids} | {d['spec']['id'] for d in imported}
    if stage in ('regen', 'fix'):
        if accepted | set(exhausted) != wanted or accepted & set(exhausted):
            raise RuntimeError('Unaccounted partners')
        lines(dest/'effective.jsonl', (p for p in partners if p['id'] in accepted))
    loads = [r['load_s'] for r in read_rows(dest/'loads.jsonl')] if (dest/'loads.jsonl').is_file() else []
    wall = spent(dest)
    result = dict(stage=stage, plan_sha256=plan_sha, partners=len(wanted), accepted=len(accepted),
                  exhausted=len(exhausted), imported=len(imported), attempts=attempts_n, counts=counts,
                  wall_s=wall, load_s=sum(loads), shards=len(shards),
                  accepted_by_kind=dict(Counter(p['probe'] for p in partners if p['id'] in accepted)),
                  pilot_projection=cost)
    write(dest/'generation.json', result)
    return result


# ---------------------------------------------------------------- collision fix

FIX_PREFIX_SEED = 'b3fix'
PENDING_FILE = 'pending_text.jsonl'
# Round 2 : two bank addition forms are retired; their rows get item-specific texts like the off-context
# partner additions (build3_additions). The other bank addition forms stay.
RETIRED_ADDITION_FORMS = ('include one more detail', 'add a title')
# Accept-side blind check: share of detector-accepted rows that a blind reader rejects, per kind
# (additions ~20%, partner new_questions ~7%; bank new_questions assumed equal to partner; corrections none).
ACCEPT_CHECK_REJECT = dict(addition=.20, new_question=.07, correction=0.)


def retired_addition(text):
    from analysis.exp02.mix_export_eval import normalize
    t = normalize(text)
    return any(normalize(f) in t for f in RETIRED_ADDITION_FORMS)


def fix_gate(out, budget_h, plan_sha):
    """The fix stage runs only on its own plan's projection, within the budget (no pilot: same teacher, same rule)."""
    path = Path(out)/'projection_fix.json'
    if not path.is_file():
        raise ValueError(f'No fix projection {path}')
    cost = read(path)
    if cost.get('plan_sha256') != plan_sha:
        raise ValueError('Fix projection is for another plan')
    if not cost['full_regen_gpu_h'] <= budget_h:
        raise ValueError(f"Projected fix regen {cost['full_regen_gpu_h']:.2f} GPU-h exceeds budget {budget_h}")
    return cost


def fix_spec(spec, origin, verdict, *, pending_text=False):
    """The regen spec of one content row: the same item, seed (arrival schedule), offset and interjection as the row
    the mix holds, plus the prompt-only uptake cue (rtstream.teacher.UPTAKE_CUE) and a new sample-seed rule
    (sample_seed: crc32('<id>|b3fix|<attempt>')). pending_text: the interjection is replaced by an item-specific
    text first (build3_additions); the row is not runnable before that."""
    s = dict(strip(spec), uptake_cue=True)
    s['fix'] = dict(origin=origin, row_id=spec['id'], verdict=verdict['verdict'], reasons=verdict['reasons'],
                    text=s['events'][0]['text'], pending_text=pending_text)
    return s


def fix_rows(detect_dir, plan=None):
    """(runnable fix specs, pending-text specs, report) from a build3_uptake detect directory.

    Runnable: every detector reject except the pending-text rows. Pending text: every partner addition whose
    interjection fails context_fit on its own item, and (round 2) every bank addition with a retired form
    (RETIRED_ADDITION_FORMS), rejected or not: they get item-specific texts. Other bank additions keep their
    context-free texts unless rejected."""
    from analysis.exp02.build3_uptake import context_fit
    plan = Path(plan) if plan else TIMING/'build3/regen/plan'
    verdicts = list(read_rows(Path(detect_dir)/'verdicts.jsonl'))
    partners = {p['id']: p for p in load_plan(plan)['partners']}
    bank_ids = {v['id'] for v in verdicts if v['part'] == 'bank' and (
        v['verdict'] == 'reject' or (v['kind'] == 'addition' and retired_addition(v['view']['interjection'])))}
    bank = {}
    if bank_ids:
        for d in read_rows(FIX/'regen/accepted.jsonl'):
            if d['spec']['id'] in bank_ids:
                bank[d['spec']['id']] = d['spec']
    runnable, pending, report = [], [], defaultdict(Counter)
    fit = Counter()
    for v in verdicts:
        cell = report[f"{v['part']}/{v['kind']}"]
        cell['rows'] += 1
        off = False
        if v['part'] == 'partner' and v['kind'] == 'addition':
            p = partners[v['id']]
            ok, cls, _ = context_fit(p['partner']['surface'], v['view'])
            fit[cls] += 1
            off = not ok
        elif v['part'] == 'bank' and v['kind'] == 'addition' and retired_addition(v['view']['interjection']):
            off = True
            cell['retired_form'] += 1
        if off:
            spec = partners[v['id']] if v['part'] == 'partner' else bank[v['id']]
            pending.append(fix_spec(spec, v['part'], v, pending_text=True))
            cell['pending_text'] += 1
            cell['pending_text_rejected'] += v['verdict'] == 'reject'
        elif v['verdict'] == 'reject':
            spec = partners[v['id']] if v['part'] == 'partner' else bank[v['id']]
            runnable.append(fix_spec(spec, v['part'], v))
            cell['regen_reject'] += 1
    return runnable, pending, dict(by_cell={k: dict(c) for k, c in sorted(report.items())},
                                   partner_addition_context_fit=dict(fit))


def fix_rates(detect_dir):
    """Measured rates for the projection: teacher acceptance per kind (step-4 regen attempts, clean_attempt) and the
    detector pass rate per part x kind (and x task) on the rows the mix holds."""
    gen_dir = TIMING/'build3/regen/plan/regen'
    attempts = list(read_rows(gen_dir/'attempts.jsonl'))
    gen = read(gen_dir/'generation.json')
    tries = Counter(a['kind'] for a in attempts)
    wins = Counter(a['kind'] for a in attempts if not a['reason'])
    verdicts = list(read_rows(Path(detect_dir)/'verdicts.jsonl'))
    det = defaultdict(Counter)
    for v in verdicts:
        det[v['part'], v['kind']][v['verdict']] += 1
    return dict(seconds_per_attempt=gen['wall_s']/gen['attempts'], load_s=gen['load_s'],
                structural={k: wins[k]/tries[k] for k in tries},
                detector={f'{a}/{b}': c['accept']/(c['accept']+c['reject']) for (a, b), c in det.items()},
                source=dict(attempts=str(gen_dir/'attempts.jsonl'), attempts_sha256=sha(gen_dir/'attempts.jsonl'),
                            generation_sha256=sha(gen_dir/'generation.json')))


def fix_projection(runnable, pending, rates, task_of=None, cap=MAX_ATTEMPTS):
    """Expected attempts and GPU-h. p = structural acceptance (kind) x detector pass rate (part x kind; for the
    pending-text partner additions, the bank addition rate: context-free texts). Two variants: 'measured' as above,
    'pessimistic' with the detector pass rate squared (the rejected rows may be the harder items); headline = max."""
    s = rates['seconds_per_attempt']
    groups = Counter()
    for x in runnable:
        groups[x['fix']['origin'], x['probe'], 'texted' if x['fix'].get('texted') else 'reject'] += 1
    for x in pending:
        groups[x.get('fix', {}).get('origin', 'partner'), x['probe'], 'pending_text'] += 1
    by, totals = {}, Counter()
    for (origin, kind, why), n in sorted(groups.items()):
        ps = rates['structural'][kind]
        pd = rates['detector']['bank/addition' if why in ('pending_text', 'texted') else f'{origin}/{kind}']
        # one retry round after the direct read : retry share = detector reject share + detector accept
        # share x accept-check reject share of the stratum
        retry_share = (1 - pd) + pd * ACCEPT_CHECK_REJECT[kind]
        row = dict(rows=n, p_struct=ps, p_detector=pd, retry_share=retry_share)
        for name, p in (('measured', ps*pd), ('pessimistic', ps*pd*pd)):
            e, ok = expected_attempts(p, p, cap)
            r_rows = n*ok*retry_share
            row[name] = dict(p=p, attempts=n*e, expected_accepted=n*ok, gpu_h=n*e*s/3600,
                             retry_rows=r_rows, retry_attempts=r_rows*e, retry_gpu_h=r_rows*e*s/3600)
            totals[name] += n*e
            totals[name + '_ok'] += n*ok
            totals[name + '_retry'] += r_rows*e
        by[f'{origin}/{kind}/{why}'] = row
    variants = {v: (totals[v]*s + rates['load_s'])/3600 for v in ('measured', 'pessimistic')}
    retry = {v: (totals[v + '_retry']*s + rates['load_s'])/3600 for v in ('measured', 'pessimistic')}
    return dict(by_group=by, attempts={v: totals[v] for v in variants},
                expected_accepted={v: totals[v + '_ok'] for v in variants}, gpu_h=variants,
                full_regen_gpu_h=max(variants.values()), headline_rule='max of measured and pessimistic',
                retry_round_gpu_h=retry, with_retry_gpu_h=max(variants[v] + retry[v] for v in variants),
                accept_check_reject=ACCEPT_CHECK_REJECT,
                runnable_rows=len(runnable), pending_text_rows=len(pending),
                runnable_gpu_h={v: (sum(r[v]['attempts'] for k, r in by.items() if not k.endswith('/pending_text'))*s
                                    + rates['load_s'])/3600 for v in variants},
                cap=cap, seconds_per_attempt=s, load_s=rates['load_s'],
                formula='rows x E[attempts | p, cap 8] x 3.46 s + one teacher load; p = clean_attempt acceptance '
                        '(step-4 regen, per kind) x detector pass rate')


def fix_plan(out, detect_dir, plan=None):
    """CPU, plan only. OUT/partners.jsonl (runnable fix specs), links.jsonl, pilot.json (empty), pending_text.jsonl,
    manifest.json, projection_fix.json."""
    runnable, pending, report = fix_rows(detect_dir, plan)
    return write_fix_plan(out, runnable, pending, report, detect_dir)


def write_fix_plan(out, runnable, pending, report, detect_dir, extra=None):
    out = Path(out)
    rates = fix_rates(detect_dir)
    out.mkdir(parents=True)
    lines(out/'partners.jsonl', runnable)
    lines(out/'links.jsonl', [dict(row_id=x['fix']['row_id'], origin=x['fix']['origin'], kind=x['probe'],
                                   reasons=x['fix']['reasons']) for x in runnable])
    write(out/'pilot.json', dict(ids=[], rule='none: the fix regen reuses the step-4 teacher, environment and rates'))
    lines(out/PENDING_FILE, pending)
    manifest = dict(version=1, created_by='analysis.exp02.build3_regen fix-plan',
                    files={name: sha(out/name) for name in FILES},
                    pending_text_sha256=sha(out/PENDING_FILE),
                    counts=dict(partners=len(runnable), pilot=0, pending_text=len(pending), **report),
                    rule=dict(rows='detector rejects (bank and partner), except partner additions that fail '
                                   'context_fit on their own item and bank additions with a retired form '
                                   f'{RETIRED_ADDITION_FORMS}, which wait for an item-specific text (pending_text)',
                              spec='same item, seed (arrival schedule), offset and interjection; uptake_cue=True '
                                   '(prompt-only, rtstream.teacher.UPTAKE_CUE); fix dict with the row id and reasons',
                              seed="attempt r: crc32('<id>|b3fix|r') mod 2^30 (never the accepted row's seed)",
                              acceptance='collision_rows.clean_attempt and build3_uptake.fix_reason',
                              cap=MAX_ATTEMPTS),
                    detect=dict(dir=str(detect_dir), verdicts_sha256=sha(Path(detect_dir)/'verdicts.jsonl')),
                    code=dict(module_sha256=sha(Path(__file__)), git_head=git_head()), **(extra or {}))
    write(out/'manifest.json', manifest)
    cost = fix_projection(runnable, pending, rates)
    # regen_projection (the in-run budget check) reads pilot_wall_s and per-kind p0 / p_retry
    kinds = Counter(x['probe'] for x in runnable)
    p_kind = {k: sum(r['measured']['p']*r['rows'] for g, r in cost['by_group'].items()
                     if g.split('/')[1] == k and not g.endswith('/pending_text'))/n for k, n in kinds.items()}
    cost.update(plan_sha256=manifest['files']['partners.jsonl'], rates=rates, pilot_wall_s=0.,
                by_kind={k: dict(p0=p, p_retry=p) for k, p in p_kind.items()})
    write(out/'projection_fix.json', cost)
    return dict(manifest, projection=cost)


# ---------------------------------------------------------------- supervisor

HOST_LOG = 'host.jsonl'
HOST_EVERY_S = 60
MEM_MIN_GB = float(os.environ.get('B3_MEM_MIN_GB', '64'))   # stop our own job below this
MEM_POLL_S = 2          # Poll MemAvailable at this interval.
SLOW_POLL_S = 15        # GPU / stall checks keep their old cadence
MEM_LOW_RC = 75                                            # EX_TEMPFAIL: rerun when the host recovers


def mem_avail_gb():
    """MemAvailable from /proc/meminfo in GiB (None if unreadable)."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return None


def host_snapshot(me=None):
    """Load average, CPU count and the top foreign CPU consumer (another user's process), for
    diagnosing stalls from the run directory alone. Read-only: nothing is signalled or reniced."""
    me = me or os.environ.get('USER') or str(os.getuid())
    load1, load5, load15 = os.getloadavg()
    ncpu = os.cpu_count() or 1
    top = None
    try:
        out = subprocess.run(['ps', '-eo', 'user:32,pid,pcpu,rss,comm', '--sort=-pcpu', '--no-headers'],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            parts = line.split(None, 4)
            if len(parts) == 5 and parts[0] != me:
                top = dict(user=parts[0], pid=int(parts[1]), pcpu=float(parts[2]),
                           rss_gb=round(int(parts[3])/1048576, 1), comm=parts[4].strip())
                break
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    mem = mem_avail_gb()
    return dict(at=time.time(), load1=load1, load5=load5, load15=load15, ncpu=ncpu,
                saturated=load1 >= ncpu, mem_avail_gb=None if mem is None else round(mem, 1), top_foreign=top)


def log_host(dest, event):
    rec = dict(host_snapshot(), event=event)
    with (Path(dest)/HOST_LOG).open('a') as f:
        fix.emit(f, rec)
    return rec


def last_progress(dest):
    """Newest mtime under dest; the host log is not progress."""
    dest = Path(dest)
    return max(p.stat().st_mtime for p in [dest, *dest.rglob('*')] if p.name != HOST_LOG)


def stall_message(rec):
    top = rec.get('top_foreign') or {}
    state = 'SATURATED' if rec['saturated'] else 'not saturated'
    return (f"No progress for 20 minutes (host {state}: load1 {rec['load1']:.0f} on {rec['ncpu']} CPUs; "
            f"top foreign CPU {top.get('user', '?')}/{top.get('comm', '?')} {top.get('pcpu', '?')}%)")


def mem_low_message(rec):
    return (f"Host MemAvailable {rec.get('mem_avail_gb')} GiB < {MEM_MIN_GB:g} GiB: our job stopped "
            f"(exit {MEM_LOW_RC}); rerun when the host recovers (load1 {rec['load1']:.0f})")


# Round 3b: after any stop or child exit the guard stops the child's whole process group and then checks
# the assigned device for orphaned engine processes belonging to the job.
GROUP_TERM_WAIT_S = 20      # SIGTERM -> SIGKILL for the group; with the sweep below this fits timeout --kill-after=60s
SWEEP_TERM_WAIT_S = 10
SCRATCH_ENV = 'B3_GUARD_SCRATCH'    # the job's scratch (default: the guard's own TMPDIR unless it is a shared temp)
SHARED_TMP = {'', '/tmp', '/var/tmp', '/dev/shm'}


def log_event(dest, event, **fields):
    """A light host.jsonl record (no ps snapshot) for the cleanup steps."""
    with (Path(dest)/HOST_LOG).open('a') as f:
        fix.emit(f, dict(at=time.time(), event=event, **fields))


def proc_info(pid):
    """dict(ppid, pgrp, state, start, uid) of a live process, None when gone (or unreadable)."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        fields = stat.rsplit(')', 1)[1].split()
        uid = None
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('Uid:'):
                uid = int(line.split()[1])
                break
    except (OSError, ValueError, IndexError):
        return None
    return dict(state=fields[0], ppid=int(fields[1]), pgrp=int(fields[2]), start=int(fields[19]), uid=uid)


def proc_cmd(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()[:300]
    except OSError:
        return None


def proc_tmpdir(pid):
    """TMPDIR from /proc/PID/environ (None if unset or unreadable)."""
    try:
        for kv in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0'):
            if kv.startswith(b'TMPDIR='):
                return kv[7:].decode(errors='replace')
    except OSError:
        pass
    return None


def ancestors(pid):
    out = []
    while pid > 1:
        info = proc_info(pid)
        if not info:
            break
        pid = info['ppid']
        out.append(pid)
    return out


def alive(pid, ident=None):
    """Live (not a zombie) and, given ident=(uid, start), still the same process."""
    info = proc_info(pid)
    if not info or info['state'] in 'ZX':
        return False
    return ident is None or (info['uid'], info['start']) == ident


def group_members(pgid):
    """Our live processes in process group PGID (scan of /proc; zombies excluded)."""
    me = os.getuid()
    out = []
    for d in Path('/proc').iterdir():
        if d.name.isdigit():
            info = proc_info(int(d.name))
            if info and info['pgrp'] == pgid and info['uid'] == me and info['state'] not in 'ZX':
                out.append(int(d.name))
    return sorted(out)


def stop_group(dest, pgid, why):
    """SIGTERM the child's whole group, wait GROUP_TERM_WAIT_S, then SIGKILL; logged in host.jsonl."""
    members = group_members(pgid)
    if not members:
        return dict(term=[], kill=[])
    rec = dict(term=members, kill=[])
    cmds = {m: proc_cmd(m) for m in members}
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    end = time.time() + GROUP_TERM_WAIT_S
    while group_members(pgid) and time.time() < end:
        time.sleep(.2)
    left = group_members(pgid)
    if left:
        rec['kill'] = left
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        end = time.time() + 5
        while group_members(pgid) and time.time() < end:
            time.sleep(.1)
    log_event(dest, 'group_stopped', pgid=pgid, why=why, left=group_members(pgid), cmds=cmds, **rec)
    return rec


def compute_pids(gpu):
    out = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    return [int(x) for x in out.split()]


def job_scratch():
    s = os.environ.get(SCRATCH_ENV) or os.environ.get('TMPDIR', '')
    s = s.rstrip('/')
    return None if s in SHARED_TMP else s


def ours_on_card(gpu, root, scratch):
    """Processes of ours left on the assigned card: our uid and (process group = the child's, the child in the
    parent chain, or TMPDIR = the job's scratch or below it). Other users' processes are only reported."""
    me, protect = os.getuid(), {os.getpid(), *ancestors(os.getpid())}
    ours, other = [], []
    for pid in compute_pids(gpu):
        info = proc_info(pid)
        if not info:
            continue
        if info['uid'] != me:
            other.append(pid)
            continue
        if pid in protect:
            continue
        tmp = proc_tmpdir(pid)
        how = ('pgid' if info['pgrp'] == root else
               'parent_chain' if root in ancestors(pid) else
               'tmpdir' if scratch and tmp and (tmp.rstrip('/') == scratch or tmp.startswith(scratch + '/')) else
               None)
        if how:
            ours.append(dict(pid=pid, how=how, ident=(info['uid'], info['start']), cmd=proc_cmd(pid), tmpdir=tmp))
        else:
            other.append(pid)
    return ours, other


def sweep_card(dest, gpu, root, scratch):
    """After the group stop: kill by explicit PID any process of ours still on the card (SIGTERM, then SIGKILL),
    log each in host.jsonl, then verify the card holds none."""
    try:
        ours, other = ours_on_card(gpu, root, scratch)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        log_event(dest, 'card_sweep_failed', gpu=str(gpu), error=repr(e))
        return None
    for p in ours:
        if alive(p['pid'], p['ident']):
            os.kill(p['pid'], signal.SIGTERM)
    end = time.time() + SWEEP_TERM_WAIT_S
    while any(alive(p['pid'], p['ident']) for p in ours) and time.time() < end:
        time.sleep(.2)
    for p in ours:
        sig = 'SIGTERM'
        if alive(p['pid'], p['ident']):
            os.kill(p['pid'], signal.SIGKILL)
            sig = 'SIGKILL'
        log_event(dest, 'leftover_killed', gpu=str(gpu), pid=p['pid'], how=p['how'], signal=sig, cmd=p['cmd'],
                  tmpdir=p['tmpdir'])
    end = time.time() + 10
    left = [p['pid'] for p in ours if alive(p['pid'], p['ident'])]
    while left and time.time() < end:
        time.sleep(.2)
        left = [p['pid'] for p in ours if alive(p['pid'], p['ident'])]
    try:
        again, _ = ours_on_card(gpu, root, scratch)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        again = [dict(pid=None, error=repr(e))]
    rec = dict(gpu=str(gpu), killed=[p['pid'] for p in ours], still_ours=[p['pid'] for p in again] + left,
               other_on_card=other, scratch=scratch)
    log_event(dest, 'card_clean' if not rec['still_ours'] else 'card_leftover', **rec)
    return rec


TRAIN_DISK_MIN_GIB = 25   # a running training stops only at the hard floor; launchers start at >= 30 GiB
TRAIN_STALL_S = 1200      # B3 steps take ~25 s, guard evaluations ~1 min, a checkpoint save a few minutes


def train_check(gpu, out, child, *, disk_min_gib=TRAIN_DISK_MIN_GIB):
    """collision_guard.check with the hard disk floor in place of the 30 GiB start rule."""
    from analysis.exp02.collision_guard import descendant

    free = subprocess.check_output(['df', '-BG', '--output=avail', str(out)], text=True)
    if int(free.splitlines()[-1].strip().rstrip('G')) < disk_min_gib:
        raise RuntimeError(f'Less than {disk_min_gib} GiB free')
    pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True)
    if any(not descendant(int(pid), child) for pid in pids.split()):
        raise RuntimeError('Foreign compute on assigned card')


def guard(gpu, dest, cmd, *, gpu_check=True, stall_s=1200, progress=None, check=None):
    """collision_guard.supervise for a resumable directory: a fresh job log per run, recursive progress.

    MemAvailable is read every MEM_POLL_S (2 s); below MEM_MIN_GB the job's process group is stopped and the guard
    exits MEM_LOW_RC so the stage can retry when memory is available.
    gpu_check=False / stall_s=None: the CPU form (memguard), for stages with no GPU and no steady file output.
    Round 3b: the child runs in its own process group (session); after any stop (foreign compute, memory, disk, stall,
    timeout signal) or child exit the whole group is stopped (stop_group), and with a GPU the card is checked by PID
    (sweep_card): any process of ours left there is killed by explicit PID and logged in host.jsonl.
    progress: one file whose mtime is the progress signal (a training log), counted from the guard's start
    while it does not exist yet; default: the newest mtime under dest. check: replaces collision_guard.check."""
    if gpu_check and check is None:
        from analysis.exp02.collision_guard import check
    started = time.time()

    def progressed():
        if progress is None:
            return last_progress(dest)
        try:
            return max(started, Path(progress).stat().st_mtime)
        except FileNotFoundError:
            return started

    def interrupted(*_):
        raise SystemExit(124)
    old_handler = signal.signal(signal.SIGTERM, interrupted)
    scratch = job_scratch()
    dest = Path(dest)
    n = 0
    while (dest/f'job_{n}.log').exists():
        n += 1
    with (dest/f'job_{n}.log').open('x') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        last_host = log_host(dest, 'start')
        try:
            last_slow = 0.0
            while proc.poll() is None:
                mem = mem_avail_gb()
                if mem is not None and mem < MEM_MIN_GB:
                    rec = log_host(dest, 'mem_low')
                    print(mem_low_message(rec), file=sys.stderr, flush=True)
                    raise SystemExit(MEM_LOW_RC)
                if time.time()-last_slow >= SLOW_POLL_S:
                    last_slow = time.time()
                    if gpu_check:
                        check(gpu, dest, proc.pid)
                    if stall_s is not None and time.time()-progressed() > stall_s:
                        rec = log_host(dest, 'stall')
                        raise TimeoutError(stall_message(rec))
                if time.time()-last_host['at'] >= HOST_EVERY_S:
                    last_host = log_host(dest, 'tick')
                try:
                    proc.wait(timeout=MEM_POLL_S)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                raise SystemExit(proc.returncode)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)     # finish the cleanup; timeout -k is the backstop
            try:
                why = 'child_exit' if proc.poll() is not None else 'stop'
                stop_group(dest, proc.pid, why)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                if gpu is not None:
                    sweep_card(dest, gpu, proc.pid, scratch)
            finally:
                signal.signal(signal.SIGTERM, old_handler)


def harvest(shard, out):
    """(full retries stopped at the inner timeout): keep the rows an incomplete fix shard already accepted.
    Every accepted dump is re-checked on CPU with the current build3_uptake.fix_reason (content detector + gold, with
    fix.gold_ref) and must be the row's only accept in the shard. Writes OUT/accepted.jsonl (cleaned dumps, usable as
    a --fix file) and OUT/harvest.json. SHARD is left unchanged."""
    from analysis.exp02.build3_uptake import fix_reason
    shard, out = Path(shard), Path(out)
    if (shard/'DONE.json').is_file() or (shard.parent.parent/'DONE').is_file():
        raise ValueError(f'{shard} belongs to a finished run: use its accepted.jsonl')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is not empty')
    tok = fix.tokenizer()
    rows = list(read_rows(shard/'accepted.jsonl'))
    ids = Counter(d['spec']['id'] for d in rows)
    if any(n > 1 for n in ids.values()):
        raise ValueError(f'{shard}: a row accepted twice')
    kept, bad = [], []
    for d in rows:
        why = fix_reason(d, tok)
        (bad if why else kept).append(d if not why else dict(id=d['spec']['id'], reason=why))
    out.mkdir(parents=True, exist_ok=True)
    with (out/'accepted.jsonl').open('x') as f:
        for d in kept:
            f.write(json.dumps(d) + '\n')
    res = dict(shard=str(shard), accepted_in_shard=len(rows), kept=len(kept), recheck_rejects=bad,
               shard_accepted_sha256=sha(shard/'accepted.jsonl'), accepted_sha256=sha(out/'accepted.jsonl'),
               rule='incomplete-shard accepts, re-checked with build3_uptake.fix_reason')
    (out/'harvest.json').write_text(json.dumps(res, indent=1))
    return res


def recover(dest, out):
    """Round 4 : re-judge the exhausted rows of a finished fix run under the current content detector,
    on CPU, from the attempts already generated. An attempt is eligible only if the teacher-side checks passed (its
    recorded reason is a detector reject, 'uptake_...'); the row's earliest eligible attempt that the current
    fix_reason accepts is recovered. Writes OUT/accepted.jsonl (cleaned dumps, a `fixes` file for build3_uptake /
    build3_read), OUT/effective.jsonl, OUT/still_exhausted.jsonl, OUT/recover.json. DEST is left unchanged."""
    import gzip
    from analysis.exp02.build3_uptake import fix_reason
    dest, out = Path(dest), Path(out)
    if not (dest/'DONE').is_file() or read(dest/'generation.json')['stage'] != 'fix':
        raise ValueError(f'{dest} is not a finished fix run')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    partners = {p['id']: p for p in read_rows(dest.parent/'partners.jsonl')}
    exhausted = [r['id'] for r in read_rows(dest/'exhausted.jsonl')]
    want = set(exhausted)
    tok = fix.tokenizer()
    found, seen = {}, Counter()
    for sd in sorted((dest/'shards').glob('[0-9][0-9][0-9]')):
        with gzip.open(sd/'cleaned.jsonl.gz', 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r['id'] not in want:
                    continue
                seen[r['id']] += 1
                if not (r['reason'] or '').startswith('uptake_') or not r.get('dump'):
                    continue
                if fix_reason(r['dump'], tok) is None:
                    prev = found.get(r['id'])
                    if prev is None or int(r['attempt']) < int(prev['attempt']):
                        found[r['id']] = r
    rec = [i for i in exhausted if i in found]
    with (out/'accepted.jsonl').open('x') as f:
        for i in rec:
            fix.emit(f, found[i]['dump'])
    lines(out/'effective.jsonl', (partners[i] for i in rec))
    lines(out/'still_exhausted.jsonl', ({'id': i, 'attempts': seen[i]} for i in exhausted if i not in found))
    def stratum(i):
        p = partners[i]
        return f"{p['fix']['origin']}/{p['probe']}"
    result = dict(source=str(dest), source_generation_sha256=sha(dest/'generation.json'),
                  source_exhausted_sha256=sha(dest/'exhausted.jsonl'), exhausted=len(exhausted), recovered=len(rec),
                  still_exhausted=len(exhausted) - len(rec),
                  recovered_by_stratum=dict(Counter(stratum(i) for i in rec)),
                  recovered_from_reason=dict(Counter(found[i]['reason'] for i in rec)),
                  recovered_attempt=dict(Counter(int(found[i]['attempt']) for i in rec)),
                  rule='build3_uptake round 4 (echo_only dropped; addition take-up on the whole reply)',
                  note='recovered rows go through the direct read like every other content row')
    write(out/'recover.json', result)
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'guard':
        if len(sys.argv) < 5:
            raise SystemExit('guard GPU DEST CMD...')
        guard(sys.argv[2], sys.argv[3], sys.argv[4:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'trainguard':
        # trainguard GPU|- DEST PROGRESS|- CMD...: GPU '-' skips the card check (stub); PROGRESS '-' no stall check
        if len(sys.argv) < 6:
            raise SystemExit('trainguard GPU|- DEST PROGRESS|- CMD...')
        gpu, dest, progress = sys.argv[2:5]
        Path(dest).mkdir(parents=True, exist_ok=True)
        guard(None if gpu == '-' else gpu, dest, sys.argv[5:], gpu_check=gpu != '-',
              stall_s=None if progress == '-' else TRAIN_STALL_S, progress=None if progress == '-' else progress,
              check=train_check)
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'memguard':
        if len(sys.argv) < 4:
            raise SystemExit('memguard DEST CMD...')
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        guard(None, sys.argv[2], sys.argv[3:], gpu_check=False, stall_s=None)
        return
    if len(sys.argv) > 1 and sys.argv[1].startswith('repair-'):
        repair_main()
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['plan', 'project', 'preflight', 'run', 'pilot-check', 'fix-plan', 'recover', 'harvest'])
    parser.add_argument('args', nargs='+')
    a = parser.parse_args()
    if a.action == 'harvest':
        print(json.dumps(harvest(*a.args), indent=1, default=str))
        return
    if a.action == 'recover':
        if len(a.args) != 2:
            parser.error('recover DEST OUT')
        print(json.dumps(recover(*a.args), indent=1, default=str))
        return
    if a.action == 'fix-plan':
        if len(a.args) != 2:
            parser.error('fix-plan OUT DETECT_DIR')
        r = fix_plan(*a.args)
        print(json.dumps(dict(counts=r['counts'], gpu_h=r['projection']['gpu_h'],
                              runnable_gpu_h=r['projection']['runnable_gpu_h']), indent=1, default=str))
        return
    if a.action in ('plan', 'project', 'pilot-check'):
        if len(a.args) != 1:
            parser.error(f'{a.action} OUT')
        result = dict(plan=plan, project=project, **{'pilot-check': pilot_check})[a.action](a.args[0])
        summary = {k: result[k] for k in ('counts', 'total_gpu_h', 'full_regen_gpu_h', 'within_budget',
                                          'regen_gpu_h_headline') if k in result}
        print(json.dumps(summary, indent=1, default=str), flush=True)
        if a.action == 'pilot-check' and result['alert_main']:
            print('pilot projection over budget or a zero-yield kind', file=sys.stderr)
    else:
        if len(a.args) != 2 or a.args[0] not in ('pilot', 'regen', 'fix'):
            parser.error(f'{a.action} STAGE OUT')
        if a.action == 'preflight':
            preflight(*a.args)
        else:
            print(json.dumps(run(a.args[1], a.args[0]), default=str), flush=True)


def repair_main(argv=None):
    """build3_regen repair-plan | repair-prompts | repair-generate | repair-rows | repair-show (b3rep; see
    analysis.exp02.build3_repair). A parser of its own: the other actions' command lines are unchanged."""
    from analysis.exp02 import build3_repair as rp
    parser = argparse.ArgumentParser(prog='build3_regen', description=rp.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=rp.ACTIONS)
    parser.add_argument('args', nargs='+')
    parser.add_argument('--reads', nargs='+', default=[])
    parser.add_argument('--extra-reads', nargs='+', default=[])
    parser.add_argument('--gold', nargs='?', const=True, default=False,
                        help='flag gold failures; with a path: build3_gold score verdicts.jsonl (adjudicated reference)')
    parser.add_argument('--fix', nargs='+', default=[])
    parser.add_argument('--fix-drop', nargs='+', default=[])
    parser.add_argument('--plan', default=None)
    parser.add_argument('--detect', default=None)
    parser.add_argument('--stub', action='store_true')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--ids', default=None)
    parser.add_argument('--allow-stub', action='store_true')
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--seed', default='0')
    a = parser.parse_args(argv)
    print(json.dumps(rp.cli(a, parser), indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
