"""Build 3 step 5: the build-3 training mix (CPU), plus the direction-2 resume stages.

Usage: source scripts/build3_build_env.sh (the bank's rtstream environment; checked), then, always with
CUDA_VISIBLE_DEVICES= except resume-generate, which scripts/build3_resume.sh runs:
  python -m analysis.exp02.build3_build build OUT --stage pilot|regen [--plan PLAN] [--resume DIR] [--k 2]
                                             [--strict-forms] [--confirm-fit] [--a19-report-only (dev only)]
                                             [--drop-plan F] [--fix FILE... --fix-drop FILE...]
                                             [--eval-confirm-pool F] [--eval-additions F]
  python -m analysis.exp02.build3_build check OUT
  python -m analysis.exp02.build3_build length-match OUT --stage pilot|regen [--plan PLAN]
  python -m analysis.exp02.build3_build ack-phrases OUT
  python -m analysis.exp02.build3_build resume-prompts DIR [--confirm-fit] [--fix FILE... --fix-drop FILE...]
  python -m analysis.exp02.build3_build resume-preflight DIR
  python -m analysis.exp02.build3_build resume-generate DIR [--stub]   (GPU stage -> DIR/gen; --stub: test output)
  python -m analysis.exp02.build3_build resume-rows DIR

Design note: runs/timing/build3/step5_dev/design.md; the 14 Dec phase-B decisions (A1-A22).
Blocks: N1d with the §1c repairs; the collision bank with v4 train forms substituted (KEEP and stop rows);
stop continuations; step-4 content partners (after the conditional length match); direction-2 resume
partners (when DIR has generations); the build_b2 check-in block relabelled (v3 B1); wait-cue check-ins,
will_continue twins and B2 rows, k = 2 draws. Unchanged N1d/bank/build_b2 rows with a held-out phrase in
their user-side interjection or cue are dropped if they are <= 1% of those rows (A19), else the build stops.

Collision fix (15 Dec; build3_collision "collision fix integration"):
  --fix FILE...       accepted fix dumps (build3_regen fix stage / recover accepted.jsonl), in order (a later file wins
                      on a row_id). Each fixed bank / step-4 partner content row is rendered from its fix dump by the rule
                      that rendered the original (bank: collision_rows.direct as the export; partner: partner_example),
                      after a same-row check (build3_collision.check_fix_dump).
  --fix-drop FILE...  content rows that leave the mix with their derived rows: still_exhausted.jsonl (plan ids, mapped
                      through the fix plan's partners.jsonl) -> fix_exhausted; no_text.jsonl (row_id) -> fix_no_text.
  Derived rows: resume partners must come from resume-prompts with the same fix set (sha check; each prompt records
  the dump it replays, content_sha256); length-match pairs use the fix attempt's raw prefix (a drop-listed partner's
  pair leaves); the prefix check runs with the same files. fix_pair_check refuses any pair that mixes an old and a new
  content row. A --fix build (and resume-prompts --fix) refuses unless the final eval texts (the eval confirm forms
  of $B3_CONFIRM_POOL, the eval addition texts of $B3_EVAL_ADDITIONS; --eval-confirm-pool / --eval-additions must
  name the same files) are on the exclusion list the A19 scan uses. report.json: fix (files by sha), content_rows
  (kind x source table), fix_derived.
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from analysis.exp02 import build3_regen as b3r

TIMING = Path(rtpaths.root())/'runs/timing'
PLAN = TIMING/'build3/regen/plan'
REPO = rtpaths.EXPERIMENT_DIR
ACCEPTED_SHA = '534a2dc24cba6fe1c41cced7598be9f7601a33294fb7564a4fff97f35d6fd325'
B35_DATA_SHA = '59e76144eef3c6e70526d24988b38cd0ccf8e469a9cc103c60dec917f7276069'
MICRO = 8
A19_SHARE = .01
SEED = 'build3_build/assemble'
NEW_K2 = ('wait_checkin', 'twin_wc', 'b2')
STUB = 'stub'


BANK_ENV = dict(RT_SENT='punkt', RT_EXACT_R='1', RT_CONTENT_DRAW='full', RL_SPLIT_FROM='raw', KEEP_RULE_ROUNDED='0',
                RT_CORRVAL='1', RT_HALFSENT='1', RT_HALFSENT_JOINS='all', RT_CORR_DIRECT='3', RT_COLLIDE='1',
                RT_ARM='A', RT_V3='1', RT_V4='1', RT_V46='1', RT_CLEAN5='1', RT_JOIN_DIGIT='1', RT_JOIN_LETTER='1')


def env_problems():
    """The bank's generation environment (scripts/build3_build_env.sh); replays differ without it."""
    return {k: os.environ.get(k) for k, v in BANK_ENV.items() if os.environ.get(k) != v}


class StopBuild(RuntimeError):
    """A pre-committed stop condition (A12 is report-only; A19 over 1%; A21 branch CE hits)."""


def key(tag, ident):
    return hashlib.sha256(f'build3_build/{tag}/{ident}'.encode()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_default) + '\n')
    tmp.replace(path)


def _default(x):
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, Counter):
        return dict(sorted(x.items()))
    raise TypeError(type(x))


def write_rows(path, rows, *, gz=False):
    tmp = path.with_suffix(path.suffix + '.tmp')
    if gz:
        with tmp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=3) as f:
            for r in rows:
                f.write((json.dumps(r, separators=(',', ':')) + '\n').encode())
    else:
        with tmp.open('w') as f:
            for r in rows:
                print(json.dumps(r, separators=(',', ':')), file=f)
    tmp.replace(path)


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


# ---------------------------------------------------------------- assembly (A18 dropped: as N1d, generalised)

def units_of(rows):
    """Check-in pairs (build_b2 part checkin/twin with one pair key) are one unit; every other row is one."""
    pairs, out = defaultdict(list), []
    for r in rows:
        if 'pair' in r:
            pairs[r['pair']].append(r)
        else:
            out.append([r])
    for k in sorted(pairs):
        if len(pairs[k]) != 2:
            raise ValueError(f'Broken pair {k}')
        out.append(sorted(pairs[k], key=lambda r: r['part']))
    return out


def has_ce(row):
    return not row.get('s_only') and any(t != -100 for t in row['labels'])


def assemble(rows, *, micro=MICRO, seed=SEED):
    """data.mixed_batches generalised to unequal pools: the no-CE pool (rollouts, S-only rows) and the CE pool
    are seeded-shuffled, stably length-sorted and dealt into micro-batches in rank order (Bresenham share of
    no-CE rows per batch, at most micro - 1, so every batch has a CE row); check-in pairs stay together; two
    copies of one row are never in one micro-batch; the micro-batches are shuffled. A22: one micro-batch may be
    partial (fewer than 8 rows); it is dealt last and lands anywhere after the shuffle (its index is reported)."""
    rng = random.Random(seed)
    units = units_of(rows)
    ce = [u for u in units if any(has_ce(r) for r in u)]
    quiet = [u for u in units if not any(has_ce(r) for r in u)]
    if any(len(u) != 1 for u in quiet):
        raise ValueError('S-only pair')
    for pool in (ce, quiet):
        rng.shuffle(pool)
        pool.sort(key=lambda u: max(len(r['input_ids']) for r in u))
    share = len(quiet) / len(rows)
    batches, at = [], {'q': 0, 'c': 0}
    pools = {'q': quiet, 'c': ce}

    def take(name, batch, size):
        """Move the first unit (in rank order) that fits and repeats no row of the batch to the cursor."""
        pool, i = pools[name], at[name]
        keys = {(r['kind'], r['id']) for r in batch}
        for j in range(i, min(len(pool), i + 64)):
            u = pool[j]
            if len(batch) + len(u) <= size and not keys & {(r['kind'], r['id']) for r in u}:
                pool.insert(i, pool.pop(j))
                at[name] += 1
                return u
        return None

    m = 0
    while at['q'] < len(quiet) or at['c'] < len(ce):
        size = min(micro, len(quiet) - at['q'] + len(ce) - at['c'])
        want = min(size - 1, math.floor((m + 1) * micro * share) - math.floor(m * micro * share))
        batch = []
        while len(batch) < want and at['q'] < len(quiet) and (u := take('q', batch, want)):
            batch += u
        while len(batch) < size and at['c'] < len(ce) and (u := take('c', batch, size)):
            batch += u
        while len(batch) < size and at['q'] < len(quiet) and (u := take('q', batch, size)):
            batch += u
        if not batch:
            raise ValueError('Empty micro-batch')
        batches.append(batch)
        m += 1
    if at['q'] != len(quiet) or at['c'] != len(ce):
        raise ValueError(f"Unplaced rows: quiet {len(quiet) - at['q']}, ce {len(ce) - at['c']}")
    for b in batches:
        if not any(has_ce(r) for r in b):
            swap_in_ce(b, batches)
    rng.shuffle(batches)
    return batches


def swap_in_ce(b, batches):
    """Tail fix: a batch left without a CE row (its last units were copies of rows already in the batch before
    it) swaps one of its no-CE rows with a single-row CE unit of the first batch that keeps a CE row and
    repeats no row either way; if no swap exists, it takes one such CE row (two partial batches then)."""
    key_ = lambda r: (r['kind'], r['id'])
    for other in batches:
        if other is b or sum(has_ce(r) for r in other) < 2:
            continue
        for i, r in enumerate(other):
            if not has_ce(r) or 'pair' in r or key_(r) in {key_(x) for x in b}:
                continue
            rest = {key_(x) for k, x in enumerate(other) if k != i}
            for j, q in enumerate(b):
                if 'pair' not in q and key_(q) not in rest:
                    other[i], b[j] = q, r
                    return
    # no swap possible (every quiet row repeats a row of each candidate): move one CE row instead
    for other in batches:
        if other is b or sum(has_ce(r) for r in other) < 2:
            continue
        for i, r in enumerate(other):
            if has_ce(r) and 'pair' not in r and key_(r) not in {key_(x) for x in b}:
                b.append(other.pop(i))
                return
    raise ValueError('No CE row can be moved into a quiet micro-batch')


def check_batches(batches, heldout):
    from smodel import joint_head_data as data
    seen = defaultdict(set)
    for b, batch in enumerate(batches):
        if not 0 < len(batch) <= MICRO:
            raise ValueError(f'Bad micro-batch size at {b}')
        data.validate_rows(batch, heldout)
        data.check_pairs(batch)
        if not any(has_ce(r) for r in batch):
            raise ValueError(f'Micro-batch {b} has no CE row')
        for r in batch:
            if (r['kind'], r['id']) in [(s['kind'], s['id']) for s in batch if s is not r]:
                raise ValueError(f"Two copies of {r['id']} in micro-batch {b}")
            seen[r['kind'], r['id']].add(b)
    return seen


def collate_all(batches):
    from smodel import joint_head_data as data
    for batch in batches:
        data.collate(batch, 0)


# ---------------------------------------------------------------- A19 (scope: every row of the mix)

def phrase_pattern(phrases):
    import re
    phrases = [x for x in phrases if x.strip()]
    if not phrases:
        raise ValueError('empty phrase set')
    # word-bounded: no word character or '#' (a masked digit run) directly before or after
    return re.compile(r"(?<![\w#])(?:" + "|".join(map(re.escape, sorted(phrases, key=lambda x: (-len(x), x)))) +
                      r")(?![\w#])")


def heldout_texts(words, extra=()):
    """The held-out texts of build3_regen.exclusions (suites heldout_phrases.json forms and surfaces, the
    wordings' heldout_eval forms and `extra`: the final eval confirm forms), raw."""
    held = b3r.read(b3r.pinned(b3r.HELDOUT, b3r.HELDOUT_SHA))
    texts = []
    for entry in held['classes'].values():
        texts += [f['raw'] for f in entry['forms']] + [f['raw'] for f in entry.get('surfaces', [])]
    for forms in words['heldout_eval'].values():
        texts += forms
    return texts + list(extra)


class A19Scanner:
    """A19 (permanent rule): word-bounded substring search of the held-out phrases in a row's decoded
    user stream (every delivery, joined across timing markers) in three normalizations: mix_export_eval.normalize
    (exact), digits/slots masked (build3_regen.numeric) and the v2b template (null_definitions.template, the
    v2b normalization applied to the held-out texts). hits is the drop rule.

    diagnostic searches the inherited v2b exclusion list (collision plan_v2b) the same way; it is reported,
    never a drop criterion (the list holds single words such as 'right', 'okay', 'yeah')."""

    def __init__(self, ex, tok, markers, words, extra=()):
        from analysis.exp02.mix_export_eval import normalize
        from analysis.exp02.null_definitions import template
        self.tok, self.inputs, self.t = tok, set(markers.in_d.values()), markers.t
        self.forms = dict(exact=normalize, masked=b3r.numeric, template=template)
        held = [t for t in heldout_texts(words, extra) if not b3r.SLOTS.search(t)]
        self.patterns = dict(exact=phrase_pattern(ex['exact']), masked=phrase_pattern(ex['masked']),
                             template=phrase_pattern({template(t) for t in held}))
        self.v2b = phrase_pattern(ex['v2b'])
        self.template = template

    def covers(self, text):
        """Does the drop rule catch `text` in a user stream (any of the three matchers)?"""
        return any(p.search(self.forms[n](text)) for n, p in self.patterns.items())

    def diagnostic(self, row):
        m = self.v2b.search(self.template(self.user_text(row['input_ids'])))
        return m[0] if m else None

    def user_text(self, ids):
        user, reading = [], False
        for t in ids:
            if t in self.inputs:
                reading = True
            elif t >= self.t:
                reading = False
            elif reading:
                user.append(t)
        return self.tok.decode(user)

    def hits(self, row):
        text = self.user_text(row['input_ids'])
        out = []
        for name, pattern in self.patterns.items():
            m = pattern.search(self.forms[name](text))
            if m:
                out.append([name, m[0]])
        if out and inserted_text(row) is not None:
            # attribution only: does the hit disappear when the inserted string is cut out (in each matcher's form)?
            survives = False
            for name, pattern in self.patterns.items():
                rest = self.forms[name](text)
                for ins in inserted_text(row):
                    if self.forms[name](ins):
                        rest = rest.replace(self.forms[name](ins), ' | ')
                survives |= bool(pattern.search(rest))
            out.append(['inserted_string', not survives])
        return out


def inserted_text(r):
    """The strings build 3 inserted into a row's user stream (None for rows with no insertion)."""
    if r.get('part') in NEW_K2:
        return [r['cue']]
    if r.get('form'):
        return [r['form']]
    return None


def block_of(r):
    if r.get('part') in ('bank', 'partner', 'resume', 'stop_cont', *NEW_K2, 'checkin', 'twin', 'rule_A', 'after', 'null'):
        return r['part'] if r['part'] in ('bank', 'partner', 'resume', 'stop_cont', *NEW_K2) else 'build_b2/' + r['part']
    return 'n1d/' + r['kind'] + ('/repaired' if r.get('repaired') else '')


def closure(rows, seeds):
    """Derived rows follow their parents (point 4). seeds: {(kind, id)} dropped directly. Returns
    {(kind, id): reason} for every dropped row: bank row -> its stop_cont row and its contrast partners (step-4
    partner, resume partner; whole pairs both ways); build_b2 row -> its pair mate and every wait_checkin /
    twin_wc / b2 row of the same item."""
    key_ = lambda r: (r['kind'], r['id'])
    by_link, by_item, by_pair, stop_of = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    bank = {}
    for r in rows:
        if r.get('part') in ('partner', 'resume'):
            by_link[r['link']].append(r)
        elif r.get('part') == 'stop_cont':
            stop_of[r['provenance']['stop_row']].append(r)
        elif r.get('part') == 'bank':
            bank[r['id']] = r
        if r.get('part') in ('checkin', 'twin', 'rule_A', 'after', 'null', *NEW_K2):
            by_item[r['item']].append(r)
        if 'pair' in r:
            by_pair[r['pair']].append(r)
    index = {key_(r): r for r in rows}
    dropped = {k: 'direct' for k in sorted(seeds) if k in index}
    todo = [(k, None) for k in dropped]
    while todo:
        k, why = todo.pop()
        if why is not None:
            if k in dropped or k not in index:
                continue
            dropped[k] = why
        r = index[k]
        kids = []
        if r.get('part') == 'bank':
            kids += [(key_(x), f'stop_cont of {r["id"]}') for x in stop_of.get(r['id'], [])]
            kids += [(key_(x), f'contrast partner of {r["id"]}') for x in by_link.get(r['id'], [])]
        if r.get('part') in ('partner', 'resume') and r['link'] in bank:
            kids.append((key_(bank[r['link']]), f'contrast source of {r["id"]}'))
        if r.get('part') in ('checkin', 'twin', 'rule_A', 'after', 'null'):
            kids += [(key_(x), f'derived from build_b2 item {r["item"]}') for x in by_item[r['item']]
                     if x.get('part') in NEW_K2]
        if 'pair' in r:
            kids += [(key_(x), f'pair mate of {r["id"]}') for x in by_pair[r['pair']] if x is not r]
        todo += [x for x in kids if x[0] not in dropped]
    return dropped


# ---------------------------------------------------------------- the build

def inputs_manifest(plan, stage, lm_files=(), resume=None, fix=None):
    files = ('b38/N1d/mix.jsonl.gz', 'b38/N1d/conflict_causes.json', 'b38/N1d/labels_report.json',
             'checkin_p2/build_b2/mix.jsonl.gz', 'checkin_p2/build_b2/manifest.json',
             'checkin_p2/build_b2/heldout_cues.json', 'checkin_p2/build/manifest.json',
             'checkin_p2/build/scratch/wait.jsonl.gz', 'checkin_p2/build/scratch/sources.jsonl.gz',
             'collision/fix/export/train.jsonl', 'collision/fix/regen/effective.jsonl',
             'collision/fix/regen/accepted.jsonl', 'build3/wordings_r2/frozen/wordings_v4.json',
             'build3/suites/heldout_phrases.json', 'b35/data.json')
    out = {k: b3r.sha(TIMING/k) for k in files}
    plan = Path(plan)
    for name in ('partners.jsonl', 'links.jsonl', 'pilot.json', 'manifest.json', f'{stage}/accepted.jsonl'):
        out[f'plan/{name}'] = b3r.sha(plan/name)
    for f in lm_files:
        f = Path(f)
        out[str(f.relative_to(plan) if plan in f.parents else f.relative_to(TIMING))] = b3r.sha(f)
    if resume:
        for name in ('prompts.jsonl', 'prompts.json', 'gen/generations.jsonl', 'gen/generation.json'):
            out[f'resume/{name}'] = b3r.sha(Path(resume)/name)
    if fix:
        for i, f in enumerate(fix['files']):
            out[f'fix/{i}:{f["path"]}'] = f['sha256']
        for i, f in enumerate(fix['drop_files']):
            out[f'fix_drop/{i}:{f["path"]}'] = f['sha256']
        out['fix_set'] = fix['sha256']
    return out


# ---------------------------------------------------------------- collision fix integration (15 Dec)

def check_eval_exclusions(ctx, *, required=False, confirm_pool=None, eval_additions=None):
    """The final eval texts must be on the exclusion list (build3_collision.context: $B3_CONFIRM_POOL eval forms and
    $B3_EVAL_ADDITIONS texts join build3_regen.exclusions and the A19 held-out texts). required (--fix builds and
    resume-prompts --fix): both files loaded. confirm_pool / eval_additions (command line; default the env): the
    files that must be the ones loaded (resolved path and sha). Returns the record for report.json."""
    from analysis.exp02 import build3_uptake as up
    from analysis.exp02.mix_export_eval import normalize
    loaded = dict(confirm_pool=ctx.get('confirm_pool'), eval_additions=ctx.get('eval_additions'))
    named = dict(confirm_pool=confirm_pool or os.environ.get(up.CONFIRM_POOL_ENV) or None,
                 eval_additions=eval_additions or os.environ.get(up.EVAL_ADDITIONS_ENV) or None)
    env = dict(confirm_pool=up.CONFIRM_POOL_ENV, eval_additions=up.EVAL_ADDITIONS_ENV)
    rec = {}
    for name, got in loaded.items():
        want = named[name]
        if want is None and got is None:
            if required:
                raise StopBuild(f'--fix needs the final eval texts on the exclusion list: ${env[name]} is not set '
                                f'(scripts/build3_build_env.sh)')
            rec[name] = None
            continue
        if got is None:
            raise StopBuild(f'{name} {want} named but not loaded: set ${env[name]} to it before the build')
        if want is None or Path(got['path']).resolve() != Path(want).resolve():
            raise StopBuild(f'{name}: the context loaded {got["path"]} (${env[name]}), the command line names {want}')
        if got['file_sha256'] != b3r.sha(Path(want)):
            raise StopBuild(f'{name}: {want} changed since the context loaded it')
        rec[name] = dict(path=got['path'], file_sha256=got['file_sha256'])
    texts = (list(loaded['confirm_pool']['eval']) if loaded['confirm_pool'] else []) + \
            (list(loaded['eval_additions']['forms']) if loaded['eval_additions'] else [])
    ex = ctx['ex']
    missing = [t for t in texts if normalize(t) not in ex['exact'] and b3r.numeric(t) not in ex['masked']]
    missing += [t for t in texts if t not in set(ctx.get('heldout_extra', ()))]
    if missing:
        raise StopBuild(f'{len(missing)} final eval texts are not on the exclusion list: {missing[:3]}')
    rec.update(eval_confirm_forms=len(loaded['confirm_pool']['eval']) if loaded['confirm_pool'] else 0,
               eval_addition_texts=len(loaded['eval_additions']['forms']) if loaded['eval_additions'] else 0,
               on_exclusion_list=len(texts), required=required)
    return rec


def check_scanner_covers(scanner, ctx):
    """Every final eval text is caught by the A19 scanner's drop rule (not only by the form exclusions)."""
    pool, adds = ctx.get('confirm_pool'), ctx.get('eval_additions')
    texts = (list(pool['eval']) if pool else []) + (list(adds['forms']) if adds else [])
    missed = [t for t in texts if not scanner.covers(t)]
    if missed:
        raise StopBuild(f'{len(missed)} final eval texts escape the A19 scanner: {missed[:3]}')
    return len(texts)


def check_resume_fix(resume, fx, eval_rec):
    """Resume prompts must have been made with this build's fix set (and, with a fix set, the same eval exclusion
    files): a resume partner replays its content row's tokens up to the cut."""
    meta = json.loads((Path(resume)/'prompts.json').read_text())
    got = (meta.get('fix_set') or {}).get('sha256')
    want = fx['sha256'] if fx else None
    if got != want:
        raise StopBuild(f'Resume prompts were made with fix set {got and got[:16]}, the build has {want and want[:16]} '
                        '(resume-prompts --fix with the same files)')
    if fx:
        theirs = meta.get('eval_exclusions') or {}
        for name in ('confirm_pool', 'eval_additions'):
            if (theirs.get(name) or {}).get('file_sha256') != (eval_rec.get(name) or {}).get('file_sha256'):
                raise StopBuild(f'Resume prompts were made with another {name}')


def fix_pair_check(content_digest, derived, *, strict):
    """No pair may mix an old and a new content row. content_digest: content row id -> dump_digest of the dump its
    mix row is rendered from. derived: dicts (kind, id, content, digest): a derived row or pair and the digest of the
    content dump it was built from (resume partner: the prompt's content_sha256; length-match pair: partner_digest;
    contrast link: the source must not be a content row). strict (fix builds): a missing digest or content row is a
    violation too. Returns the violations."""
    bad = []
    for e in derived:
        want = content_digest.get(e['content'])
        if e['kind'] == 'contrast_source':
            if want is not None:
                bad.append(dict(e, why='contrast source is a content row'))
            continue
        if want is None:
            if strict:
                bad.append(dict(e, why='no content row'))
            continue
        if e['digest'] is None:
            if strict:
                bad.append(dict(e, why='no content digest'))
            continue
        if e['digest'] != want:
            bad.append(dict(e, why='old/new content mix'))
    return bad


def fix_drop_seeds(rows, fx):
    """The closure seeds of the drop-listed content rows ({(kind, id)}); refuses a listed row that is not a bank /
    partner content row of the candidate rows with the listed origin."""
    if not fx:
        return set()
    content_rows = {r['id']: r for r in rows if r.get('part') in ('bank', 'partner') and r.get('probe') in CONTENT_KINDS}
    unknown = sorted(rid for rid, v in fx['drops'].items()
                     if rid not in content_rows or content_rows[rid]['part'] != v['origin'])
    if unknown:
        raise StopBuild(f'{len(unknown)} drop-listed rows are not content rows of the mix with their listed origin: '
                        f'{unknown[:5]}')
    return {(content_rows[rid]['kind'], rid) for rid in fx['drops']}


def content_table(rows, dropped, fixed, fx, read_seeds):
    """Per kind x source (bank / partner) over the candidate content rows: rows, replaced_by_fix (rendered from a
    fix dump), old_kept / fixed_kept (in the mix), dropped_exhausted, dropped_no_text, dropped_direct_read (the
    read's drop plan) and dropped_other_old / dropped_other_fixed (length match, A19, off-context, derived)."""
    table = defaultdict(Counter)
    drops = fx['drops'] if fx else {}
    for r in rows:
        if r.get('part') not in ('bank', 'partner') or r.get('probe') not in CONTENT_KINDS:
            continue
        t = table[f"{r['probe']}/{r['part']}"]
        k = (r['kind'], r['id'])
        isfix = r['id'] in fixed
        t['rows'] += 1
        t['replaced_by_fix'] += isfix
        why = dropped.get(k)
        if why is None:
            t['fixed_kept' if isfix else 'old_kept'] += 1
        elif why == 'direct' and r['id'] in drops:
            t['dropped_' + drops[r['id']]['reason'].split('_', 1)[1]] += 1
        elif why == 'direct' and k in read_seeds:
            t['dropped_direct_read'] += 1
        else:
            t['dropped_other_' + ('fixed' if isfix else 'old')] += 1
    keys = ('rows', 'old_kept', 'replaced_by_fix', 'fixed_kept', 'dropped_exhausted', 'dropped_no_text',
            'dropped_direct_read', 'dropped_other_old', 'dropped_other_fixed')
    return {c: {k: t.get(k, 0) for k in keys} for c, t in sorted(table.items())}


CONTENT_KINDS = ('new_question', 'addition', 'correction')


def code_manifest():
    names = ['analysis/exp02/build3_build.py', 'analysis/exp02/build3_collision.py', 'analysis/exp02/build3_checkin.py',
             'analysis/exp02/build3_repairs.py']
    sha256 = {n: b3r.sha(REPO/n) for n in names}
    git = ['git', '-C', str(REPO)]
    head = subprocess.run(git + ['rev-parse', 'HEAD'], capture_output=True, text=True)
    tracked = subprocess.run(git + ['ls-files', '--error-unmatch', names[0]], capture_output=True, text=True)
    if head.returncode or tracked.returncode:
        # A code snapshot carries the commit separately from Git.
        commit = REPO/'COMMIT'
        if not commit.is_file():
            raise StopBuild(f'{REPO} is neither a git work tree nor a snapshot with COMMIT')
        return dict(git_head=commit.read_text().strip(), snapshot=str(REPO), modules_dirty=None, dirty_paths=[],
                    sha256=sha256)
    # every imported repo module: analysis/, rtstream/, smodel/, scripts/
    dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', 'analysis', 'rtstream', 'smodel',
                            'scripts'], capture_output=True, text=True).stdout.splitlines()
    return dict(git_head=head.stdout.strip(), modules_dirty=bool(dirty), dirty_paths=dirty[:50], sha256=sha256)


ACKS = TIMING/'build3/step5_dev/ack_phrases.json'
ACKS_APPROVED = TIMING/'build3/step5_dev/ack_phrases.approved.json'
ACKS_APPROVED_SHA = 'dfdc96a10fbca9f914c22bdf53954a513232d911f4c0e2341eebff72ff7f3f23'   # 184 phrases


def phrases_sha(phrases):
    return hashlib.sha256(json.dumps(phrases, sort_keys=True).encode()).hexdigest()


def load_acks(path=ACKS, approved=ACKS_APPROVED):
    """The ack phrase texts, only if their sha equals the approved sha (file and pinned constant); else None."""
    path, approved = Path(path), Path(approved)
    if not (path.is_file() and approved.is_file()):
        return None, 'no list or no approval'
    body, ok = json.loads(path.read_text()), json.loads(approved.read_text())
    sha = phrases_sha(body['phrases'])
    if sha != ok['phrases_sha256'] or sha != ACKS_APPROVED_SHA or len(body['phrases']) != ok['n']:
        return None, f'phrases sha {sha[:16]} not approved'
    return [p['text'] for p in body['phrases']], dict(phrases_sha256=sha, n=ok['n'], approved_by=ok['approved_by'],
                                                     date=ok['date'])


def check_acks(stage, checkin_report):
    """A10: a regen (training) build refuses while any odd-parity question-form row still waits for its ack."""
    if stage == 'regen' and checkin_report['ack_pending']:
        raise StopBuild(f"{len(checkin_report['ack_pending'])} ack_pending rows: approved acks required (A10)")


def resume_ready(dest):
    """Point 6: DONE, generation.json, prompts_sha256 = sha(prompts.jsonl), generations_sha256 = sha(generations)."""
    dest = Path(dest)
    gen = dest/'gen'
    for f in (dest/'DONE', gen/'generation.json', gen/'generations.jsonl', dest/'prompts.jsonl'):
        if not f.is_file():
            raise StopBuild(f'Resume stage incomplete: missing {f}')
    info = json.loads((gen/'generation.json').read_text())
    if info['prompts_sha256'] != b3r.sha(dest/'prompts.jsonl'):
        raise StopBuild('generation.json prompts_sha256 differs from prompts.jsonl')
    if info['generations_sha256'] != b3r.sha(gen/'generations.jsonl'):
        raise StopBuild('generation.json generations_sha256 differs from generations.jsonl')
    return info


def mix_row(example, part, **extra):
    from smodel import joint_head_data as data
    row = data.teacher_row(example, [])
    if row['labels'] != example['label_ids'][1:] + [-100]:
        raise ValueError(f"Label shift mismatch {example['id']}")
    return dict(row, part=part, **extra)


def build(out, *, plan=PLAN, stage, resume=None, k=2, strict_forms=False, acks_path=ACKS, approved_path=ACKS_APPROVED,
          a19_report_only=False, confirm_fit=False, drop_plan=None, fix=(), fix_drop=(), eval_confirm_pool=None,
          eval_additions=None):
    from analysis.exp02 import build3_checkin as bk, build3_collision as bc, build3_repairs as br
    from smodel import joint_head_restricted as rq
    if stage not in ('pilot', 'regen'):
        raise ValueError('stage must be pilot or regen')
    if a19_report_only and stage == 'regen':
        raise StopBuild('--a19-report-only is for dev builds only')
    if stage == 'regen' and not confirm_fit:
        # the run3 final build was made without it and carried the dropped confirm forms
        raise StopBuild('regen builds need --confirm-fit (the final confirm pool); a pilot build is the dev form')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = bc.context()
    pool = ctx.get('confirm_pool')
    if confirm_fit and stage == 'regen' and not pool:
        raise StopBuild('--confirm-fit regen builds need the final confirm pool ($B3_CONFIRM_POOL)')
    # collision fix (15 Dec): the fix set, and the final eval texts on the exclusion list before anything is built
    fx = bc.load_fix_set(fix, fix_drop) if (fix or fix_drop) else None
    eval_rec = check_eval_exclusions(ctx, required=fx is not None, confirm_pool=eval_confirm_pool,
                                     eval_additions=eval_additions)
    tok, markers, labels_eot, positions, _ = rq.position_inputs(TIMING, checkin_tail=12)
    ex = ctx['ex']
    gen_info = resume_ready(resume) if resume else None
    if resume:
        check_resume_fix(resume, fx, eval_rec)
    if resume and confirm_fit:
        meta = json.loads((Path(resume)/'prompts.json').read_text())
        if not pool or (meta.get('confirm_pool') or {}).get('forms_sha256') != pool['forms_sha256']:
            raise StopBuild('Resume prompts were not made with this confirm pool (resume-prompts --confirm-fit)')
    report = dict(code=code_manifest(), stage=stage, k=k, strict_forms=strict_forms, confirm_fit=confirm_fit,
                  confirm_pool=dict(path=pool['path'], file_sha256=pool['file_sha256'],
                                    forms_sha256=pool['forms_sha256']) if pool else None,
                  eval_additions=dict(path=ctx['eval_additions']['path'],
                                      file_sha256=ctx['eval_additions']['file_sha256'])
                  if ctx.get('eval_additions') else None, heldout_extra=len(ctx.get('heldout_extra', ())),
                  eval_exclusions=eval_rec, fix=bc.fix_set_record(fx))

    # N1d + §1c repairs; I2 pinned (no edits)
    batches = br.load_n1d(TIMING)
    diffs, report['repairs'] = br.repair(TIMING, batches, tok, markers, positions, labels_eot)
    if report['repairs']['null_v2_branch_ce_stop_for_review']:
        raise StopBuild(f"CE-bearing branch null-v2 hits: {report['repairs']['null_v2_branch_ce_stop_for_review']}")
    i2 = report['repairs']['i2']
    if i2['streaming_late'] != br.I2_STREAMING_PINNED:
        write_json(out/'report.json', report)
        raise StopBuild(f"I2 streaming recount changed: {i2['streaming_late']} != {br.I2_STREAMING_PINNED}")
    write_rows(out/'repairs.jsonl.gz', diffs, gz=True)
    changed_n1d = {(d['kind'], d['id']) for d in diffs}
    n1d = [dict(r, repaired=True) if (r['kind'], r['id']) in changed_n1d else r for batch in batches for r in batch]

    # collision bank (items 3, 4)
    export = list(read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)))
    dumps = {d['spec']['id']: d for d in read_rows(b3r.pinned(bc.ACCEPTED, ACCEPTED_SHA))}
    if len(export) != 3000 or set(dumps) != {x['id'] for x in export}:
        raise ValueError('Bank export and dumps differ')
    bank, new_dumps, report['forms'] = bc.substitute_bank(export, dumps, ctx, resleep=not strict_forms,
                                                          confirm_fit=confirm_fit)
    # collision fix: bank content rows with a fix dump are rendered from it (direct teacher rows, as the export)
    content_ids = {x['id'] for x in export if x['provenance']['probe'] in bc.CONTENT}
    fixed_bank = {}
    if fx:
        by_id = {x['id']: x for x in export}
        for rid, d in sorted(fx['dumps'].items()):
            if d['spec']['fix']['origin'] != 'bank':
                continue
            if rid not in content_ids:
                raise StopBuild(f'Bank fix {rid} names no bank content row')
            fixed_bank[rid] = bc.render_fix(by_id[rid], dumps[rid], d, ctx)
        bank = [fixed_bank.get(x['id'], x) for x in bank]
    content_digest = {x['id']: x['provenance'].get('dump_sha256') or bc.dump_digest(dumps[x['id']])
                      for x in bank if x['id'] in content_ids}
    report['forms']['synthetic_cut_moved'] = sum(v.get('synthetic_cut_moved', 0)
                                                 for v in report['forms']['by_kind'].values())
    report['forms']['synthetic_cut_moved_note'] = (
        'synthetic_cut_moved counts synthetic rows whose recovery cut moved because the new form changed the '
        'delivery time (and, with resleep, the listening tail); collision_rows.synthetic recomputes the cut and '
        'collision_rows.recover validates every such row (exact replay), as for the bank')
    stop_rows, stop_report = [], Counter()
    for x in bank:
        if x['provenance']['probe'] != 'stop':
            continue
        d = new_dumps.get(x['id'], dumps[x['id']])
        try:
            row, info = bc.stop_continuation(d, markers, positions, f"{x['id']}#stop_cont")
        except ValueError as err:
            stop_report['failed/' + str(err).split(':')[-1].strip()[:40]] += 1
            continue
        stop_report['ok'] += 1
        stop_report['explicit_survive'] += info['explicit_survive']
        if 'form' in x['provenance']:
            row['form'] = x['provenance']['form']
        stop_rows.append(row)
    report['stop_continuations'] = dict(stop_report)

    # step-4 partners (item 2) and the length match (§10.6, whole pairs, paired re-test)
    accepted = Path(plan)/stage/'accepted.jsonl'
    planned = {p['id']: p for p in b3r.load_plan(plan)['partners']}
    partners, report['partners'] = bc.partner_examples(accepted, planned, ctx, fixes=fx)
    if fx and any(x['id'] in content_digest for x in partners):
        raise StopBuild('A partner id is also a bank content row')
    content_digest.update({x['id']: x['provenance']['dump_sha256'] for x in partners})
    fixed = set(fixed_bank) | {x['id'] for x in partners if x['provenance']['fixed']}
    pairs, lm_files = bc.stage_pairs(Path(plan), stage)
    raw_rep = None
    if fx:
        part_fixed = [rid for rid in fx['dumps'] if rid in pairs]
        raw, raw_rep = bc.fix_raw_dumps(fx, part_fixed)
    pairs, lm_fix = bc.fix_stage_pairs(pairs, fx, content_digest, raw if fx else {})
    lm = bc.length_match(pairs)
    report['length_match'] = dict(lm, inputs=lm_files, fix=dict(pairs=lm_fix, raw_lookup=raw_rep) if fx else None)
    write_json(out/'length_match.json', report['length_match'])
    report['prefix_check'] = prefix_check(out, plan, stage, fix=fix, fix_drop=fix_drop)
    lm_drop = set(lm['dropped'])

    # direction-2 resume partners (item 1)
    resume_rows = []
    if resume:
        prompts = list(read_rows(Path(resume)/'prompts.jsonl'))
        gens = list(read_rows(Path(resume)/'gen/generations.jsonl'))
        if any(g.get('generator') == STUB for g in gens) or gen_info.get('stub'):
            raise StopBuild('Stub generations never enter a mix')
        resume_rows, report['resume'] = bc.resume_rows(prompts, gens, ctx)
    else:
        report['resume'] = 'not built (no continuations yet; A1 GPU stage pending)'
    report['inputs'] = inputs_manifest(plan, stage, lm_files['files'], resume, fx)

    # no pair may mix an old and a new content row (every derived row / pair against the dump its content row has)
    derived = [dict(kind='resume', id=x['id'], content=x['provenance']['pair'],
                    digest=x['provenance'].get('content_sha256')) for x in resume_rows]
    derived += [dict(kind='length_match', id=pid, content=pid, digest=p['partner_digest']) for pid, p in pairs.items()]
    derived += [dict(kind='contrast_source', id=x['id'], content=x['provenance']['pair'], digest=None)
                for x in partners]
    bad = fix_pair_check(content_digest, derived, strict=fx is not None)
    report['fix_pair_check'] = dict(checked=dict(Counter(e['kind'] for e in derived)), violations=bad[:50],
                                    n_violations=len(bad), strict=fx is not None)
    if bad:
        write_json(out/'report.json', report)
        raise StopBuild(f'{len(bad)} derived rows / pairs mix an old and a new content row: {bad[:3]}')

    # check-in side (items 5-7, §1c v3, A10 acks)
    acks, ack_info = load_acks(acks_path, approved_path)
    report['acks'] = ack_info
    block, new_ck, report['checkin'] = bk.build(TIMING, tok, markers, positions, ex, acks=acks)
    check_acks(stage, report['checkin'])
    write_json(out/'ack_phrases_used.json', dict(approval=ack_info, rows={r['id']: r['ack'] for r in new_ck if 'ack' in r},
                                                 exceptions={r['id']: r['ack_exception'] for r in new_ck
                                                             if 'ack_exception' in r}))

    # candidate rows
    rows = list(n1d)
    for x in bank:
        p = x['provenance']
        rows.append(mix_row(x, 'bank', probe=p['probe'], source=p['source'],
                            **({'form': p['form']} if 'form' in p else {})))
    rows += [dict(r, kind='stop_cont') for r in stop_rows]
    rows += [mix_row(x, 'partner', probe=x['provenance']['content_kind'], link=x['provenance']['pair'],
                     form=x['provenance']['form']) for x in partners]
    rows += [mix_row(x, 'resume', probe=x['provenance']['keep'], link=x['provenance']['pair'],
                     form=x['provenance']['form']) for x in resume_rows]
    rows += block
    for r in new_ck:
        for draw in range(k):
            rows.append(dict(r, draw=draw))

    # drops: length match (whole pairs) and A19 on every row of the mix, derived rows following their parents
    lm_seeds = {(r['kind'], r['id']) for r in rows if r.get('part') in ('bank', 'partner') and r['id'] in lm_drop}
    # collision fix: drop-listed content rows (exhausted, no text) leave with their derived rows
    fix_seeds = fix_drop_seeds(rows, fx)
    # round 2 : content rows that fail the direct read after the retry (build3_uptake drop-plan)
    read_seeds = set()
    if drop_plan:
        plan_ = json.loads(Path(drop_plan).read_text())
        fail = set(plan_['direct'])
        read_seeds = {(r['kind'], r['id']) for r in rows if r.get('part') in ('bank', 'partner') and r['id'] in fail}
        report['direct_read'] = dict(path=str(drop_plan), sha256=b3r.sha(drop_plan), listed=len(fail),
                                     matched=len(read_seeds))
    # round 2 : off-context on-policy bank confirm rows, if <= 1% of the rows (derived rows follow)
    op_seeds = set()
    if confirm_fit:
        off, n_op = bc.onpolicy_confirm_offcontext(export, dumps, ctx)
        op_seeds = {(r['kind'], r['id']) for r in rows if r.get('part') == 'bank' and r['id'] in off}
        report['onpolicy_confirm'] = dict(rows=n_op, off_context=len(off), share_of_rows=len(op_seeds) / len(rows),
                                          ids=sorted(off), rule='drop with derived rows if <= 1% of the rows')
        if len(op_seeds) > A19_SHARE * len(rows):
            write_json(out/'report.json', report)
            raise StopBuild(f'Off-context on-policy confirm rows {len(op_seeds)} > 1% of {len(rows)} rows')
    scanner = A19Scanner(ex, tok, markers, ctx['words'], ctx.get('heldout_extra', ()))
    if eval_rec.get('on_exclusion_list'):
        eval_rec['a19_scanner_covers'] = check_scanner_covers(scanner, ctx)
    hits, by_block, scanned, phrases = {}, Counter(), Counter(), Counter()
    diag_block, diag_phrase = Counter(), Counter()
    for r in rows:
        blk = block_of(r)
        scanned[blk] += 1
        dg = scanner.diagnostic(r)
        if dg:
            diag_block[blk] += 1
            diag_phrase[dg] += 1
        h = scanner.hits(r)
        if h:
            hits[r['kind'], r['id']] = h
            by_block[blk] += 1
            for name, m in h:
                if name != 'inserted_string':
                    phrases[f'{name}:{m}'] += 1
    n_hit_slots = sum(by_block.values())
    a19 = dict(rows_scanned=len(rows), hit_rows=n_hit_slots, share=n_hit_slots / len(rows),
               by_block=dict(sorted(by_block.items())), scanned_by_block=dict(sorted(scanned.items())),
               by_phrase=dict(phrases.most_common()),
               from_inserted_string=sum(1 for h in hits.values() if ['inserted_string', True] in h),
               rule='drop if hit rows <= 1% of rows (derived rows follow), else stop and report',
               v2b_list_diagnostic=dict(rows=sum(diag_block.values()), by_block=dict(sorted(diag_block.items())),
                                        by_phrase=dict(diag_phrase.most_common()),
                                        note='inherited v2b exclusion list, same word-bounded search on the '
                                             'v2b template; reported only, not a drop criterion'))
    over = n_hit_slots > A19_SHARE * len(rows)
    a19['decision'] = ('stop: over 1%' if over and not a19_report_only else
                       'report only (dev build override; not a training mix)' if over else 'dropped')
    report['a19'] = a19
    write_json(out/'a19_hits.json', {f'{k[0]}/{k[1]}': v for k, v in sorted(hits.items())})
    if over and not a19_report_only:
        write_json(out/'report.json', report)
        raise StopBuild(f'A19: {n_hit_slots} of {len(rows)} rows carry a held-out phrase (> 1%); see a19_hits.json')
    seeds = lm_seeds | op_seeds | read_seeds | fix_seeds | (set(hits) if not over else set())
    dropped = closure(rows, seeds)
    reasons = Counter()
    for kk, why in dropped.items():
        reasons[fx['drops'][kk[1]]['reason'] if kk in fix_seeds and why == 'direct' else
                'length_match' if kk in lm_seeds and why == 'direct' else
                'onpolicy_confirm_off_context' if kk in op_seeds and why == 'direct' else
                'direct_read' if kk in read_seeds and why == 'direct' else
                'a19' if why == 'direct' else why.split(' of ')[0].split(' from ')[0]] += 1
    report['dropped'] = dict(rows=sum(1 for r in rows if (r['kind'], r['id']) in dropped), by_reason=dict(reasons),
                             length_match=sorted(lm_drop),
                             derived=sorted([f'{k[0]}/{k[1]}: {w}' for k, w in dropped.items() if w != 'direct'])[:200])
    report['content_rows'] = content_table(rows, dropped, fixed, fx, read_seeds)
    if fx:
        report['fix_derived'] = fix_derived(rows, dropped, fixed, fix_seeds, resume, resume_rows, lm_fix, raw_rep,
                                            report['prefix_check'], partners)
    rows = [r for r in rows if (r['kind'], r['id']) not in dropped]
    for r in rows:
        r.pop('repaired', None)

    if confirm_fit:
        report['confirm_forms'] = check_confirm_forms(rows, ctx)
        if report['confirm_forms']['outside']:
            write_json(out/'report.json', report)
            raise StopBuild(f"{report['confirm_forms']['outside']} confirm rows carry a form outside the final pool: "
                            f"{report['confirm_forms']['outside_examples'][:5]}")
    heldout = set(json.loads(b3r.pinned(TIMING/'b35/data.json', B35_DATA_SHA).read_text())['heldout_items'])
    batches = assemble(rows)
    seen = check_batches(batches, heldout)
    copies = Counter(len(v) for v in seen.values())
    collate_all(batches)
    write_rows(out/'mix.jsonl.gz', batches, gz=True)

    # manifest (form counts after every drop)
    from smodel import joint_head_checkin as b36, joint_head_native as native
    acc = b36.accounting(batches)
    blocks = Counter(r.get('part') or r['kind'] for b in batches for r in b)
    forms = defaultdict(set)
    for b in batches:
        for r in b:
            if r.get('form') and r.get('part') in ('bank', 'partner', 'resume', 'stop_cont'):
                forms[f"{r['part']}/{r.get('probe', 'stop')}"].add(r['form'])
            elif r.get('part') in NEW_K2:
                forms[f"{r['part']}/{r['family']}"].add(r['cue'])
    report['forms']['in_mix_by_kind'] = report['forms_in_mix'] = {k: len(v) for k, v in sorted(forms.items())}
    partial = [i for i, b in enumerate(batches) if len(b) < MICRO]
    report.update(
        blocks=dict(sorted(blocks.items())), rows=sum(map(len, batches)), micro_batches=len(batches),
        partial_batch_index=partial, copies_per_row=dict(copies), accounting=acc,
        tokens=sum(acc['tokens'].values()), positions_sha256=native.position_digest(batches),
        data_sha256=b3r.sha(out/'mix.jsonl.gz'), k1_variant=k1_variant(rows, k))
    write_json(out/'report.json', report)
    (out/'mix.sha256').write_text(f"{report['data_sha256']}  mix.jsonl.gz\n")
    return report


def confirm_form_allowed(form, pool):
    """True if a confirm row's form is one of the final pool's forms (ConfirmCycle.pool: train forms and value
    templates), or a value template filled with a value."""
    if form in pool:
        return True
    for t in pool:
        if '{value}' in t:
            head, tail = t.split('{value}', 1)
            if form.startswith(head) and form.endswith(tail) and len(form) > len(head) + len(tail):
                return True
    return False


def check_confirm_forms(rows, ctx):
    """every confirm row (probe confirm) of the bank and resume blocks in the finished mix carries a form
    of the final confirm pool. The only exception is the bank's on-policy confirm rows (their own interjection, screened
    by build3_collision.onpolicy_confirm_offcontext; the off-context ones are dropped), listed by id."""
    from analysis.exp02 import build3_collision as bc
    pool = bc.ConfirmCycle(ctx).pool
    checked, outside, onpolicy = Counter(), [], []
    for r in rows:
        if r.get('part') not in ('bank', 'resume') or r.get('probe') != 'confirm':
            continue
        if r['part'] == 'bank' and r.get('source') == 'on_policy':
            onpolicy.append(r['id'])
            continue
        checked[r['part']] += 1
        if not confirm_form_allowed(r.get('form') or '', pool):
            outside.append(f"{r['id']}: {r.get('form')!r}")
    return dict(pool_forms=len(pool), checked=dict(checked), outside=len(outside), outside_examples=outside[:50],
                onpolicy_exempt=len(onpolicy), onpolicy_exempt_ids=sorted(onpolicy),
                rule='bank and resume confirm rows: form in the final pool (filled templates allowed); bank on-policy '
                     'confirm rows exempt (screened, listed)')


def fix_derived(rows, dropped, fixed, fix_seeds, resume, resume_rows, lm_fix, raw_rep, prefix, partners):
    """Derived rows of the fixed and drop-listed content rows: resume partners (prompts and rows from the fix dumps),
    contrast links of fixed partners (their bank source rows), length-match pairs and the prefix check (rebuilt from
    the fix attempts' raw dumps / removed), and the rows the drop lists took with them (closure reasons)."""
    key_ = lambda r: (r['kind'], r['id'])
    out = {}
    res = [r for r in rows if r.get('part') == 'resume']
    if resume:
        meta = json.loads((Path(resume)/'prompts.json').read_text())
        out['resume'] = dict(prompts_for_fixed=meta.get('fixed_prompts'), fixed_content_rows=meta.get('fixed_rows'),
                             fixed_without_prompt=meta.get('fixed_report'),
                             rows_from_fixed=sum(1 for r in res if r['link'] in fixed),
                             rows_from_fixed_in_mix=sum(1 for r in res if r['link'] in fixed and key_(r) not in dropped))
    else:
        out['resume'] = 'not built (no --resume)'
    fixed_partners = [x for x in partners if x['provenance']['fixed']]
    part = {r['id']: r for r in rows if r.get('part') == 'partner'}
    out['contrast'] = dict(fixed_partners=len(fixed_partners),
                           kept_with_source=sum(1 for x in fixed_partners if key_(part[x['id']]) not in dropped))
    out['length_match'] = dict(pairs=lm_fix, raw_lookup=raw_rep)
    out['prefix_check'] = prefix.get('accepted', {}).get('fix')
    took = closure(rows, fix_seeds)
    out['dropped_with_drop_lists'] = dict(Counter('direct' if w == 'direct' else w.split(' of ')[0]
                                                  for w in took.values()))
    return out


def prefix_check(out, plan, stage, fix=(), fix_drop=()):
    """build3_prefix_check (accepted and --all) as a subprocess; both JSONs go into the report. With a fix set the
    accepted check reads the fixed partners' fix attempts (raw) and leaves the drop-listed ones out; --all (every
    attempt-0 episode of the step-4 run, the selection-effect check) is unchanged."""
    res = {}
    fix_args = (['--fix', *map(str, fix)] if fix else []) + (['--fix-drop', *map(str, fix_drop)] if fix_drop else [])
    for flag in ('', '--all'):
        dest = Path(out)/f"prefix_check{flag.replace('--', '_')}.json"
        cmd = [sys.executable, '-m', 'analysis.exp02.build3_prefix_check', str(plan), stage, str(dest)] + \
              ([flag] if flag else fix_args)
        subprocess.run(cmd, check=True, capture_output=True, cwd=REPO)
        res[flag or 'accepted'] = json.loads(dest.read_text())
    return res


def k1_variant(rows, k):
    """Rows and tokens with one draw of the new check-in rows (lean variant, A7)."""
    extra = [r for r in rows if r.get('draw', 0) > 0]
    return dict(rows=len(rows) - len(extra), tokens=sum(len(r['input_ids']) for r in rows) -
                sum(len(r['input_ids']) for r in extra), k=k)


# ---------------------------------------------------------------- check

def check(out):
    from smodel import joint_head_data as data
    out = Path(out)
    report = json.loads((out/'report.json').read_text())
    if b3r.sha(out/'mix.jsonl.gz') != report['data_sha256']:
        raise ValueError('mix.jsonl.gz changed')
    batches = list(read_rows(out/'mix.jsonl.gz'))
    heldout = set(json.loads((TIMING/'b35/data.json').read_text())['heldout_items'])
    check_batches(batches, heldout)
    for batch in batches:
        data.collate(batch, 0)
    n = sum(map(len, batches))
    if n != report['rows']:
        raise ValueError('Row count differs')
    return dict(rows=n, micro_batches=len(batches), data_sha256=report['data_sha256'])


# ---------------------------------------------------------------- resume stages (A1)

def resume_prompts(dest, confirm_fit=False, fix=(), fix_drop=(), eval_confirm_pool=None, eval_additions=None,
                   ctx=None, export=None, dumps=None):
    """Direction-2 resume prompts (CPU). With a fix set (--fix / --fix-drop): a fixed bank content row's prompt
    replays its fix dump, a drop-listed one gets none; the keep cells are assigned over every content row as before.
    prompts.json records the fix set (the build refuses prompts made with another one) and the eval exclusion files.
    ctx / export / dumps: test injection only."""
    from analysis.exp02 import build3_collision as bc
    dest = Path(dest)
    for f in (dest/'gen', dest/'DONE', dest/'rows.jsonl'):
        if f.exists():
            raise StopBuild(f'{f} exists: resume-prompts never overwrites a directory with generations')
    ctx = ctx or bc.context()
    fx = bc.load_fix_set(fix, fix_drop) if (fix or fix_drop) else None
    eval_rec = check_eval_exclusions(ctx, required=fx is not None, confirm_pool=eval_confirm_pool,
                                     eval_additions=eval_additions)
    dest.mkdir(parents=True, exist_ok=True)
    pool = ctx.get('confirm_pool')
    if confirm_fit and not pool:
        raise StopBuild('--confirm-fit resume prompts need the final confirm pool ($B3_CONFIRM_POOL)')
    if export is None:
        export = list(read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)))
    if dumps is None:
        dumps = {d['spec']['id']: d for d in read_rows(b3r.pinned(bc.ACCEPTED, ACCEPTED_SHA))}
    content = [x for x in export if x['provenance']['probe'] in bc.CONTENT]
    keep_specs = [dumps[x['id']]['spec'] for x in content]
    fixed, skip, fix_meta = set(), set(), {}
    if fx:
        ids = {x['id'] for x in content}
        bank_fix = {k: d for k, d in fx['dumps'].items() if d['spec']['fix']['origin'] == 'bank'}
        unknown = sorted(set(bank_fix) - ids)
        if unknown:
            raise StopBuild(f'{len(unknown)} bank fixes name no bank content row: {unknown[:5]}')
        dumps = dict(dumps)
        for rid, d in bank_fix.items():
            bc.check_fix_dump(dumps[rid], d)
            dumps[rid] = d
        fixed = set(bank_fix)
        skip = {k for k, v in fx['drops'].items() if v['origin'] == 'bank'}
        if skip - ids:
            raise StopBuild(f'Drop-listed bank rows that are no content rows: {sorted(skip - ids)[:5]}')
    prompts, report = bc.resume_prompts([x for x in content if x['id'] not in skip], dumps, ctx,
                                        confirm_fit=confirm_fit, keep_specs=keep_specs, fixed=fixed)
    if fx:
        got = Counter(p['content_id'] in fixed for p in prompts)
        fix_meta = dict(fixed_rows=len(fixed), fixed_prompts=got[True], dropped_rows=len(skip),
                        fixed_report={k[len('fixed/'):]: v for k, v in report.items() if k.startswith('fixed/')},
                        fixed_cells=dict(sorted(Counter(f"{p['spec']['partner']['content_kind']}/{p['keep']}"
                                                        for p in prompts if p['content_id'] in fixed).items())))
    write_rows(dest/'prompts.jsonl', prompts)
    cells = Counter(f"{p['spec']['partner']['content_kind']}/{p['keep']}" for p in prompts)
    report = dict(report, prompts=len(prompts), cells=dict(sorted(cells.items())),
                  prompts_sha256=b3r.sha(dest/'prompts.jsonl'), confirm_fit=confirm_fit,
                  confirm_pool=dict(path=pool['path'], file_sha256=pool['file_sha256'],
                                    forms_sha256=pool['forms_sha256']) if confirm_fit else None,
                  confirm_forms=dict(Counter(p['spec']['partner']['form'] for p in prompts if p['keep'] == 'confirm')),
                  fix_set=bc.fix_set_record(fx), eval_exclusions=eval_rec, **fix_meta)
    write_json(dest/'prompts.json', report)
    return report


def resume_preflight(dest):
    """Read-only: prompts present and pinned, no generations yet."""
    dest = Path(dest)
    meta = json.loads((dest/'prompts.json').read_text())
    if b3r.sha(dest/'prompts.jsonl') != meta['prompts_sha256']:
        raise ValueError('prompts.jsonl changed')
    for f in (dest/'gen', dest/'DONE', dest/'rows.jsonl', dest/'rows.json'):
        if f.exists():
            raise ValueError(f'{f} exists; use a fresh directory')
    return dict(prompts=meta['prompts'], cells=meta['cells'], prompts_sha256=meta['prompts_sha256'])


RESUME_CHUNK = 128


def resume_generate(dest, *, stub=False):
    """GPU stage: Qwen3-8B (collision_fix.teacher), greedy, the bank's on-policy sampling parameters
    (collision_rows.policy_rows). Writes DIR/gen/ (the guard watches it): progress.json after each chunk of
    128 prompts, then generations.jsonl (tmp + rename) and generation.json."""
    import time
    from rtstream.teacher import IM_END
    dest = Path(dest)
    gen = dest/'gen'
    meta = json.loads((dest/'prompts.json').read_text())
    if b3r.sha(dest/'prompts.jsonl') != meta['prompts_sha256']:
        raise ValueError('prompts.jsonl changed')
    if (gen/'generations.jsonl').exists() or (dest/'DONE').exists():
        raise ValueError(f'{gen} already has generations')
    gen.mkdir(exist_ok=True)
    prompts = list(read_rows(dest/'prompts.jsonl'))
    start = time.monotonic()
    if not stub:
        from vllm import SamplingParams
        from analysis.exp02 import collision_fix as fix
        teacher = fix.teacher(fix.tokenizer())
        params = SamplingParams(temperature=0, max_tokens=1024, stop_token_ids=[IM_END], detokenize=False)
    gens = []
    for i in range(0, len(prompts), RESUME_CHUNK):
        chunk = prompts[i:i + RESUME_CHUNK]
        if stub:
            # A fixed test sentence (never model-written text in a pool: the build refuses stub generations).
            from analysis.exp02 import collision_fix as fix
            ids = fix.tokenizer().encode(' and that completes the stub continuation.', add_special_tokens=False)
            gens += [dict(id=p['id'], token_ids=ids + [IM_END], finish_reason='stop', im_end=IM_END, generator=STUB)
                     for p in chunk]
        else:
            res = teacher.llm.generate([dict(prompt_token_ids=p['prompt_token_ids']) for p in chunk], params,
                                       use_tqdm=False)
            gens += [dict(id=p['id'], token_ids=list(r.outputs[0].token_ids), finish_reason=r.outputs[0].finish_reason,
                          im_end=IM_END, generator='qwen3-8b/T8/greedy') for p, r in zip(chunk, res, strict=True)]
        write_json(gen/'progress.json', dict(done=len(gens), total=len(prompts), wall_s=time.monotonic() - start))
    write_rows(gen/'generations.jsonl', gens)          # tmp + rename
    info = dict(n=len(gens), stub=stub, wall_s=time.monotonic() - start,
                generations_sha256=b3r.sha(gen/'generations.jsonl'), prompts_sha256=meta['prompts_sha256'])
    write_json(gen/'generation.json', info)
    return info


def resume_rows_stage(dest, *, allow_stub=False):
    from analysis.exp02 import build3_collision as bc
    dest = Path(dest)
    info = resume_ready(dest)
    prompts = list(read_rows(dest/'prompts.jsonl'))
    gens = list(read_rows(dest/'gen/generations.jsonl'))
    stub = info.get('stub') or any(g.get('generator') == STUB for g in gens)
    if stub and not allow_stub:
        raise StopBuild('Stub generations: refusing to build rows')
    rows, report = bc.resume_rows(prompts, gens, bc.context())
    write_rows(dest/'rows.jsonl', rows)
    report = dict(report, rows_sha256=b3r.sha(dest/'rows.jsonl'), stub=stub)
    write_json(dest/'rows.json', report)
    return report


def length_match_only(out, plan, stage):
    from analysis.exp02 import build3_collision as bc
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, files = bc.stage_pairs(Path(plan), stage)
    lm = dict(bc.length_match(pairs), inputs=files)
    write_json(out/'length_match.json', lm)
    lm['prefix_check'] = prefix_check(out, plan, stage)
    return {k: v for k, v in lm.items() if k not in ('inputs', 'prefix_check')}


def report_dropped(out):
    return json.loads((Path(out)/'report.json').read_text())['dropped']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['build', 'check', 'length-match', 'ack-phrases', 'resume-prompts',
                                      'resume-preflight', 'resume-generate', 'resume-rows'])
    p.add_argument('dir')
    p.add_argument('--plan', default=str(PLAN))
    p.add_argument('--stage', choices=['pilot', 'regen'])
    p.add_argument('--resume')
    p.add_argument('--k', type=int, default=2, choices=[1, 2])
    p.add_argument('--stub', action='store_true')
    p.add_argument('--strict-forms', action='store_true', help='no resleep tail: keep the bank form instead')
    p.add_argument('--confirm-fit', action='store_true',
                   help='collision fix : confirm rows take context-free forms or value templates that '
                        'fit the row (build3_collision.ConfirmCycle)')
    p.add_argument('--allow-stub', action='store_true')
    p.add_argument('--drop-plan', help='round 2: build3_uptake drop-plan output (rows failing the direct read)')
    p.add_argument('--fix', nargs='+', default=[], metavar='FILE',
                   help='collision fix: accepted fix dumps in order (a later file wins on a row_id); build and '
                        'resume-prompts')
    p.add_argument('--fix-drop', nargs='+', default=[], metavar='FILE',
                   help='collision fix: still_exhausted.jsonl / no_text.jsonl lists (rows leave with derived rows)')
    p.add_argument('--eval-confirm-pool', help='final confirm pool; must be the file $B3_CONFIRM_POOL loads')
    p.add_argument('--eval-additions', help='eval addition texts; must be the file $B3_EVAL_ADDITIONS loads')
    p.add_argument('--a19-report-only', action='store_true',
                   help='dev builds only: record A19 hits above 1%% instead of stopping (never a training mix)')
    a = p.parse_args()
    if a.action in ('build', 'length-match') and not a.stage:
        p.error('--stage pilot|regen is required')
    if a.action != 'resume-generate' and os.environ.get('CUDA_VISIBLE_DEVICES', None) != '':
        p.error('CPU stage: run with CUDA_VISIBLE_DEVICES=')
    if env_problems():
        p.error(f'source scripts/build3_build_env.sh first (bank generation environment): {env_problems()}')
    if (a.fix or a.fix_drop) and a.action not in ('build', 'resume-prompts'):
        p.error('--fix / --fix-drop are for build and resume-prompts')
    if a.action == 'build':
        r = build(a.dir, plan=a.plan, stage=a.stage, resume=a.resume, k=a.k, strict_forms=a.strict_forms,
                  a19_report_only=a.a19_report_only, confirm_fit=a.confirm_fit, drop_plan=a.drop_plan, fix=a.fix,
                  fix_drop=a.fix_drop, eval_confirm_pool=a.eval_confirm_pool, eval_additions=a.eval_additions)
        r = {k: r[k] for k in ('blocks', 'rows', 'tokens', 'micro_batches', 'data_sha256', 'k1_variant', 'forms_in_mix')}
        r['dropped'] = {k: v for k, v in report_dropped(a.dir).items() if k != 'derived'}
    elif a.action == 'check':
        r = check(a.dir)
    elif a.action == 'length-match':
        r = length_match_only(a.dir, a.plan, a.stage)
    elif a.action == 'ack-phrases':
        from analysis.exp02 import build3_checkin as bk
        phrases, rejected = bk.ack_phrases()
        dest = Path(a.dir)/'ack_phrases.json'
        if dest.exists():
            p.error(f'{dest} exists (approved list): never rewritten')
        body = dict(status='approval in ack_phrases.approved.json (A10)', phrases=phrases,
                    rejected=rejected, omitted_formula_alternatives=list(bk.OMITTED), n=len(phrases),
                    assignment='one phrase per odd-parity question-form row: int(sha256(row id), 16) // 2 % n')
        body['sha256'] = hashlib.sha256(json.dumps(phrases, sort_keys=True).encode()).hexdigest()
        write_json(dest, body)
        r = dict(n=len(phrases), rejected=len(rejected), sha256=body['sha256'])
    elif a.action == 'resume-prompts':
        r = resume_prompts(a.dir, confirm_fit=a.confirm_fit, fix=a.fix, fix_drop=a.fix_drop,
                           eval_confirm_pool=a.eval_confirm_pool, eval_additions=a.eval_additions)
    elif a.action == 'resume-preflight':
        r = resume_preflight(a.dir)
    elif a.action == 'resume-generate':
        if not a.stub and not os.environ.get('B3_RESUME_ALLOCATED'):
            p.error('resume-generate runs on a GPU only through scripts/build3_resume.sh (or --stub)')
        r = resume_generate(a.dir, stub=a.stub)
    else:
        r = resume_rows_stage(a.dir, allow_stub=a.allow_stub)
    print(json.dumps(r, indent=1, default=_default), flush=True)


if __name__ == '__main__':
    main()
