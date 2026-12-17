"""Build 3 step 5, collision side (CPU unless stated): plan §1a items 1-4 and the length match.

Design note: runs/timing/build3/step5_dev/design.md (items 1-4, §10.6), with the 14 Dec decisions:
  - form substitution in every replayable non-stopping row AND in the stop rows (v4 train pools);
  - stop continuations use the substituted form;
  - resume partners (direction 2) take their remainder from a separate Qwen3-8B greedy stage.

Replay rule. A bank dump is replayed from its first [r] with rtstream's EpisodeMachine on an edited spec
(new interjection text). Accepted only if every model token, role and clock is unchanged and every
environment token is unchanged except the interjection's deliveries (<in d> + payload) and the <now s>
buckets that follow from the new word times. Identity replay (the bank's own text) reproduces the sampled bank
dumps token for token. Needs the bank's rtstream environment (scripts/build3_build_env.sh): the unit splitting,
hence main_last and the event schedule, differs without it. If the strict replay fails, a second rule
(resleep) lets only the plain-[sleep] listening tail after the last other model token change length.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import random
import re
from pathlib import Path

from analysis.exp02 import build3_regen as b3r, collision_rows as rows
from analysis.exp02.build3_suites import joined
from analysis.exp02.collision_metrics import boundary, payload_indices, replies
from analysis.exp02.collision_phase1 import END, R, T
from rtstream.collision import CONTENT, KEEP, decisive

FIX = b3r.FIX
ACCEPTED = FIX/'regen/accepted.jsonl'            # the bank's cleaned teacher dumps (3,000)
SUB_TRIES = 16                                    # forms tried per row before keeping the bank form
RESUME_PREFIX = 'b3rp'
STOP_CONT_MIN_S, STOP_CONT_MAX_S = 8, 30


class ReplayError(ValueError):
    pass


def key(tag, ident):
    return hashlib.sha256(f'build3_build/{tag}/{ident}'.encode()).hexdigest()


@lru_cache(maxsize=1)
def context():
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    tok = b3r.fix.tokenizer()
    from analysis.exp02 import build3_uptake as up
    words = b3r.load_wordings()
    # Round 2 : with $B3_CONFIRM_POOL set, the final eval confirm forms join the held-out exclusions
    # (and A19); ConfirmCycle and the resume prompts draw from the pool's train forms.
    pool = up.load_confirm_pool()
    adds = up.load_eval_additions()          # Amendment 2: collision_c eval addition texts
    extra = (list(pool['eval']) if pool else []) + (list(adds['forms']) if adds else [])
    return dict(tok=tok, I=Ids.of(tok), stok=StableTokenizer(tok), words=words, ex=b3r.exclusions(words, extra),
                confirm_pool=pool, eval_additions=adds, heldout_extra=extra)


def strip_spec(spec):
    return {k: v for k, v in spec.items() if k not in ('units', 'input_s')}


# ---------------------------------------------------------------- replay

def replay_from_reply(d, spec, ctx, *, upto=None, resleep=False):
    """Replay d's model tokens from its first [r] on `spec` (possibly with a new interjection).

    Returns (machine, first span). upto: stop before this token index of d. resleep: the listening tail after
    d's last non-[sleep] model token may end earlier or need more plain [sleep] tokens (one per interjection
    unit delivered during the sleep, the teacher's own listening action)."""
    from rtstream import p2_build
    tok, I = ctx['tok'], ctx['I']
    spans = replies(d, tok.decode)
    if not spans:
        raise ReplayError('no_reply')
    first = spans[0]
    e = p2_build.episode(spec, tok, I, ctx['stok'])
    m = e.m
    if first['start'] < m.main_last:
        raise ReplayError('reply_before_main_end')
    # As collision_rows.recover: the main input has ended; recreate the event schedule at [r].
    m.nxt = len(m.arrivals)
    m.input_end = m.last_word = m.last_event = m.last_input = m.main_last
    m.input_complete = True
    m.tl.clock = first['start']
    end = len(d['ids']) if upto is None else upto
    model = [j for j in range(first['i'], end) if d['roles'][j] == 'model']
    last_active = max((j for j in model if d['ids'][j] != I.sleep), default=first['i'])
    for j in model:
        m.pending_env()
        if m.done:
            if resleep and j > last_active:
                break
            raise ReplayError('episode_ended_early')
        m.on_model(d['ids'][j])
    if upto is None:
        m.pending_env()
        for _ in range(64):
            if m.done or not resleep:
                break
            m.on_model(I.sleep)
            m.pending_env()
    return m, first


def _segments(ids, roles, clocks, interjection, now_ids):
    """Model tokens (id, clock) and the non-interjection env tokens, with <now s> reduced to a marker."""
    model, env = [], []
    for i, (v, r, c) in enumerate(zip(ids, roles, clocks, strict=True)):
        if r == 'model':
            model.append((v, c))
        elif i not in interjection:
            env.append(('now', len(model)) if v in now_ids else (v, len(model), c))
    return model, env


def _trim_tail(segments, sleep):
    """Drop the trailing plain-[sleep] model tokens and every env token after the last other model token."""
    model, env = segments
    k = len(model)
    while k and model[k - 1][0] == sleep:
        k -= 1
    return model[:k], [e for e in env if e[1] <= k]


def interjection_indices(ids, roles, start, in_ids):
    """Every env index from `start` on that belongs to an <in d> delivery (marker + payload)."""
    out, inside = set(), False
    for i in range(start, len(ids)):
        if roles[i] != 'env':
            inside = False
            continue
        if ids[i] in in_ids:
            inside = True
        elif ids[i] >= T:       # wake / now: not payload
            inside = False
        if inside:
            out.add(i)
    return out


def substitute(d, text, ctx, *, resleep=False):
    """Dump d with its single interjection replaced by `text` (same kind, offset, filler flag).

    Raises ReplayError unless the replay keeps every model token, role and clock (strict). With resleep, only
    the plain-[sleep] listening tail after the last other model token may differ in length."""
    I = ctx['I']
    old, = d['spec']['events']
    ev = dict(old, text=text)
    spec = dict(strip_spec(d['spec']), events=[ev])
    m, first = replay_from_reply(d, spec, ctx, resleep=resleep)
    i0, tl = first['i'], m.tl
    n = tl.prompt_len
    ids = d['ids'][:i0] + tl.ids[n:]
    roles = d['roles'][:i0] + tl.roles[n:]
    clocks = d['clock_at'][:i0] + tl.clock_at[n:]
    in_ids, now_ids = set(I.in_d.values()), set(I.now_s.values())
    a = _segments(d['ids'], d['roles'], d['clock_at'], interjection_indices(d['ids'], d['roles'], i0, in_ids), now_ids)
    b = _segments(ids, roles, clocks, interjection_indices(ids, roles, i0, in_ids), now_ids)
    if resleep:
        a, b = _trim_tail(a, I.sleep), _trim_tail(b, I.sleep)
    if a[0] != b[0]:
        raise ReplayError('model_tokens_or_clocks_changed')
    if a[1] != b[1]:
        raise ReplayError('env_changed_outside_interjection')
    if not m.done:
        raise ReplayError('episode_not_done')
    kinds_model = iter([k for k, r in zip(d['kinds'], d['roles'], strict=True) if r == 'model'])
    kinds = [next(kinds_model, 'marker') if r == 'model' else None for r in roles]   # extra tail [sleep]: marker
    out = dict(d, spec=dict(d['spec'], events=[ev]), ids=ids, roles=roles, clock_at=clocks, kinds=kinds,
               events=[list(e) for e in d['events'][:sum(v in in_ids for v, r in zip(d['ids'][:i0], d['roles'][:i0])
                                                         if r == 'env')]] + [list(e) for e in tl.events],
               arrivals=[list(x) for x in d['arrivals'] if x[1] == 0] +
                        [[x.step, x.utt, x.idx, len(x.ids), x.onset] for x in m.arrivals if x.utt],
               clock=tl.clock, done=bool(d['done'] and m.done))
    out['decisions'] = [decision(out, d['decisions'][0], ctx)]
    why = rows.audit(out, ctx['tok'])
    if why:
        raise ReplayError(f'audit_{why}')
    return out


def decision(d, old, ctx):
    """The teacher's decision record recomputed on the delivered interjection (collision.fold rule)."""
    tok = ctx['tok']
    payload = list(payload_indices(d))
    units = sorted((a for a in d['arrivals'] if a[1] == 1), key=lambda a: (a[0], a[2]))
    spans = replies(d, tok.decode)
    acc, pos = [], 0
    for j, a in enumerate(units):
        n = a[3]
        if not n:
            continue
        idx = payload[pos:pos + n]
        if len(idx) != n:
            raise ReplayError('undelivered_interjection')
        acc += [d['ids'][i] for i in idx]
        pos += n
        word = decisive(tok.decode(acc), j == len(units) - 1)
        if word is None:
            continue
        at = d['clock_at'][idx[-1]]
        first = spans[0]
        rec = dict(label=old['label'], word=word, delivery=at, decision=at, unit=a[2],
                   in_reply=first['i'] < idx[-1] < first['j'])
        if old['label'] not in KEEP:
            rec.update(text=tok.decode(acc), complete=True, close=first['close'])
        return rec
    raise ReplayError('no_decisive_word')


# ---------------------------------------------------------------- forms (items 1 and 4)

def form_pool(kind, ctx):
    pool = [f for f in ctx['words']['train'][kind] if not b3r.form_blocked(f, ctx['ex'])]
    random.Random(f'build3_build/forms/{kind}').shuffle(pool)
    return pool


def surface_for(event, form, ctx):
    """Keep the filler prefix; lowercase after it (build3_suites.joined). None if excluded."""
    prefix = b3r.split_prefix(event)
    surface = joined(prefix, form)
    text = prefix + surface
    if b3r.SLOTS.search(form) or b3r.violations(text, surface, ctx['ex']):
        return None
    return text, prefix, surface


class Cycle:
    """Seeded round-robin over a pool; rows ordered by sha256 key, as build3_regen.build_partners."""

    def __init__(self, kind, ctx):
        self.pool, self.at = form_pool(kind, ctx), 0

    def candidates(self, n):
        for _ in range(min(n, len(self.pool))):
            form = self.pool[self.at % len(self.pool)]
            self.at += 1
            yield form


class ConfirmCycle:
    """Confirm forms under the context-fit switch (collision fix): the context-free train forms (minus
    the eval reservation) and value templates filled with a number the assistant has fully said before the onset
    (build3_uptake.confirm_pools / said_values / context_fit). Seeded round-robin as Cycle; a candidate that does not
    fit the row is skipped without counting as a try."""

    def __init__(self, ctx):
        from analysis.exp02 import build3_uptake as up
        self.up = up
        self.pools = up.confirm_pools(ctx['words'], ctx['ex'], ctx.get('confirm_pool'))
        self.pool = self.pools['train_free'] + self.pools['templates']
        random.Random('build3_build/forms/confirm_fit').shuffle(self.pool)
        self.at = 0

    def candidates(self, n, item):
        tried = 0
        for _ in range(len(self.pool)):
            if tried >= n:
                return
            form = self.pool[self.at % len(self.pool)]
            self.at += 1
            text = form
            if '{value}' in form:
                values = self.up.said_values(item.get('before'))
                if not values:
                    continue
                text = form.replace('{value}', values[-1])
            if not self.up.context_fit(text, item)[0]:
                continue
            tried += 1
            yield form, text


def pre_onset(d, ctx):
    """The assistant's spoken reply text before the interjection's first payload token, and the request."""
    from analysis.exp02.build3_uptake import view
    v = view(d, ctx['tok'])
    return dict(request=v['request'], before=v['before'])


def substitute_bank(export, dumps, ctx, *, tries=SUB_TRIES, resleep=True, confirm_fit=False):
    """Item 4 (+ stop rows): new v4 train forms in every replayable bank row.

    export: train.jsonl examples in order; dumps: spec id -> cleaned dump. confirm_fit (collision fix):
    confirm rows draw from ConfirmCycle (context-free forms and value templates that fit the row) instead of the
    full v4 confirm pool.
    Returns (examples in export order, new dumps by id for the substituted rows, report)."""
    cycles = {k: Cycle(k, ctx) for k in KEEP + ('stop',)}
    if confirm_fit:
        cycles['confirm'] = ConfirmCycle(ctx)
    report = defaultdict(Counter)
    fails = Counter()
    new, used = {}, defaultdict(Counter)
    order = sorted((x for x in export if x['provenance']['probe'] in cycles
                    and x['provenance']['source'] in ('teacher', 'synthetic')),
                   key=lambda x: key('form', x['id']))
    for x in order:
        kind, source = x['provenance']['probe'], x['provenance']['source']
        d = dumps[x['id']]
        event, = d['spec']['events']
        done = None
        if confirm_fit and kind == 'confirm':
            cands = cycles[kind].candidates(tries, pre_onset(d, ctx))
        else:
            cands = ((f, f) for f in cycles[kind].candidates(tries))
        for form, filled in cands:
            s = surface_for(event, filled, ctx)
            if s is None:
                fails['excluded_surface'] += 1
                continue
            try:
                try:
                    d2, mode = substitute(d, s[0], ctx), 'strict'
                except ReplayError:
                    if not resleep:
                        raise
                    d2, mode = substitute(d, s[0], ctx, resleep=True), 'resleep_tail'
                if source == 'teacher':
                    ex2 = rows.direct(d2)
                else:
                    ex2 = rows.synthetic(d2, ctx['tok'])
                    if ex2 is None:
                        raise ReplayError('no_synthetic_cut')
                    t_old, t_new = x['branch']['target'], ex2['branch']['target']
                    if x['label_ids'][t_old:] != ex2['label_ids'][t_new:]:
                        report[kind]['synthetic_cut_moved'] += 1
            except ReplayError as err:
                fails[str(err)] += 1
                continue
            except ValueError as err:   # collision_rows checks
                fails['rows_' + str(err)[:40]] += 1
                continue
            done = (form, s, d2, ex2)
            report[kind][mode] += 1
            break
        if done is None:
            report[kind]['kept_bank_form'] += 1
            continue
        form, (text, prefix, surface), d2, ex2 = done
        ex2['provenance'] = dict(x['provenance'], form=form, surface=surface, prefix=prefix,
                                 bank_text=event['text'])
        new[x['id']] = (ex2, d2)
        used[kind][form] += 1
        report[kind]['substituted'] += 1
    out = [new[x['id']][0] if x['id'] in new else x for x in export]
    for x in export:
        p = x['provenance']
        if p['probe'] in KEEP and p['source'] == 'on_policy':
            report[p['probe']]['on_policy_kept'] += 1
    return out, {k: v[1] for k, v in new.items()}, dict(
        by_kind={k: dict(v) for k, v in sorted(report.items())}, failures=dict(fails),
        forms_used={k: len(v) for k, v in used.items()}, form_usage={k: dict(sorted(v.items())) for k, v in used.items()},
        pools={k: len(c.pool) for k, c in cycles.items()}, tries=tries, resleep_allowed=resleep,
        confirm_fit=confirm_fit, **({'confirm_pools': {k: v for k, v in cycles['confirm'].pools.items()
                                                      if k != 'eval_distance'}} if confirm_fit else {}))


def forms_in_mix(examples, dumps_by_id):
    """Distinct interjection surfaces per kind actually used by the bank rows of the mix."""
    used = defaultdict(set)
    for x in examples:
        p = x['provenance']
        text = p.get('surface') or b3r_surface(dumps_by_id[x['id']]['spec']['events'][0])
        used[p['probe']].add(text.lower())
    return {k: len(v) for k, v in sorted(used.items())}


def b3r_surface(event):
    return event['text'][len(b3r.split_prefix(event)):]


# ---------------------------------------------------------------- item 3: stop continuations

def stop_continuation(d, markers, positions, rid):
    """No-reopen continuation: the stop dump without its terminal [sleep], then 1 s sleeps to a hard
    horizon 8-30 s later. S-only (labels all -100); S targets SURVIVE at the silence decisions only."""
    from smodel import joint_head_checkin_p2 as p2
    from analysis.exp02 import decision_head_h1 as h1
    ids = d['ids']
    if ids[-1] != markers.sleep or d['roles'][-1] != 'model':
        raise ValueError(f"{d['spec']['id']}: stop dump does not end in [sleep]")
    spans = replies(d, lambda x: '')
    if len(spans) != 1 or spans[0]['close'] is None:
        raise ValueError(f"{d['spec']['id']}: stop dump reopened or unclosed")
    cut = len(ids) - 1
    start = d['clock_at'][cut]
    rng = random.Random(f'build3_build/stop_cont/{rid}')
    duration = rng.randint(STOP_CONT_MIN_S * 50, STOP_CONT_MAX_S * 50)
    tr = dict(spec=d['spec'], ids=ids[:cut], roles=d['roles'][:cut], clock_at=d['clock_at'][:cut], clock=start,
              prompt_len=d['prompt_len'], arrivals=[list(a) for a in d['arrivals']])
    ext = p2.silence_tail(tr, start, duration, markers, after_answer=False)
    if max(a[0] for a in ext['arrivals']) > start:
        raise ValueError('input after the continuation start')
    points = positions(ext)
    conv, _ = p2.convert(ext, markers, points)
    tail = [(p, c) for p, c in zip(points, conv, strict=True) if p['clock'] >= start]
    explicit = sum(c[2] != h1.SURVIVE for _, c in tail)
    if any(p['is_opening'] for p, _ in tail) or not tail:
        raise ValueError('opening or no decision in the stop silence')
    pos = [[p['index'], c[1], h1.SURVIVE, -1, c[4]] for p, c in tail]
    item = d['spec']['id']
    row = dict(id=rid, item=item, kind='streaming', part='stop_cont', s_only=True, input_ids=ext['ids'],
               labels=[-100] * len(ext['ids']), positions=pos, silence=[start, start + duration],
               silence_indices=[p['index'] for p, _ in tail], provenance=dict(stop_row=item, link='stop_cont'))
    return row, dict(explicit_survive=explicit, duration=duration)


# ---------------------------------------------------------------- item 2: step-4 partners

def partner_examples(accepted_path, effective, ctx, fixes=None):
    """Accepted step-4 dumps -> direct examples (collision_topup.assemble rules). effective: id -> planned spec;
    the dump's spec must equal collision_fix.teacher_spec(planned spec), as build3_regen.run_shard ran it.
    fixes (load_fix_set): a partner row with a fix dump is rendered from it instead, by the same rule
    (render_fix); the step-4 dump must still pass the plan check. Every example's provenance carries
    dump_sha256 (dump_digest of the dump it was rendered from) and fixed (bool)."""
    out, report = [], Counter()
    fixed = {} if fixes is None else {k: v for k, v in fixes['dumps'].items()
                                      if v['spec']['fix']['origin'] == 'partner'}
    seen = set()
    for d in rows_jsonl(accepted_path):
        s = b3r.strip(d['spec'])
        planned = effective.get(s['id'])
        if planned is None or b3r.spec_hash(s) != b3r.spec_hash(b3r.fix.teacher_spec(planned)):
            raise ValueError(f"Partner spec differs from its plan {s['id']}")
        seen.add(s['id'])
        if s['id'] in fixed:
            x = render_fix(None, d, fixed[s['id']], ctx)
            report['fixed'] += 1
            report['fixed_texted'] += bool(x['provenance']['fix']['texted'])
        else:
            x = partner_example(d, ctx)
        out.append(x)
        p = s['partner']
        report[f"{p['source_kind']}/{s['probe']}"] += 1
    unknown = sorted(set(fixed) - seen)
    if unknown:
        raise ValueError(f'{len(unknown)} partner fixes name no accepted step-4 row: {unknown[:5]}')
    return out, dict(sorted(report.items()))


def partner_example(d, ctx, *, surface=None, form=None, prefix=None):
    """One step-4 partner dump -> its direct example (bank audit, exclusions on the event text and the surface).
    surface/form/prefix: override the planned ones (a fix dump whose interjection got an item-specific text)."""
    s = b3r.strip(d['spec'])
    why = rows.audit(d, ctx['tok'])
    if why:
        raise ValueError(f"Partner fails the bank audit {s['id']}: {why}")
    p = s['partner']
    surface = p['surface'] if surface is None else surface
    if b3r.violations(s['events'][0]['text'], surface, ctx['ex']):
        raise ValueError(f"Excluded partner surface {s['id']}")
    x = rows.direct(d)
    x['provenance'].update(pair=p['source_id'], content_kind=s['probe'], source_kind=p['source_kind'],
                           form=p['form'] if form is None else form, surface=surface,
                           prefix=p['prefix'] if prefix is None else prefix, link='step4_partner',
                           dump_sha256=dump_digest(d), fixed=False)
    return x


# ---------------------------------------------------------------- collision fix integration (15 Dec)
#
# The collision fix regenerated content rows (bank and step-4 partner new_question / addition rows) whose replies the
# uptake detector rejected. A fix dump (cleaned teacher dump; spec.fix.row_id = the replaced row, spec.fix.origin =
# bank | partner) replaces the row's dump; the row is rendered from it by the rule that rendered the original (bank
# content rows: collision_rows.direct, as the pinned export; partners: partner_example). Rows on a drop list
# (exhausted fix rows, rows the text review gave no text) leave the mix with their derived rows (build3_build).

FIX_ORIGINS = ('bank', 'partner')
# 'repair' (b3rep, build3_repair): a content repair by continuation (the row's dump up to a cut in its reply after the
# interjection, plus a regenerated continuation) records its cut, attempt, seed and prompt-cue digest there.
FIX_SPEC_EXTRA = ('fix', 'uptake_cue', 'repair')


def dump_digest(d):
    """The identity of a cleaned dump: sha256 of its ids, roles and clocks (what every rendering reads)."""
    return hashlib.sha256(json.dumps([d['ids'], d['roles'], d['clock_at']], separators=(',', ':')).encode()).hexdigest()


def fix_set_digest(files, drop_files):
    """Order matters for the fix files (a later file wins), not for the drop lists."""
    return hashlib.sha256(json.dumps(dict(fix=[f['sha256'] for f in files],
                                          drop=sorted(f['sha256'] for f in drop_files))).encode()).hexdigest()


def fix_run_dir(path):
    """The fix run whose shards hold the attempts behind an accepted fix file: the file's directory (a fix stage,
    build3_regen run) or the recover source (build3_regen recover: recover.json['source']). None if neither."""
    here = Path(path).resolve().parent
    if (here/'shards').is_dir():
        return here
    if (here/'recover.json').is_file():
        return Path(json.loads((here/'recover.json').read_text())['source'])
    return None


def _drop_plan_lookup(path):
    """Plan id -> partners.jsonl spec for a still_exhausted list: the recover source's plan (recover.json), else
    the list's own directory or its parent."""
    here = Path(path).resolve().parent
    cands = []
    if (here/'recover.json').is_file():
        cands.append(Path(json.loads((here/'recover.json').read_text())['source']).parent/'partners.jsonl')
    cands += [here/'partners.jsonl', here.parent/'partners.jsonl']
    for c in cands:
        if c.is_file():
            return c, {p['id']: p for p in rows_jsonl(c)}
    raise ValueError(f'{path}: no partners.jsonl (fix plan) to map its ids to content rows')


def load_fix_set(fix_files=(), drop_files=()):
    """The collision-fix outputs the build consumes.

    fix_files: accepted fix dumps (cleaned; spec.fix.row_id, spec.fix.origin), in order: a later file wins on the same
    row_id (overlaps are recorded); a row_id twice in one file is an error. drop_files: content rows that leave the mix
    (build3_regen recover still_exhausted.jsonl: plan ids mapped through the fix plan's partners.jsonl to fix.row_id /
    fix.origin -> reason fix_exhausted; fix-plan no_text.jsonl: row_id, origin -> reason fix_no_text). A row both fixed
    and drop-listed is refused (a retry that recovers a row comes with a new, shorter exhausted list).
    Returns dict(dumps={row_id: dump}, source={row_id: file}, drops={row_id: dict(reason, origin, file)}, files,
    drop_files, overlaps, sha256 (fix_set_digest))."""
    dumps, source, overlaps, files = {}, {}, [], []
    for path in fix_files:
        path = Path(path)
        here, n = set(), Counter()
        for d in rows_jsonl(path):
            s = d['spec']
            f = s.get('fix')
            if not f or f.get('origin') not in FIX_ORIGINS:
                raise ValueError(f"{path}: {s.get('id')} has no fix origin bank|partner")
            rid = f['row_id']
            if rid in here:
                raise ValueError(f'{path}: {rid} twice')
            if s['probe'] not in CONTENT:
                raise ValueError(f"{path}: {rid} is not a content row ({s['probe']})")
            if s['id'] != rid:
                raise ValueError(f"{path}: spec id {s['id']} differs from fix.row_id {rid}")
            here.add(rid)
            if rid in dumps:
                overlaps.append(dict(row_id=rid, earlier=source[rid], later=str(path)))
            dumps[rid], source[rid] = d, str(path)
            n[f"{f['origin']}/{s['probe']}"] += 1
        files.append(dict(path=str(path), sha256=b3r.sha(path), rows=len(here), by_cell=dict(sorted(n.items()))))
    drops, dfiles, dup, overrides = {}, [], 0, set()
    for path in drop_files:
        path = Path(path)
        n, plan = Counter(), None
        for r in rows_jsonl(path):
            if 'attempts' in r:
                if plan is None:
                    plan = _drop_plan_lookup(path)
                spec = plan[1].get(r['id'])
                if spec is None:
                    raise ValueError(f"{path}: {r['id']} not in {plan[0]}")
                rid, origin, reason = spec['fix']['row_id'], spec['fix']['origin'], 'fix_exhausted'
            elif r.get('drop') == 'repair':
                # (b3rep option A): a row the repair could not fix (repair_failed / retry_failed) or whose
                # maths reference is unusable (gold_drop_*) leaves the mix even if an earlier fix file holds it
                rid, origin, reason = r['row_id'], r['origin'], 'repair_' + r['why']
                overrides.add(rid)
            elif 'row_id' in r:
                rid, origin, reason = r['row_id'], r['origin'], 'fix_no_text'
            else:
                raise ValueError(f'{path}: neither a still_exhausted (id, attempts), a repair drop (drop: repair) nor '
                                 f'a no_text (row_id) row')
            if origin not in FIX_ORIGINS:
                raise ValueError(f'{path}: {rid} origin {origin}')
            if rid in drops:
                dup += 1
                continue
            drops[rid] = dict(reason=reason, origin=origin, file=str(path))
            n[f'{reason}/{origin}'] += 1
        dfiles.append(dict(path=str(path), sha256=b3r.sha(path), rows=sum(n.values()), by_reason=dict(sorted(n.items())),
                           **({'plan': str(plan[0])} if plan else {})))
    superseded = sorted(set(dumps) & overrides)
    for rid in superseded:                       # a repair drop wins over an earlier fix of the same row
        dumps.pop(rid)
        source.pop(rid)
    both = sorted(set(dumps) & set(drops))
    if both:
        raise ValueError(f'{len(both)} rows are both fixed and drop-listed: {both[:5]}')
    return dict(dumps=dumps, source=source, drops=drops, files=files, drop_files=dfiles, overlaps=overlaps,
                duplicate_drops=dup, superseded_by_repair_drop=superseded, sha256=fix_set_digest(files, dfiles))


def fix_set_record(fx):
    """The fix set as recorded in report.json / prompts.json (pins every file by sha)."""
    if fx is None:
        return None
    return dict(sha256=fx['sha256'], files=fx['files'], drop_files=fx['drop_files'], overlaps=fx['overlaps'],
                duplicate_drops=fx['duplicate_drops'], fixed=len(fx['dumps']), drop_listed=len(fx['drops']),
                superseded_by_repair_drop=len(fx.get('superseded_by_repair_drop', ())))


def check_fix_dump(orig, d):
    """A fix dump may replace `orig` only if it is the same row: the spec equals the original spec (units / input_s
    aside) except the fix record, the prompt-only uptake cue and, for a texted row (fix.texted: an item-specific
    interjection text, build3_additions), the event text (fix.old_text = the original text, fix.text = the new one).
    Returns texted."""
    a, b = b3r.strip(orig['spec']), {k: v for k, v in b3r.strip(d['spec']).items() if k not in FIX_SPEC_EXTRA}
    f = d['spec']['fix']
    ea, eb = a.pop('events'), b.pop('events')
    if a != b:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ValueError(f"Fix spec of {f['row_id']} differs from the row's spec: {diff}")
    if len(ea) != 1 or len(eb) != 1:
        raise ValueError(f"{f['row_id']}: one interjection expected")
    (ea,), (eb,) = ea, eb
    if {k: v for k, v in ea.items() if k != 'text'} != {k: v for k, v in eb.items() if k != 'text'}:
        raise ValueError(f"{f['row_id']}: interjection fields other than the text changed")
    if eb['text'] != f['text']:
        raise ValueError(f"{f['row_id']}: event text differs from fix.text")
    texted = bool(f.get('texted'))
    if texted and f.get('old_text') != ea['text']:
        raise ValueError(f"{f['row_id']}: fix.old_text is not the row's interjection")
    if not texted and ea['text'] != eb['text']:
        raise ValueError(f"{f['row_id']}: interjection changed without fix.texted")
    return texted


def render_fix(orig_example, orig_dump, d, ctx):
    """The row rendered from its fix dump d by the rule that rendered the original.

    Bank content rows (orig_example: the pinned export row, a direct teacher row): collision_rows.direct(d) with the
    export row's provenance. Partners (orig_example None): partner_example. A texted row's interjection is a build-3
    text: it passes the exclusions (event text and surface) and is the row's form (A19 inserted-string attribution).
    provenance.fix = dict(texted, file sha later in the report); provenance.dump_sha256 = dump_digest(d)."""
    texted = check_fix_dump(orig_dump, d)
    event, = d['spec']['events']
    prefix = b3r.split_prefix(event)
    surface = event['text'][len(prefix):]
    if orig_example is None:
        if texted:
            x = partner_example(d, ctx, surface=surface, form=surface, prefix=prefix)
        else:
            x = partner_example(d, ctx)
    else:
        why = rows.audit(d, ctx['tok'])
        if why:
            raise ValueError(f"Fix dump fails the bank audit {d['spec']['id']}: {why}")
        if orig_example['provenance']['source'] != 'teacher':
            raise ValueError(f"{orig_example['id']}: only direct teacher bank rows are fixed")
        if texted and b3r.violations(event['text'], surface, ctx['ex']):
            raise ValueError(f"Excluded fix interjection {d['spec']['id']}")
        x = rows.direct(d)
        if x['id'] != orig_example['id']:
            raise ValueError(f"Fix row id {x['id']} != {orig_example['id']}")
        x['provenance'] = dict(orig_example['provenance'], dump_sha256=dump_digest(d))
        if texted:
            x['provenance'].update(form=surface, surface=surface, prefix=prefix)
    x['provenance'].update(fixed=True, fix=dict(texted=texted, origin=d['spec']['fix']['origin'],
                                                reasons=d['spec']['fix'].get('reasons')))
    if d['spec'].get('repair'):            # b3rep: only repaired rows carry the key (earlier mixes are unchanged)
        x['provenance']['fix']['repair'] = {k: d['spec']['repair'][k] for k in ('cut', 'attempt', 'seed')}
    return x


def fix_raw_dumps(fx, ids):
    """row_id -> the RAW dump of the accepted fix attempt, for the prefix statistics (length match, prefix check),
    which read raw dumps (cleaning changes the prefix). The attempt is found in its fix run's shards
    (fix_run_dir): the cleaned record of that row whose dump equals the accepted dump, then the raw record with
    the same (id, attempt). Returns (found, report)."""
    import gzip
    by_run, report = defaultdict(dict), Counter()
    for rid in ids:
        run = fix_run_dir(fx['source'][rid])
        if run is None:
            report['no_run_dir'] += 1
            continue
        by_run[run][rid] = dump_digest(fx['dumps'][rid])
    found = {}
    for run, want in sorted(by_run.items()):
        attempt = {}
        for sd in sorted(p for p in (run/'shards').iterdir() if (p/'cleaned.jsonl.gz').is_file()):
            hit = set()
            with gzip.open(sd/'cleaned.jsonl.gz', 'rt') as f:
                for line in f:
                    m = _ID.match(line)
                    if not m or m[1] not in want:
                        continue
                    r = json.loads(line)
                    if r.get('dump') and dump_digest(r['dump']) == want[r['id']]:
                        if r['id'] in attempt:
                            report['ambiguous'] += 1
                            continue
                        attempt[r['id']] = int(r['attempt'])
                        hit.add(r['id'])
            if not hit:
                continue
            with gzip.open(sd/'raw.jsonl.gz', 'rt') as f:
                for line in f:
                    m = _ID.match(line)
                    if not m or m[1] not in hit:
                        continue
                    r = json.loads(line)
                    if int(r['attempt']) == attempt[r['id']] and r['id'] not in found:
                        found[r['id']] = r['dump']
        report['found'] += sum(1 for k in want if k in found)
        report['no_raw'] += sum(1 for k in want if k not in found)
    return found, dict(sorted(report.items()))


_ID = re.compile(r'^\{"id":\s*"([^"]+)"')


def fix_stage_pairs(pairs, fx, digests, raw):
    """The length-match pairs with the fix applied: a fixed partner's prefix is its fix attempt's raw prefix
    (fix_raw_dumps), a drop-listed partner's pair leaves; every pair records partner_digest, the dump its partner
    prefix belongs to (digests: partner id -> dump_digest of the original accepted dump). A fixed partner without
    its raw dump leaves the length match (counted; it is never measured on the old dump)."""
    out, report = {}, Counter()
    for pid, p in pairs.items():
        if fx is not None and pid in fx['drops']:
            report['removed_drop_listed'] += 1
            continue
        if fx is not None and pid in fx['dumps']:
            r = raw.get(pid)
            a = None if r is None else b3r.first_payload(r)
            if a is None:
                report['removed_fixed_no_raw'] += 1
                continue
            out[pid] = dict(p, partner=a, partner_digest=dump_digest(fx['dumps'][pid]), fixed=True)
            report['rebuilt_fixed'] += 1
        else:
            out[pid] = dict(p, partner_digest=digests.get(pid), fixed=False)
            report['kept'] += 1
    return out, dict(sorted(report.items()))


def rows_jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


# ---------------------------------------------------------------- item 1: resume partners (direction 2)

def assign_keep(content_rows):
    """Per content kind: backchannel / continue / confirm in turn over rows ordered by (task, offset, sha256
    key), so every content x keep cell gets a third and each stratum is spread over the three kinds."""
    out = {}
    for c in CONTENT:
        group = sorted((s for s in content_rows if s['probe'] == c),
                       key=lambda s: (s['task'], s['offset_s'], key('keep', s['id'])))
        for i, s in enumerate(group):
            out[s['id']] = KEEP[i % 3]
    return out


def resume_cut(d, ctx):
    """Bank synthetic cut rule on a content dump; else its own close if mid-clause (policy_cut rule).
    Returns (cut index, rule) or None."""
    tok = ctx['tok']
    first, = replies(d, tok.decode)[:1]
    delivery = next(payload_indices(d))
    content = first['content']
    choices = []
    for j, i in enumerate(content):
        if i <= delivery or not j or d['clock_at'][i] - d['clock_at'][delivery] > 20:
            continue
        left = tok.decode([d['ids'][k] for k in content[:j]])
        right = tok.decode([d['ids'][k] for k in content[j:]])
        if right[:1].isspace() and boundary(left) == 'mid-clause' and left[-1:].isalnum():
            choices.append(i)
    if choices:
        return choices[d['spec']['seed'] % len(choices)], 'synthetic'
    if rows.policy_cut(d, tok):
        return first['j'], 'close'
    return None


def partner_spec(content_spec, keep, form_text, form, prefix, surface):
    from rtstream.p2_build import collision_event
    old, = content_spec['events']
    ev = collision_event(keep, form_text, old['offset_s'], filler=bool(prefix))
    s = dict(strip_spec(content_spec), id=f"{RESUME_PREFIX}/{content_spec['id']}/{keep}", probe=keep,
             events=[ev], recovery=True)
    if content_spec['probe'] == 'correction':
        for k in ('old', 'new', 'N', 'N2', 'corrected_gold', 'gold_old'):
            s.pop(k, None)
        s['gold'] = content_spec.get('gold_old', content_spec['gold'])
    s['partner'] = dict(content_id=content_spec['id'], content_kind=content_spec['probe'], keep_kind=keep,
                        form=form, prefix=prefix, surface=surface)
    return s


def resume_history(d, spec, cut, ctx):
    """collision_rows.recover with the partner's interjection: replay d's model tokens to the cut on `spec`,
    close, sleep until every interjection unit is delivered. Model tokens and clocks must equal d's."""
    I = ctx['I']
    m, first = replay_from_reply(d, spec, ctx, upto=cut)
    m.pending_env()
    n = m.tl.prompt_len
    got = [(v, c) for v, r, c in zip(m.tl.ids[n:], m.tl.roles[n:], m.tl.clock_at[n:]) if r == 'model']
    want = [(v, c) for v, r, c in zip(d['ids'][first['i']:cut], d['roles'][first['i']:cut],
                                       d['clock_at'][first['i']:cut]) if r == 'model']
    if got != want or m.tl.clock != d['clock_at'][cut]:
        raise ReplayError('resume_replay_diverged')
    if not any(a.utt == 1 for a in m.arrivals[:m.nxt]):
        raise ReplayError('interjection_not_delivered_before_cut')
    m.on_model(I.end)
    m.pending_env()
    while m.nxt < len(m.arrivals):
        m.on_model(I.sleep)
        m.pending_env()
    if m.done:
        raise ReplayError('episode_done_before_resume')
    return d['ids'][:first['i']] + m.tl.ids[n:], first


def onpolicy_confirm_offcontext(export, dumps, ctx):
    """Round 2 : the bank's on-policy confirm rows (their v1 bank-wide forms were never substituted)
    screened with build3_uptake.context_fit on the form (filler prefix dropped) against the row's request and the
    assistant's text before the onset. Returns {id: dict(text, cls, missing)} for the off-context rows, and n."""
    from analysis.exp02 import build3_uptake as up
    rows = [x for x in export if x['provenance']['probe'] == 'confirm' and x['provenance']['source'] == 'on_policy']
    off = {}
    for x in rows:
        event, = dumps[x['id']]['spec']['events']
        prefix = b3r.split_prefix(event)
        surface = event['text'][len(prefix):]
        ok, cls, missing = up.context_fit(surface, pre_onset(dumps[x['id']], ctx))
        if not ok:
            off[x['id']] = dict(text=event['text'], cls=cls, missing=missing)
    return off, len(rows)


def resume_prompts(content_examples, dumps, ctx, confirm_fit=False, keep_specs=None, fixed=()):
    """CPU stage before the teacher: one prompt per content row with a valid cut and replay. confirm_fit (round 2):
    confirm partners draw from ConfirmCycle (the final pool's train forms and value templates that fit the row).
    Collision fix: dumps holds the fix dump of every fixed row (ids in `fixed`; their outcomes are also counted
    under fixed/...); keep_specs: the specs the keep kinds are assigned over (every content row, dropped ones
    included, so a drop list does not move the other rows' cells). Each prompt records content_sha256, the
    dump_digest of the content dump its history replays."""
    tok = ctx['tok']
    specs = [dumps[x['id']]['spec'] for x in content_examples] if keep_specs is None else keep_specs
    keep = assign_keep(specs)
    fixed = set(fixed)
    cycles = {k: Cycle(k, ctx) for k in KEEP}
    if confirm_fit:
        cycles['confirm'] = ConfirmCycle(ctx)
    out, report = [], Counter()
    for x in sorted(content_examples, key=lambda x: key('resume', x['id'])):
        d = dumps[x['id']]
        s = d['spec']
        k = keep[s['id']]
        tag = 'fixed/' if s['id'] in fixed else None
        cut = resume_cut(d, ctx)
        if cut is None:
            report['no_cut'] += 1
            if tag:
                report[tag + 'no_cut'] += 1
            continue
        made = None
        event, = s['events']
        if confirm_fit and k == 'confirm':
            cands = cycles[k].candidates(SUB_TRIES, pre_onset(d, ctx))
        else:
            cands = ((f, f) for f in cycles[k].candidates(SUB_TRIES))
        for form, filled in cands:
            sf = surface_for(event, filled, ctx)
            if sf is None:
                report['excluded_surface'] += 1
                continue
            spec = partner_spec(s, k, sf[0], form, sf[1], sf[2])
            try:
                history, first = resume_history(d, spec, cut[0], ctx)
            except ReplayError as err:
                report[str(err)] += 1
                continue
            made = spec, history, first
            break
        if made is None:
            report['no_valid_form'] += 1
            if tag:
                report[tag + 'no_valid_form'] += 1
            continue
        spec, history, first = made
        from rtstream import p2_build
        question = ''.join(u[1] for u in p2_build.episode(spec, tok, ctx['I'], ctx['stok']).spec['units'])
        prompt = tok.apply_chat_template([dict(role='user', content=question)], add_generation_prompt=True,
                                         enable_thinking=False, tokenize=True, return_dict=False)
        prefix = [d['ids'][i] for i in first['content'] if i < cut[0]]
        out.append(dict(id=spec['id'], content_id=s['id'], keep=k, cut=cut[0], cut_rule=cut[1],
                        cut_clock=d['clock_at'][cut[0]], spec=spec, history=history,
                        prefix_text=tok.decode(prefix), prompt_token_ids=list(prompt) + prefix,
                        content_sha256=dump_digest(d), content_fixed=s['id'] in fixed))
        report[f'ok/{cut[1]}'] += 1
        if tag:
            report[f'{tag}ok/{cut[1]}'] += 1
    return out, dict(sorted(report.items()))


# Markdown in a spoken reply (resume acceptance): headings, bold, rules, list items, LaTeX.
MARKDOWN = re.compile(r"(^|\n)\s*#{1,4} |\*\*|\n---|\n- |\\boxed|\\frac|\$\$")


def resume_rows(prompts, generations, ctx):
    """CPU stage after the teacher: the bank on-policy filters, then a recovery branch row."""
    tok = ctx['tok']
    gen = {g['id']: g for g in generations}
    out, report = [], Counter()
    for p in prompts:
        g = gen.get(p['id'])
        if g is None:
            report['missing_generation'] += 1
            continue
        ids = [v for v in g['token_ids'] if v != g['im_end']]
        rest = tok.decode(ids)
        if (g['finish_reason'] != 'stop' or len(rest.split()) < 3 or '�' in rest
                or any(v >= 151643 for v in ids) or boundary(rest) != 'sentence'):
            report['filtered'] += 1
            continue
        if rows.repeats(p['prefix_text'], rest):
            report['repeats'] += 1
            continue
        if MARKDOWN.search(rest):              # a spoken continuation has no markdown
            report['markdown'] += 1
            continue
        history = p['history']
        target = [R, *ids, END]
        if len(history) + len(target) > 12288:
            report['too_long'] += 1
            continue
        s = p['spec']
        x = rows.example(dict(s, src=s['src']), history + target, [-100] * len(history) + target, 'on_policy_resume',
                         len(history))
        x['provenance'].update(pair=p['content_id'], keep=p['keep'], cut_rule=p['cut_rule'],
                               form=s['partner']['form'], surface=s['partner']['surface'], link='resume_partner',
                               content_sha256=p.get('content_sha256'))
        out.append(x)
        report['ok'] += 1
    return out, dict(sorted(report.items()))


# ---------------------------------------------------------------- length match (§10.6)

def boot_ci(vals, n=4000, seed=160):
    """build3_prefix_check.boot verbatim: the one CI for the trigger and the re-test."""
    rnd = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rnd.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return dict(mean=m, lo=bs[int(.025 * n)], hi=bs[int(.975 * n)])


def paired_ci(pairs, dropped=()):
    """Paired bootstrap of (partner - source) prefix tokens over the kept pairs, in pair (raw-file) order."""
    return boot_ci([p['partner'] - p['source'] for k, p in pairs.items() if k not in dropped])


def length_match(pairs, cap_share=.05):
    """pairs: pair id -> dict(partner=prefix tokens, source=prefix tokens, partner_id, source_id).

    If the registered paired CI excludes 0, drop whole pairs (partner and source) from the longer branch's tail
    (longest longer-branch prefix first, ties by sha256 id), the smallest number whose re-test with the same
    paired CI includes 0, up to cap_share of the pair rows (2 rows per pair). If no such number fits the cap,
    keep every row and record a documented shift."""
    paired = paired_ci(pairs)
    cap_rows = int(cap_share * 2 * len(pairs))
    result = dict(n_pairs=len(pairs), paired=paired, cap_rows=cap_rows, cap_pairs=cap_rows // 2, dropped_pairs=[],
                  dropped=[])
    if paired['lo'] <= 0 <= paired['hi']:
        return dict(result, decision='ci_includes_0')
    longer = 'source' if paired['mean'] < 0 else 'partner'
    order = sorted(pairs, key=lambda k: (-pairs[k][longer], key('length_match', pairs[k][longer + '_id'])))
    for n in range(1, cap_rows // 2 + 1):
        drop = order[:n]
        ci = paired_ci(pairs, set(drop))
        if ci['lo'] <= 0 <= ci['hi']:
            return dict(result, longer=longer, decision='dropped', after=ci, dropped_pairs=drop,
                        dropped=sorted([pairs[k]['partner_id'] for k in drop] + [pairs[k]['source_id'] for k in drop]))
    ci = paired_ci(pairs, set(order[:cap_rows // 2]))
    return dict(result, longer=longer, decision='documented_shift', at_cap=ci)


def stage_pairs(plan_dir, stage):
    """Per-pair raw prefix lengths for the accepted partners of plan/<stage>/accepted.jsonl, read as
    build3_prefix_check does (stage shards: last record per id at its first position; regen imports the pilot
    shard with setdefault), but only from shard directories with DONE.json (set-aside *.incomplete* shards are
    skipped). Returns (pairs, files used)."""
    import gzip
    import re
    plan_dir = Path(plan_dir)
    plan = b3r.load_plan(plan_dir)
    by = {p['id']: p for p in plan['partners']}
    accepted = {json.loads(line)['spec']['id'] for line in open(plan_dir/stage/'accepted.jsonl')}
    acc, used = {}, []
    for path in sorted((plan_dir/stage/'shards').glob('*/raw.jsonl.gz')):
        if not (path.parent/'DONE.json').is_file() or 'incomplete' in path.parent.name:
            continue
        used.append(path)
        for line in gzip.open(path, 'rt'):
            r = json.loads(line)
            if r['reason'] is None:
                acc[r['id']] = r
    if stage == 'regen':
        path = plan_dir/'pilot/shards/000/raw.jsonl.gz'
        used.append(path)
        for line in gzip.open(path, 'rt'):
            r = json.loads(line)
            if r['reason'] is None:
                acc.setdefault(r['id'], r)
    acc = {k: v for k, v in acc.items() if k in accepted}
    missing = accepted - set(acc)
    want = {(by[i]['partner']['source_id'], by[i]['partner']['source_sample_seed']): i for i in acc}
    head = re.compile(r'^\{"id":"([^"]+)","attempt":(\d+),"sample_seed":(\d+),"reason":null,')
    src = {}
    for path in b3r.SOURCE_RAW:
        used.append(path)
        for line in gzip.open(path, 'rt'):
            m = head.match(line)
            if m and (m[1], int(m[3])) in want:
                src[want[m[1], int(m[3])]] = json.loads(line)['dump']
    pairs = {}
    for pid, r in acc.items():
        if pid not in src:
            continue
        a, s = b3r.first_payload(r['dump']), b3r.first_payload(src[pid])
        if a is not None and s is not None:
            pairs[pid] = dict(partner=a, source=s, partner_id=pid, source_id=by[pid]['partner']['source_id'])
    return pairs, dict(files=[str(p) for p in used], accepted=len(accepted), missing_raw=sorted(missing))
