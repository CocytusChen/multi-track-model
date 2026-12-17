"""Build 3 step 5, check-in side (CPU): plan §1b items 5-7 and the §1c v3 relabel (design note §5-§8.5).

Sources are the 451 rule-B check-in traces of checkin_p2/build/scratch/wait.jsonl.gz (B36, rejoined by
checkin_p2_sources.wait_sources) and the frozen build_b2 check-in block (3,521 rows).

  wait_checkin  cue (v4 train ask_wait / will_continue) appended to the pause-onset delivery, the teacher's
                check-in kept: S SURVIVE < 8 s, WINDOW 8-10 s, OVERDUE 10-12 s, SURVIVE after it (v3 B1).
  twin_wc       +180 will_continue twins (p2.twin) on implicit traces; MASKED at >= 8 s in the window.
  b2            300 dont_respond twins; strict: SURVIVE through the whole window, no ack, no check-in.
  relabel       build_b2 twin and rule_A rows: S MASKED at >= 8 s in the B1 window (v3: no total silence).

v4 acknowledgements: the approved phrase list (ack_phrases.json) gives odd-parity
question-form wait_checkin rows an ack-then-silence (insert_ack); without the list they are flagged ack_pending.
"""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import random
import re

from analysis.exp02 import build3_regen as b3r, checkin_p2_build as cb, decision_head_h1 as h1
from analysis.exp02 import timing_policy as policy
from analysis.exp02.build3_suites import V4_ACK, brief_wait_ack, question_form
from analysis.exp02.mix_export_eval import normalize
from analysis.exp02.rl_eot_calibration import rows

RATE = policy.RATE
B2_MIX_SHA = '951b7ba803c842d3625c602178bc557ce7f62232a5f2e3967cad9d6a4088a69c'
BUILD_MANIFEST_SHA = 'b3887a2e4906360d867c826efd2cb041d0770deae86627151bbce91c3aa4a7b3'
B2_HELDOUT_CUES_SHA = '9c9a258248ea029f54a0c5043293dc01468bef687d631e3590b98db66930e84b'
FAMILY = {'implicit': 'ask_wait', 'thinking_pause': 'will_continue'}
TWIN_WC, B2_ROWS = 180, 300
BLOCK_PARTS = ('checkin', 'twin', 'rule_A', 'after', 'null')


def key(tag, ident):
    return hashlib.sha256(f'build3_build/{tag}/{ident}'.encode()).hexdigest()


def parity(row_id):
    """v4 §3: odd sha256(row id) = ack-then-silence."""
    return int(hashlib.sha256(row_id.encode()).hexdigest(), 16) % 2


def pinned_file(path, digest):
    if b3r.sha(path) != digest:
        raise ValueError(f'Pinned input changed: {path}')
    return path


def load_wait(timing):
    files = json.loads(pinned_file(timing/'checkin_p2/build/manifest.json', BUILD_MANIFEST_SHA).read_text())['files']
    path = timing/'checkin_p2/build/scratch/wait.jsonl.gz'
    pinned_file(path, files['checkin_p2/build/scratch/wait.jsonl.gz'])
    checkin, rule_a = {}, {}
    for tr, row, clock in rows(path):
        (checkin if clock is not None else rule_a)[row['item']] = (tr, row, clock)
    if len(checkin) != 451 or len(rule_a) != 1005:
        raise ValueError(f'Unexpected B36 wait traces {len(checkin)}/{len(rule_a)}')
    return checkin, rule_a


def load_block(timing):
    """The build_b2 check-in block, in mix order (k = 2 draws as frozen)."""
    path = pinned_file(timing/'checkin_p2/build_b2/mix.jsonl.gz', B2_MIX_SHA)
    block = [r for batch in rows(path) for r in batch if r.get('part') in BLOCK_PARTS]
    counts = Counter(r['part'] for r in block)
    if counts != Counter(checkin=902, twin=902, rule_A=815, after=451, null=451):
        raise ValueError(f'Unexpected build_b2 block {counts}')
    return block


def old_heldout_pattern(timing):
    held = json.loads(pinned_file(timing/'checkin_p2/build_b2/heldout_cues.json', B2_HELDOUT_CUES_SHA).read_text())
    return cb.wording_pattern(set(held))


def cue_pool(family, ex, old_pattern):
    words = b3r.load_wordings()
    pool, blocked = [], []
    for cue in words['train'][family]:
        if b3r.violations(cue, cue, ex) or old_pattern.search(normalize(cue)):
            blocked.append(cue)
        else:
            pool.append(cue)
    random.Random(f'build3_build/cues/{family}').shuffle(pool)
    return pool, blocked


class Cues:
    def __init__(self, ex, old_pattern):
        self.pools, self.blocked, self.at = {}, {}, Counter()
        for f in ('ask_wait', 'will_continue', 'dont_respond'):
            self.pools[f], self.blocked[f] = cue_pool(f, ex, old_pattern)
        self.used = defaultdict(Counter)

    def next(self, family):
        pool = self.pools[family]
        cue = pool[self.at[family] % len(pool)]
        self.at[family] += 1
        self.used[family][cue] += 1
        return cue


# ---------------------------------------------------------------- traces

def cue_checkin(trace, cue, family, tok, markers):
    """p2.twin's cue insertion into the pause-onset delivery, keeping the check-in and every clock."""
    spec, ids = trace['spec'], trace['ids']
    start, stop = policy.wait_window(spec)
    payload = tok.encode(' ' + cue, add_special_tokens=False)
    arrivals = [list(a) for a in trace['arrivals']]
    onset, = (a for a in arrivals if a[0] == start and a[1] == 0)
    marker, = (i for i, t in enumerate(trace['clock_at']) if t == start and ids[i] in markers.in_d.values())
    insert = marker + 1 + onset[3]
    onset[3] += len(payload)
    edited = dict(trace, arrivals=arrivals)
    for k, extra in (('ids', payload), ('roles', ['env'] * len(payload)), ('clock_at', [start] * len(payload))):
        edited[k] = trace[k][:insert] + extra + trace[k][insert:]
    units = [list(u) for u in spec['units']]
    units[onset[2]][1] += ' ' + cue
    edited['spec'] = dict(spec, units=units, wait_rule='A', wait_cat=family, wait_cue=cue)
    if policy.wait_window(edited['spec']) != (start, stop):
        raise ValueError('Window moved')
    back = [x for i, x in enumerate(edited['ids']) if not insert <= i < insert + len(payload)]
    if back != ids or edited['roles'][insert - 1] != 'env':
        raise ValueError('Cue insertion is not a pure env insertion')
    return edited, insert, len(payload)


def wait_checkin_row(trace, base, cue, family, rid, tok, markers, positions, p2):
    """base: the frozen build_b2 check-in row of this item (labels with B36's D2 masks)."""
    if base['input_ids'] != trace['ids']:
        raise ValueError(f'{rid}: build_b2 check-in row differs from its trace')
    edited, insert, n = cue_checkin(trace, cue, family, tok, markers)
    start, stop = policy.wait_window(edited['spec'])
    points = positions(edited)
    converted, _ = p2.convert(edited, markers, points)
    converted = p2.checkin_exception(points, converted, start, stop)
    labels = base['labels'][:insert - 1] + [-100] * n + base['labels'][insert - 1:]
    if len(labels) != len(edited['ids']) or labels.count(markers.r) != 2:
        raise ValueError(f'{rid}: check-in and answer CE expected')
    opening = [(p, c) for p, c in zip(points, converted, strict=True) if p['is_opening'] and start <= p['clock'] < stop]
    if len(opening) != 1 or opening[0][1][2] != h1.WINDOW or not 8 * RATE <= opening[0][0]['clock'] - start <= 10 * RATE:
        raise ValueError(f'{rid}: check-in not a WINDOW target in [8, 10] s')
    for p, c in zip(points, converted, strict=True):
        if start <= p['clock'] < stop and p['clock'] - start < 8 * RATE and c[2] != h1.SURVIVE:
            raise ValueError(f'{rid}: non-SURVIVE target before 8 s')
    # Outside the window the targets equal the frozen plain-pause row's (indices shifted by the cue).
    shift = {i: i + n if i >= insert else i for i in range(len(trace['ids']) + 1)}
    frozen = {shift[p[0]]: p[2] for p in base['positions']}
    for p, c in zip(points, converted, strict=True):
        if not start <= p['clock'] < stop + 12 * RATE and frozen.get(p['index'], c[2]) != c[2]:
            raise ValueError(f'{rid}: target changed outside the window')
    row = dict(id=rid, item=base['item'], kind='wait_checkin', part='wait_checkin', input_ids=edited['ids'],
               labels=labels, positions=[list(c) for c in converted], family=family, cue=cue,
               silence=[start, stop], checkin_index=edited['ids'].index(markers.r, insert))
    d2 = cb.mask_d2(row, points, (start, stop))
    return row, d2, edited


class AckFallback(ValueError):
    """The ack cannot be inserted without moving the check-in: the row keeps pure silence (parity exception)."""


def ack_index(row_id, n):
    """Frozen assignment (ack_phrases.json): int(sha256(row id), 16) // 2 % n."""
    return int(hashlib.sha256(row_id.encode()).hexdigest(), 16) // 2 % n


def insert_ack(row, edited, ack, tok, markers, positions, p2):
    """v4 ack-then-silence (design §5): [r] <ack> [/] right after the cue delivery at the window start; the
    sleep block before the check-in is re-rendered with policy.sleep_timers so the check-in keeps its exact clock.
    The whole episode is replayed with the EpisodeMachine against the frozen arrivals (build3_repairs.clamp_trace
    pattern). CE on the ack; S MASKED at the ack opening; the check-in stays WINDOW in [8, 10] s."""
    from analysis.exp02 import build3_repairs as br
    from rtstream.machine import EpisodeMachine
    ids, roles, clk = edited['ids'], edited['roles'], edited['clock_at']
    start, stop = policy.wait_window(edited['spec'])
    c = row['checkin_index']
    onset, = (x for x in edited['arrivals'] if x[0] == start and x[1] == 0)
    marker, = (i for i, t in enumerate(clk) if t == start and ids[i] in markers.in_d.values())
    a = marker + 1 + onset[3]
    if any(roles[i] == 'env' and ids[i] in markers.in_d.values() for i in range(a, c)):
        raise AckFallback('input_before_checkin')
    sleeps = {markers.sleep, *markers.sleep_k.values()}
    window_model = [i for i in range(a, c) if roles[i] == 'model']
    # Keep every window token before the final sleep run (thoughts etc. move later by the ack's steps); only the
    # final sleep run before the check-in is re-rendered.
    split = len(window_model)
    while split and ids[window_model[split - 1]] in sleeps:
        split -= 1
    kept, trail = window_model[:split], window_model[split:]
    if not trail:
        raise AckFallback('no_sleep_before_checkin')
    sleep_ce = {row['labels'][i - 1] != -100 for i in trail}
    if len(sleep_ce) > 1:
        raise AckFallback('mixed_sleep_ce')
    sleep_ce = sleep_ce.pop() if sleep_ce else False
    ack_ids = [markers.r] + tok.encode(' ' + ack, add_special_tokens=False) + [markers.end]
    n = edited['prompt_len']
    before = [ids[i] for i in range(n, a) if roles[i] == 'model']
    after = [ids[i] for i in range(c, len(ids)) if roles[i] == 'model']
    arrivals = br.arrivals_of(edited, markers)

    def run(model, horizon):
        m = EpisodeMachine(markers, arrivals, horizon)
        for t in model:
            m.pending_env(hard_horizon=True)
            if m.done:
                raise AckFallback('episode_ended_early')
            m.on_model(t)
        return m

    kept_ids = [ids[i] for i in kept]
    probe = run(before + ack_ids + kept_ids, edited['clock'])
    delay = clk[c] - probe.tl.clock
    if delay < 11:
        raise AckFallback('no_room_for_sleep')
    timers, actual = policy.sleep_timers(delay)
    if actual != delay:
        raise AckFallback('inexact_sleep_splice')
    new_sleeps = [markers.sleep_k[t] for t in timers]
    m = run(before + ack_ids + kept_ids + new_sleeps + after, edited['clock'])
    m.pending_env(hard_horizon=True)
    tl = m.tl
    tl.check_timing()
    tl.check_causality()
    if not m.done or tl.clock != edited['clock'] or m.nxt != len(arrivals):
        raise AckFallback('incomplete_replay')
    tm = [x for x, r in enumerate(tl.roles) if r == 'model']
    k0 = tm[len(before)]
    if tl.ids[k0] != markers.r or tl.clock_at[k0] != start:
        raise AckFallback('ack_not_at_window_start')
    nk = len(before) + len(ack_ids) + len(kept) + len(new_sleeps)
    kc = tm[nk]
    if (tl.ids[kc] != markers.r or tl.clock_at[kc] != clk[c] or
            [(tl.ids[x], tl.clock_at[x]) for x in tm[nk:]] != [(ids[x], clk[x]) for x in range(c, len(ids)) if roles[x] == 'model']):
        raise AckFallback('checkin_or_later_tokens_moved')
    # Frozen prefix up to the cue, the rendered ack + window, then the frozen tail from the check-in on (model tokens
    # and clocks identical; B30's own <now> check points and input buckets kept, as checkin_p2_splice.replay allows).
    new = dict(edited, ids=ids[:a] + tl.ids[k0:kc] + ids[c:], roles=roles[:a] + tl.roles[k0:kc] + roles[c:],
               clock_at=clk[:a] + tl.clock_at[k0:kc] + clk[c:])
    new.pop('kinds', None)
    try:
        from analysis.exp02 import checkin_p2_splice as sp
        sp.replay(new, markers)
    except (ValueError, AssertionError) as err:
        raise AckFallback('replay_' + str(err).split(' at ')[0][:30])
    nids, nroles, nclk = new['ids'], new['roles'], new['clock_at']
    model_idx = [x for x in range(a, len(nids)) if nroles[x] == 'model']
    ack_span = model_idx[:len(ack_ids)]
    kept_span = model_idx[len(ack_ids):len(ack_ids) + len(kept)]
    sleep_span = model_idx[len(ack_ids) + len(kept):len(ack_ids) + len(kept) + len(new_sleeps)]
    c2 = a + (kc - k0)
    if nids[c2:] != ids[c:] or nids[c2] != markers.r:
        raise AckFallback('tail_alignment')
    # labels: prefix as the row; CE on the ack; new sleeps as the old window sleeps; the rest shifted
    shift = c2 - c
    mask = [row['labels'][x - 1] != -100 if 0 < x < a else False for x in range(len(nids))]
    for x in ack_span:
        mask[x] = True
    for x in sleep_span:
        mask[x] = sleep_ce
    for x, y in zip(kept_span, kept, strict=True):
        mask[x] = row['labels'][y - 1] != -100
    for x in range(c, len(ids)):
        mask[x + shift] = row['labels'][x - 1] != -100
    labels = [nids[x + 1] if x + 1 < len(nids) and mask[x + 1] else -100 for x in range(len(nids))]
    points = positions(new)
    converted, _ = p2.convert(new, markers, points)
    ack_r = ack_span[0]
    plain = [dict(p, is_opening=False) if p['index'] == ack_r else p for p in points]
    converted = p2.checkin_exception(plain, converted, start, stop)
    converted = [(*c_[:2], h1.MASKED, -1, c_[4]) if p['index'] == ack_r else c_ for p, c_ in zip(points, converted)]
    if not any(p['index'] == ack_r for p in points):
        raise AckFallback('no_decision_point_at_ack')
    target = {p[0]: p[2] for p in converted}
    if target.get(c2) != h1.WINDOW or not 8 * RATE <= nclk[c2] - start <= 10 * RATE:
        raise AckFallback('checkin_not_window')
    for p, cv in zip(points, converted):
        if start <= p['clock'] < stop and p['clock'] - start < 8 * RATE and p['index'] != ack_r and cv[2] != h1.SURVIVE:
            raise AckFallback('non_survive_before_8s')
    old = {q[0] + shift: q[2] for q in row['positions'] if q[0] >= c}
    if any(old.get(q[0], q[2]) != q[2] for p, q in zip(points, converted) if q[0] >= c2 and p['clock'] >= stop):
        raise AckFallback('target_changed_after_window')
    out = dict(row, input_ids=nids, labels=labels, positions=[list(x) for x in converted], checkin_index=c2,
               ack=ack, ack_index=ack_r)
    out.pop('ack_pending', None)
    d2 = cb.mask_d2(out, points, (start, stop))
    return out, d2


def twin_row(trace, base, cue, family, rid, part, tok, markers, positions, p2, audit):
    edited = p2.twin(trace, cue, tok, markers)
    if part == 'b2':
        edited['spec'] = dict(edited['spec'], wait_cat='dont_respond')
    row = dict(base, id=rid, input_ids=edited['ids'], labels=[], cue=cue, family=family)
    row.pop('pair', None)
    row = cb.label_row(edited, row, 'twin', markers, positions, audit, silence=policy.wait_window(edited['spec']))
    row.update(kind=part, part=part)
    row.pop('checkin_index', None)
    return row, edited


def mask_after_8s(row, trace, positions):
    """v3 relabel (B1 cue windows): S MASKED at >= 8.00 s after the window start; SURVIVE before."""
    start, stop = policy.wait_window(trace['spec'])
    points = positions(trace)
    if [p['index'] for p in points] != [p[0] for p in row['positions']]:
        raise ValueError(f"{row['id']}: positions do not join their trace")
    n = 0
    out = []
    for p, pos in zip(points, row['positions'], strict=True):
        pos = list(pos)
        if start <= p['clock'] < stop:
            if p['is_opening']:
                raise ValueError(f"{row['id']}: opening inside an S-only cue window")
            if pos[2] != h1.SURVIVE:
                raise ValueError(f"{row['id']}: non-SURVIVE target in the cue window")
            if p['clock'] - start >= 8 * RATE:
                pos[2], pos[3] = h1.MASKED, -1
                n += 1
        out.append(pos)
    return dict(row, positions=out), n


def strata_pick(items, count, strata, tag):
    """Largest remainders over strata, then sha256 order within each stratum."""
    groups = defaultdict(list)
    for it in items:
        groups[strata(it)].append(it)
    total = len(items)
    quota = {k: count * len(v) // total for k, v in groups.items()}
    for k in sorted(groups, key=lambda k: (-(count * len(groups[k]) % total), k))[:count - sum(quota.values())]:
        quota[k] += 1
    out = []
    for k in sorted(groups):
        out += sorted(groups[k], key=lambda it: key(tag, it))[:quota[k]]
    return sorted(out)


# ---------------------------------------------------------------- build

def build(timing, tok, markers, positions, ex, acks=None):
    """acks: the approved ack phrase texts (build3_build checks the approval), or None (rows flagged ack_pending)."""
    from smodel import joint_head_checkin_p2 as p2
    checkin, rule_a = load_wait(timing)
    block = load_block(timing)
    cues = Cues(ex, old_heldout_pattern(timing))
    audit = dict(families=defaultdict(Counter), d2_masked=Counter(), raw_hits=defaultdict(Counter))
    base = {r['item']: r for r in block if r['part'] == 'checkin'}
    report = dict(masked=Counter(), d2=Counter(), ack_pending=[], question_form=Counter(), acks=Counter(),
                  ack_exceptions=Counter())

    # relabel the frozen block (rule_A and twin rows), keeping the frozen order and draws
    twin_traces, relabelled = {}, []
    for r in block:
        if r['part'] == 'rule_A':
            tr = rule_a[r['item']][0]
            if tr['ids'] != r['input_ids']:
                raise ValueError(f"{r['id']}: rule_A trace mismatch")
            r, n = mask_after_8s(r, tr, positions)
            report['masked']['rule_A'] += n
        elif r['part'] == 'twin':
            k = (r['item'], r['cue'])
            if k not in twin_traces:
                twin_traces[k] = p2.twin(checkin[r['item']][0], r['cue'], tok, markers)
            tr = twin_traces[k]
            if tr['ids'] != r['input_ids']:
                raise ValueError(f"{r['id']}: twin trace mismatch")
            r, n = mask_after_8s(r, tr, positions)
            report['masked']['twin'] += n
        relabelled.append(r)

    new = []
    items = sorted(checkin)
    for item in items:                                     # item 5
        tr, _, clock = checkin[item]
        family = FAMILY[tr['spec']['wait_cat']]
        cue = cues.next(family)
        rid = f'{item}#wcheckin'
        row, d2, edited = wait_checkin_row(tr, base[item], cue, family, rid, tok, markers, positions, p2)
        report['d2']['wait_checkin'] += d2
        if question_form(cue):
            report['question_form'][family] += 1
            if parity(rid):
                if acks is None:
                    row['ack_pending'] = True
                    report['ack_pending'].append(rid)
                else:
                    ack = acks[ack_index(rid, len(acks))]
                    try:
                        row, d2 = insert_ack(row, edited, ack, tok, markers, positions, p2)
                        report['acks'][ack] += 1
                        report['d2']['wait_checkin_ack'] += d2
                    except AckFallback as err:
                        row['ack_exception'] = str(err)
                        report['ack_exceptions'][str(err)] += 1
        new.append(row)
    implicit = [i for i in items if checkin[i][0]['spec']['wait_cat'] == 'implicit']
    for item in strata_pick(implicit, TWIN_WC, lambda i: checkin[i][0]['spec']['task'], 'twin_wc'):   # item 6
        tr = checkin[item][0]
        row, edited = twin_row(tr, base[item], cues.next('will_continue'), 'will_continue', f'{item}#twin_wc',
                               'twin_wc', tok, markers, positions, p2, audit)
        row, n = mask_after_8s(row, edited, positions)
        report['masked']['twin_wc'] += n
        new.append(row)
    pick = strata_pick(items, B2_ROWS, lambda i: (checkin[i][0]['spec']['task'], checkin[i][0]['spec']['wait_cat']), 'b2')
    for item in pick:                                       # item 7
        tr = checkin[item][0]
        row, edited = twin_row(tr, base[item], cues.next('dont_respond'), 'dont_respond', f'{item}#b2', 'b2',
                               tok, markers, positions, p2, audit)
        start, stop = policy.wait_window(edited['spec'])
        if any(p[2] != h1.SURVIVE for p, q in zip(row['positions'], positions(edited)) if start <= q['clock'] < stop):
            raise ValueError(f"{row['id']}: B2 window not strict SURVIVE")
        new.append(row)
    report['d2'].update({f'label_row/{k}': v for k, v in audit['d2_masked'].items()})
    report.update(cue_pools={f: len(p) for f, p in cues.pools.items()},
                  cue_blocked={f: b for f, b in cues.blocked.items()},
                  cues_used={f: len(u) for f, u in cues.used.items()},
                  cue_usage={f: dict(sorted(u.items())) for f, u in cues.used.items()},
                  twin_wc_items=len([r for r in new if r['part'] == 'twin_wc']),
                  b2_items=len([r for r in new if r['part'] == 'b2']))
    return relabelled, new, report


# ---------------------------------------------------------------- v4 ack phrase list (for review)

ACK_PREFIXES = ('ok', 'okay', 'sure', 'sure thing', 'of course', 'no problem', 'absolutely', 'all right',
                'alright', 'yes', 'yeah')
ACK_CORES = ('i ll hold', 'i ll hold on', 'i ll hold here', 'i ll hold on here', 'i ll wait', 'i ll wait here',
             'i ll be here', 'i ll be right here', 'i m here', 'i m right here', 'take your time', 'no rush',
             'go ahead', 'whenever you re ready', 'let me know when you re ready')
ACK_INTERJECTIONS = ('sure thing', 'of course', 'no problem', 'ok', 'okay', 'sure', 'absolutely', 'all right',
                     'alright')


def surface(phrase):
    text = phrase
    for a, b in (("i ll", "I'll"), ("i m", "I'm"), ("you re", "you're")):
        text = re.sub(rf'\b{a}\b', b, text)
    return text[:1].upper() + text[1:]


OMITTED = ("i ll wait on", "i ll wait on here")    # Formula-legal but unidiomatic.


def ack_phrases(ex=None):
    """Mechanical expansion of the V4_ACK formula's alternatives: every core alone, every interjection alone,
    and prefix + ", " + core (prefixes not repeated as interjection cores). No added words; apostrophes,
    capitals, a comma after the prefix and a final period only. Kept only if brief_wait_ack accepts it, V4_ACK
    fullmatches it, it has <= 7 words, no digit and no exclusion hit (build3_regen.violations); the rest are
    returned as rejected with the reason."""
    from analysis.exp02 import null_v2
    if ex is None:
        ex = b3r.exclusions(b3r.load_wordings())
    raw = [(None, c) for c in ACK_CORES + ACK_INTERJECTIONS]
    raw += [(p, c) for p, c in itertools.product(ACK_PREFIXES, ACK_CORES)]
    out, seen, rejected = [], set(), []
    for p, c in raw:
        text = surface(c) + '.' if p is None else surface(p) + ', ' + surface(c)[:1].lower() + surface(c)[1:] + '.'
        if text.startswith(('Ok,', 'Ok.')):
            text = 'OK' + text[2:]
        text = text.replace(", i'll", ", I'll").replace(", i'm", ", I'm")
        if text in seen:
            continue
        seen.add(text)
        why = []
        if not brief_wait_ack(text):
            why.append('brief_wait_ack')
        if not V4_ACK.fullmatch(null_v2.normalize(null_v2.clean(text))):
            why.append('V4_ACK')
        if re.search(r'\d', text) or null_v2.words(text) > 7:
            why.append('length_or_digit')
        why += b3r.violations(text, text, ex)
        if why:
            rejected.append(dict(text=text, why=why))
            continue
        out.append(dict(text=text, formula=c if p is None else f'{p} {c}', words=null_v2.words(text)))
    return out, rejected
