"""Build 3 step 5, plan §1c label repairs on the full N1d (CPU). Design note §8, (A11-A13, A21).

Per conflict (b38/N1d/conflict_causes.json, 644 at CE [r] tokens with an S SURVIVE target):
  null remark   the null-v2 CE violations get the build_b2 silence splice (checkin_p2_splice.render/replay),
                generalised to every N1d streaming row (D2 rows included: the pre-cut D2 set must not grow);
                the other null-remark conflicts are v2-acceptable openings: S MASKED.
  short silence clamp: [sleep k] timers before the teacher [r] so that it falls in the policy window; the whole
                episode is replayed with rtstream's EpisodeMachine against the frozen arrivals and the row is
                repacked; required: the [r] target becomes WINDOW, nothing before the clamp changes, no input
                after the opening. Otherwise S MASKED.
  mid-thought, correction-not-final, no-active-R, mid-sentence: S MASKED at the [r] (CE kept).
I2 (late first openings): recounted only (A12: stop and report if the count is far from 21; I2 rows are never
edited by this module).
"""
from collections import Counter, defaultdict
import json
import math

from analysis.exp02 import checkin_p2_splice as sp, decision_head_h1 as h1, null_v2, timing_policy as policy
from analysis.exp02.rl_eot_calibration import rows
from rtstream.machine import Arrival, EpisodeMachine
from rtstream.p3_data import labels

N1D_MIX_SHA = '45d81d5f453296bb8c5873f8f5cddc6c7c3240e25583a4b3177158773267d65a'
CAUSES_SHA = '24e4271b1ac5f94d76b13d5024c39c4eb96b1b39a2403e6e785745bbae8e0b8a'
MASK_CAUSES = ('native mid-thought', 'correction not final', 'no active R state', 'mid-sentence')
CLAMP_TRIES = 3
I2_DOC, I2_TOLERANCE = 21, .2
I2_LATE = 70          # > R start + 1.4 s on the teacher clock


def pinned(path, digest):
    from analysis.exp02 import build3_regen as b3r
    if b3r.sha(path) != digest:
        raise ValueError(f'Pinned input changed: {path}')
    return path


def load_n1d(timing):
    return list(rows(pinned(timing/'b38/N1d/mix.jsonl.gz', N1D_MIX_SHA)))


def load_cases(timing):
    data = json.loads(pinned(timing/'b38/N1d/conflict_causes.json', CAUSES_SHA).read_text())
    cases = data['cases']['N1d']
    if len(cases) != 644:
        raise ValueError(f'Unexpected conflict count {len(cases)}')
    return cases


def join(timing, batches):
    """(b, i) -> trace for every N1d streaming, branch and rollout row (rejoined B30 sources)."""
    wanted = {(r['kind'], r['id']): (b, i) for b, batch in enumerate(batches) for i, r in enumerate(batch)
              if r['kind'] != 'chat'}
    out = {}
    for key, tr in rows(timing/'checkin_p2/build/scratch/sources.jsonl.gz'):
        slot = wanted.get(tuple(key))
        if slot is None or 'roles' not in tr:
            continue
        b, i = slot
        if tr['ids'] != batches[b][i]['input_ids']:
            raise ValueError(f'Source token mismatch {key}')
        out[slot] = tr
    return out


# ---------------------------------------------------------------- repack (N1d streaming rows)

def repack(row, tr, markers, positions, resume=None):
    """checkin_p2_splice.repack for N1d rows: no kl_indices, pre-existing D2 tolerated (checked by the caller)."""
    points = positions(tr)
    converted, _ = sp.p2.convert(tr, markers, points)
    if resume is not None:
        j, = (j for j, p in enumerate(points) if p['index'] == resume and p['at_wake'] and p['is_opening'])
        window = 1 + max(p[3] for p in converted)
        converted[j] = (*converted[j][:2], h1.WINDOW, window, -1)
    model = [role == 'model' and i >= tr['prompt_len'] for i, role in enumerate(tr['roles'])]
    return dict(row, input_ids=tr['ids'], labels=labels(tr['ids'], model),
                positions=list(map(list, converted))), points


def d2_set(points, row_labels, upto=None):
    return {p['index'] for p in sp.b36.no_open_targets(points, row_labels, (0, 0))
            if upto is None or p['index'] < upto}


# ---------------------------------------------------------------- null-v2 splice (A11)

def null_scan(batches, traces, tok, markers):
    hits, counts, branch_ce, rollout = {}, Counter(), [], []
    for (b, i), tr in sorted(traces.items()):
        row = batches[b][i]
        after, result = sp.detect(row, tr, tok, markers)
        counts[f"{row['kind']}/rows"] += 1
        if not result['v2']:
            continue
        counts[f"{row['kind']}/v2"] += 1
        bad = [o for o in result['openings'] if not o['exempt'] and o['ce']]
        if row['kind'] == 'streaming' and bad:
            hits[b, i] = result, bad[0]
        elif row['kind'] == 'branch' and bad:
            branch_ce.append(row['id'])
        elif row['kind'] == 'rollout':
            rollout.append(row['id'])
        else:
            counts[f"{row['kind']}/v2_without_ce"] += 1
    return hits, dict(counts), branch_ce, rollout


def splice(row, tr, result, opening, tok, markers, positions):
    _, start, _ = result['windows'][0]
    cut = opening['index']
    edited, timers, resume = sp.render(tr, opening, start, markers)
    buckets = sp.replay(edited, markers)
    packed, points = repack(row, edited, markers, positions, resume)
    before = d2_set(positions(tr), row['labels'], cut)
    if (packed['labels'][:cut - 1] != row['labels'][:cut - 1]
            or any(edited[k][:cut] != tr[k][:cut] for k in ('ids', 'roles', 'clock_at'))
            or any(p[2] != h1.SURVIVE for p in packed['positions']
                   if cut <= p[0] < (resume or len(edited['ids'])))
            or d2_set(points, packed['labels']) - before
            or sp.detect(packed, edited, tok, markers)[1]['v2']):
        raise ValueError(f"Invalid splice {row['id']}")
    return packed, edited, dict(cut=cut, start=start, timers=list(timers), resume_index=resume,
                                reason=opening['reason'], input_bucket_diffs=buckets, d2_pre_cut=len(before))


# ---------------------------------------------------------------- clamp (short silence)

def arrivals_of(tr, markers):
    sizes = Counter()
    for clock, _, _, size, *_ in tr['arrivals']:
        sizes[clock] += size
    main = policy.main_arrivals(tr['arrivals'])[-1][0]
    seq, clocks = tr['ids'], tr['clock_at']
    inputs = set(markers.in_d.values())
    out = [Arrival(clocks[i], seq[i + 1:i + 1 + sizes.pop(clocks[i])], clocks[i] == main)
           for i, t in enumerate(seq) if t in inputs]
    if any(sizes.values()):
        raise ValueError('Missing scheduled input')
    return out


def clamp_trace(tr, j, delay, markers):
    """Insert sleep timers (>= delay steps) before the model token j and replay the whole episode."""
    timers, actual = policy.sleep_timers(delay)
    n = tr['prompt_len']
    model = []
    for i in range(n, len(tr['ids'])):
        if tr['roles'][i] == 'model':
            if i == j:
                model += [markers.sleep_k[t] for t in timers]
            model.append(tr['ids'][i])
    arrivals = arrivals_of(tr, markers)
    m = EpisodeMachine(markers, arrivals, tr['clock'] + actual)
    for t in model:
        m.pending_env(hard_horizon=True)
        if m.done:
            raise ValueError('episode ended early')
        m.on_model(t)
    m.pending_env(hard_horizon=True)
    tl = m.tl
    tl.check_timing()
    tl.check_causality()
    if not m.done or tl.clock != tr['clock'] + actual or m.nxt != len(arrivals):
        raise ValueError('incomplete clamp replay')
    # The frozen prefix is kept token for token (B30 input buckets may differ from a fresh render, as in
    # checkin_p2_splice.replay); the rendered tail starts at the first inserted [sleep].
    before = sum(r == 'model' for r in tr['roles'][n:j])
    seen, jj = 0, None
    for x, r in enumerate(tl.roles):
        if r == 'model':
            if seen == before:
                jj = x
                break
            seen += 1
    if jj is None or tl.clock_at[jj] != tr['clock_at'][j] or tl.ids[jj] != markers.sleep_k[timers[0]]:
        raise ValueError('prefix changed')
    edited = dict(tr, clock=tl.clock, ids=tr['ids'][:j] + tl.ids[jj:], roles=tr['roles'][:j] + tl.roles[jj:],
                  clock_at=tr['clock_at'][:j] + tl.clock_at[jj:])
    edited.pop('kinds', None)
    sp.replay(edited, markers)
    old = [(t, c + actual) for t, r, c in zip(tr['ids'][j:], tr['roles'][j:], tr['clock_at'][j:]) if r == 'model']
    new = [(t, c) for t, r, c in zip(edited['ids'][j:], edited['roles'][j:], edited['clock_at'][j:]) if r == 'model']
    if new[len(timers):] != old:
        raise ValueError('model tokens moved by other than the delay')
    k = next(i for i in range(j, len(edited['ids'])) if edited['roles'][i] == 'model'
             and edited['ids'][i] == tr['ids'][j] and edited['clock_at'][i] == tr['clock_at'][j] + actual)
    return edited, k, timers, actual


def clamp(row, tr, case, markers, positions):
    j = case['index']
    if tr['ids'][j] != markers.r or tr['roles'][j] != 'model' or tr['clock_at'][j] != case['clock']:
        raise ValueError(f"{row['id']}: case does not point at its [r]")
    if policy.crosses_input(tr['arrivals'], case['clock'], tr['clock'] + 1):
        return None, 'input_after_opening'
    base = max(1, math.ceil((case['if_listening_s'] or 0) * policy.RATE))
    before = d2_set(positions(tr), row['labels'], j)
    why = 'not_window'
    for attempt in range(CLAMP_TRIES):
        try:
            edited, k, timers, actual = clamp_trace(tr, j, base + attempt * 10, markers)
        except (ValueError, AssertionError) as err:
            why = 'replay_' + str(err).split(' at ')[0][:30]
            continue
        packed, points = repack(row, edited, markers, positions)
        target = {p[0]: p[2] for p in packed['positions']}.get(k)
        if target != h1.WINDOW:
            why = f'target_{target}'
            continue
        if d2_set(points, packed['labels']) - before - {k}:
            why = 'd2_introduced'
            continue
        if packed['labels'][:j - 1] != row['labels'][:j - 1]:
            why = 'labels_before_changed'
            continue
        return (packed, edited, dict(index=j, new_index=k, timers=list(timers), delay=actual)), 'clamped'
    return None, why


# ---------------------------------------------------------------- masks

def mask_at(row, index):
    out, hit = [], 0
    for p in row['positions']:
        p = list(p)
        if p[0] == index:
            if p[2] != h1.SURVIVE:
                raise ValueError(f"{row['id']}: masking a non-SURVIVE target at {index}")
            p[2], p[3] = h1.MASKED, -1
            hit += 1
        out.append(p)
    if hit != 1:
        raise ValueError(f"{row['id']}: {hit} positions at {index}")
    return dict(row, positions=out)


# ---------------------------------------------------------------- I2 recount (A12)

I2_STREAMING_PINNED = 6        # no I2 edits; the build stops if this recount changes
I2_DECISION = 'no edits '
BRANCH_SUFFIXES = ('#slbranch', '#branch_long', '#branch')
BRANCH_PAIR_STEPS = 51         # one [sleep 5] + <wake 5> pair: 5 ticks of 10 steps + the sleep token's step


def late_states(tr, labels_eot):
    """(R state start, index of its first opening) for every R state whose first opening is > 1.4 s late."""
    opens = [i for i, (t, r) in enumerate(zip(tr['ids'], tr['roles'])) if r == 'model' and t == policy.R_ID]
    out, n = [], 0
    for st in policy.states(tr['spec'], tr['arrivals'], labels_eot, end=tr['clock'], threshold=.5):
        if st.kind != 'R':
            continue
        n += 1
        stop = st.stop if st.stop is not None else tr['clock'] + 1
        j = next((j for j in opens if st.start <= tr['clock_at'][j] < stop), None)
        if j is not None and tr['clock_at'][j] - st.start > I2_LATE:
            out.append((st.start, j))
    return n, out


def branch_delay(tr, j, markers, parent):
    """Is the late opening j the branch's delayed opening (rtstream/p3_data.branch_of and its timing_export /
    mixfix_export variants: parent[:o] + [sleep 5, wake 5] * d + parent[o:])? Returns (verdict, o, d)."""
    ids, roles, clk = tr['ids'], tr['roles'], tr['clock_at']
    d, k = 0, j
    # Inserted pairs each last exactly 51 steps; an earlier [sleep 5] cut short belongs to the parent.
    while k >= 2 and roles[k - 2] == 'model' and ids[k - 2] == markers.sleep_k[5] and roles[k - 1] == 'env' \
            and ids[k - 1] == markers.wake_k[5] and clk[k] - clk[k - 2] == BRANCH_PAIR_STEPS:
        d += 1
        k -= 2
    if not d:
        return 'no_sleep_run_before_opening', None, 0
    o = k
    if clk[j] - clk[o] != BRANCH_PAIR_STEPS * d:
        return f'sleep_run_clock_mismatch/{clk[j] - clk[o]}_steps_for_{d}_pairs', o, d
    if parent is None:
        return 'explained_structural/no_parent_trace', o, d
    if (parent['ids'][:o] != ids[:o] or parent['ids'][o] != markers.r or parent['roles'][o] != 'model'
            or parent['clock_at'][o] != clk[o]):
        # N1d's parent row was retimed after the branch was cut (other sleep timers): structural evidence only
        return 'explained_structural/parent_retimed', o, d
    return 'explained_parent_match', o, d


def i2_recount(traces, batches, labels_eot, markers):
    counts, examples = Counter(), defaultdict(list)
    parents = {batches[b][i]['id']: tr for (b, i), tr in traces.items() if batches[b][i]['kind'] in ('streaming', 'rollout')}
    verify, unexplained = Counter(), []
    for (b, i), tr in sorted(traces.items()):
        row = batches[b][i]
        kind = row['kind']
        if kind not in ('streaming', 'branch'):
            continue
        n, late = late_states(tr, labels_eot)
        counts[f'{kind}/R_states'] += n
        for start, j in late:
            counts[f'{kind}/late'] += 1
            if len(examples[kind]) < 5:
                examples[kind].append([row['id'], round((tr['clock_at'][j] - start) / policy.RATE, 2)])
            if kind != 'branch':
                continue
            pid = next((row['id'][:-len(x)] for x in BRANCH_SUFFIXES if row['id'].endswith(x)), None)
            verdict, o, d = branch_delay(tr, j, markers, parents.get(pid))
            if verdict.startswith('explained'):
                on_time = tr['clock_at'][o] - start <= I2_LATE
                verdict += '/parent_opening_on_time' if on_time else '/parent_opening_also_late'
            verify[verdict] += 1
            if not verdict.endswith('/parent_opening_on_time'):
                unexplained.append(dict(id=row['id'], reason=verdict, late_s=round((tr['clock_at'][j] - start) / policy.RATE, 2),
                                        opening_index=j, parent_opening_index=o, sleep_pairs=d,
                                        parent_late_s=None if o is None else round((tr['clock_at'][o] - start) / policy.RATE, 2)))
    streaming = counts['streaming/late']
    return dict(counts=dict(sorted(counts.items())), examples=dict(examples), doc=I2_DOC, streaming_late=streaming,
                streaming_pinned=I2_STREAMING_PINNED, decision=I2_DECISION,
                branch_verification=dict(sorted(verify.items())),
                branch_explained=sum(v for k, v in verify.items() if k.endswith('/parent_opening_on_time')),
                branch_not_explained=len(unexplained), branch_not_explained_examples=unexplained[:20])


# ---------------------------------------------------------------- driver

def summary(row):
    return dict(tokens=len(row['input_ids']), ce=sum(x != -100 for x in row['labels']),
                targets=dict(Counter(h1.TARGETS[p[2]] for p in row['positions'])))


def repair(timing, batches, tok, markers, positions, labels_eot):
    """Repairs the N1d batches in place; returns (diff records, report)."""
    traces = join(timing, batches)
    cases = load_cases(timing)
    slot = {(r['kind'], r['id']): (b, i) for b, batch in enumerate(batches) for i, r in enumerate(batch)}
    by_row = defaultdict(list)
    for c in cases:
        by_row[slot[c['family'], c['row']]].append(c)
    hits, scan_counts, branch_ce, rollout = null_scan(batches, traces, tok, markers)
    report = dict(conflicts=dict(Counter(c['cause'] for c in cases)), conflict_rows=len(by_row),
                  null_v2_scan=scan_counts, null_v2_streaming_ce=len(hits),
                  null_v2_branch_ce_stop_for_review=branch_ce, null_v2_rollout_reported=len(rollout),
                  actions=Counter(), clamp_fallback=Counter(),
                  d2_rows=sum(any(sp.b36.no_open_targets(positions(tr), batches[b][i]['labels'], (0, 0)))
                              for (b, i), tr in traces.items() if batches[b][i]['kind'] == 'streaming'))
    diffs = []
    for b, i in sorted(set(by_row) | set(hits)):
        row, tr = batches[b][i], traces.get((b, i))
        old = summary(row)
        acts, masks = [], []           # masks: (clock of the [r] model token, cause)
        cut = None
        if (b, i) in hits:
            result, opening = hits[b, i]
            row, tr, info = splice(row, tr, result, opening, tok, markers, positions)
            cut = info['cut']
            acts.append(dict(action='null_v2_splice', **info))
            report['actions']['null_v2_splice'] += 1
        for c in sorted(by_row.get((b, i), []), key=lambda c: -c['index']):
            j = c['index']
            if cut is not None and j >= cut:
                acts.append(dict(action='resolved_by_splice', index=j, cause=c['cause']))
                report['actions']['resolved_by_splice/' + c['cause']] += 1
                continue
            if c['cause'] == 'short silence' and row['kind'] == 'streaming':
                done, why = clamp(row, tr, c, markers, positions)
                if done:
                    packed, edited, info = done
                    masks = [(clk + info['delay'] if clk > c['clock'] else clk, cause) for clk, cause in masks]
                    row, tr = packed, edited
                    acts.append(dict(action='clamp', **info))
                    report['actions']['clamp'] += 1
                    continue
                report['clamp_fallback'][why] += 1
            masks.append((c['clock'], c['cause']))
        for clk, cause in masks:
            if tr is not None:
                k, = (k for k, (t, r, cc) in enumerate(zip(tr['ids'], tr['roles'], tr['clock_at']))
                      if t == markers.r and r == 'model' and cc == clk)
            else:
                raise ValueError(f"{row['id']}: no trace")
            row = mask_at(row, k)
            acts.append(dict(action='mask', index=k, cause=cause))
            report['actions']['mask/' + cause] += 1
        batches[b][i] = row
        diffs.append(dict(batch=b, slot=i, kind=row['kind'], id=row['id'], actions=acts, old=old, new=summary(row)))
    report['actions'] = dict(sorted(report['actions'].items()))
    report['clamp_fallback'] = dict(report['clamp_fallback'])
    report['i2'] = i2_recount(traces, batches, labels_eot, markers)
    report['rows_changed'] = len(diffs)
    return diffs, report


def null_v2_detector_sha():
    from analysis.exp02 import decision_head as h0
    from pathlib import Path
    return h0.sha256(Path(null_v2.__file__))
