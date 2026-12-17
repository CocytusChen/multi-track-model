"""Collision fix preparation, CPU simulation and teacher shards."""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
import time
import zlib

from analysis.exp02 import collision_rows as rows, collision_specs as specs
from analysis.exp02.collision_metrics import lines, replies
from analysis.exp02.collision_phase2 import write
from analysis.exp02.dolly_panel_read import sha
from rtstream.collision import KEEP

STORAGE = Path(rtpaths.root())
TIMING = STORAGE/'runs/timing'
ROOT = TIMING/'collision/fix'


def run_suffix(half, tag):
    return ('_half' if half else '') + ('_' + tag if tag else '')


def read(path):
    return json.loads(path.read_bytes())


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(STORAGE/'runs/rt_base_markers', local_files_only=True)


def inventory(out, n=3000):
    out.mkdir(parents=True, exist_ok=True)
    data, stats = specs.build(STORAGE, n)
    lines(out/'specs.jsonl', data)
    lines(out/'gate.jsonl', specs.gate_specs(TIMING))
    write(out/'heldout.json', specs.heldout())
    write(out/'manifest.json', dict(stats, specs_sha256=sha(out/'specs.jsonl'), gate_sha256=sha(out/'gate.jsonl')))
    return data


def inventory_v2(out, *, strict=True, inherit_from='plan_v2b'):
    original = load_specs()
    parent = 'plan_v2' if strict else 'plan'
    gate = load_specs(True, parent)
    previous = load_specs(plan=parent) if strict else original
    if strict and (gate != load_specs(True) or read(ROOT/parent/'heldout.json') != specs.heldout()):
        raise ValueError('Frozen evaluation inputs changed')
    inherited = ()
    if strict and out.name != 'plan_v2b':
        raw, parent_digest = specs.load_exclusion(ROOT/inherit_from)
        inherited = json.loads(raw)['phrases']
    data, stats = specs.build(STORAGE, original=original, parent=previous if strict else None,
                              gate_rows=gate, inherited=inherited)
    specs.verify(data, {s['src'] for s in gate})
    out.mkdir()
    lines(out/'specs.jsonl', data)
    for name in ('gate.jsonl', 'heldout.json'):
        (out/name).write_bytes((ROOT/parent/name).read_bytes())
    old = {s['id'] for s in previous}
    cells = {offset: Counter(s['probe'] for s in data if s['offset_s'] == offset)
             for offset in sorted(stats['offsets'])}
    manifest = dict(stats, cells=cells,
          reused_ids=[s['id'] for s in data if s['id'] in old],
          new_ids=[s['id'] for s in data if s['id'] not in old],
          filler=sum(s['events'][0]['filler'] for s in data),
          parent_sha256=sha(ROOT/parent/'specs.jsonl'), specs_sha256=sha(out/'specs.jsonl'),
          gate_sha256=sha(out/'gate.jsonl'), heldout_sha256=sha(out/'heldout.json'))
    if strict:
        if inherited:
            manifest['parent_phrase_exclusion_sha256'] = parent_digest
        manifest['phrase_exclusion_sha256'] = specs.write_exclusion(TIMING, out, manifest, inherited)
    write(out/'manifest.json', manifest)


def load_specs(gate=False, plan='plan'):
    path = ROOT/plan
    m = read(path/'manifest.json')
    file = path/('gate.jsonl' if gate else 'specs.jsonl')
    if m['forms'] != specs.heldout() or sha(file) != m['gate_sha256' if gate else 'specs_sha256']:
        raise ValueError('Inventory changed')
    return list(specs.audit.read_rows(file))


def teacher_spec(s):
    """Translate inventory source tasks into P2 shard tasks without editing the plan."""
    if s['probe'] == 'correction':
        return dict(s, task='corr', fillspan=True)
    if s['task'] == 'dolly':
        return dict(s, constraints=s.get('constraints', []))
    return s


def dry(out):
    from analysis.exp02.collision_stub import simulate
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    tok = tokenizer()
    I, stok = Ids.of(tok), StableTokenizer(tok)
    data = inventory(out, 350)
    direct, recovery, examples = [], [], {}
    counts, pruned = Counter(), 0
    with (out/'traces.jsonl').open('x') as f:
        for s in data:
            raw = simulate(teacher_spec(s), tok, filtered=True)
            d, reason = rows.clean_attempt(raw, tok, I, stok)
            if reason:
                raise ValueError((s['id'], reason, raw.get('decisions')))
            print(json.dumps(d), file=f)
            pruned += 'pruned' in d
            k = s['probe']
            counts[k] += 1
            rec, = d['decisions']
            spans = replies(d, tok.decode)
            step = rec['delivery']
            after = [i for i in spans[0]['content'] if d['clock_at'][i] >= step]
            examples.setdefault(k, dict(id=s['id'], event=s['events'][0]['text'], decision=rec,
                before=tok.decode([d['ids'][i] for i in spans[0]['content'] if d['clock_at'][i] < step])[-65:],
                after=tok.decode([d['ids'][i] for i in after[:12]]), close=spans[0]['close'],
                reopen=spans[1]['text'] if len(spans)>1 else None))
            if k in KEEP and len(recovery) < 50:
                x = rows.synthetic(d, tok)
                if x:
                    recovery.append(x)
                    continue
            direct.append(rows.direct(d))
    if len(recovery) != 50:
        raise ValueError('Insufficient synthetic cuts')
    result = rows.export(STORAGE, out, direct+recovery)
    write(out/'dry.json', dict(result, kinds=counts, decoded=examples, pruned=pruned, stub_only=True))
    print(result, flush=True)


def teacher(tok):
    from rtstream.teacher import Teacher
    from rtstream.p3_final_specs import T8
    from rtstream.format import Ids
    return Teacher(T8, tok, Ids.of(tok), gpu_mem=.6, seed=13)


def projection(seconds, n, accepted, policy_n, gate_n, *, estimated_attempts=None):
    if estimated_attempts is None and accepted:
        estimated_attempts = 3000*n/accepted
    # Phase 2 v2 includes decode, startup and judgment. Charge that full rate
    # for policy rollout as well, plus a teacher attempt per policy prefix.
    seconds_per_probe = read(TIMING/'collision/phase2/v2/metrics.json')['elapsed_s'] / (448*2)
    per_step = read(TIMING/'b38/N1d160/DONE')['wall']/160
    costs = dict(regen=estimated_attempts*seconds/n if estimated_attempts else None,
                 on_policy=policy_n*(seconds_per_probe+seconds/n),
                 topup=math.ceil(12000/64)*per_step, gate=gate_n*4*seconds_per_probe,
                 retention=read(TIMING/'rl_n1d160/main_v2_amend/projection.json')['baseline_s'])
    hours = sum(costs.values())/3600 if estimated_attempts else None
    return dict(attempts=n, usable=accepted, wall_s=seconds, wall_s_per_episode=seconds/n,
                wall_s_per_usable=seconds/accepted if accepted else None, policy_n=policy_n, gate_n=gate_n,
                estimated_attempts=estimated_attempts or None,
                gpu_hours={k:v/3600 if v is not None else None for k,v in costs.items()},
                total_gpu_hours=hours, alert_main=hours is None or hours > 8,
                over_ceiling=hours is None or hours > 24)


def breakdown(attempts, key):
    groups = defaultdict(list)
    for a in attempts:
        groups[str(a[key])].append(a)
    report = {}
    for value, group in groups.items():
        n = len(group)
        causes = Counter(a['reason'] or 'ok' for a in group)
        ok = causes['ok']
        exposed = sum(a['exposed'] for a in group)
        report[value] = dict(attempts=n, exposed=exposed, usable=ok, acceptance=ok/n,
                             attempts_per_usable=n/ok if ok else None, outcomes=causes)
    return report


def pilot_projection(seconds, attempts, data, gate_n):
    old = Counter(a['reason'] or 'ok' for a in specs.audit.read_rows(ROOT/'pilot/attempts.jsonl'))
    outcomes = Counter(a['reason'] or 'ok' for a in attempts)
    comparison = {k: dict(pilot=old[k], current=outcomes[k]) for k in sorted(old.keys() | outcomes.keys())}
    kinds = breakdown(attempts, 'kind')
    quotas = Counter(s['probe'] for s in data)
    multipliers = {k: kinds.get(k, {}).get('attempts_per_usable') for k in quotas}
    missing = [k for k, factor in multipliers.items() if factor is None]
    estimate = 0 if missing else sum(quotas[k]*factor for k, factor in multipliers.items())
    cost = projection(seconds, len(attempts), outcomes['ok'], sum(s['recovery'] for s in data),
                      gate_n, estimated_attempts=estimate)
    return dict(cost, outcomes=outcomes, causes=comparison, previous_attempts=sum(old.values()), by_kind=kinds,
                by_offset=breakdown(attempts, 'offset_s'), by_task=breakdown(attempts, 'task'),
                exposure=sum(a['exposed'] for a in attempts)/len(attempts),
                markdown_alert=bool(outcomes['markdown_latex']), quotas=quotas,
                attempt_multiplier=multipliers, unestimated_kinds=missing)


def completed_pilot():
    # The projection is the final receipt, including for a measured refusal.
    # Never fall back to a cheaper previous pilot after a refusal.
    paths = [ROOT/name/'projection.json' for name in ('pilot2', 'pilot2_mini')]
    completed = [p for p in paths if p.is_file()]
    if not completed:
        raise ValueError('No completed collision re-pilot')
    path = max(completed, key=lambda p: p.stat().st_mtime_ns)
    return path.parent, read(path)


def latest_pilot(plan=None):
    directory, cost = completed_pilot()
    if plan:
        cost = capped_projection(plan, directory, cost)
    if cost['over_ceiling']:
        raise ValueError(f'{directory.name} over budget or missing usable kinds')
    return directory, cost


def spec_hash(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def capped_projection(plan, directory, receipt):
    attempts = list(specs.audit.read_rows(directory/'attempts.jsonl'))
    original = load_specs()[:receipt['attempts']]
    if (len(attempts) != receipt['attempts'] or len(original) != len(attempts)
            or sum(not a['reason'] for a in attempts) != receipt['usable']):
        raise ValueError('Incomplete pilot')
    for a, s in zip(attempts, original, strict=True):
        if ((a['id'], a['kind'], a['offset_s']) != (s['id'], s['probe'], s['offset_s'])
                or (not a['reason'] and not a['exposed'])):
            raise ValueError('Pilot membership or exposure mismatch')
    subset = [a for a in attempts if .5 <= a['offset_s'] <= 3]
    if not subset:
        raise ValueError('No in-range attempts')
    rate = receipt['wall_s']/len(attempts)
    cost = pilot_projection(rate*len(subset), subset, load_specs(plan=plan), len(load_specs(True)))
    return dict(cost, plan=plan, pilot=directory.name, batch_size=len(attempts),
                pilot_wall_s=receipt['wall_s'], seconds_per_attempt=rate,
                specs_sha256=sha(ROOT/plan/'specs.jsonl'), attempts_sha256=sha(directory/'attempts.jsonl'))


def pilot_import(directory, data):
    planned = {s['id']: spec_hash(s) for s in data}
    original = {s['id']: spec_hash(s) for s in map(teacher_spec, load_specs())}
    attempted, successes = set(), set()
    for a in specs.audit.read_rows(directory/'attempts.jsonl'):
        key = a['id']
        if planned.get(key) == original[key]:
            attempted.add(key)
        if not a['reason']:
            successes.add(key)
    imported = []
    for d in specs.audit.read_rows(directory/'accepted.jsonl'):
        # P2 adds arrival metadata after scheduling the teacher spec.
        s = {k:v for k,v in d['spec'].items() if k not in ('units', 'input_s')}
        key = s['id']
        if key not in successes:
            raise ValueError('Unexpected pilot success')
        successes.remove(key)
        if key in attempted and spec_hash(s) == planned[key]:
            imported.append(d)
    if successes:
        raise ValueError('Incomplete pilot successes')
    return attempted, imported


def resample(s, plan, rnd):
    """Retry the same source twice, then draw from its audited train cell.

    A naturally short solution may never expose a late interjection. Keep
    offset, filler, kind, task and recovery allocation fixed across refills.
    """
    if rnd < 3:
        return s
    def cell(x):
        return x['probe'], x['task'], x['events'][0]['filler']
    rng = random.Random(f"{s['seed']}/{rnd}")
    donor = rng.choice([x for x in plan if cell(x) == cell(s) and x['id'] != s['id']])
    ev = dict(donor['events'][0], offset_s=s['offset_s'])
    return dict(donor, id=s['id'], events=[ev], offset_s=s['offset_s'], recovery=s['recovery'],
                tsample_seed_slot=s['tsample_seed_slot'], seed=rng.randrange(1 << 30),
                refill_round=rnd, donor=donor['id'])


def effective_plan(plan='plan_v2b'):
    data = list(map(teacher_spec, load_specs(plan=plan)))
    accepted = {s['id']:s for s in specs.audit.read_rows(ROOT/'regen/effective.jsonl')}
    result = []
    for s in data:
        actual = accepted.pop(s['id'])
        if actual != resample(s, data, actual.get('refill_round', 0)):
            raise ValueError(f"Unverified replacement {s['id']}")
        result.append(actual)
    if accepted:
        raise ValueError('Unexpected effective specs')
    return result


def emit(file, record):
    print(json.dumps(record, ensure_ascii=False, separators=(',', ':')), file=file)


def check_budget(cost, wall, pending, tries, wins):
    # Late rounds concentrate the remaining work in the low-yield kinds.
    remaining = Counter(s['probe'] for s, _ in pending)
    needed = sum(n*tries[k]/wins[k] for k,n in remaining.items())
    regen = wall + needed*wall/(sum(tries.values())-cost['attempts'])
    hours = cost['total_gpu_hours'] - cost['gpu_hours']['regen'] + (cost['pilot_wall_s']+regen)/3600
    if hours > 8:
        print(f'projected cost {hours:.2f} GPU-h exceeds 8', flush=True)
    if hours > 24 or regen > 64800:
        raise TimeoutError(f'Regeneration exceeds budget, projected total {hours:.2f} h')


def generate(out, pilot, limit=200, *, plan=None):
    if not pilot and plan != 'plan_v2b':
        raise ValueError('regen requires --plan plan_v2b')
    from rtstream import p2_build, teacher as rules, p2_clean, p2_filter
    from rtstream.stable_tok import StableTokenizer
    if not (rules.COLLIDE and rules.V46 and rules.ARM == 'A' and p2_clean.CLEAN5 and p2_clean.RELAYOUT2
            and p2_clean.HALFSENT and p2_clean.HALFSENT_JOINS == 'all' and p2_filter.FINALREPLY
            and p2_clean.STRIP_BOX and p2_clean.STRIP_ALL and os.environ.get('RT_STRIP_BOX_THINK') == '1'):
        raise ValueError('Missing P2 collision environment')
    data = list(map(teacher_spec, load_specs(plan='plan' if pilot else plan)))
    wanted = data[:limit] if pilot else data
    counts, accepted, attempts = Counter(), {}, []
    tries, wins = Counter(), Counter()
    imported = []
    attempted = set()
    if not pilot:
        directory, cost = latest_pilot(plan)
        attempted, imported = pilot_import(directory, data)
        for k, stats in cost['by_kind'].items():
            tries[k], wins[k] = stats['attempts'], stats['usable']
    start = time.monotonic()
    tok = tokenizer()
    stok = StableTokenizer(tok)
    planned = {s['id']: s for s in wanted}
    for d in imported:
        s = d['spec']
        slot = planned[s['id']]
        if (s['id'] in accepted or s['id'] not in attempted or any(s[k] != v for k,v in slot.items())
                or rows.audit(d, tok)):
            raise ValueError('Pilot membership or exposure mismatch')
        accepted[s['id']] = slot
    t = teacher(tok)
    # Each slot owns one unit of its kind x offset quota, including the
    # recovery assignment. Only a success retires it. Requeue all failures.
    pending = deque((s, int(s['id'] in attempted)) for s in wanted if s['id'] not in accepted)
    with ((out/'accepted.jsonl').open('x') as f, (out/'attempts.jsonl').open('x') as log,
          gzip.open(out/'raw.jsonl.gz', 'xt', compresslevel=4) as raw_file,
          gzip.open(out/'cleaned.jsonl.gz', 'xt', compresslevel=4) as clean_file):
        for d in imported:
            emit(f, d)
        while pending:
            jobs = [pending.popleft() for _ in range(min(200, len(pending)))]
            samples = [resample(slot, data, rnd) for slot, rnd in jobs]
            batch = []
            for s, (_, rnd) in zip(samples, jobs, strict=True):
                e = p2_build.episode(s, tok, t.I, stok)
                e.sample_seed = zlib.crc32(f"{s['id']}|13|{rnd}|0".encode()) % (1 << 30)
                batch.append(e)
            t.run(batch, dict(temperature=.6, top_p=.95, top_k=20),
                  dict(temperature=.7, top_p=.8, top_k=20))
            for (slot, rnd), s, e in zip(jobs, samples, batch, strict=True):
                raw = p2_build.dump(e, tok)
                d, reason = rows.clean_attempt(raw, tok, t.I, stok)
                k = s['probe']
                key = dict(id=s['id'], attempt=rnd, sample_seed=e.sample_seed, reason=reason)
                emit(raw_file, dict(key, dump=raw))
                emit(clean_file, dict(key, dump=d))
                entry = dict(key, kind=k, offset_s=s['offset_s'], task=s['task'],
                             exposed=any(r['in_reply'] for r in raw.get('decisions', [])),
                             early_miss=raw.get('early_miss', False), decisions=raw.get('decisions'))
                emit(log, entry)
                counts[reason or 'ok'] += 1
                tries[k] += 1
                if pilot:
                    attempts.append(entry)
                if not reason:
                    wins[k] += 1
                    accepted[s['id']] = s
                    emit(f, d)
                elif not pilot:
                    pending.append((slot, rnd+1))
            for file in (raw_file, clean_file, log, f):
                file.flush()
            print('attempts', sum(counts.values()), 'remaining', len(pending), counts, flush=True)
            if not pilot:
                check_budget(cost, time.monotonic()-start, pending, tries, wins)
    elapsed = time.monotonic()-start
    sizes = {name: (out/name).stat().st_size for name in ('raw.jsonl.gz', 'cleaned.jsonl.gz')}
    if pilot:
        cost = pilot_projection(elapsed, attempts, data, len(load_specs(True)))
        write(out/'projection.json', dict(cost, bytes=sizes))
        print(cost, flush=True)
        if cost['over_ceiling']:
            raise RuntimeError('Projected cost exceeds 24 GPU-h or a kind has zero usable episodes')
    else:
        if accepted.keys() != planned.keys():
            raise RuntimeError('Incomplete training set')
        lines(out/'effective.jsonl', (accepted[s['id']] for s in data))
        write(out/'generation.json', dict(counts=counts, accepted=len(accepted), elapsed=elapsed,
                                          pilot=directory.name, plan=plan, projection=cost, imported=len(imported), bytes=sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'project', 'dry', 'pilot', 'regen'])
    parser.add_argument('--plan', choices=['plan_v2b'])
    parser.add_argument('--limit', type=int, choices=[40])
    args = parser.parse_args()
    if args.limit and args.action != 'pilot':
        parser.error('--limit is for the mini-pilot only')
    if args.action in ('regen', 'project') and not args.plan:
        parser.error('requires --plan plan_v2b')
    out = ROOT/args.action
    if args.action == 'plan':
        inventory_v2(ROOT/'plan_v2b')
    elif args.action == 'project':
        cost = capped_projection(args.plan, *completed_pilot())
        write(ROOT/args.plan/'projection.json', cost)
        print(cost, flush=True)
    elif args.action == 'dry':
        dry(out)
    elif args.action == 'pilot':
        generate(ROOT/('pilot2_mini' if args.limit else 'pilot2'), True, args.limit or 200)
    else:
        generate(out, False, plan=args.plan)


if __name__ == '__main__':
    main()
