"""Offline N1d160 collision census. Run from repository root with python -m analysis.exp02.collision_phase1."""
from rtstream import paths as rtpaths

import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from rtstream.format import BASE_VOCAB, BUCKETS, MODEL_MARKERS

T, R = BASE_VOCAB, BASE_VOCAB + 1
END = T + len(MODEL_MARKERS) - 1
TYPES = ('ack', 'new', 'correction', 'wait_stop', 'aside', 'other')


def candidate(ids):
    active = False
    for v in ids:
        if T <= v <= END:
            active = v == R
        if active and END < v <= END + len(BUCKETS):
            return True
    return False


def classify(s, utt, msg):
    if not utt:
        return 'new' if re.search(r'\w',msg) else 'other'
    event = s['events'][utt - 1]
    label = event['label']
    if label == 'correction':
        return 'correction'
    if label == 'backchannel' or re.match(r'^(Yes,|Thanks, keep going)', event['text'], re.I):
        return 'ack'
    assert label in ('like_correction', 'irrelevant', 'filler'), event
    return 'other'


def collisions(t, decode):
    ids, clocks, roles, s = (t[x] for x in ('ids', 'clock_at', 'roles', 'spec'))
    # Sentinel at the observation horizon for a right-censored final reply.
    ids, clocks, roles = ids+[END], clocks+[t.get("clock",clocks[-1]+1)], roles+['model']
    start = None
    arrivals = defaultdict(list)
    for a in t['arrivals']:
        arrivals[a[0]].append(a)
    for i, (v, role) in enumerate(zip(ids, roles, strict=True)):
        if role == 'model' and v == R and start is None:
            start, seen, text, hits = i, set(), [], []
        if start is None:
            continue
        if role == 'model' and v < T:
            text.append(i)
        if role == 'env' and END < v <= END + len(BUCKETS):
            assert sum(a[3] for a in arrivals[clocks[i]]) > 0
            for a in arrivals[clocks[i]]:
                if a[3] and a[1] not in seen:
                    seen.add(a[1])
                    hits.append((i, a))
            assert arrivals[clocks[i]], (s['id'], clocks[i])
        if role != 'model' or not (T <= v <= END and v != R):
            continue
        for j, a in hits:
            if clocks[j] <= clocks[start]:
                continue
            utt = a[1]
            event = s['events'][utt-1] if utt else {}
            before = decode([ids[q] for q in text if q < j])
            after = decode([ids[q] for q in text if q > j])
            nxt = next((q for q in range(i+1, len(ids)) if roles[q]=='model' and ids[q]==R), None)
            later = []
            if nxt is not None:
                for q in range(nxt+1, len(ids)):
                    if roles[q] != 'model' or ids[q] == R:
                        continue
                    if ids[q] >= T:
                        break
                    later.append(ids[q])
            follow = decode(later)
            delay = clocks[i]-clocks[j]
            offset = clocks[j]-clocks[start]
            last = (before+after).rstrip().rstrip('"\'”)]}*')
            boundary = ('sentence' if last.endswith(('.', '!', '?')) else
                        'clause' if last.endswith((',', ':', ';', '—')) else 'none')
            msg = event.get('text') or ''.join(u[1] for u in s['units'][a[2]:])
            onset = min(u[4] for u in t['arrivals'] if u[1]==utt) if utt else a[4]
            yield dict(type=classify(s, utt, msg), task=s['task'], main_kind=s['kind'], utt=utt,
                       speech=bool(utt or s['kind']=='speech'), label=event.get('label','main_tail'),
                       response_needed=event.get('response_needed',s.get('response_needed')),
                       remark_class=s.get('remark_class'), anchor=event.get('anchor'),
                       requested_s=event.get('offset_s'), open=clocks[start], delivery=clocks[j],
                       unit_onset=a[4], onset=onset, close=clocks[i], offset=offset, position=round(offset/(offset+delay),4),
                       bin='0-.5' if offset<25 else '.5-2' if offset<100 else '2-5' if offset<250 else '5+',
                       delay=delay, onset_delay=clocks[i]-onset, tokens=sum(roles[q]=='model' for q in range(j,i)),
                       onset_tokens=sum(roles[q]=='model' and clocks[q]>=onset for q in range(start,i)),
                       content=sum(q>j for q in text), censored=i==len(ids)-1, close_token='horizon' if i==len(ids)-1 else 'end' if v==END else 'think' if v==T else 'sleep',
                       boundary=boundary, next_reply=bool(follow.strip()),
                       ack_next=bool(re.match(r"(?i)^\s*(ok(?:ay)?|sure|thanks?|got it|understood|sorry|right|yes|alright|no problem|of course)\b",follow)),
                       before=before[-150:], input=msg[:155], delivered=decode(ids[j+1:j+1+a[3]]),
                       continued=after[:135], ending=(before+after)[-85:], follow=follow[:155])
        start = None


def quant(values):
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    return [(values[(n-1)//2]+values[n//2])/2, values[math.ceil(.9*n)-1]]


def stats(rows):
    by = lambda key: Counter(x[key] for x in rows)
    d = dict(n=len(rows), flags=Counter(flag for x in rows for flag in x['flags']), close=by('close_token'), offsets=by('bin'), labels=by('label'),
             boundary=by('boundary'), response_needed=by('response_needed'), main_kind=by('main_kind'),
             anchor=by('anchor'), next_reply=sum(x['next_reply'] for x in rows),
             ack_next=sum(x['ack_next'] for x in rows), within20=sum(x['delay']<=20 for x in rows),
             continued=sum(x['content']>0 for x in rows),
             long_no_follow=sum(not x['censored'] and x['delay']>20 and not x['next_reply'] for x in rows),
             end_after_text=sum(x['boundary']!='none' and x['content']>0 for x in rows))
    for k in ('tokens','content','onset_tokens','offset','delay','onset_delay'):
        d[k] = quant([x[k] for x in rows if not x['censored'] or k=='offset'])
    for k in ('delay','onset_delay'):
        d[k+'_s'] = [v/50 for v in d[k]] if d[k] else None
    return d


def summarize(rows):
    return dict(total=stats(rows), types={k:stats([x for x in rows if x['type']==k]) for k in TYPES},
                builds={k:stats([x for x in rows if x['build']==k]) for k in sorted({x['build'] for x in rows})},
                cells=Counter('/'.join((x['build'],x['type'],x['bin'])) for x in rows))


def main():
    from transformers import AutoTokenizer
    from smodel import joint_head_data as data
    timing = Path(rtpaths.root())/'runs/timing'
    out = timing/'collision/phase1'
    source = timing/'b30/export_bt4/arm_S'
    tok = AutoTokenizer.from_pretrained(timing/'b30/sft_bt_s0/final', local_files_only=True)
    info = json.loads((timing/'b38/N1d160/run_info.json').read_text())
    mix = timing/'b38/N1d/mix.jsonl.gz'
    def digest(p):
        with p.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    assert digest(mix)==info['data_sha256']
    draws, kinds, roll = Counter(), Counter(), Counter()
    key = lambda ids: hashlib.sha256(str(ids).encode()).hexdigest()
    with gzip.open(mix) as f:
        for i,line in enumerate(f):
            if i>=info['max_steps']*info['global_batch']//info['micro_batch']:
                break
            for row in json.loads(line):
                kinds[row['kind']]+=1
                pair = row['id'],key(row['input_ids'])
                if row['kind']=='rollout':
                    assert set(row['labels'])=={-100}
                    roll[pair]+=1
                else:
                    draws[pair]+=1
    counts, train, examples, builds, reps = Counter(),Counter(),[],{},{}
    for a in data.rows(source/'train.jsonl'):
        b = a['provenance']['source']+('/branch' if 'branch' in a else '')
        counts[b]+=1
        n = draws.pop((a['id'],key(a['input_ids'])),0)
        train[b]+=n
        if candidate(a['input_ids']):
            examples.append(a)
            builds[a['id']]=b
            reps[a['id']]=n
    assert not draws
    bt, joint, histories = [], [], []
    def add(t,sid,b,n,teacher):
        rr = [dict(x,id=sid,build=b,joint_draws=n) for x in collisions(t,tok.decode)]
        for x in rr:
            x['flags']=[]
            if x['type']=='ack' and x['delay']<=20:
                x['flags'].append('ack_fast')
            if x['type']=='ack' and x['next_reply']:
                x['flags'].append('ack_reopen')
            if not x['censored'] and x['type'] in ('new','correction') and x['delay']>20 and not x['next_reply']:
                x['flags'].append('content_possible_ignore')
            if x['response_needed'] is not None and x['response_needed']!=x['next_reply']:
                x['flags'].append('response_mismatch')
        if teacher:
            bt.append(rr)
        for _ in range(n):
            (joint if teacher else histories).append(rr)
    for sid,t in data.teacher_positions(source,examples,tok,data.Ids.of(tok),lambda x:x):
        add(t,sid,builds[sid],reps[sid],True)
    assert len(bt)==len(examples)
    distinct=Counter()
    for path,b in [('b34','BT_seed2'),('b35/roll','BT_seed3')]:
        for name,sha in json.loads((timing/path/'collect.json').read_text())['source_dumps'].items():
            assert digest(Path(name))==sha
            for t in data.rows(Path(name)):
                sid=t['spec']['id']
                n=roll.pop((sid,key(t['ids'])),0)
                if n:
                    train[b]+=n
                    distinct[b]+=1
                    if candidate(t['ids']):
                        add(t,sid,b,n,False)
    assert not roll, list(roll)[:3]
    results=dict(bt_rows=counts,joint_rows=train,joint_kinds=kinds,distinct_rollouts=distinct,
                 mix_sha256=info['data_sha256'],bt_sha256=digest(source/'train.jsonl'))
    cases={}
    results['definitions']=dict(rate=50,quantiles=['median','nearest rank p90'],
        strict='first positive delivery strictly inside reply per trace, speech only',
        inclusive='speech also counting input before a same-clock close',
        explicit='first strict scheduled utterance only', events='all strict speech reply/utterance pairs',
        ordered_all='inclusive with typing and paste', all_modalities='strict with typing and paste',
        unique_types='strict by distinct source trace', onset='event onset or colliding main unit onset',
        joint_rollout='draw weighted, censored ends excluded from latency quantiles')

    for group,traces in [('BT',bt),('joint_teacher',joint),('joint_rollout',histories)]:
        def select(strict,speech):
            return [x for trace in traces if (x:=next((e for e in trace if (e['delay'] or not strict)
                                                      and (e['speech'] or not speech)),None))]
        strict=select(True,True)
        all_speech=select(False,True)
        results[group]=dict(unique_types=Counter({k:len({(x['id'],x['build']) for x in strict if x['type']==k}) for k in TYPES}),
                            explicit=summarize([x for tr in traces if (x:=next((e for e in tr if e['utt'] and e['delay']),None))]),
                            strict=summarize(strict),inclusive=summarize(all_speech),
                            all_modalities=summarize(select(True,False)),ordered_all=summarize(select(False,False)),
                            events=summarize([e for tr in traces for e in tr if e['speech'] and e['delay']]),
                            unique_strict=len({(x['id'],x['build']) for x in strict}),
                            unique_ordered=len({(x['id'],x['build']) for x in all_speech}))
        if group!='joint_teacher':
            for tr in traces:
                for x in tr:
                    cases[x['build'],x['id'],x['open'],x['utt']]=dict(x,group=group)
    bt_info = json.loads((timing/'b30/sft_bt_s0/run_info.json').read_text())
    manifest = json.loads((source/'manifest.json').read_text())
    assert manifest['outputs']['train.jsonl'] == results['bt_sha256']
    assert bt_info['n_train'] == sum(counts.values()) and not bt_info['dropped_over_max_len']
    logged = Counter()
    for entry in data.rows(timing/'b38/N1d160/train_log.jsonl'):
        composition = entry.get('composition', {})
        logged.update(composition.get('teacher_kinds', {}))
        logged['rollout'] += composition.get('rollout', 0)
    assert logged == kinds
    epochs = int(bt_info['args']['epochs'])
    distinct_types = Counter(results['BT']['unique_types']) + Counter(results['joint_rollout']['unique_types'])
    exposure = {}
    for kind in TYPES:
        b, j, h = [results[name]['strict']['types'][kind]['n']
                   for name in ('BT', 'joint_teacher', 'joint_rollout')]
        exposure[kind] = dict(unique=distinct_types[kind], teacher_draws=epochs*b+j, history_draws=h)
    results['summary'] = dict(by_type=exposure, unique=sum(distinct_types.values()),
                              draws=sum(x['teacher_draws']+x['history_draws'] for x in exposure.values()),
                              bt_epochs=epochs, joint_steps=info['max_steps'],
                              unique_inclusive=results['BT']['unique_ordered']+results['joint_rollout']['unique_ordered'])
    with (out/'examples.jsonl').open('w') as f:
        for x in cases.values():
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
    (out/'data_audit.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
