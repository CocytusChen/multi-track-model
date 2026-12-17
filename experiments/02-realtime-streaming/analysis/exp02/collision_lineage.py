"""Rejoin the phase 1 training prefix and index all source prompts and events, including non-collisions."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from analysis.exp02.dolly_panel_read import sha
from analysis.exp02.mix_export_eval import normalize, source_ids
from analysis.exp02.null_definitions import template
from rtstream.p5_pool import clean_spec_question


def read(path):
    return json.loads(path.read_bytes())


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Inventory:
    def __init__(self):
        self.ids, self.questions, self.hashes = set(), set(), set()
        self.backchannels, self.corrections, self.events = Counter(), Counter(), Counter()

    def add(self, spec):
        self.ids.update(source_ids(spec, training=True))
        self.ids.update(spec.get('source_ids', []))
        self.ids.add(spec['id'].removeprefix('chat/'))
        if spec.get('text') or spec.get('question'):
            q = clean_spec_question(spec)
            tail = ' '.join(c['text'] for c in spec.get('constraints') or [])
            for text in (q, q.removesuffix(tail).strip()):
                self.questions.add(normalize(text))
                self.hashes.add(hashed(normalize(text)))
        events = {(e['label'], e['text']) for e in spec.get('events', [])}
        if spec.get('event_text'):
            events.add((spec.get('event_sem'), spec['event_text']))
        for label, text in events:
            self.events[text] += 1
            if label == 'backchannel':
                self.backchannels[text] += 1
            if label == 'correction' or spec.get('task') == 'corr':
                self.corrections[template(text)] += 1

    def check(self, src, question):
        q = normalize(question)
        if not q or src in self.ids or q in self.questions or hashed(q) in self.hashes:
            raise ValueError(f'Overlapping source or question {src}')
        return hashed(q)

    def verify_words(self, choices):
        bank = {template(t) for t in self.events}
        if not self.backchannels or any(template(t) in bank for t in choices):
            raise ValueError('Missing or overlapping event bank')

    def stats(self):
        return dict(ids=len(self.ids), questions=len(self.questions), hashes=len(self.hashes),
                    backchannels=self.backchannels, correction_templates=self.corrections,
                    distinct_events=len(self.events), source_hits=0, question_hits=0, hash_hits=0)


def exclusions(timing):
    from rtstream import rl_v2_data as v2
    from rtstream.rl_native_v2 import PROPOSAL
    root = timing/'rl_n1d160'
    reserved, wording = v2.wording(root/'diag_null/v2/heldout_wording')
    proposal = read(root/'train_code9/wait_proposal.json')
    source = timing.parent/'rt_p3/wait_scale2/specs_all.json'
    if sha(source) != v2.WAIT_SHA:
        raise ValueError('Wait bank changed')
    by_id = {s['id']: s for s in read(source)}
    waits = [dict(by_id[k], streams='A') for k in proposal['wait_ids']]
    if len(waits) != 100 or v2.fingerprint(waits) != PROPOSAL:
        raise ValueError('Wait panel changed')
    index = Inventory()
    for sp in wording + waits:
        index.add(sp)
    return index, reserved, dict(wait_sha=PROPOSAL, waits=len(waits), wording_sha=v2.WORDING_SHA,
                                 wording=len(wording), **index.stats())


def lineage(timing, tok):
    from smodel import joint_head_data as data
    from analysis.exp02.rl_eot_calibration import token_digest
    audit = read(timing/'collision/phase1/data_audit.json')
    source = timing/'b30/export_bt4/arm_S'
    info = read(timing/'b38/N1d160/run_info.json')
    mix = timing/'b38/N1d/mix.jsonl.gz'
    inputs = {}

    def verify(path, expected):
        inputs[str(path)] = sha(path)
        if inputs[str(path)] != expected:
            raise ValueError(f'Lineage mismatch at {path}')

    verify(mix, audit['mix_sha256'])
    for name in ('train.jsonl', 'selection_ids.jsonl', 'streaming.jsonl'):
        verify(source/name, read(source/'manifest.json')['outputs'][name])
    if audit['bt_sha256'] != inputs[str(source/'train.jsonl')] or info['data_sha256'] != audit['mix_sha256']:
        raise ValueError('Phase 1 mismatch')
    teacher, rollout, kinds = Counter(), Counter(), Counter()
    with gzip.open(mix) as f:
        for _ in range(info['max_steps'] * info['global_batch'] // info['micro_batch']):
            for r in json.loads(next(f)):
                kinds[r['kind']] += 1
                bank = rollout if r['kind'] == 'rollout' else teacher
                bank[r['id'], token_digest(r['input_ids'])] += 1
    index = Inventory()
    receipts = {r['id']: r for r in data.rows(source/'selection_ids.jsonl')}
    fixed = Path(read(source/'manifest.json')['timing_policy']['source'])
    parents = {source: set(), fixed: set()}
    for ex in data.rows(source/'train.jsonl'):
        teacher.pop((ex['id'], token_digest(ex['input_ids'])), None)
        receipt = receipts.pop(ex['id'])
        index.add(receipt)
        if receipt['kind'] == 'chat':
            prompt = tok.decode(ex['input_ids'][:receipt['prompt_len']], skip_special_tokens=True)
            index.add(dict(id=ex['id'], text=re.sub(r'^user\s+|\s*assistant\s*$', '', prompt)))
        else:
            old_branch = 'branch' in ex and not ex['branch'].get('sleeping_listener')
            parents[fixed if old_branch else source].add(ex['id'].rsplit('#', 1)[0])
    # Branches reuse the parent's user input. Match the actual parent reply digest
    # at each export without trying to replay the assistant's branch edits.
    seen = set()
    for path, wanted in parents.items():
        for sid, _, receipt, raw in data.reconstruct_parents(path, wanted, tok):
            index.add(receipt)
            index.add(raw['spec'])
            seen.add((path, sid))
    if len(seen) != sum(map(len, parents.values())):
        raise ValueError('Incomplete BT join')
    histories = 0
    for stage in ('b34', 'b35/roll'):
        for name, digest in read(timing/stage/'collect.json')['source_dumps'].items():
            verify(Path(name), digest)
            for trace in data.rows(Path(name)):
                spec = trace['spec']
                if rollout.pop((spec['id'], token_digest(trace['ids'])), None):
                    histories += 1
                    index.add(spec)
    if rollout or histories != sum(audit['distinct_rollouts'].values()):
        raise ValueError('Unmatched rollout histories')
    return index, dict(inputs=inputs, bt_rows=audit['bt_rows'], reconstructed=len(seen), joint=kinds,
                       distinct_rollouts=histories, **index.stats())
