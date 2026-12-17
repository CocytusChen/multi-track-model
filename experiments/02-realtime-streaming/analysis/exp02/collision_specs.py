"""Deterministic P2 training inventory and paired held-out probes."""
from rtstream import paths as rtpaths

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from analysis.exp02 import mix_export_eval as audit, p3v3_mix_gate as gate
from analysis.exp02.collision_lineage import exclusions
from analysis.exp02.collision_panel import DETAIL
from analysis.exp02.collision_phase2 import PANEL_SHA, V2_SHA
from analysis.exp02.dolly_panel_read import sha
from analysis.exp02.null_definitions import template
from rtstream.collision import KINDS, KEEP

SEED = 20261213
FORMS = Path(__file__).resolve().parents[2]/'rtstream/collision_forms_v1.json'
BANK = json.loads(FORMS.read_bytes())


def heldout():
    data = dict(version=1, forms=BANK['heldout'], prefixes=BANK['prefixes'])
    raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    return dict(data, sha256=hashlib.sha256(raw).hexdigest(), bank_sha256=sha(FORMS))


def surface(text):
    for prefix in BANK['prefixes']:
        text = text.removeprefix(prefix)
    return template(text)


def phrases(rows):
    return {surface(e['text']) for row in rows for e in row.get('events', [])}


def heldout_phrases():
    return {surface(t.format(value=8, old=8, new=9)) for forms in BANK['heldout'].values() for t in forms}


def phrase_sources(base, gate_rows, inherited=()):
    sources = dict(legacy_phase2=phrases(base), gate=phrases(gate_rows), heldout=heldout_phrases())
    if inherited:
        sources['inherited'] = set(inherited)
    return sources


def verify(specs, blocked, reserved=(), *, forbidden=()):
    held = heldout_phrases()
    held.update(forbidden)
    for s in specs:
        if s['src'] in blocked:
            raise ValueError(f"Panel overlap {s['src']}")
        for e in s['events']:
            if surface(e['text']) in held or template(e['text']) in reserved:
                raise ValueError(f"Held-out event {e['text']}")


def panel(timing):
    path = timing/'collision/phase2'
    panels = []
    for root, digest in ((path, PANEL_SHA), (path/'v2', V2_SHA)):
        manifest = root/'panel_manifest.json'
        if sha(manifest) != digest or sha(root/'specs.jsonl') != json.loads(manifest.read_bytes())['specs_sha256']:
            raise ValueError('Panel changed')
        panels.append(list(audit.read_rows(root/'specs.jsonl')))
    if panels[0] != panels[1][:len(panels[0])]:
        raise ValueError('Collision panel prefix mismatch')
    return panels[1], json.loads((path/'panel_manifest.json').read_bytes())['items']


def event(kind, slot, offset, item, split):
    forms = BANK[split][kind]
    if kind == 'confirm' and not item.get('value'):
        forms = [f for f in forms if '{value}' not in f]
    form = forms[slot % len(forms)]
    prefix = BANK['prefixes'][(slot//2) % len(BANK['prefixes'])] if slot % 2 else ''
    from rtstream.p2_build import collision_event
    return collision_event(kind, prefix+form.format(**item), offset, filler=bool(prefix))


def gate_specs(timing):
    base, items = panel(timing)
    probes = []
    for slot, item in enumerate(items):
        ctl = base[4*slot+3]
        for kind in KINDS:
            parent = base[4*slot+1] if kind == 'correction' else ctl
            e = event(kind, slot, 2.5, dict(item, value=item['old'] if slot < 32 else None), 'heldout')
            probes.append(dict(parent, id=f"held/{slot}/{kind}", probe=kind, heldout=True,
                               offset_s=2.5, events=[e], rubric=item['rubric'] if kind == 'correction' else e['text']))
    return base + probes


def pools(storage, timing, blocked, counts):
    import pyarrow.ipc as ipc
    index, _ = gate.build_eval_index(storage)
    excluded, reserved, _ = exclusions(timing)
    held = set(json.loads((timing/'b35/data.json').read_bytes())['heldout_items'])
    aliases = audit.general_source_aliases(storage)
    frozen = timing/'b30/export_bt4/arm_S/selection_ids.jsonl'
    for row in audit.read_rows(frozen):
        if row['provenance']['spec_id'] in held:
            blocked.update(row['source_ids'])
    # Include the RL monitor's source aliases, even for correction groups
    # whose primary key is ev/gsm8k_train/... rather than gsm8k_train/...
    from rtstream import rl_native_data as native, rl_native_paired as paired
    locked = timing/'rl_n1d160/train_code4/lock/heldout.jsonl'
    if sha(locked) != paired.HELDOUT:
        raise ValueError('Changed monitor panel')
    for s in audit.read_rows(locked):
        excluded.add(s)
    extra = native.exclusions(storage)
    blocked.update(excluded.ids)
    blocked.update(s['src'] for s in audit.read_rows(timing/'dolly_panel/panel_specs.jsonl'))
    blocked.update(k for key in list(blocked) for k in aliases.get(key, ()))
    arrow, = (rtpaths.datasets_cache(storage) / 'openai___gsm8k/main').glob('*/*/gsm8k-train.arrow')
    with ipc.open_stream(str(arrow)) as stream:
        raw = stream.read_all().to_pylist()
    edits = {}
    for filename in ('groups.jsonl', 'groups_new_corr.jsonl'):
        for g in audit.read_rows(storage/'data/cf/events_train'/filename):
            if g['op'] in ('o1_mid', 'o1_endq'):
                edits[g['gsm8k_idx']] = dict(old=g['N'], new=g['N2'],
                    corrected_gold=next(b['gold_chain'] for b in g['branches'] if b['src'] == 'real'))
    rng = random.Random(SEED)
    groups = {'math': [], 'dolly': [], 'edit': []}
    seen = set()

    def eligible(src, q, ids, task):
        norm = audit.normalize(q)
        text = DETAIL[task]+' '+q
        if ids & blocked or norm in seen or norm in excluded.questions or not 5 <= len(q.split()) <= 160:
            counts['blocked_or_length'] += 1
            return False
        if native.overlap(extra, dict(id='fix/'+src, src=src, text=q, task=task)):
            counts['extra_holdouts'] += 1
            return False
        if gate.contamination_hits(index, {}, src, 'streaming', [q, text], ids):
            counts['eval_hits'] += 1
            return False
        seen.add(norm)
        return True

    for i, x in enumerate(raw):
        src, q = f'gsm8k_train/{i}', x['question'].strip()
        if not eligible(src, q, {src}, 'gsm8k'):
            continue
        value = re.search(r'(?<![\d.,])\b\d+\b(?![.,]\d)', q)
        item = dict(task='gsm8k', src=src, text=DETAIL['gsm8k']+' '+q,
                    gold=x['answer'].split('####')[-1].strip().replace(',', ''),
                    value=value[0] if value else None)
        if i in edits:
            groups['edit'].append(dict(item, **edits[i]))
        else:
            groups['math'].append(item)
    for x in audit.read_rows(storage/'data/stage_b/general_train.jsonl'):
        q = x['rounds'][0].strip()
        if eligible(x['key'], q, aliases[x['key']], 'dolly'):
            groups['dolly'].append(dict(task='dolly', src=x['key'], text=DETAIL['dolly']+' '+q, gold=None))
    for k, pool in groups.items():
        rng.shuffle(pool)
        counts[k] = len(pool)
    return groups, reserved


def build(storage, n=3000, *, original=None, parent=None, gate_rows=None, inherited=()):
    timing = storage/'runs/timing'
    base, _ = panel(timing)
    blocked = {s['src'] for s in base}
    stats = Counter()
    groups, reserved = pools(storage, timing, blocked, stats)
    rng = random.Random(SEED)
    specs = []
    # Interleave kinds for a representative pilot.
    for i in range(n):
        k, j = i % len(KINDS), i // len(KINDS)
        kind = KINDS[k]
        source = 'edit' if kind == 'correction' else 'dolly' if (j+k+j//10) % 2 else 'math'
        item = groups[source].pop()
        if kind == 'correction':
            item.update(gold_old=item['gold'], gold=item['corrected_gold'], N=item['old'], N2=item['new'])
        offset = .5 * (1 + (j + k*3) % 10)
        e = event(kind, j + 7*(j//20), offset, item, 'train')
        specs.append(dict(item, id=f'fix/{i}/{kind}', seed=rng.randrange(1 << 30), task=item['task'],
                          kind='speech', tier='mid', case='ontime', events=[e], probe=kind, offset_s=offset,
                          tsample_seed_slot=i, recovery=kind in KEEP and j % 9 < 7))
    if original is not None:
        if specs != original or n != 3000:
            raise ValueError('Audited inventory no longer reproduces plan')
        specs = capped(original, groups, rng, base)
    forbidden = set(inherited)
    if parent is not None:
        if specs != parent or not gate_rows:
            raise ValueError('Audited inventory no longer reproduces plan_v2 or missing gate')
        forbidden = set().union(*phrase_sources(base, gate_rows, inherited).values())
        blocked.update(s['src'] for s in gate_rows)
        first_slot = next_slot = 1 + max(s['tsample_seed_slot'] for s in parent)
        for i, old in enumerate(parent):
            if phrases([old]) & forbidden:
                specs[i] = replacement(old, old['offset_s'], next_slot, groups, rng, forbidden)
                next_slot += 1
        if not inherited and next_slot - first_slot != 140:
            raise ValueError('Expected 140 legacy phrase replacements')
    if len({s['src'] for s in specs}) != n:
        raise ValueError('Repeated training source')
    verify(specs, blocked, reserved, forbidden=forbidden)
    return specs, dict(seed=SEED, inventory=stats, blocked=len(blocked), forms=heldout(),
                       kinds=Counter(s['probe'] for s in specs), tasks=Counter(s['task'] for s in specs),
                       recovery=sum(s['recovery'] for s in specs), offsets=Counter(s['offset_s'] for s in specs))


def capped(original, groups, rng, panel_rows):
    kept = [s for s in original if s['offset_s'] <= 3]
    counts = Counter((s['probe'], s['offset_s']) for s in kept)
    slots = {}
    # Six rows of seven kinds, with three rotating extra slots per offset.
    for k, kind in enumerate(KINDS):
        slots[kind] = []
        for j in range(6):
            offset = (j+1)/2
            target = 71 + ((k-3*j) % 7 < 3)
            slots[kind].extend([offset]*(target-counts[kind, offset]))
        rng.shuffle(slots[kind])
    legacy = phrases(panel_rows)
    added = []
    for old in original:
        if old['offset_s'] <= 3:
            continue
        kind = old['probe']
        offset = slots[kind].pop()
        added.append(replacement(old, offset, len(original) + len(added), groups, rng, legacy))
    if len(kept) != 1800 or any(slots.values()):
        raise ValueError('Unfilled capped plan')
    return kept + added


def replacement(old, offset, i, groups, rng, forbidden):
    kind = old['probe']
    source = 'edit' if kind == 'correction' else 'dolly' if old['task'] == 'dolly' else 'math'
    item = groups[source].pop()
    if kind == 'correction':
        item.update(gold_old=item['gold'], gold=item['corrected_gold'], N=item['old'], N2=item['new'])
    # Preserve the replaced slot's filler allocation while avoiding legacy panel phrases.
    start = rng.randrange(10000)*2 + int(old['events'][0]['filler'])
    for slot in range(start, start+100, 2):
        e = event(kind, slot, offset, item, 'train')
        if surface(e['text']) not in forbidden:
            break
    else:
        raise ValueError(f'No eligible form for {kind}')
    return dict(item, id=f'fix/{i}/{kind}', seed=rng.randrange(1 << 30),
                kind='speech', tier='mid', case='ontime', events=[e], probe=kind,
                offset_s=offset, tsample_seed_slot=i, recovery=old['recovery'])


# The live plan predates the manifest field and is immutable during regen.
V2B_EXCLUSION_SHA = '18ffa64ddf1f0c9bf7ec682e41764f51ead1c6e11863b974767accaf065a8c51'


def load_exclusion(path):
    raw = (path/'phrase_exclusion.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads((path/'manifest.json').read_bytes())
    fallback = V2B_EXCLUSION_SHA if path.name == 'plan_v2b' else None
    if digest != manifest.get('phrase_exclusion_sha256', fallback):
        raise ValueError('Phrase exclusion hash mismatch')
    return raw, digest


def write_exclusion(timing, path, manifest, inherited=()):
    base, _ = panel(timing)
    if (sha(path/'gate.jsonl') != manifest['gate_sha256']
            or sha(path/'heldout.json') != manifest['heldout_sha256']
            or json.loads((path/'heldout.json').read_bytes()) != manifest['forms']
            or manifest['forms'] != heldout()
            or sha(path/'specs.jsonl') != manifest['specs_sha256']):
        raise ValueError('Phrase exclusion inputs changed')
    sources = phrase_sources(base, audit.read_rows(path/'gate.jsonl'), inherited)
    blocked = sorted(set().union(*sources.values()))
    verify(audit.read_rows(path/'specs.jsonl'), set(), forbidden=blocked)
    sources_sha = {name: sha(timing/name) for name in
                   ('collision/phase2/specs.jsonl', 'collision/phase2/v2/specs.jsonl')}
    sources_sha.update({'gate.jsonl': manifest['gate_sha256'], 'heldout.json': manifest['heldout_sha256'],
                        'rtstream/collision_forms_v1.json': sha(FORMS)})
    if inherited:
        sources_sha['parent/phrase_exclusion.json'] = manifest['parent_phrase_exclusion_sha256']
    data = dict(version=1, normalization=dict(
        name='surface', code='analysis.exp02.collision_specs.surface',
        rule='Remove BANK prefixes in order, then apply analysis.exp02.null_definitions.template',
        heldout_values=dict(value=8, old=8, new=9)),
        source_sha256=sources_sha, sources={k: sorted(v) for k, v in sources.items()},
        phrases=blocked, phrases_sha256=hashlib.sha256(json.dumps(blocked, separators=(',', ':')).encode()).hexdigest())
    file = path/'phrase_exclusion.json'
    with file.open('x') as out:
        print(json.dumps(data, sort_keys=True, indent=2), file=out)
    return sha(file)


if __name__ == '__main__':
    import argparse
    from analysis.exp02.collision_fix import ROOT, TIMING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['exclusion'])
    parser.add_argument('--plan', choices=['plan_v2b'], required=True)
    path = ROOT/parser.parse_args().plan
    print(write_exclusion(TIMING, path, json.loads((path/'manifest.json').read_bytes())))
