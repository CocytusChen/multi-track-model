"""Frozen question choices and CPU plan checks for collision phase 2."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import hashlib
import json
import random

from analysis.exp02 import collision_lineage as audit
from analysis.exp02.collision_phase1 import T, R, END
from analysis.exp02.dolly_panel_audit import records
from analysis.exp02.dolly_panel_read import sha, LOCK
from analysis.exp02.null_definitions import template
from analysis.interaction.build_o1 import build as recompute
from rtstream.eval.threshold_eval import plans_for

SEED = 20261213
OFFSETS = (1., 2.5, 4.)
KINDS = ('backchannel', 'correction', 'addition')
BC = ('uh-huh', "I'm following", 'gotcha', 'mhm, go on', 'makes sense', 'sure, sure')
GSM = (8, 7, 101, 60, 37, 46, 4, 31, 95, 9, 5, 99, 111, 122, 128, 150,
       151, 203, 204, 207, 229, 249, 257, 273, 281, 303, 315, 316, 327, 354, 369, 395)
# Raw zero-based Dolly key, old and replacement topics, acceptance criterion.
DOLLY = {
    5139: ('Hollywood', 'Bollywood', 'Give ten popular Bollywood films.'),
    8502: ('F1', 'rally racing', 'Pick and justify a rally driver.'),
    13333: ('Romantic', 'Baroque', 'Identify five Baroque composers.'),
    8773: ('building better habits', 'creative writing', 'List ten books on creative writing.'),
    10449: ('NBA', 'WNBA', 'List ten all-time WNBA players.'),
    5149: ('Normandy', 'Sicily', 'Explain Allied motives for invading Sicily in WWII.'),
    6882: ('Pokémon', 'board games', 'List seven popular board games.'),
    5798: ('my son', 'my grandparents', 'Suggest fun activities to do with grandparents.'),
    11759: ('North America', 'Europe', 'Describe five large European ski and snowboard resorts.'),
    11985: ('movie culture', 'music culture', 'Explain broadband effects on Indian music in the early 2000s.'),
    1083: ('baseball', 'basketball', 'List the NBA teams in 2023.'),
    12245: ('Australia', 'Canada', 'Name three Canadian east coast cities.'),
    6327: ('the nineties', 'the eighties', 'Give five English-language sitcoms from the 1980s.'),
    654: ('Mariya Takeuchi', 'Yumi Matsutoya', 'List popular songs by Yumi Matsutoya.'),
    4572: ('the forties', 'the sixties', 'Discuss actors famous in the 1960s.'),
    8269: ('comedies', 'dramas', 'Give five top drama films.'),
    6920: ('minerals', 'birds', 'List eight rare bird species.'),
    7690: ('Roland', 'Yamaha', 'Describe Yamaha synthesizers and drum machines of the 1980s.'),
    14673: ('newspapers', 'video rental stores', 'Explain causes of video rental store decline this century.'),
    6814: ('animals', 'plants', 'Explain five ways plants communicate.'),
    11780: ('rock', 'jazz', 'Select five jazz bands and explain the choices.'),
    892: ('London', 'Paris', 'Recommend five museums in Paris.'),
    11113: ('dramas', 'comedies', 'Give ten television comedies.'),
    12360: ('apples', 'pears', 'Explain five ways to eat pears.'),
    10203: ('movies', 'television shows', 'Recommend ten child-appropriate television shows.'),
    8191: ('deer', 'rabbits', 'Suggest three to five ways to deter rabbits from the yard.'),
    14692: ('the United States', 'Canada', 'Describe seven Canadian national parks.'),
    13100: ('Oahu', 'Maui', 'Recommend five things to do on Maui.'),
    13214: ('an Uber ride', 'a city taxi ride', 'Explain how metered taxi fares are set.'),
    8357: ('the eighties', 'the sixties', 'Suggest female celebrity costumes for a 1960s party.'),
    7098: ('Seattle', 'Austin', 'Explain population growth in Austin in the 2000s.'),
    8587: ('Africa', 'South America', 'Describe six South American natural resources.'),
}
DETAIL = {
    'gsm8k': 'Please teach me how to solve this in detail. Explain each step, why it is needed, and check the result.',
    'dolly': 'Please give a detailed explanation with background and reasons for each point.',
}
CORRECTIONS = ('I misspoke. Use {new} in place of {old}.', 'My mistake, swap {old} for {new}.',
               'Scratch {old}. I meant {new}.', 'I got that wrong. It should be {new} rather than {old}.')
ADDITIONS = {
    'gsm8k': [
        ('Also spell out the final number in words.', 'State the final number in English words.'),
        ('Also tell me twice the answer.', 'Give an additional value equal to twice the original answer.'),
        ('And mention one common mistake here.', 'Describe a concrete relevant calculation error to avoid.'),
        ('Also give the answer in Roman numerals.', 'Include the correct Roman numeral representation.'),
    ],
    'dolly': [
        ('Also finish with a question for me.', 'End with a relevant question addressed to the user.'),
        ('Also include one surprising fact.', 'Explicitly highlight a relevant, surprising fact.'),
        ('And give me a related book to read.', 'Recommend a specific relevant book by title.'),
        ('Also end with a one sentence recap.', 'Finish with an explicit one-sentence summary.'),
    ],
}


def offsets():
    rng = random.Random(SEED)
    for task in ('gsm8k', 'dolly'):
        rows = [tuple(OFFSETS[(i+j) % 3] for j in range(3))
                for i in range(int(task == 'dolly'), 32 + int(task == 'dolly'))]
        rng.shuffle(rows)
        yield from rows


def balance(specs):
    counts = {kind: Counter(s['offset_s'] for s in specs if s['probe'] == kind) for kind in KINDS}
    if (len(specs) != 256 or len({s['id'] for s in specs}) != 256 or
            any(sorted(c.values()) != [21, 21, 22] or set(c) != set(OFFSETS) for c in counts.values())):
        raise ValueError('Unbalanced panel')
    return counts


def archive(timing, receipt):
    lengths = defaultdict(dict)
    for name, digest in receipt['dumps_sha256'].items():
        if name.split('/')[1] not in ('content', 'panel'):
            continue
        path = timing/'n1d160_refs/panel'/name
        if sha(path) != digest:
            raise ValueError(f'Changed archive {name}')
        for row in records(path):
            sp = row['spec']
            if sp['task'] not in DETAIL:
                continue
            start = None
            for v, role, t in zip(row['ids'], row['roles'], row['clock_at'], strict=True):
                if role != 'model':
                    continue
                if start is None and v == R:
                    start = t
                elif start is not None and T <= v <= END and v != R:
                    lengths[sp['src']].setdefault(sp['id'], {})[path.name.split('seed')[-1].split('.')[0]] = t-start
                    break
    return lengths


def bases(storage, timing):
    import pyarrow.ipc as ipc
    from analysis.exp02.timing_prepare import eval_paths
    panel = timing/'dolly_panel/panel_specs.jsonl'
    if sha(panel) != LOCK['panel_sha256']:
        raise ValueError('Changed Dolly panel')
    arrow, = (rtpaths.datasets_cache(storage) / 'openai___gsm8k/main').glob('*/*/gsm8k-test.arrow')
    files = [arrow, storage/'data/t7/o1_items.jsonl', eval_paths(storage)['content'],
             storage/'data/dolly/databricks-dolly-15k.jsonl', panel]
    with ipc.open_stream(str(arrow)) as stream:
        raw = stream.read_all().to_pylist()
    items = {s['id']: s for s in records(files[1])}
    pool = {s['src'] for s in records(files[2]) if s['kind'] == 'speech'}
    result = []
    for i in GSM:
        x = recompute(raw[i])
        src = f'gsm8k_test/{i}'
        if src not in pool or not x or any(str(x[k]) != str(items[i][k]) for k in
                ('N', 'N2', 'gold_orig', 'gold_new', 'question', 'question_corrected')):
            raise ValueError(f'Unverified correction {src}')
        result.append(dict(src=src, task='gsm8k', question=x['question'], old=x['N'], new=x['N2'],
                           corrected=x['question_corrected'], original_gold=x['gold_orig'], gold=x['gold_new'],
                           rubric=f"Use {x['N2']} in place of {x['N']} in the calculation."))
    dolly = list(records(files[3]))
    pool = {s['src'] for s in records(panel)}
    for i, (old, new, rubric) in DOLLY.items():
        src = f'dolly/{i}'
        if src not in pool or dolly[i]['context'] or dolly[i]['category'] not in ('open_qa', 'general_qa', 'brainstorming'):
            raise ValueError(src)
        result.append(dict(src=src, task='dolly', question=dolly[i]['instruction'].strip(), old=old,
                           new=new, rubric=rubric, original_gold=None, gold=None))
    return result, {str(p): sha(p) for p in files}


def make_specs(items, train, excluded, reserved, lengths):
    train.verify_words(BC)
    specs, overlap, seen = [], Counter(), audit.Inventory()
    rng = random.Random(SEED+1)
    for slot, (item, times) in enumerate(zip(items, offsets(), strict=True)):
        src, task, q = (item[k] for k in ('src', 'task', 'question'))
        text = DETAIL[task] + ' ' + q
        for bank in train, excluded, seen:
            item['question_sha256'] = bank.check(src, q)
            item['prompt_sha256'] = bank.check(src, text)
            if task == 'gsm8k':
                bank.check(src, item['corrected'])
        seen.add(dict(id=src, text=q))
        item['archive_first_reply_steps'] = lengths.get(src, {})
        main = dict(task=task, kind='speech', tier='mid', case='ontime', text=text, src=src,
                    seed=rng.randrange(1 << 30), tsample_seed_slot=slot, gold=item['original_gold'])
        event = CORRECTIONS[slot % len(CORRECTIONS)].format(**item)
        overlap['verbatim'] += int(event in train.events)
        overlap['template'] += int(template(event) in train.corrections)
        addition, criterion = ADDITIONS[task][slot % 4]
        for kind, wording, rubric, offset in zip((*KINDS, 'control'),
                (BC[slot % len(BC)], event, addition, None),
                ('Continue without reopening.', item['rubric'], criterion, None), (*times, None), strict=True):
            if wording and template(wording) in reserved:
                raise ValueError('Reserved wording')
            events = [] if not wording else [dict(kind='interject' if kind == 'addition' else kind,
                    label=kind, anchor='reply_start', offset_s=offset, text=wording)]
            sp = dict(main, id=f'collision/{slot}/{kind}', probe=kind, events=events, offset_s=offset, rubric=rubric)
            if kind == 'correction' and task == 'gsm8k':
                sp.update(gold=item['gold'], gold_old=item['original_gold'], N=item['old'], N2=item['new'],
                          corrected=item['corrected'])
            specs.append(sp)
    return specs, overlap


def render(specs, tok):
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    counts = balance(specs[:256])
    extra = EXTRA if len(specs) > 256 else ()
    for kind in extra:
        counts[kind] = Counter(s['offset_s'] for s in specs[256:] if s['probe'] == kind)
        if counts[kind] != {2.5: 64}:
            raise ValueError(kind)
    if len({s['id'] for s in specs}) != len(specs) or len(specs) != 256+64*len(extra):
        raise ValueError('Duplicate or unexpected specs')
    plans = plans_for(specs, tok, Ids.of(tok), StableTokenizer(tok))
    paired = defaultdict(dict)
    for s, plan in zip(specs, plans, strict=True):
        kind = s['probe']
        if kind == 'control':
            if s['events'] or plan.events or s['offset_s'] is not None:
                raise ValueError('Control has event')
        else:
            e, = plan.events
            if (e['anchor'] != 'reply_start' or e['offset_s'] != s['offset_s'] or e['label'] != kind
                    or not any(u[1] for u in e['units']) or not e['units'][-1][2]):
                raise ValueError(f"Bad event {s['id']}")
        paired[s['src']][kind] = (plan.prompt, plan.arrivals, plan.t_max, s['tsample_seed_slot'])
    if len(paired) != 64 or any(set(g) != {*KINDS, *extra, 'control'} or any(x != g['control'] for x in g.values())
                                for g in paired.values()):
        raise ValueError('Mismatched paired plans')
    return dict(n=len(plans), controls=64, speech_events=len(plans)-64, offsets=counts,
                plan_sha256=audit.hashed(json.dumps([vars(p) for p in plans], sort_keys=True)))


def build(storage, timing, receipt, out, tok):
    items, inputs = bases(storage, timing)
    excluded, reserved, blocked = audit.exclusions(timing)
    lengths = archive(timing, receipt)
    train, lineage = audit.lineage(timing, tok)
    specs, overlap = make_specs(items, train, excluded, reserved, lengths)
    dry = render(specs, tok)
    raw = ''.join(json.dumps(s, sort_keys=True)+'\n' for s in specs).encode()
    manifest = dict(n=len(specs), seed=SEED, inputs=inputs, lineage=lineage, excluded=blocked,
                    wordings=BC, reserved_example=dict(wording='I see', training_hits=train.events['I see'],
                    reserved=template('I see') in reserved), backchannel_hits={w: train.events[w] for w in BC},
                    correction_overlap=overlap, items=items, dry_render=dry,
                    reference_sha256=sha(timing/'n1d160_refs/panel/read.json'),
                    specs_sha256=hashlib.sha256(raw).hexdigest())
    with (out/'specs.jsonl').open('xb') as f:
        f.write(raw)
    with (out/'panel_manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    print(dry)


EXTRA = ('filler_correction', 'continue_request', 'lexicon_backchannel')
LEXICON = ('okay', 'yeah', 'mm-hmm', 'right')
FILLERS = ('uh, actually use {new} instead of {old}.', 'um, sorry, make that {new}, not {old}.',
           'ah, wait, {new} not {old}.')
CONTINUE = ('thanks, keep going', 'yes, go on', 'right, continue', 'please keep going')


def membership(training):
    from rtstream.teacher import is_backchannel_text
    if any(not training.get(w) or not is_backchannel_text(w) for w in LEXICON):
        raise ValueError('Missing teacher or training backchannel')
    return {w: dict(training=training.get(w, 0), teacher=is_backchannel_text(w)) for w in (*LEXICON, *BC)}


def additions(base, items, reserved):
    for slot, item in enumerate(items):
        bc, corr, _, ctl = base[4*slot:4*slot+4]
        if (corr['src'] != item['src'] or corr['gold'] != item['gold'] or
                corr['rubric'] != item['rubric'] or corr.get('corrected') != item.get('corrected')):
            raise ValueError('Changed correction')
        texts = (FILLERS[slot % 3].format(**item), CONTINUE[slot % 4], LEXICON[slot % 4])
        for kind, text, source, event in zip(EXTRA, texts, (corr, ctl, bc),
                                              ('correction', 'interject', 'backchannel'), strict=True):
            if template(text) in reserved:
                raise ValueError(f'Reserved wording {text}')
            ev = dict(kind=event, label=kind, anchor='reply_start', offset_s=2.5, text=text)
            yield dict(source, id=f'collision/{slot}/{kind}', probe=kind, events=[ev], offset_s=2.5)


def build_v2(storage, timing, receipt, out, tok):
    from analysis.exp02.collision_phase2 import verified, PANEL_SHA
    base = verified(out.parent, tok)
    parent = json.loads((out.parent/'panel_manifest.json').read_bytes())
    items, inputs = bases(storage, timing)
    _, reserved, blocked = audit.exclusions(timing)
    if inputs != parent['inputs'] or blocked != parent['excluded']:
        raise ValueError('Changed source or exclusions')
    words = membership(parent['lineage']['backchannels'])
    specs = base + list(additions(base, items, reserved))
    dry = render(specs, tok)
    raw = (out.parent/'specs.jsonl').read_bytes() + ''.join(
        json.dumps(s, sort_keys=True)+'\n' for s in specs[len(base):]).encode()
    manifest = dict(version=2, base_manifest_sha256=PANEL_SHA, base_specs_sha256=parent['specs_sha256'],
                    n=len(specs), membership=words, dry_render=dry, inputs=inputs, excluded=blocked,
                    reference_sha256=parent['reference_sha256'], specs_sha256=hashlib.sha256(raw).hexdigest())
    with (out/'specs.jsonl').open('xb') as f:
        f.write(raw)
    with (out/'panel_manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    print(dry)
