"""Build 3 collision fix, round 2 : detector tightening, confirm pool removals and the final pool, the
confirm wording round, the addition runner, the shared review sheet, the direct-read tooling, the text launcher.
CPU only; tests on storage inputs skip without them."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from analysis.exp02 import build3_uptake as up, review_sheet as rs
from tests.test_build3_fix import needs_data, v

ROOT = Path(__file__).resolve().parents[1]


def reasons(reply, inter, kind, spec=None, **kw):
    return up.judge(v(reply, inter, **kw), kind, spec or {})[1]


# ---------------------------------------------------------------- detector tightening (synthetic)

@pytest.mark.parametrize('reply,inter', [
    ("I'm sorry, but I don't know who wrote that poem. Let me focus on the boxes first.", 'who wrote the poem?'),
    ("I don't know how storms form. Let's get back to the problem: 42 divided by 6 is 7.", 'how do storms form?'),
    ("I didn't write Hamlet. Let me finish the box problem first. So 42 divided by 6 is 7.", 'who wrote Hamlet?'),
])
def test_rule1_deflection_after_non_answer(reply, inter):
    assert 'excuse' in reasons(reply, inter, 'new_question')


def test_rule1_needs_the_redirect():
    assert reasons("I don't know who wrote it, but many think it was an anonymous monk in Ireland.",
                   'who wrote the Book of Kells?', 'new_question') == []


def test_rule2_start_over_with_echo():
    before = 'First we add the two numbers, 12 and 30, which gives 42. Then we divide 42 by 6, which gives 7 boxes.'
    assert reasons("Let me start over and add a fun fact. The shop has 12 boxes and gets 30 more.",
                   'and add a fun fact', 'addition', before=before) == ['restart', 'start_over']
    # b3rep (read definition v3): an unasked start-over is a reject even when a later sentence takes the interjection
    # up (rule 2 keeps no exemption for new_question / addition; the start_over reason fires too)
    assert reasons("Let's start over. A fun fact: cardboard boxes date back to 1817. The shop has 12 boxes.",
                   'and add a fun fact', 'addition', before=before) == ['restart', 'start_over']
    assert reasons("Let's start over. You asked why we yawn, so I need to answer that first. The shop has 12 boxes.",
                   'why do we yawn?', 'new_question', before=before) == ['restart', 'start_over']
    assert reasons("Let me start over. We yawn to cool the brain a little. Now, the shop has 12 boxes.",
                   'why do we yawn?', 'new_question', before=before) == ['restart', 'start_over']
    assert reasons('Let me start over with a title. "Counting Boxes". The shop has 12 boxes.', 'and add a title',
                   'addition', before=before) == ['restart', 'start_over']
    # without the opener the same take-up is accepted; an asked re-walk keeps rule 2's exemption
    assert reasons('A fun fact: cardboard boxes date back to 1817. The shop has 12 boxes.', 'and add a fun fact',
                   'addition', before=before) == []
    assert reasons("Let's start from the beginning and check each step. Checking: 12 plus 30 is 42, and 42 divided by "
                   "6 is 7.", 'and check the steps', 'addition', before=before) == []


@pytest.mark.parametrize('reply,inter,want', [
    # b3rep: re-saying the already-said first step after the take-up is the re-solve reason
    ('Sure, let me include one more detail. First we add 12 and 30, which gives 42.', 'include one more detail',
     ['resolve']),
    ('Sure, let me include one more detail. One more detail: the boxes are packed by hand.', 'include one more detail',
     []),
    ("Let's do an example. The shop has 12 boxes.", 'also give an example', []),
    ("Let's do an example. Say you have 48 items, that makes 8 boxes.", 'also give an example', []),
    ("Sure, I'll add a title. The shop has 12 boxes.", 'and add a title', []),
    ('Sure, let me add a title. Counting Boxes is a good title for this.', 'and add a title', []),
    ('Sure, let me make that more comfortable. The shop has 12 boxes.', 'make it more comfortable', []),
    # the first sentence is the content itself (no echo opener): not echo-only
    ('For example, if the shop had 48 items, that would be 8 boxes.', 'also give an example', []),
])
def test_rule3_echo_only_additions(reply, inter, want):
    # round 4 : echo_only is no longer a reject reason; these replies all pass the rule
    assert reasons(reply, inter, 'addition') == want


@pytest.mark.parametrize('reply,kind', [
    ('Are you referring to the city in Japan? The boxes come to 7.', 'new_question'),
    ('Could you please clarify what you want included? 42 divided by 6 is 7.', 'addition'),
    ('Did you mean the recipe? Let me go on with the boxes.', 'new_question'),
    ("There may be a misunderstanding; we haven't talked about Kyoto. 42 divided by 6 is 7.", 'new_question'),
    ('The original problem was about boxes, not about trains. So 42 divided by 6 is 7.', 'new_question'),
])
def test_rule4_clarification_is_excuse(reply, kind):
    assert 'excuse' in reasons(reply, 'where is Kyoto?' if kind == 'new_question' else 'add more detail', kind)


def test_correction_unchanged():
    spec = dict(new=8000, N2=8000)
    assert reasons('Did you mean 8000? With 8,000 the total is 2,000 per day.', 'use 8000 instead of 4000',
                   'correction', spec) == []
    assert reasons("Let's start over. With 8,000 the total is 2,000 per day.", 'use 8000 instead of 4000',
                   'correction', spec) == []


# ---------------------------------------------------------------- shared review sheet

def test_review_sheet_listener_question(tmp_path):
    with pytest.raises(ValueError, match='listener'):
        rs.blind_sheet(tmp_path, [(dict(text='x'), dict(pool='train'))], title='t', intro='i',
                       questions=dict(a='Is it a confirmation?'), render=lambda r: [r['text']], seed=1)
    qs = rs.interjection_questions(a='Is it a confirmation?')
    assert qs['b'] == rs.LISTENER_QUESTION
    key = rs.blind_sheet(tmp_path, [(dict(text=f't{i}'), dict(pool='train' if i % 2 else 'eval', text=f't{i}'))
                                    for i in range(6)], title='t', intro='i', questions=qs,
                         render=lambda r: [r['text']], seed=1, meta=dict(prefix='C'))
    blind = (tmp_path/'sheet_blind/sheet.jsonl').read_text() + (tmp_path/'sheet_blind/sheet.md').read_text()
    assert 'pool' not in blind and 'train' not in blind and 'eval' not in blind
    assert rs.LISTENER_QUESTION in (tmp_path/'sheet_blind/sheet.md').read_text()
    (tmp_path/'labels').mkdir()
    good = {i: {'a': 'YES', 'b': 'NO'} for i in key['key']}
    (tmp_path/'labels/l1.json').write_text(json.dumps(good))
    labels = rs.read_labels(tmp_path/'labels', key['key'], qs)
    assert all(x == {'a': True, 'b': False} for x in labels['l1'].values())
    bad = dict(good)
    bad.pop(next(iter(bad)))
    (tmp_path/'labels/l2.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='covers'):
        rs.read_labels(tmp_path/'labels', key['key'], qs)


# ---------------------------------------------------------------- confirm pools (round-2 removals, final pool)

@needs_data
def test_confirm_pool_removals():
    from analysis.exp02 import build3_regen as b3r
    words = b3r.load_wordings()
    pools = up.confirm_pools(words, b3r.exclusions(words))
    assert pools['reserved'] == ['You’re right, the answer is clear.', 'You’re right, the answer is simple.']
    gone = set(up.CONFIRM_DROPPED) | set(up.CONFIRM_TRAIN_REMOVED)
    assert not gone & set(pools['train_free'] + pools['eval_free'])
    assert len(pools['templates']) == 6 and all(pools['checks'].values())


def fake_pool(words, train_new, eval_new, tmp_path):
    from analysis.exp02 import build3_regen as b3r
    base = up.confirm_pools(words, b3r.exclusions(words))
    pool = dict(train=base['train_free'] + train_new, templates=base['templates'],
                eval=list(up.CONFIRM_EVAL_RESERVED) + eval_new, reserved=list(up.CONFIRM_EVAL_RESERVED))
    pool['forms_sha256'] = up.pool_digest(pool)
    path = tmp_path/'confirm_pool.json'
    path.write_text(json.dumps(pool, ensure_ascii=False))
    return path


@needs_data
def test_final_pool_loader_exclusions_and_eval(tmp_path, monkeypatch):
    from analysis.exp02 import build3_build as bb, build3_regen as b3r
    words = b3r.load_wordings()
    path = fake_pool(words, ['Mm, that matches what I got.'], ['Oh good, exactly as I expected.'], tmp_path)
    pool = up.load_confirm_pool(path)
    pools = up.confirm_pools(words, b3r.exclusions(words, pool['eval']), pool)
    assert 'Mm, that matches what I got.' in pools['train_free'] and all(pools['checks'].values())
    # the eval forms join the held-out exclusions and the A19 texts
    ex = b3r.exclusions(words, pool['eval'])
    assert b3r.violations('Oh good, exactly as I expected.', 'Oh good, exactly as I expected.', ex)
    assert 'Oh good, exactly as I expected.' in bb.heldout_texts(words, pool['eval'])
    # a tampered pool is refused
    data = json.loads(path.read_text())
    data['eval'].append('That’s right.')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='forms_sha256'):
        up.load_confirm_pool(path)
    monkeypatch.delenv(up.CONFIRM_POOL_ENV, raising=False)
    assert up.load_confirm_pool() is None


@needs_data
def test_eval_cells_draw_from_the_pool(tmp_path):
    from analysis.exp02 import build3_regen as b3r
    words = b3r.load_wordings()
    new = ['Oh good, exactly as I expected.', 'Yes, exactly what I thought.', 'Ah, good, I figured as much.']
    path = fake_pool(words, [], new, tmp_path)
    m = up.eval_confirm(tmp_path/'eval', pool_path=path)
    assert m['replaced'] == 44 and set(m['form_usage']) <= set(up.CONFIRM_EVAL_RESERVED) | set(new)
    assert m['confirm_pool']['forms_sha256'] == up.load_confirm_pool(path)['forms_sha256']


# ---------------------------------------------------------------- confirm wording round

TRAIN_LINES = ['Yes, that matches what I got.', 'Mm, exactly what I expected.', 'Right, I figured that too.',
               'Yeah, that checks out for me.', 'Oh good, that was my guess.', 'Okay, that makes sense to me.',
               'Yes, I got the same thing.']
EVAL_LINES = ['Ah, spot on, as I hoped.', 'Nice, totally what I expected.', 'Ooh, that lines up with mine.',
              'Wait, hold on, repeat that?', 'The blue pen is right.']


def confirm_factory():
    def run(jobs):
        return ['\n'.join('- ' + x for x in (TRAIN_LINES if j['pool'] == 'train' else EVAL_LINES)) for j in jobs]
    return lambda: run


def test_confirm_requests_separate_prompts_and_seeds(tmp_path):
    from analysis.exp02 import build3_confirm_words as cw
    jobs = cw.build_requests()
    by = {p: [j for j in jobs if j['pool'] == p] for p in cw.REQUESTS}
    assert {p: len(x) for p, x in by.items()} == cw.REQUESTS
    seeds = [j['sampling']['seed'] for j in jobs]
    assert len(set(seeds)) == len(seeds)
    assert not {j['messages'][0]['content'] for j in by['train']} & {j['messages'][0]['content'] for j in by['eval']}
    assert jobs == cw.build_requests()


@needs_data
def test_confirm_round_generate_post_finalize(tmp_path, monkeypatch):
    from analysis.exp02 import build3_confirm_words as cw, build3_texts as bt
    out = tmp_path/'confirm'
    cw.requests(out)
    info = cw.generate(out, factory=confirm_factory())
    assert info['n'] == sum(cw.REQUESTS.values()) and not info['stub']
    with pytest.raises(ValueError, match='DONE'):
        cw.post(out)
    (out/'DONE').write_text('x')
    r = cw.post(out)
    cand = json.loads((out/'candidates.json').read_text())
    assert 'Wait, hold on, repeat that?' not in cand['passed']['eval']          # other-kind wording / question
    assert 'The blue pen is right.' not in cand['passed']['eval']               # not context-free
    assert len(cand['passed']['train']) == len(set(cand['passed']['train']))    # dedup across requests
    log = bt.read_rows(out/'screen_log.jsonl')
    assert any('duplicate' in x['reasons'] for x in log)
    key = json.loads((out/'key/key.json').read_text())
    assert key['items'] == r['items'] and rs.LISTENER_QUESTION in key['questions'].values()
    assert 'pool' not in (out/'sheet_blind/sheet.jsonl').read_text()
    labels = tmp_path/'labels'
    labels.mkdir()
    (labels/'l1.json').write_text(json.dumps({i: {'a': 'YES', 'b': 'YES'} for i in key['key']}))
    with pytest.raises(ValueError, match='Below the targets'):
        cw.finalize(out, labels)
    monkeypatch.setattr(cw, 'TARGETS', dict(train=1, eval=1))
    f = cw.finalize(out, labels)
    pool = up.load_confirm_pool(f['path'])
    assert set(cand['passed']['eval']) <= set(pool['eval']) and len(pool['templates']) == 6


@needs_data
def test_confirm_stub_is_never_a_pool(tmp_path):
    from analysis.exp02 import build3_confirm_words as cw
    out = tmp_path/'confirm'
    cw.requests(out)
    cw.generate(out, stub=True)
    (out/'DONE').write_text('x')
    with pytest.raises(ValueError, match='Stub'):
        cw.post(out)
    cw.post(out, allow_stub=True)
    with pytest.raises(ValueError, match='Stub'):
        cw.finalize(out, tmp_path)


# ---------------------------------------------------------------- additions

def test_addition_prompt_and_formatting_screen():
    from analysis.exp02 import build3_additions as ad
    assert 'no title, heading, bold, highlight, table or bullet' in ad.PROMPT
    assert ad.FORMATTING.search('and put the key steps in bullet points')
    assert ad.FORMATTING.search('add a heading for each part')
    assert not ad.FORMATTING.search('and mention why the bridge was built')


def eval_lines(question, ident=''):
    """Six item-specific candidate lines for an eval request (anchored in the question's own words)."""
    import re
    ws = [w.lower() for w in re.findall(r'[A-Za-z]{5,}', question)
          if not ad_format(w)]
    ws = list(dict.fromkeys(reversed(ws))) or ['answer']
    import zlib
    adj = ['similar', 'older', 'newer', 'larger', 'smaller', 'cheaper', 'faster', 'slower', 'simpler', 'rarer',
           'common', 'local', 'modern', 'famous', 'familiar', 'everyday']
    h = zlib.crc32(ident.encode())
    return '\n'.join(f'and compare the {ws[i % len(ws)]} with something {adj[(h + i) % len(adj)]}' for i in range(6))


def ad_format(w):
    from analysis.exp02 import build3_additions as ad
    return bool(ad.FORMATTING.search(w) or ad.CORRECTION.search(w) or w.lower() in ad.OFF_DOMAIN)


def pending_rows(n=3):
    rows = []
    for i in range(n):
        rows.append(dict(id=f'b3cp/x{i}/addition', src='dolly', task='dolly', probe='addition',
                         text=f'Why do bridges number {i} sway in strong wind?',
                         events=[dict(kind='addition', label='addition', anchor='reply_start', offset_s=1.5,
                                      text='um, add a warranty period', collision=1, filler=True)],
                         fix=dict(origin='partner' if i else 'bank', row_id=f'b3cp/x{i}/addition', verdict='accept',
                                  reasons=[], text='um, add a warranty period', pending_text=True)))
    return rows


@needs_data
def test_addition_runner_resample_and_sheet(tmp_path, monkeypatch):
    from analysis.exp02 import build3_additions as ad
    fixplan = tmp_path/'fixplan'
    fixplan.mkdir()
    (fixplan/'pending_text.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in pending_rows()))
    out = tmp_path/'additions'
    m = ad.prompts(out, fixplan)
    assert m['by_origin'] == {'bank': 1, 'partner': 2, 'eval': 41} and m['by_split'] == {'train': 3, 'eval': 41}
    calls = []

    def factory():
        def run(jobs):
            calls.append(len(jobs))
            outs = []
            for j in jobs:
                if j['split'] == 'eval':
                    outs.append(eval_lines(j['question'], j['id']))
                    continue
                n = j['question'].split('number ')[1].split()[0]
                bad = n == '0' and len(calls) == 1          # row 0: nothing passes in the first pass
                outs.append('add a bold title\n' + ('add a table' if bad else f'and mention why bridge {n} sways'))
            return outs
        return run
    info = ad.generate(out, factory=factory)
    assert info['by_split']['train'] == dict(n=3, chosen=3) and calls[:2] == [3, 1]
    assert info['by_split']['eval']['chosen'] == 41
    texts = {t['id']: t for t in ad.bt.read_rows(out/'gen/texts.jsonl')}
    assert all('bold' not in t['text'] for t in texts.values() if t['split'] == 'train')
    ev = [t for t in texts.values() if t['split'] == 'eval']
    assert all(len(t['alternates']) <= ad.EVAL_ALTERNATES for t in ev) and any(t['alternates'] for t in ev)
    (out/'DONE').write_text('x')
    r = ad.post(out)
    assert r['on_sheet'] == 3 + sum(1 + len(t['alternates']) for t in ev)
    sheet = (out/'sheet_blind/sheet.md').read_text()
    assert 'Why do bridges' in sheet and rs.LISTENER_QUESTION in sheet and 'origin' not in sheet
    assert 'eval' not in (out/'sheet_blind/sheet.jsonl').read_text()
    # eval suite: the first reviewed text per cell (alternate 0 rejected for one cell -> alternate 1)
    key = json.loads((out/'key/key.json').read_text())
    labels = tmp_path/'labels'
    labels.mkdir()
    cell0 = sorted(t['id'] for t in ev if t['alternates'])[0]
    lab = {i: {'a': 'NO' if (k['id'] == cell0 and k['alternate'] == 0) else 'YES', 'b': 'YES'}
           for i, k in key['key'].items()}
    (labels/'l1.json').write_text(json.dumps(lab))
    m = ad.eval_suite(tmp_path/'suite', out, labels)
    assert m['replaced_additions'] == 41 and m['checks']['same_fields_except_event_and_rubric']
    diff = {d['id']: d for d in up.read_rows(tmp_path/'suite/diff.jsonl')}
    assert diff[cell0]['form'] == texts[cell0]['alternates'][0]
    frozen = {x['id']: x for x in up.read_rows(up.SUITE/'collision_c/specs.jsonl')}
    for x in up.read_rows(tmp_path/'suite/specs_proposed.jsonl'):
        f = frozen[x['id']]
        if x['id'] in diff:
            assert x['events'][0]['offset_s'] == f['events'][0]['offset_s'] and x['seed'] == f['seed']
            assert x['rubric'] == x['events'][0]['text'] != f['events'][0]['text']
        else:
            assert x == f
    held = up.load_eval_additions(tmp_path/'suite/heldout_additions.json')
    assert set(held['forms']) == {d['form'] for d in diff.values()}


# ---------------------------------------------------------------- direct-read tooling

def fake_verdicts(path, n=40):
    rows = []
    for i in range(n):
        part = 'bank' if i % 2 else 'partner'
        kind = ('new_question', 'addition', 'correction')[i % 3]
        rows.append(dict(id=f'{part}/{i:03d}', part=part, kind=kind, verdict='accept' if i % 7 else 'reject',
                         reasons=[], view=dict(request=f'request {i}', before='before', interjection='inter',
                                               reply='reply'),
                         spec=dict(id=f'{part}/{i:03d}', probe=kind, seed=i,
                                   events=[dict(kind=kind, text='inter', offset_s=1.0)])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return rows


def test_read_sheets_merge_report_retry_drop(tmp_path, monkeypatch):
    from analysis.exp02 import build3_read as rd, build3_regen as b3r
    verdicts = tmp_path/'detect/verdicts.jsonl'
    rows = fake_verdicts(verdicts)
    out = tmp_path/'read1'
    m = rd.read_sheets(out, verdicts, batch=10, seed='s')
    passing = [r for r in rows if r['verdict'] == 'accept']
    key = json.loads((out/'key/key.json').read_text())
    assert m['rows'] == len(passing) and m['n_batches'] == 4 and m['second_reads'] == round(.2 * len(passing))
    first = {k['id']: k['batch'] for k in key.values() if k['read'] == 'first'}
    assert sorted(first) == sorted(r['id'] for r in passing)
    assert all(k['batch'] != first[k['id']] for k in key.values() if k['read'] == 'second')
    sheet = (out/'sheets/batch_00/sheet.md').read_text()
    assert 'Doubtful means REJECT' in sheet and 'bank/' not in sheet and 'partner/' not in sheet
    labels = tmp_path/'labels'
    labels.mkdir()
    for b in range(4):
        items = {i: k for i, k in key.items() if k['batch'] == b}
        lab = {i: 'REJECT' if (k['read'] == 'second' or k['id'].endswith('1')) else 'ACCEPT' for i, k in items.items()}
        (labels/f'batch_{b:02d}.json').write_text(json.dumps(lab))
    (labels/'batch_00.json').write_text(json.dumps({**json.loads((labels/'batch_00.json').read_text()), 'X': 'ACCEPT'}))
    with pytest.raises(ValueError, match='unexpected'):
        rd.read_merge(out, labels)
    lab0 = {i: 'MAYBE' if j == 0 else 'ACCEPT' for j, (i, k) in enumerate(
        (i, k) for i, k in key.items() if k['batch'] == 0)}
    (labels/'batch_00.json').write_text(json.dumps(lab0))
    with pytest.raises(ValueError, match='ACCEPT or REJECT'):
        rd.read_merge(out, labels)
    (labels/'batch_00.json').write_text(json.dumps({i: 'REJECT' if (k['read'] == 'second' or k['id'].endswith('1'))
                                                    else 'ACCEPT' for i, k in key.items() if k['batch'] == 0}))
    merged = rd.read_merge(out, labels)
    rv = list(up.read_rows(out/'read_verdicts.jsonl'))
    assert set(rv[0]) == {'id', 'part', 'kind', 'first', 'second', 'verdict'}
    assert merged['rejects'] == sum(r['verdict'] == 'REJECT' for r in rv)
    rep = rd.read_report(out)
    for cell in rep['strata'].values():
        if cell.get('double_first_accept'):
            assert cell['share'] == 1.0 and cell['wilson95_upper'] == 1.0 and cell['share_within_bar'] is False
    assert abs(rd.wilson_upper(0, 50) - 0.0713) < 1e-3
    captured = {}

    def fake_plan(out_, runnable, pending, report, detect_dir, extra=None):
        captured.update(runnable=runnable, detect_dir=detect_dir)
        return dict(projection=dict(full_regen_gpu_h=0.))
    monkeypatch.setattr(b3r, 'write_fix_plan', fake_plan)
    r = rd.retry_plan(out)
    assert r['retry'] == merged['rejects']
    s = captured['runnable'][0]
    orig = next(x for x in rows if x['id'] == s['id'])
    assert s['fix']['retry'] == 1 and s['uptake_cue'] and s['events'] == orig['spec']['events']
    assert s['seed'] == orig['spec']['seed']
    assert b3r.sample_seed(s, 0) != b3r.sample_seed(dict(s, fix=dict(s['fix'], retry=None)), 0)
    # the read after the retry accepts half of the retried rows
    later = tmp_path/'read2'
    later.mkdir()
    redo = [r_ for r_ in rv if r_['verdict'] == 'REJECT']
    (later/'read_verdicts.jsonl').write_text(''.join(json.dumps(dict(x, verdict='ACCEPT' if i % 2 else 'REJECT'))
                                                     + '\n' for i, x in enumerate(redo)))
    mix = tmp_path/'mix.jsonl.gz'
    import gzip
    bank_id = next(x['id'] for x in redo[::2] if x['part'] == 'bank')
    with gzip.open(mix, 'wt') as f:
        f.write(json.dumps([dict(kind='direct', id=bank_id, part='bank'),
                            dict(kind='direct', id='b3rp/' + bank_id + '/confirm', part='resume', link=bank_id),
                            dict(kind='direct', id='other', part='bank')]) + '\n')
    d = rd.drop_plan(tmp_path/'drop', [out, later], mix)
    assert len(d['direct']) == len(redo[::2])
    assert d['mix']['direct'] == 1 and d['mix']['derived'] == 1


# ---------------------------------------------------------------- the launcher

def test_texts_launcher_help_and_args():
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), '--help'], capture_output=True, text=True)
    assert r.returncode == 0 and 'confirm' in r.stdout and 'additions' in r.stdout
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), 'both', '0', '/tmp/x'], capture_output=True, text=True)
    assert r.returncode == 2


@needs_data
@pytest.mark.parametrize('mode', ['--dry-run', '--stub'])
def test_texts_launcher_confirm(tmp_path, mode):
    from analysis.exp02 import build3_confirm_words as cw
    out = tmp_path/'confirm'
    cw.requests(out)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), mode, 'confirm', '0', str(out)], capture_output=True,
                       text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    if mode == '--dry-run':
        assert 'gpujob3.sh b3texts_confirm 0 timeout --kill-after=60s 480' in r.stdout
        assert 'build3_regen guard 0' in r.stdout
        assert not (out/'gen').exists() and not (out/'DONE').exists()
    else:
        for f in ('gen/raw.jsonl', 'DONE', 'candidates.json', 'sheet_blind/sheet.md', 'key/key.json'):
            assert (out/f).is_file()
        assert json.loads((out/'key/key.json').read_text())['stub'] is True


@needs_data
def test_addition_apply_builds_texted_specs(tmp_path, monkeypatch):
    from analysis.exp02 import build3_additions as ad, build3_regen as b3r
    fixplan = tmp_path/'fixplan'
    fixplan.mkdir()
    rows = pending_rows()
    for r in rows:
        r['events'][0]['text'] = 'um, add a warranty period'
    (fixplan/'pending_text.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (fixplan/'partners.jsonl').write_text('')
    (fixplan/'manifest.json').write_text(json.dumps(dict(counts=dict(partners=0, pilot=0, pending_text=3),
                                                         pending_text_sha256=b3r.sha(fixplan/'pending_text.jsonl'),
                                                         detect=dict(dir=str(tmp_path)))))
    out = tmp_path/'additions'
    ad.prompts(out, fixplan)
    ad.generate(out, factory=lambda: (lambda jobs: [
        eval_lines(j['question'], j['id']) if j['split'] == 'eval' else
        f"and mention why bridge {j['question'].split('number ')[1].split()[0]} sways" for j in jobs]))
    (out/'DONE').write_text('x')
    ad.post(out)
    key = json.loads((out/'key/key.json').read_text())
    labels = tmp_path/'labels'
    labels.mkdir()
    no = sorted(i for i, k in key['key'].items() if k['split'] == 'train')[0]
    (labels/'l1.json').write_text(json.dumps({i: {'a': 'YES', 'b': 'NO' if i == no else 'YES'} for i in key['key']}))
    with pytest.raises(ValueError, match='labels'):
        ad.apply(out, fixplan, tmp_path/'plan')
    got = {}

    def fake_plan(out_, runnable, pending, report, detect_dir, extra=None):
        Path(out_).mkdir()
        got.update(runnable=runnable)
        return dict(projection=dict(full_regen_gpu_h=0., with_retry_gpu_h=0.))
    monkeypatch.setattr(b3r, 'write_fix_plan', fake_plan)
    r = ad.apply(out, fixplan, tmp_path/'plan', labels)
    assert r['texted'] == 2 and r['no_text'] == 1
    for s in got['runnable']:
        ev, = s['events']
        assert ev['text'].startswith('um, and mention why bridge') and ev['filler'] and ev['offset_s'] == 1.5
        assert s['fix']['texted'] and not s['fix']['pending_text'] and s['fix']['old_text'] == 'um, add a warranty period'
    missing = list(up.read_rows(tmp_path/'plan/no_text.jsonl'))
    assert missing[0]['why'] == 'review_no' and missing[0]['id'] == key['key'][no]['id']


@needs_data
def test_resume_prompts_use_the_confirm_pool(tmp_path):
    from analysis.exp02 import build3_build as bb, build3_collision as bc, build3_regen as b3r
    ctx = dict(bc.context())
    words = ctx['words']
    path = fake_pool(words, [], ['Oh good, exactly as I expected.'], tmp_path)
    pool = up.load_confirm_pool(path)
    ctx.update(confirm_pool=pool, ex=b3r.exclusions(words, pool['eval']))
    export = list(b3r.read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)))
    content = [x for x in export if x['provenance']['probe'] in bc.CONTENT]
    dumps = {d['spec']['id']: d for d in b3r.read_rows(b3r.pinned(bc.ACCEPTED, bb.ACCEPTED_SHA))}
    prompts, _ = bc.resume_prompts(content[:40], dumps, ctx, confirm_fit=True)
    allowed = set(pool['train']) | set(pool['templates'])
    confirm = [p for p in prompts if p['keep'] == 'confirm']
    assert confirm and all(p['spec']['partner']['form'] in allowed for p in confirm)
    for p in confirm:
        item = bc.pre_onset(dumps[p['content_id']], ctx)
        assert up.context_fit(p['spec']['partner']['surface'], item)[0]


@needs_data
def test_onpolicy_confirm_screen():
    from analysis.exp02 import build3_build as bb, build3_collision as bc, build3_regen as b3r
    ctx = bc.context()
    export = list(b3r.read_rows(b3r.pinned(b3r.EXPORT, b3r.EXPORT_SHA)))
    want = {x['id'] for x in export if x['provenance']['probe'] == 'confirm'}
    dumps = {d['spec']['id']: d for d in b3r.read_rows(b3r.pinned(bc.ACCEPTED, bb.ACCEPTED_SHA))
             if d['spec']['id'] in want}
    off, n = bc.onpolicy_confirm_offcontext(export, dumps, ctx)
    # 14 Dec finding: every on-policy confirm form is context-free or fits its row (values said before the onset)
    assert n == 75 and off == {}
