"""Build 3 collision fix, round 3 : addition prompt rules and screens, the confirm eval top-up and the
round-merging finalize, the additions top-up and round-merging apply / eval-suite, the combined top-up job, the even
eval confirm spread. CPU only; tests on storage inputs skip without them."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from analysis.exp02 import build3_uptake as up
from tests.test_build3_fix import needs_data
from tests.test_build3_fix_r2 import confirm_factory, eval_lines, fake_pool, pending_rows

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- addition rules (prompt + screen)

EX = dict(v2b=set(), exact=set(), masked=set())
MATH_Q = ('John drives for 3 hours at 60 mph, then restarts after a delay and drives home at 30 mph. How far is he '
          'from home, and what is the total restart delay cost?')


@pytest.mark.parametrize('text,question,task,reason', [
    ('Include the genre of each book and why it fits that category.',
     'Classify each book by its genre and say why it fits that category.', 'dolly', 'redundant'),
    ('Skip the calculation of the restart delay.', MATH_Q, 'gsm8k', 'skips_step'),
    ('Include the name of the first man she married.', 'Tell me about the life of Elizabeth Taylor.', 'dolly',
     'obscure_fact'),
    ('explain why we use fractions in this calculation', MATH_Q, 'gsm8k', 'vague_math'),
    ('explain how to find the total without adding all together', MATH_Q, 'gsm8k', 'skips_step'),
])
def test_round3_screen_rejects_main_examples(text, question, task, reason):
    from analysis.exp02 import build3_additions as ad
    assert reason in ad.screen(text, dict(request=question, task=task), EX)


@pytest.mark.parametrize('text,question,task', [
    ('explain how the 30 mph part changes the distance', MATH_Q, 'gsm8k'),
    ('and compare her films with her stage roles', 'Tell me about the life of Elizabeth Taylor and her films.', 'dolly'),
    ('keep the part about her early films short', 'Tell me about the life of Elizabeth Taylor and her films.', 'dolly'),
])
def test_round3_screen_keeps_good_additions(text, question, task):
    from analysis.exp02 import build3_additions as ad
    assert ad.screen(text, dict(request=question, task=task), EX) == []


def test_round3_prompts_carry_the_rules():
    from analysis.exp02 import build3_additions as ad
    for p in (ad.PROMPT, ad.EVAL_PROMPT):
        text = p.format(question='Q?', k=6, n=12)
        assert 'already asks for' in text and 'skip a step' in text and 'obscure facts' in text
        assert 'name a quantity or a step' in text and 'Skip the calculation of the restart delay.' in text
    assert 'obscure' not in ad.PROMPT_R1 and 'obscure' not in ad.EVAL_PROMPT_R1


# ---------------------------------------------------------------- confirm: top-up and merged rounds

def confirm_round(tmp_path, name, jobs, factory, prior=None, yes=lambda k: True):
    from analysis.exp02 import build3_confirm_words as cw
    out = tmp_path/name
    cw.requests(out, jobs=jobs, prior=prior)
    cw.generate(out, factory=factory)
    (out/'DONE').write_text('x')
    cw.post(out)
    key = json.loads((out/'key/key.json').read_text())
    (out/'labels').mkdir()
    (out/'labels/l1.json').write_text(json.dumps({i: {'a': 'YES' if yes(k) else 'NO', 'b': 'YES'}
                                                  for i, k in key['key'].items()}))
    return out, key


TOPUP_LINES = ['Ah, spot on, as I hoped.', 'Mm, yes, I figured the same.', 'Right, that agrees with mine.',
               'Oh good, exactly my result.', 'Yeah, that was my thinking.']


def topup_factory():
    return lambda: (lambda jobs: ['\n'.join('- ' + x for x in TOPUP_LINES) for _ in jobs])


@needs_data
def test_confirm_topup_screens_against_round2_and_merges(tmp_path, monkeypatch):
    from analysis.exp02 import build3_confirm_words as cw
    r2, _ = confirm_round(tmp_path, 'r2', cw.build_requests(), confirm_factory())
    top = cw.topup_requests()
    assert len(top) == cw.TOPUP_REQUESTS and all(j['pool'] == 'eval' for j in top)
    assert not {j['sampling']['seed'] for j in top} & {j['sampling']['seed'] for j in cw.build_requests()}
    r3, key3 = confirm_round(tmp_path, 'r3', top, topup_factory(), prior=r2)
    log = cw.bt.read_rows(r3/'screen_log.jsonl')
    # 'Ah, spot on, as I hoped.' was a round-2 line: a duplicate now
    assert any(x['text'] == 'Ah, spot on, as I hoped.' and 'duplicate' in x['reasons'] for x in log)
    kept3 = [k['text'] for k in key3['key'].values()]
    assert kept3 and 'Ah, spot on, as I hoped.' not in kept3
    # whole pool: the train target counts v4 context-free + reviewed + templates
    with pytest.raises(ValueError, match='Below the targets'):
        cw.finalize_rounds(tmp_path/'pool0', [r2, r3])
    monkeypatch.setattr(cw, 'TARGETS', dict(train=cw.TARGETS['train'], eval=3))
    with pytest.raises(ValueError, match='Below the targets'):
        cw.finalize_rounds(tmp_path/'pool1', [r2, r3])          # 7 reviewed + 10 + 6 = 23 < 40
    monkeypatch.setattr(cw, 'TARGETS', dict(train=20, eval=3))
    f = cw.finalize_rounds(tmp_path/'pool2', [r2, r3], whole_pool=True)
    pool = up.load_confirm_pool(f['path'])
    c = f['counts']
    assert c['train_whole'] == c['train_v4_context_free'] + c['train_reviewed'] + c['templates']
    assert c['eval_reviewed'] >= 3 and pool['reserved'] == [] and c['eval_reserved_kept'] == 0
    assert not set(up.CONFIRM_EVAL_RESERVED) & set(pool['eval'] + pool['train'])
    assert pool['removed']['reserved_dropped'] == list(up.CONFIRM_EVAL_RESERVED)
    # fewer reviewed eval forms than the target: the reserved forms stay
    monkeypatch.setattr(cw, 'TARGETS', dict(train=20, eval=c['eval_reviewed'] + 1))
    f = cw.finalize_rounds(tmp_path/'pool3', [r2, r3], whole_pool=True)
    pool = up.load_confirm_pool(f['path'])
    assert pool['reserved'] == list(up.CONFIRM_EVAL_RESERVED) and set(pool['reserved']) <= set(pool['eval'])


@needs_data
def test_eval_confirm_even_spread_and_counts(tmp_path):
    from analysis.exp02 import build3_regen as b3r
    words = b3r.load_wordings()
    new = ['Oh good, exactly as I expected.', 'Yes, exactly what I thought.', 'Ah, good, I figured as much.',
           'Mm, I got the same.', 'Oh yes, precisely what I expected.']
    path = fake_pool(words, [], new, tmp_path)
    m = up.eval_confirm(tmp_path/'eval', pool_path=path)
    counts = m['per_form_counts']
    assert sum(counts.values()) == 44 and max(counts.values()) - min(counts.values()) <= 1
    assert set(counts) == set(up.CONFIRM_EVAL_RESERVED) | set(new)
    assert sum(sum(v.values()) for v in m['per_form_by_task'].values()) == 44
    assert up.eval_confirm(tmp_path/'eval2', pool_path=path)['proposed_sha256'] == m['proposed_sha256']


# ---------------------------------------------------------------- additions: top-up and merged rounds

def additions_round1(tmp_path, monkeypatch):
    """Round 1 on 3 synthetic pending rows + the 41 eval cells; one train row and two eval cells rejected."""
    from analysis.exp02 import build3_additions as ad, build3_regen as b3r
    fixplan = tmp_path/'fixplan'
    fixplan.mkdir()
    (fixplan/'pending_text.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in pending_rows()))
    (fixplan/'partners.jsonl').write_text('')
    (fixplan/'manifest.json').write_text(json.dumps(dict(counts=dict(partners=0, pilot=0, pending_text=3),
                                                         pending_text_sha256=b3r.sha(fixplan/'pending_text.jsonl'),
                                                         detect=dict(dir=str(tmp_path)))))
    r1 = tmp_path/'r1'
    ad.prompts(r1, fixplan)

    def run(jobs):
        return [eval_lines(j['question'], j['id']) if j['split'] == 'eval' else
                f"and mention why bridge {j['question'].split('number ')[1].split()[0]} sways" for j in jobs]
    ad.generate(r1, factory=lambda: run)
    (r1/'DONE').write_text('x')
    ad.post(r1)
    key = json.loads((r1/'key/key.json').read_text())
    evals = sorted({k['id'] for k in key['key'].values() if k['split'] == 'eval'})[:2]
    bad = {'b3cp/x1/addition'} | set(evals)
    (r1/'labels').mkdir()
    (r1/'labels/l1.json').write_text(json.dumps({i: {'a': 'NO' if k['id'] in bad else 'YES', 'b': 'YES'}
                                                 for i, k in key['key'].items()}))

    def fake_plan(out_, runnable, pending, report, detect_dir, extra=None):
        Path(out_).mkdir()
        (Path(out_)/'manifest.json').write_text(json.dumps(dict(texts=extra['texts'], counts=report)))
        return dict(projection=dict(full_regen_gpu_h=0., with_retry_gpu_h=0.))
    monkeypatch.setattr(b3r, 'write_fix_plan', fake_plan)
    r = ad.apply(None, fixplan, tmp_path/'fixplan_texts', rounds=[(r1, None)])
    assert r['texted'] == 2 and r['no_text'] == 1
    return fixplan, r1, evals


@needs_data
def test_additions_topup_and_merged_rounds(tmp_path, monkeypatch):
    from analysis.exp02 import build3_additions as ad
    fixplan, r1, evals = additions_round1(tmp_path, monkeypatch)
    r3 = tmp_path/'r3'
    m = ad.topup_prompts(r3, r1, tmp_path/'fixplan_texts')
    assert m['by_split'] == {'train': 1, 'eval': 2} and m['eval_without_text'] == evals and m['seed_tag'] == 't3'
    reqs = {r['id']: r for r in ad.bt.read_rows(r3/'prompts.jsonl')}
    old = {r['id']: r for r in ad.bt.read_rows(r1/'prompts.jsonl')}
    assert all(reqs[i]['sampling']['seed'] != old[i]['sampling']['seed'] for i in reqs)
    assert all('obscure facts' in r['messages'][0]['content'] for r in reqs.values())
    prior = json.loads((r3/'prior.json').read_text())
    rejected = old_text = None
    for t in ad.bt.read_rows(r1/'gen/texts.jsonl'):
        if t['id'] == 'b3cp/x1/addition':
            rejected = t['text']
    assert rejected.lower() in prior['excluded']['b3cp/x1/addition']

    def run(jobs):
        # the rejected round-1 text first, then new ones
        return [rejected + '\n' + (eval_lines(j['question'], 't3' + j['id']) if j['split'] == 'eval' else
                                   'and mention why bridge 1 sways at night') for j in jobs]
    ad.generate(r3, factory=lambda: run)
    att = ad.bt.read_rows(r3/'gen/attempts.jsonl')
    first = next(a for a in att if a['id'] == 'b3cp/x1/addition')
    assert 'rejected_before' in first['candidates'][0]['reasons']
    (r3/'DONE').write_text('x')
    ad.post(r3)
    key3 = json.loads((r3/'key/key.json').read_text())
    (r3/'labels').mkdir()
    # round 3: the train row accepted, one eval cell accepted, the other rejected
    (r3/'labels/l1.json').write_text(json.dumps({i: {'a': 'NO' if k['id'] == evals[1] else 'YES', 'b': 'YES'}
                                                 for i, k in key3['key'].items()}))
    got = {}
    from analysis.exp02 import build3_regen as b3r

    def fake_plan(out_, runnable, pending, report, detect_dir, extra=None):
        Path(out_).mkdir()
        got.update(runnable=runnable, report=report)
        return dict(projection=dict(full_regen_gpu_h=0., with_retry_gpu_h=0.))
    monkeypatch.setattr(b3r, 'write_fix_plan', fake_plan)
    r = ad.apply(None, fixplan, tmp_path/'plan', rounds=[(r1, None), (r3, None)])
    assert r['texted'] == 3 and r['no_text'] == 0
    assert r['texted_by_round'] == {str(r1): 2, str(r3): 1}
    s = next(x for x in got['runnable'] if x['id'] == 'b3cp/x1/addition')
    assert s['events'][0]['text'].endswith('and mention why bridge 1 sways at night')
    # eval suite: round 1 + round 3; one cell still without a text -> excluded list, frozen text kept
    e = ad.eval_suite(tmp_path/'suite', None, None, rounds=[(r1, None), (r3, None)])
    assert e['replaced_additions'] == 40 and e['excluded_cells'] == [evals[1]]
    assert json.loads((tmp_path/'suite/excluded_cells.json').read_text())['cells'] == [evals[1]]
    frozen = {x['id']: x for x in up.read_rows(up.SUITE/'collision_c/specs.jsonl')}
    prop = {x['id']: x for x in up.read_rows(tmp_path/'suite/specs_proposed.jsonl')}
    assert prop[evals[1]] == frozen[evals[1]] and prop[evals[0]] != frozen[evals[0]]
    assert e['by_round'] == {str(r1): 39, str(r3): 1}


# ---------------------------------------------------------------- the combined top-up job

@needs_data
def test_combined_topup_job_and_launcher(tmp_path, monkeypatch):
    from analysis.exp02 import build3_confirm_words as cw, build3_texts as bt, build3_topup as tp
    fixplan, r1, evals = additions_round1(tmp_path, monkeypatch)
    r2, _ = confirm_round(tmp_path, 'c2', cw.build_requests(), confirm_factory())
    out = tmp_path/'topup'
    meta = tp.requests(out, r2, r1, tmp_path/'fixplan_texts')
    est = meta['gpu']
    assert est['confirm_requests'] == cw.TOPUP_REQUESTS and est['addition_requests'] == 3
    assert est['limit_s'] == 420 and est['within_budget']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), '--dry-run', 'topup', '0', str(out)], capture_output=True,
                       text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert 'gpujob3.sh b3texts_topup 0 timeout --kill-after=60s 420' in r.stdout and not (out/'gen').exists()
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), '--dry-run', 'topup', '0', str(out)], capture_output=True,
                       text=True, env=dict(env, B3_TEXTS_LIMIT_S='600'), timeout=600)
    assert r.returncode == 2

    def run(jobs):
        return ['\n'.join('- ' + x for x in TOPUP_LINES) if 'pool' in j else
                ('and compare it with a newer tower' if j['split'] == 'eval' else
                 'and mention why bridge 1 sways at night') for j in jobs]
    info = tp.generate(out, factory=lambda: run)
    assert info['confirm']['n'] == cw.TOPUP_REQUESTS and info['additions']['n'] == 3
    progress = json.loads((out/'gen/progress.json').read_text())
    assert progress['done'] >= cw.TOPUP_REQUESTS + 3
    (out/'DONE').write_text('x')
    p = tp.post(out)
    for f in ('confirm/candidates.json', 'confirm/sheet_blind/sheet.md', 'confirm/key/key.json',
              'additions/sheet_blind/sheet.md', 'additions/key/key.json'):
        assert (out/f).is_file()
    assert p['confirm']['on_sheet']['train'] == 0
    assert bt.read_json(out/'additions/key/key.json')['questions']['b'].startswith('Would a listener')


@needs_data
def test_topup_launcher_stub(tmp_path, monkeypatch):
    from analysis.exp02 import build3_confirm_words as cw, build3_topup as tp
    fixplan, r1, _ = additions_round1(tmp_path, monkeypatch)
    r2, _ = confirm_round(tmp_path, 'c2', cw.build_requests(), confirm_factory())
    out = tmp_path/'topup'
    tp.requests(out, r2, r1, tmp_path/'fixplan_texts')
    r = subprocess.run([str(ROOT/'scripts/build3_texts.sh'), '--stub', 'topup', '0', str(out)], capture_output=True,
                       text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((out/'gen/generation.json').read_text())['stub'] is True
    assert (out/'confirm/key/key.json').is_file() and (out/'additions/key/key.json').is_file()


# ---------------------------------------------------------------- round 3b: no omission requests in eval

@pytest.mark.parametrize('text,expect', [
    ('Skip the unit conversion explanation.', True), ('skip the check at the end', True),
    ('Omit details about lift ticket prices.', True), ("Don't include the history part.", True),
    ('explain how to find the total without adding all together', True), ('No need to show the units.', True),
    ('Leave the dates out.', True),
    ('Include the total number of tires inflated that day.', False), ('focus on the total pages first', False),
    ('keep the part about her early films short', False), ('and compare the bridge with a newer one', False),
])
def test_omission_detector(text, expect):
    from analysis.exp02 import build3_additions as ad
    assert ad.omission(text) is expect


@needs_data
def test_eval_suite_skips_omission_texts(tmp_path, monkeypatch):
    from analysis.exp02 import build3_additions as ad
    fixplan, r1, evals = additions_round1(tmp_path, monkeypatch)
    real = ad.approved_texts
    acc0, _, _ = real(r1)
    c0, c1 = [i for i in sorted(acc0) if i.startswith('collision_c/') and i not in evals][:2]

    def patched(rnd, labels=None, allow_stub=False):
        acc, texts, info = real(rnd, labels, allow_stub)
        acc = dict(acc)
        acc[c0] = ['skip the check at the end'] + acc[c0]
        acc[c1] = ['Skip the unit conversion explanation.']
        return acc, texts, info
    monkeypatch.setattr(ad, 'approved_texts', patched)
    e = ad.eval_suite(tmp_path/'suite', None, None, rounds=[(r1, None)])
    assert e['excluded_reasons'][c1] == 'omission_only'
    assert all(e['excluded_reasons'][i] == 'no_accepted_text' for i in evals)
    ex = json.loads((tmp_path/'suite/excluded_cells.json').read_text())
    assert set(ex['cells']) == set(evals) | {c1} and ex['reasons'][c1] == 'omission_only'
    prop = {x['id']: x for x in up.read_rows(tmp_path/'suite/specs_proposed.jsonl')}
    assert prop[c0]['events'][0]['text'].endswith(acc0[c0][0])
    frozen = {x['id']: x for x in up.read_rows(up.SUITE/'collision_c/specs.jsonl')}
    assert prop[c1] == frozen[c1]
    assert [x['text'] for x in e['omission_skipped'][c0]] == ['skip the check at the end']


@needs_data
def test_topup_extra_eval_cells(tmp_path, monkeypatch):
    from analysis.exp02 import build3_additions as ad
    fixplan, r1, evals = additions_round1(tmp_path, monkeypatch)
    acc, texts, _ = ad.approved_texts(r1)
    cell = next(i for i in sorted(acc) if i.startswith('collision_c/') and i not in evals)
    with pytest.raises(ValueError, match='not eval cells'):
        ad.topup_prompts(tmp_path/'bad', r1, tmp_path/'fixplan_texts', ['b3cp/x0/addition'])
    r3 = tmp_path/'r3'
    m = ad.topup_prompts(r3, r1, tmp_path/'fixplan_texts', [cell])
    assert m['extra_eval'] == [cell] and m['eval_without_text'] == evals and m['by_split'] == {'train': 1, 'eval': 3}
    reqs = {r['id']: r for r in ad.bt.read_rows(r3/'prompts.jsonl')}
    assert 'leave anything out' in reqs[cell]['messages'][0]['content']
    assert 'leave anything out' not in reqs['b3cp/x1/addition']['messages'][0]['content']
    old = {r['id']: r for r in ad.bt.read_rows(r1/'prompts.jsonl')}
    assert reqs[cell]['sampling']['seed'] != old[cell]['sampling']['seed']
    prior = json.loads((r3/'prior.json').read_text())
    assert texts[cell]['text'].lower() in prior['excluded'][cell]

    def run(jobs):
        out = []
        for j in jobs:
            if j['split'] == 'eval':
                lines = eval_lines(j['question'], 't3' + j['id']).split('\n')
                out.append('\n'.join([lines[0] + ' without the units'] + lines[1:]))
            else:
                out.append('and mention why bridge 1 sways at night')
        return out
    ad.generate(r3, factory=lambda: run)
    att = [a for a in ad.bt.read_rows(r3/'gen/attempts.jsonl') if a['id'] == cell]
    assert 'omission' in att[0]['candidates'][0]['reasons']
    t = {x['id']: x for x in ad.bt.read_rows(r3/'gen/texts.jsonl')}
    assert t[cell]['text'] and not ad.omission(t[cell]['text'])
