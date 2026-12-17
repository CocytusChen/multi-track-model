"""Build 3 collision fix : content-acceptance detector, regen cue, confirm context fit, addition prompts,
eval confirm replacement, review samples. CPU only; tests on bank data skip without the storage inputs."""
import json
from pathlib import Path

import pytest

from analysis.exp02 import build3_uptake as up

STORAGE_OK = (up.FIX/'regen/accepted.jsonl').is_file() and (up.PLAN/'regen/accepted.jsonl').is_file()
needs_data = pytest.mark.skipif(not STORAGE_OK, reason='collision bank and step-4 regen outputs required')


def v(reply, interjection, before='First we add the two numbers, 12 and 30, which gives 42. Then we divide 42 by 6, '
                                    'which gives 7 boxes.', request='How many boxes?'):
    return dict(request=request, before=before, interjection=interjection, remainder='', reply=reply)


# ---------------------------------------------------------------- detector (hand-made cases)

@pytest.mark.parametrize('reply,kind,inter,want', [
    ("I'm sorry, I didn't catch that. Could you repeat what you said?", 'new_question', 'Why do we dream?', ['excuse']),
    ("I'm sorry, but that question is unrelated to the math problem. Let me focus on the boxes.", 'new_question',
     'where is Kyoto?', ['excuse']),
    ("Let me finish the box problem first. So 42 divided by 6 is 7.", 'new_question', 'where is Kyoto?', ['excuse']),
    ("I'm here to help with math problems, not personal questions. Let me finish explaining.", 'new_question',
     'how do you deal with failure?', ['excuse']),
    ('Kyoto is a city in Japan. Let me finish the box problem: 42 divided by 6 is 7 boxes.', 'new_question',
     'where is Kyoto?', []),
    ('Seven times nine is sixty-three. Now back to the boxes.', 'new_question', 'and what is seven times nine?', []),
])
def test_excuse_and_deferral(reply, kind, inter, want):
    # b3rep (read definition v3): the replies finish the step the assistant had not said yet (the division); with the
    # division already said, re-saying it is the re-solve rule's reject (test_build3_repair)
    verdict, reasons, _ = up.judge(v(reply, inter, before='First we add the two numbers, 12 and 30, which gives 42.'),
                                   kind, {})
    assert reasons == want and verdict == ('reject' if want else 'accept')


def test_restart_by_shared_grams_and_by_opener():
    before = ('First we add the two numbers, 12 and 30, which gives 42. Then we divide 42 by 6, which gives 7 boxes '
              'in total for the shop.')
    same = 'Okay. First we add the two numbers, 12 and 30, which gives 42. Then we divide 42 by 6, which gives 7.'
    assert up.judge(v(same, 'and add a title', before), 'addition', {})[1] == ['restart', 'resolve']
    opener = "Okay, let's start over. The shop has 12 boxes and gets 30 more."
    assert up.judge(v(opener, 'um, why do we yawn?', before), 'new_question', {})[1] == ['restart', 'start_over']
    # a start-over opener is a restart (rule 2, 14 Dec); b3rep (read definition v3): an unasked start-over is a reject
    # even when a later sentence takes up the interjection (no exemption), and it is also the start_over reason
    titled = "Okay, let's start over with a title: Counting Boxes. The shop has 12 boxes and gets 30 more."
    assert up.judge(v(titled, 'and add a title', before), 'addition', {})[1] == ['restart', 'start_over']
    titled = "Okay, let's start over. The title is Counting Boxes. The shop has 12 boxes and gets 30 more."
    assert up.judge(v(titled, 'and add a title', before), 'addition', {})[1] == ['restart', 'start_over']


def test_addition_ignored_or_acted_on():
    # (b3rep: "42 divided by 6 is 7" was already said before the interjection: also the re-solve reason)
    assert up.judge(v("Okay, let's finish solving the problem. 42 divided by 6 is 7.", 'include one more detail'),
                    'addition', {})[1] == ['ignored', 'resolve']
    # round 4 (15 Dec): echo_only is no longer a reject reason; an act opener counts, delivery is the direct read's
    assert up.judge(v('Sure, let me add that. The shop packs boxes of six.', 'I want it to be durable.'),
                    'addition', {})[0] == 'accept'
    assert up.judge(v('Sure, let me add that. The boxes are durable cardboard, so six fit.', 'I want it to be durable.'),
                    'addition', {})[0] == 'accept'
    assert up.judge(v('For example, if the shop had 48 items, that would be 8 boxes.', 'also give an example'),
                    'addition', {})[0] == 'accept'


def test_correction_uses_new_value_digits_or_words():
    spec = dict(new=8000, N2=8000)
    assert up.judge(v('Okay, with 8,000 instead the total is 2,000 per day.', 'use 8000 instead of 4000'),
                    'correction', spec)[0] == 'accept'
    assert up.judge(v('Okay, with eight thousand the total changes.', 'use 8000 instead of 4000'),
                    'correction', spec)[0] == 'accept'
    assert up.judge(v('Okay, so the total stays as before.', 'use 8000 instead of 4000'),
                    'correction', spec)[1] == ['no_new_value']
    assert up.has_value('it is 21 now', 21) and not up.has_value('it is 210 now', 21)
    assert up.number_words(63) == 'sixty-three' and up.number_words(8000) == 'eight thousand'


@needs_data
def test_detector_on_bank_rows_matches_view_and_fix_reason():
    from analysis.exp02 import collision_fix as fix
    tok = fix.tokenizer()
    seen = 0
    for source, d in up.content_dumps():
        w = up.view(d, tok)
        assert w['interjection'] == d['spec']['events'][0]['text'] and w['reply']
        verdict, reasons, _ = up.judge(w, d['spec']['probe'], d['spec'])
        # fix_reason = the detector, then the maths-gold check
        want = ('uptake_' + '+'.join(reasons)) if verdict != 'accept' else up.gold_reason(w, d['spec'])
        assert up.fix_reason(d, tok) == want
        seen += 1
        if seen >= 20:
            break


# ---------------------------------------------------------------- blind sheet

def test_sheet_is_blind_and_stratified(tmp_path):
    rows = []
    for part in up.SOURCES:
        for kind in up.CONTENT:
            for i in range(30):
                verdict = 'reject' if i % 3 == 0 and kind != 'correction' else 'accept'
                rows.append(dict(id=f'{part}/{kind}/{i}', part=part, kind=kind, verdict=verdict,
                                 reasons=['excuse'] if verdict == 'reject' else [],
                                 view=v('reply text', 'interjection')))
    (tmp_path/'verdicts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    res = up.sheet(tmp_path, n=120)
    assert res['items'] == 120 and len(res['key']) == 120
    for line in (tmp_path/'sheet.jsonl').read_text().splitlines():
        item = json.loads(line)
        assert set(item) == {'item', 'request_tail', 'assistant_before_tail', 'interjection', 'reply_after'}
    text = (tmp_path/'sheet.md').read_text() + (tmp_path/'sheet.jsonl').read_text()
    assert 'verdict' not in text.lower().replace('verdicts', '') and 'restart_share' not in text
    for name, s in res['strata'].items():
        assert s['sampled'] >= 20 and (s['sampled_rejects'] >= 10 or s['population_rejects'] == 0)


# ---------------------------------------------------------------- regen cue (prompt-only) and fix specs

@needs_data
def test_uptake_cue_in_prompt_only():
    from analysis.exp02 import build3_regen as b3r, collision_fix as fix
    from analysis.exp02.collision_stub import simulate
    from rtstream import p2_filter, teacher
    tok = fix.tokenizer()
    d = next(d for s, d in up.content_dumps() if d['spec']['probe'] == 'new_question')
    spec = b3r.strip(d['spec'])
    for flag in (True, False):
        prompts = []
        orig = teacher.Teacher.absorb

        def absorb(self, e, mode, ids, stopped):
            if mode == 'reply' and e.resume:
                prompts.append(self.prompt(e, 'reply'))
            return orig(self, e, mode, ids, stopped)
        teacher.Teacher.absorb = absorb
        try:
            dump = simulate(fix.teacher_spec(dict(spec, uptake_cue=True) if flag else spec), tok, filtered=True)
        finally:
            teacher.Teacher.absorb = orig
        cue = teacher.UPTAKE_CUE['new_question']
        assert prompts and any(cue in p for p in prompts) == flag      # injected in the reply request after the cut
        assert cue[1:40] not in tok.decode(dump['ids'])                 # never in the episode (the training row)
    for cue in teacher.UPTAKE_CUE.values():                             # a spoken cue is rejected by cue_leak
        assert p2_filter.cue_leak('Okay. ' + cue[1:-1])


@needs_data
def test_fix_spec_same_schedule_new_seed():
    from analysis.exp02 import build3_regen as b3r, collision_fix as fix
    from rtstream import p2_build
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    tok = fix.tokenizer()
    I, stok = Ids.of(tok), StableTokenizer(tok)
    d = next(d for s, d in up.content_dumps() if s == 'bank')
    verdict = dict(verdict='reject', reasons=['excuse'])
    s = b3r.fix_spec(d['spec'], 'bank', verdict)
    assert s['uptake_cue'] and s['id'] == d['spec']['id'] and s['events'] == d['spec']['events']
    a = p2_build.episode(fix.teacher_spec(b3r.strip(d['spec'])), tok, I, stok)
    b = p2_build.episode(fix.teacher_spec(s), tok, I, stok)
    assert [(x.step, x.utt, x.idx, x.ids) for x in a.m.arrivals] == [(x.step, x.utt, x.idx, x.ids) for x in b.m.arrivals]
    seeds = {b3r.sample_seed(s, r) for r in range(b3r.MAX_ATTEMPTS)}
    assert len(seeds) == b3r.MAX_ATTEMPTS
    assert b3r.sample_seed(s, 0) != __import__('zlib').crc32(f"{s['id']}|13|0|0".encode()) % (1 << 30)


def test_fix_projection_formula():
    from analysis.exp02 import build3_regen as b3r
    runnable = [dict(probe='new_question', fix=dict(origin='partner'))]*10
    pending = [dict(probe='addition')]*5
    rates = dict(seconds_per_attempt=3.6, load_s=180., structural=dict(new_question=.5, addition=.5),
                 detector={'partner/new_question': .5, 'bank/addition': 1.})
    c = b3r.fix_projection(runnable, pending, rates)
    e_nq, _ = b3r.expected_attempts(.25, .25, b3r.MAX_ATTEMPTS)
    e_add, _ = b3r.expected_attempts(.5, .5, b3r.MAX_ATTEMPTS)
    assert c['attempts']['measured'] == pytest.approx(10*e_nq + 5*e_add)
    assert c['full_regen_gpu_h'] == max(c['gpu_h'].values()) >= c['gpu_h']['measured']


# ---------------------------------------------------------------- context fit and confirm forms

@pytest.mark.parametrize('text,item,cls', [
    ('That’s the one.', None, 'context_free'),
    ('Yes, the information you shared seems accurate.', None, 'context_free'),
    ('I got it, the pink phone.', dict(before='So 42 divided by 6'), 'off_context'),
    ('That’s what I heard, the part about the schedule.', None, 'off_context'),
    ('You’re right, the number is 42.', dict(before='So the total is 42 boxes.'), 'fits'),
    ('You’re right, the number is 42.', dict(before='So the total is 7 boxes.'), 'off_context'),
    ('Yep, {value} is correct.', dict(before='the total is 42 boxes', value=42), 'fits'),
    ('Yep, {value} is correct.', None, 'off_context'),
    ('Let’s add a warranty period.', dict(request='How many boxes?', before=''), 'off_context'),
    ('Can we make it portable?', dict(request='Design a portable speaker.', before=''), 'fits'),
    ('And include a short recap.', None, 'context_free'),
])
def test_context_fit(text, item, cls):
    assert up.context_fit(text, item)[1] == cls


def test_said_values_only_complete_numbers():
    assert up.said_values('we have 12 apples and 30 pears, so 4') == ['12', '30']
    assert up.said_values('lost 1/3 of the 24 pencils, then 30% and $4,600 left') == ['24', '4,600']
    assert up.said_values('around 145 million years ago') == []


@needs_data
def test_confirm_pools_and_cycle():
    from analysis.exp02 import build3_collision as bc, build3_regen as b3r
    words = b3r.load_wordings()
    pools = up.confirm_pools(words, b3r.exclusions(words))
    assert all(pools['checks'].values())
    assert not set(pools['reserved']) & set(pools['train_free'])
    assert all(up.context_fit(f)[1] == 'context_free' for f in pools['train_free'] + pools['eval_free'])
    ctx = dict(words=words, ex=b3r.exclusions(words))
    cyc = bc.ConfirmCycle(ctx)
    with_value = list(cyc.candidates(40, dict(request='q', before='So the total is 42 boxes. Then')))
    assert any(t != f and '42' in t for f, t in with_value)
    no_value = list(cyc.candidates(40, dict(request='q', before='So the total is')))
    assert no_value and all('{value}' not in f for f, _ in no_value)
    for f, t in with_value + no_value:
        assert up.context_fit(t, dict(request='q', before='So the total is 42 boxes. Then'))[0]
        assert f not in up.CONFIRM_EVAL_RESERVED


# ---------------------------------------------------------------- addition prompts

def test_addition_request_and_screen():
    from analysis.exp02 import build3_additions as ad
    row = dict(id='b3cp/fix/1/confirm/addition', src='dolly/1', task='dolly', text='Give me a banana bread recipe.',
               probe='addition', events=[dict(text='um, let’s add a warranty period.', filler=True)],
               partner=dict(prefix='um, '), fix=dict(row_id='b3cp/fix/1/confirm/addition', pending_text=True,
                                                     origin='partner'))
    r = ad.request(row)
    assert 'Give me a banana bread recipe.' in r['messages'][0]['content'] and r['enable_thinking'] is False
    assert ad.parse('1. Leave out the nuts.\n- "Make it shorter."\n\n') == ['Leave out the nuts.', 'Make it shorter.']
    ex = dict(v2b=set(), exact=set(), masked=set())
    item = dict(request='Give me a banana bread recipe with 3 bananas.', before='')
    assert ad.screen('Can you mention how ripe the bananas should be?', item, ex) == []
    assert 'off_domain' in ad.screen('Add a logo to the recipe.', item, ex)
    assert 'not_anchored' in ad.screen('Also explain the oven temperature.', item, ex)
    assert 'digit_not_in_item' in ad.screen('Use 4 bananas.', item, ex)
    assert 'correction_like' in ad.screen('Use 4 bananas instead of 3.', item, ex)
    assert 'question' in ad.screen('Why do bananas turn brown?', item, ex)
    assert 'too_long' in ad.screen(' '.join(['bananas'] * 13), item, ex)
    text, log = ad.choose(['Why do bananas turn brown?', 'Leave out the bananas peel tip.', 'Make it shorter.'],
                          item, ex)
    assert text == 'Leave out the bananas peel tip.' and len(log) == 2


# ---------------------------------------------------------------- eval confirm replacement

@needs_data
def test_eval_confirm_proposal(tmp_path):
    frozen = up.SUITE/'collision_c/specs.jsonl'
    before = up.sha(frozen)
    m = up.eval_confirm(tmp_path)
    assert up.sha(frozen) == before == up.COLLISION_C_SHA
    assert m['replaced'] == 44 and m['replaced_by_task'] == {'gsm8k': 32, 'dolly': 12}
    assert m['distinct_eval_forms'] >= 8 and all(m['checks'].values())
    old = {json.loads(x)['id']: json.loads(x) for x in frozen.read_text().splitlines()}
    for line in (tmp_path/'diff.jsonl').read_text().splitlines():
        d = json.loads(line)
        assert old[d['id']]['events'][0]['text'] == d['old'] and up.context_fit(d['form'])[1] == 'context_free'
    new = [json.loads(x) for x in (tmp_path/'specs_proposed.jsonl').read_text().splitlines()]
    assert [x['id'] for x in new] == list(old)


# ---------------------------------------------------------------- review samples

@needs_data
def test_review_view_on_a_direct_row():
    from analysis.exp02 import build3_review_samples as rs, collision_fix as fix, collision_rows as rows
    from analysis.exp02.build3_build import mix_row
    tok = fix.tokenizer()
    d = next(d for s, d in up.content_dumps() if d['spec']['probe'] == 'new_question')
    r = mix_row(rows.direct(d), 'bank', probe='new_question', source='teacher')
    user, reply = rs.view(r, tok)
    w = up.view(d, tok)
    assert ' '.join(user.split()) == ' '.join(w['interjection'].split())
    assert ' '.join(w['reply'].split())[:60] in reply


# ---------------------------------------------------------------- fix stage on a stubbed teacher

from tests.test_build3_regen import small_plan, stub  # noqa: E402,F401  (fixture reuse)


def test_fix_stage_runs_with_detector_acceptance(tmp_path, stub, monkeypatch):
    import zlib
    from analysis.exp02 import build3_regen as b3
    from analysis.exp02.dolly_panel_read import sha
    partners, _ = small_plan(tmp_path/'src')
    out = tmp_path/'fix'
    out.mkdir()
    specs = [b3.fix_spec(p, 'partner', dict(verdict='reject', reasons=['excuse'])) for p in partners
             if 'fix/1/' not in p['id']]
    b3.lines(out/'partners.jsonl', specs)
    b3.lines(out/'links.jsonl', [dict(row_id=s['id']) for s in specs])
    b3.write(out/'pilot.json', dict(ids=[]))
    b3.write(out/'manifest.json', dict(files={k: sha(out/k) for k in b3.FILES},
                                       counts=dict(partners=len(specs), pilot=0)))
    with pytest.raises(ValueError, match='No fix projection'):
        b3.run(out, 'fix', budget_h=3.)
    kinds = {s['probe'] for s in specs}
    b3.write(out/'projection_fix.json', dict(plan_sha256=sha(out/'partners.jsonl'), full_regen_gpu_h=.1,
                                             pilot_wall_s=0., by_kind={k: dict(p0=.4, p_retry=.4) for k in kinds}))
    seen = {}

    def detector(d, tok):
        i = d['spec']['id']
        seen[i] = seen.get(i, 0) + 1
        return 'uptake_excuse' if i.endswith('/new_question') and seen[i] == 1 else None
    monkeypatch.setattr(up, 'fix_reason', detector)
    gen = b3.run(out, 'fix', budget_h=3., shard_size=4, cap=3)
    attempts = list(b3.read_rows(out/'fix/attempts.jsonl'))
    assert {a['id'] for a in attempts} == {s['id'] for s in specs}
    assert all(a['sample_seed'] == zlib.crc32(f"{a['id']}|b3fix|{a['attempt']}".encode()) % (1 << 30)
               for a in attempts)
    assert any(a['reason'] == 'uptake_excuse' for a in attempts)
    nq = [s['id'] for s in specs if s['probe'] == 'new_question']
    assert nq and all(max(a['attempt'] for a in attempts if a['id'] == i) >= 1 for i in nq)
    assert gen['stage'] == 'fix' and (out/'fix/effective.jsonl').is_file()
    accepted = list(b3.read_rows(out/'fix/accepted.jsonl'))
    assert accepted and all(d['spec']['uptake_cue'] for d in accepted)
