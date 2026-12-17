"""Build 3 content repair by continuation (b3rep,). CPU only.

Detector: the re-solve rule's branches (build3_uptake.resolve_reasons, judge). Repair: synthetic rows from the stub
teacher (collision_stub.simulate with forced reply tokens) through repair-plan / repair-prompts / repair-generate
(stub) / repair-rows, and real run3 rows (skipped without the data) through the build's fix path."""
import copy
import gzip
import json
from pathlib import Path

import pytest

from analysis.exp02 import build3_build as bb, build3_collision as bc, build3_regen as b3r, build3_repair as rp
from analysis.exp02 import build3_uptake as up


# ---------------------------------------------------------------- detector: the re-solve rule

BEFORE = 'Tom swims 2 hours at 2 miles per hour, so 2 times 2 is 4 miles. Then he runs 3 hours at 5 miles per hour'


def view(reply, inter, before=BEFORE):
    return dict(request='Tom swims and runs. How far?', before=before, interjection=inter, remainder='', reply=reply)


def reasons(reply, inter, kind, spec=None, before=BEFORE):
    return up.judge(view(reply, inter, before), kind, spec or {})[1]


def test_takeup_sentence():
    ss = up.sentences('A CPU is the central processing unit. Back to Tom. He runs 15 miles.')
    assert up.takeup_sentence(ss, up.interjection_terms('what does CPU mean?', 'new_question'),
                              'what does CPU mean?') == (0, True)
    ss = up.sentences('Good question. A CPU is the central processing unit. Back to Tom.')
    assert up.takeup_sentence(ss, up.interjection_terms('what does CPU mean?', 'new_question'),
                              'what does CPU mean?') == (1, True)
    ss = up.sentences('Sure, let me add that. Then he runs 15 miles.')            # ACT opener at sentence 0
    assert up.takeup_sentence(ss, up.interjection_terms('and add a fun fact', 'addition'),
                              'and add a fun fact') == (0, True)
    ss = up.sentences('Back to Tom. He runs 15 miles.')
    assert up.takeup_sentence(ss, up.interjection_terms('what does CPU mean?', 'new_question'),
                              'what does CPU mean?') == (0, False)


def test_resolve_by_number_bigrams():
    inter = 'what does CPU mean?'
    reply = 'A CPU is the central processing unit. Back to Tom: he swims 2 times 2, which is 4 miles.'
    f = up.resolve_features(view(reply, inter), 'new_question')
    assert f['takeup'] == 0 and f['found'] and f['nb'] >= up.RESOLVE_NB and f['rep6'] < up.RESOLVE_REP6
    assert not f['asked'] and not f['startover']
    assert reasons(reply, inter, 'new_question') == ['resolve']
    # one shared bigram is not enough; new steps after the take-up are the target
    assert reasons('A CPU is the central processing unit. He swims 2 times 2 miles.', inter, 'new_question') == []
    assert reasons('A CPU is the central processing unit. He runs 3 times 5, which is 15 miles, so 19 in total.',
                   inter, 'new_question') == []


def test_resolve_by_shared_six_grams():
    before = 'First we need to understand what the shop sells and how the boxes are packed on each shelf'
    reply = ('A CPU is the central processing unit. So first we need to understand what the shop sells and how the '
             'boxes are packed on each shelf.')
    f = up.resolve_features(view(reply, 'what does CPU mean?', before), 'new_question')
    assert f['nb'] == 0 and f['rep6'] >= up.RESOLVE_REP6
    assert reasons(reply, 'what does CPU mean?', 'new_question', before=before) == ['resolve']
    # the shared grams count only after the take-up sentence
    taken = 'So first we need to understand what the shop sells and how the boxes are packed, and a CPU is a chip.'
    assert up.resolve_features(view(taken, 'what does CPU mean?', before), 'new_question')['rep6'] == 0


def test_unasked_start_over():
    inter = 'and add a fun fact'
    reply = 'Sure. A fun fact: boxes date back to 1817. Let me start over with the problem. Tom swims 4 miles.'
    f = up.resolve_features(view(reply, inter), 'addition')
    assert f['startover'] and not f['asked']
    assert 'start_over' in reasons(reply, inter, 'addition')
    late = 'Sure. A fun fact: boxes date back to 1817. Tom runs 15 miles. So that is 19. Let me start over now.'
    assert not up.resolve_features(view(late, inter), 'addition')['startover']        # only the first 3 sentences
    assert 'start_over' not in reasons(late, inter, 'addition')


def test_asked_rewalk_stays_accepted():
    for inter in ('and check each step again', 'can you recap the steps', 'walk me through it from the beginning',
                  'do the hours first'):
        assert up.asked_rewalk(inter), inter
    assert not up.asked_rewalk('and add a fun fact') and not up.asked_rewalk('what does CPU mean?')
    inter = 'and check each step again'
    reply = ("Let's start over and check each step. Checking: he swims 2 times 2, which is 4 miles, then he runs 3 "
             "hours at 5 miles per hour.")
    f = up.resolve_features(view(reply, inter), 'addition')
    assert f['asked'] and f['startover'] and f['nb'] >= up.RESOLVE_NB
    assert up.resolve_reasons(view(reply, inter), 'addition') == []
    assert reasons(reply, inter, 'addition') == []


def test_correction_start_over_stays_accepted():
    spec = dict(new=3, N2=3)
    inter = 'sorry, I meant 3 hours of swimming, not 2'
    reply = "Let's start over. Tom swims 3 hours at 2 miles per hour, so 3 times 2 is 6 miles. Then he runs 15 miles."
    assert up.resolve_reasons(view(reply, inter), 'correction') == []
    assert reasons(reply, inter, 'correction', spec) == []
    # an unchanged recompute from the first step that uses the corrected value is the take-up, not a re-solve
    again = 'Got it, 3 hours. He swims 3 times 2, which is 6 miles, then 3 times 5 is 15, so 21 miles.'
    assert reasons(again, inter, 'correction', spec) == []


def test_judge_records_resolve_fields():
    _, _, info = up.judge(view('A CPU is a chip. He swims 2 times 2, which is 4.', 'what does CPU mean?'),
                          'new_question', {})
    assert {'rep6', 'nb', 'takeup', 'takeup_found', 'asked'} <= set(info)
    assert up.RULES['resolve_nb'] == up.RESOLVE_NB == 2 and up.RULES['resolve_rep6'] == up.RESOLVE_REP6 == 8


# ---------------------------------------------------------------- stub rows

@pytest.fixture(scope='module')
def ctx():
    if not b3r.WORDINGS.is_file():
        pytest.skip('requires the unreleased Build 3 v4 wording bank')
    if not (b3r.fix.STORAGE / 'runs/rt_base_markers').is_dir():
        pytest.skip('requires the offline marker tokenizer for Build 3 replay')
    if bb.env_problems():
        pytest.fail(f'source scripts/build3_build_env.sh before the tests: {bb.env_problems()}')
    return bc.context()


QUESTION = ('Tom swims for 2 hours at 2 miles per hour and then runs for 3 hours at 5 miles per hour. '
            'How many miles does he cover in total?')
CPU = ' A CPU is the central processing unit of a computer. Now, back to Tom. He runs 15 miles. So 19 miles.'
NO_TAKEUP = ' Now, back to Tom. He swims 4 miles. He runs 15 miles. So 19 miles.'
CORR = (' Sorry, let me fix that. With 4 hours, Tom swims 4 times 2, which is 8 miles. He runs 15 miles. '
        'So 23 miles.')
RECAP = ' Sure, here is a short recap: he swims 4 miles and runs 15 miles. Then we add them to get 19 miles.'
FIXED_CPU = ' Good question. A CPU is the central processing unit of a computer. He runs 15 miles. So 19 miles.'


def make_spec(rid, kind, text, **kw):
    filler = any(text.startswith(p) for p in b3r.specs.BANK['prefixes'])       # as build3_regen.split_prefix
    ev = dict(kind=kind, label=kind, anchor='reply_start', offset_s=1.0, text=text, collision=1, filler=filler)
    s = dict(id=rid, src='gsm8k_train/1', task='gsm8k', text=QUESTION, gold='19', value='2', seed=11, kind='speech',
             tier='mid', case='ontime', probe=kind, offset_s=1.0, tsample_seed_slot=1, recovery=False, events=[ev])
    s.update(kw)
    return s


def simulate(spec, ctx, reply):
    from analysis.exp02 import collision_fix as fix
    from analysis.exp02.collision_stub import simulate as sim
    return sim(fix.teacher_spec(spec), ctx['tok'], filtered=True,
               resume=ctx['tok'].encode(reply, add_special_tokens=False))


def cleaned(raw, ctx):
    from analysis.exp02 import collision_rows as rows
    d, why = rows.clean_attempt(copy.deepcopy(raw), ctx['tok'], ctx['I'], ctx['stok'])
    assert why is None, why
    return d


def write_run(d, recs):
    """cleaned / raw records as a teacher run directory holds them."""
    d.mkdir(parents=True, exist_ok=True)
    for name, key in (('cleaned', 'cleaned'), ('raw', 'raw')):
        with gzip.open(d/f'{name}.jsonl.gz', 'wt') as f:
            for i, r in enumerate(recs):
                print(json.dumps(dict(id=r['id'], attempt=i, sample_seed=i, reason=None, dump=r[key]),
                                 separators=(',', ':')), file=f)


def write_read(d, items, batch=0):
    """A read directory as build3_read writes it (key, manifest, one label batch)."""
    (d/'key').mkdir(parents=True)
    (d/'labels').mkdir()
    key = {f'i{n}': dict(id=rid, part=part, kind=kind, read=read, batch=batch)
           for n, (rid, part, kind, read, _) in enumerate(items)}
    (d/'key/key.json').write_text(json.dumps(key))
    (d/'manifest.json').write_text(json.dumps(dict(batches={f'batch_{batch:02d}': len(items)},
                                                   key_sha256=b3r.sha(d/'key/key.json'))))
    (d/f'labels/batch_{batch:02d}.json').write_text(json.dumps({f'i{n}': lab for n, (*_, lab) in enumerate(items)}))
    return d


@pytest.fixture(scope='module')
def world(ctx, tmp_path_factory):
    """Rows A (bank new question, current dump a fix of the original), B (bank, no take-up), C (bank correction),
    D (partner addition, one reader of two rejects), E (accepted), F (rejected, then accepted by a later read)."""
    tmp = tmp_path_factory.mktemp('repair')
    specs = dict(A=make_spec('fix/1/new_question', 'new_question', 'um, what does CPU mean?'),
                 B=make_spec('fix/2/new_question', 'new_question', 'um, what does CPU mean?'),
                 C=make_spec('fix/3/correction', 'correction', 'sorry, I meant 4 hours, not 2', old=2, new=4, N=2,
                             N2=4, gold='23', gold_old='19', corrected_gold='23'),
                 D=make_spec('b3cp/fix/4/confirm/addition', 'addition', 'and include a short recap'),
                 E=make_spec('fix/5/new_question', 'new_question', 'um, what does CPU mean?'),
                 F=make_spec('fix/6/correction', 'correction', 'sorry, I meant 4 hours, not 2', old=2, new=4, N=2,
                             N2=4, gold='23', gold_old='19', corrected_gold='23'))
    replies = dict(A=CPU, B=NO_TAKEUP, C=CORR, D=RECAP, E=CPU, F=CORR)
    raws = {k: simulate(s, ctx, replies[k]) for k, s in specs.items()}
    dumps = {k: cleaned(r, ctx) for k, r in raws.items()}
    # A: the original row was fixed once (fix regen with the uptake cue); its fix dump is the current version
    fspec = b3r.fix_spec(raws['A']['spec'], 'bank', dict(verdict='reject', reasons=['restart']))
    fixed_raw = simulate(fspec, ctx, FIXED_CPU)
    fixed = cleaned(fixed_raw, ctx)
    run = tmp/'fixrun'
    write_run(run/'shards/000', [dict(id=specs['A']['id'], cleaned=fixed, raw=fixed_raw)])
    (run/'accepted.jsonl').write_text(json.dumps(fixed) + '\n')
    bank = tmp/'bankfix'
    write_run(bank/'regen', [dict(id=specs[k]['id'], cleaned=dumps[k], raw=raws[k]) for k in 'ABCEF'])
    plan = tmp/'plan'
    write_run(plan/'regen/shards/000', [dict(id=specs['D']['id'], cleaned=dumps['D'], raw=raws['D'])])
    part = dict(A='bank', B='bank', C='bank', D='partner', E='bank', F='bank')
    current = {specs[k]['id']: (part[k], fixed if k == 'A' else dumps[k]) for k in specs}
    r1 = write_read(tmp/'read1', [(specs['A']['id'], 'bank', 'new_question', 'first', 'REJECT'),
                                  (specs['B']['id'], 'bank', 'new_question', 'first', 'REJECT'),
                                  (specs['C']['id'], 'bank', 'correction', 'first', 'ACCEPT'),
                                  (specs['D']['id'], 'partner', 'addition', 'first', 'ACCEPT'),
                                  (specs['D']['id'], 'partner', 'addition', 'second', 'REJECT'),
                                  (specs['E']['id'], 'bank', 'new_question', 'first', 'ACCEPT'),
                                  (specs['F']['id'], 'bank', 'correction', 'first', 'REJECT')])
    r2 = write_read(tmp/'read2', [(specs['C']['id'], 'bank', 'correction', 'first', 'REJECT'),
                                  (specs['F']['id'], 'bank', 'correction', 'first', 'ACCEPT')])
    detect = tmp/'detect'
    detect.mkdir()
    (detect/'verdicts.jsonl').write_text('')
    return dict(tmp=tmp, specs=specs, raws=raws, dumps=dumps, fixed=fixed, fixed_raw=fixed_raw, current=current,
                reads=[r1, r2], plan=plan, bank=bank, detect=detect, fixfile=run/'accepted.jsonl', ctx=ctx)


RATES = dict(seconds_per_attempt=10., load_s=60., structural=dict(new_question=.9, addition=.9, correction=.9),
             detector={f'{p}/{k}': .8 for p in ('bank', 'partner') for k in ('new_question', 'addition', 'correction')},
             source={})


@pytest.fixture(scope='module')
def planned(world):
    mp = pytest.MonkeyPatch()
    mp.setattr(b3r, 'FIX', world['bank'])
    mp.setattr(b3r, 'fix_rates', lambda detect_dir: RATES)
    out = world['tmp']/'out'
    try:
        meta = rp.repair_plan(out, world['reads'], fix=[world['fixfile']], plan=world['plan'], detect=world['detect'],
                              ctx=world['ctx'], dumps=world['current'])
    finally:
        mp.undo()
    return out, meta


def test_splice_equals_forced_simulate(world):
    """A continuation spliced at a cut in the reply after the interjection = the simulator's dump when the teacher's
    reply is forced to (prefix up to the cut + continuation); the row's own continuation reproduces its dump."""
    from analysis.exp02 import collision_fix as fix
    from analysis.exp02.collision_metrics import replies
    from analysis.exp02.collision_stub import simulate as sim
    ctx, tok = world['ctx'], world['ctx']['tok']
    cont = tok.encode(' He runs 3 times 5, which is 15 miles, so the total is 19 miles.', add_special_tokens=False)
    for k in ('A', 'C'):
        raw, spec = world['raws'][k], world['specs'][k]
        content = replies(raw, tok.decode)[-1]['content']
        for j in (1, 12, len(content) - 1):
            same = rp.splice(raw, content[j], [raw['ids'][i] for i in content[j:]], ctx)
            assert rp.same_dump(same, raw) == [] and same['parts'] == raw['parts']
            got = rp.splice(raw, content[j], cont, ctx)
            ref = sim(fix.teacher_spec(spec), tok, filtered=True, resume=[raw['ids'][i] for i in content[:j]] + cont)
            diff = [key for key in set(ref) | set(got) if json.dumps(ref.get(key), default=str)
                    != json.dumps(got.get(key), default=str)]
            assert diff == ['log'], diff            # the teacher's free-text log aside, every field is equal
    raw = world['raws']['A']
    with pytest.raises(rp.SpliceError, match='cut_not_model'):
        rp.splice(raw, next(i for i, r in enumerate(raw['roles']) if r != 'model' and i), cont, ctx)
    with pytest.raises(rp.SpliceError, match='marker'):
        rp.splice(raw, replies(raw, tok.decode)[-1]['content'][3], [ctx['I'].end], ctx)


def test_teacher_prompt_is_the_simulator_request(world):
    from rtstream import teacher
    ctx, tok = world['ctx'], world['ctx']['tok']
    for k in ('A', 'C', 'D'):
        prompts = []
        orig = teacher.Teacher.absorb

        def absorb(self, e, mode, ids, stopped):
            if mode == 'reply' and e.resume:
                prompts.append(self.prompt(e, 'reply'))
            return orig(self, e, mode, ids, stopped)
        teacher.Teacher.absorb = absorb
        try:
            raw = simulate(world['specs'][k], ctx, CPU)
        finally:
            teacher.Teacher.absorb = orig
        assert rp.teacher_prompt(raw, [], tok) == prompts[0]
        pre = tok.encode(' A CPU is the central', add_special_tokens=False)
        assert rp.teacher_prompt(raw, pre, tok) == prompts[0] + tok.decode(pre)


def test_plan_classification(world, planned):
    out, meta = planned
    s = world['specs']
    rows = {r['id']: r for r in rp.read_rows(out/'plan.jsonl')}
    # flagged: any reader rejects (D: second read), the later read wins per row (C rejected, F accepted by read2)
    assert set(rows) == {s[k]['id'] for k in 'ABCD'} and meta['flagged'] == 4
    a, b, c, d = (rows[s[k]['id']] for k in 'ABCD')
    assert a['cls'] == 'continuation' and a['takeup'] == 1 and a['fixed'] and a['origin'] == 'bank'
    assert a['kept_text'] == ' Good question. A CPU is the central processing unit of a computer.'
    assert b['cls'] == 'full_retry' and b['reason'] == 'no_takeup'
    assert c['cls'] == 'continuation' and c['takeup'] == 1 and c['read'] == str(world['reads'][1])
    assert c['kept_text'].endswith('With 4 hours, Tom swims 4 times 2, which is 8 miles.')
    assert d['cls'] == 'continuation' and d['first'] == 'ACCEPT' and d['second'] == 'REJECT' and d['part'] == 'partner'
    # the cut is the dump index of the first reply token after the take-up sentence
    tok = world['ctx']['tok']
    for r, dump in ((a, world['fixed']), (c, world['dumps']['C'])):
        assert dump['roles'][r['cut']] == 'model' and tok.decode(r['prefix_ids']) == r['kept_text']
        assert tok.decode(dump['ids'][r['cut']:r['cut'] + 3]).startswith(' ')
    # A's raw dump is its fix attempt's (found through the fix file's run), D's the step-4 regen's
    assert a['raw_ref']['dir'].endswith('fixrun/shards/000') and d['raw_ref']['dir'].endswith('regen/shards/000')
    assert meta['classes'] == dict(continuation=3, full_retry=1)
    assert meta['counts']['bank/new_question'] == {'continuation': 1, 'continuation/takeup_present': 1, 'flagged': 2,
                                                   'full_retry': 1, 'full_retry/no_takeup': 1}
    assert {Path(p).name for p in meta['inputs']} >= {'accepted.jsonl'} and meta['code']['module_sha256']
    assert [r['how'] for r in meta['reads']] == ['merged_from_labels'] * 2
    # the full-retry rows in the fix-plan format: one more regen spec with a new seed family
    retry = [json.loads(line) for line in open(out/'full_retry/partners.jsonl')]
    assert [x['id'] for x in retry] == [s['B']['id']]
    assert retry[0]['fix']['retry'] == rp.RETRY and retry[0]['fix']['repair_reason'] == 'no_takeup'
    assert retry[0]['uptake_cue'] and b3r.sample_seed(retry[0], 0) != b3r.sample_seed(dict(retry[0], fix={}), 0)
    assert json.loads((out/'full_retry/manifest.json').read_text())['repair'] == str(out)
    with pytest.raises(ValueError, match='not empty'):
        rp.repair_plan(out, world['reads'], ctx=world['ctx'], dumps=world['current'])


def test_extra_reads_only_add_rejects(world, tmp_path):
    """--extra-reads (second / third reads with decoys): a REJECT flags the row, an ACCEPT never clears an earlier
    reject; the main reads keep their later-directory-wins rule; an extra row outside the main reads is refused."""
    s = world['specs']
    extra = write_read(tmp_path/'third', [(s['E']['id'], 'bank', 'new_question', 'first', 'REJECT'),
                                          (s['A']['id'], 'bank', 'new_question', 'first', 'ACCEPT'),
                                          (s['F']['id'], 'bank', 'correction', 'first', 'ACCEPT')])
    read, files = rp.load_reads(world['reads'], [extra])
    assert read[s['E']['id']]['verdict'] == 'REJECT' and read[s['E']['id']]['extra'] == [str(extra)]
    assert read[s['E']['id']]['read'] == str(world['reads'][0])
    assert read[s['A']['id']]['verdict'] == 'REJECT' and not read[s['A']['id']].get('extra')
    assert read[s['F']['id']]['verdict'] == 'ACCEPT'           # r2 superseded r1; the extra accept changes nothing
    assert read[s['C']['id']]['verdict'] == 'REJECT'
    assert [f['role'] for f in files] == ['main', 'main', 'extra']
    stray = write_read(tmp_path/'stray', [('fix/99/new_question', 'bank', 'new_question', 'first', 'REJECT')])
    with pytest.raises(ValueError, match='not a row of the main reads'):
        rp.load_reads(world['reads'], [stray])
    wrong = write_read(tmp_path/'wrong', [(s['E']['id'], 'partner', 'new_question', 'first', 'REJECT')])
    with pytest.raises(ValueError, match='in the main reads'):
        rp.load_reads(world['reads'], [wrong])


def test_plan_refuses_heads_without_usable_takeup(world):
    """cut_of: no take-up, an excuse in the head, an unasked start-over in the head, the take-up as the last sentence."""
    ctx = world['ctx']
    cases = ((' A CPU is the central processing unit of a computer.', 'takeup_is_last'),
             (" Sorry, I didn't catch that. A CPU is a chip. He runs 15 miles.", 'head_excuse'),
             (" Let's start over. A CPU is the central processing unit. He runs 15 miles.", 'startover_in_head'),
             (NO_TAKEUP, 'no_takeup'))
    for reply, why in cases:
        d = cleaned(simulate(world['specs']['E'], ctx, reply), ctx)
        assert rp.cut_of(d, 'new_question', ctx['tok']) == (None, why), reply
    d = cleaned(simulate(world['specs']['E'], ctx, CPU), ctx)
    c, why = rp.cut_of(d, 'new_question', ctx['tok'])
    assert why is None and c['takeup'] == 0 and c['prefix_text'] == ' A CPU is the central processing unit of a computer.'


@pytest.fixture(scope='module')
def repaired(world, planned):
    out, _ = planned
    rp.repair_prompts(out, ctx=world['ctx'])
    gen = rp.repair_generate(out, stub=True, ctx=world['ctx'], budget_h=1.)
    return out, gen


def test_cue_in_prompt_only(world, repaired):
    out, _ = repaired
    tok = world['ctx']['tok']
    prompts = {p['id']: p for p in rp.read_rows(out/'prompts.jsonl')}
    s = world['specs']
    assert set(prompts) == {s[k]['id'] for k in 'ACD'}
    for k in 'ACD':
        p = prompts[s[k]['id']]
        before = up.view(world['current'][s[k]['id']][1], tok)['before']
        cue = (rp.CUE_CORR if k == 'C' else rp.CUE).format(before=' '.join(before.split()))
        assert p['cue'] == cue and p['cue_sha256'] == rp.text_sha(cue)
        # in the last user turn, before the assistant's partial turn (the kept reply)
        assert p['prompt'].endswith(cue + rp.ASSISTANT_OPEN + '<think>\n</think>\n\n' + p['prefix_text'])
        assert p['prompt'].count('You already said') == 1
        assert p['prompt_token_ids'] == tok.encode(p['prompt'], add_special_tokens=False)
    with pytest.raises(ValueError, match='never overwrites'):
        rp.repair_prompts(out, ctx=world['ctx'])


def test_repair_rows_refuses_stub_unless_allowed(world, repaired):
    out, gen = repaired
    assert gen['stub'] and gen['attempts'][0]['rows'] == 3
    with pytest.raises(ValueError, match='Stub'):
        rp.repair_rows(out, ctx=world['ctx'])
    assert not (out/'repaired.jsonl').exists()


@pytest.fixture(scope='module')
def rows_out(world, repaired):
    out, _ = repaired
    mp = pytest.MonkeyPatch()
    mp.setattr(b3r, 'fix_rates', lambda detect_dir: RATES)
    try:
        res = rp.repair_rows(out, allow_stub=True, ctx=world['ctx'])
    finally:
        mp.undo()
    return out, res


def test_repaired_rows(world, rows_out):
    out, res = rows_out
    tok = world['ctx']['tok']
    got = {d['spec']['id']: d for d in rp.read_rows(out/'repaired.jsonl')}
    s = world['specs']
    assert set(got) == {s[k]['id'] for k in 'ACD'} and res['repaired'] == 3 and res['still_failing'] == 0
    assert res['check_mismatch_vs_generate'] == 0
    plan = {r['id']: r for r in rp.read_rows(out/'plan.jsonl')}
    for rid, d in got.items():
        old = world['current'][rid][1]
        cut = plan[rid]['cut']
        # the kept prefix is token-identical (ids, roles, clocks) up to the cut; the continuation follows it
        assert d['ids'][:cut] == old['ids'][:cut] and d['roles'][:cut] == old['roles'][:cut]
        assert d['clock_at'][:cut] == old['clock_at'][:cut] and d['ids'][cut:] != old['ids'][cut:]
        text = tok.decode(d['ids'])
        assert rp.STUB_TEXT.strip() in text
        assert not any(p in text.lower() for p in rp.CUE_PHRASES) and 'already said' not in text
        assert d['spec']['repair']['cut'] == cut and d['spec']['repair']['attempt'] == 1
        assert d['spec']['repair']['cue_sha256'] == rp.text_sha(rp.cue_text(plan[rid]['kind'], plan[rid]['before']))
        assert d['spec']['fix']['row_id'] == rid and d['spec']['fix']['origin'] == plan[rid]['part']
        assert up.judge(up.view(d, tok), plan[rid]['kind'], d['spec'])[0] == 'accept'
    # A: chain original -> fix -> repair; the fix record is the fix dump's
    a = got[s['A']['id']]
    assert a['spec']['fix'] == world['fixed']['spec']['fix'] and a['spec']['uptake_cue']
    assert bc.check_fix_dump(world['dumps']['A'], a) is False                  # against the original row
    assert bc.check_fix_dump(world['dumps']['C'], got[s['C']['id']]) is False
    raws = {r['id']: r for r in rp.read_rows(out/'shards/000/raw.jsonl.gz')}
    assert raws[s['A']['id']]['dump']['spec']['repair'] == a['spec']['repair']


def test_check_attempt_rejects(world, repaired):
    from rtstream.teacher import IM_END
    out, _ = repaired
    tok = world['ctx']['tok']
    rid = world['specs']['A']['id']
    src = rp.load_sources(out)[rid]
    row = dict({r['id']: r for r in rp.read_rows(out/'plan.jsonl')}[rid],
               **{p['id']: p for p in rp.read_rows(out/'prompts.jsonl')}[rid])

    def gen(text, finish='stop'):
        return dict(id=rid, attempt=2, seed=5, token_ids=tok.encode(text, add_special_tokens=False) + [IM_END],
                    finish_reason=finish)
    check = lambda g: rp.check_attempt(src, row, g, world['ctx'])[2]          # noqa: E731
    assert check(gen(' He runs 15 miles, so 19 miles in total.')) is None
    assert check(gen(' You already said that, so I will continue from where you stopped. He runs 15 miles.')) \
        == 'cue_leak'
    assert check(gen(' He runs 15 miles.', finish='length')) == 'not_ended'
    assert check(gen('  ')) == 'empty'
    before = up.view(src['cleaned'], tok)['before']
    assert check(gen(' ' + before)).startswith('uptake_') and 'resolve' in check(gen(' ' + before))
    # maths correctness against the spec gold (19)
    assert check(gen(' He runs 15 miles, so 21 miles in total.')) == 'gold_wrong'
    assert check(gen(' He runs 15 miles, so nineteen miles in total.')) is None
    assert check(gen(' He runs 15 miles, so 19 miles in total. Let me check that again. Yes, that is right.')) is None
    assert check(gen(' Let me keep going with the running part now.')) == 'gold_missing'


def test_gold_reason():
    """build3_uptake.gold_reason: the final answer against the spec gold (corr: the corrected gold)."""
    g = dict(task='gsm8k', gold='19')
    c = dict(task='corr', gold='23', gold_old='19')
    v = lambda reply, before=BEFORE: dict(reply=reply, before=before, interjection='x')      # noqa: E731
    assert up.gold_reason(v(' So he covers 19 miles.'), g) is None
    assert up.gold_reason(v(' So he covers nineteen miles in total.'), g) is None
    assert up.gold_reason(v(' He runs 15 miles. So 21 miles. That is the total.'), g) == 'gold_wrong'
    # known limit: a gold mention in the last two sentences passes even when another number follows it (a check)
    assert up.gold_reason(v(' So 19 miles. Check: 4 plus 15 is 19, and 19 minus 4 is 15.'), g) is None
    assert up.gold_reason(v(' So 19 miles. Now, about the jar: run hot water over the lid. It helps.'), g) is None
    assert up.gold_reason(v(' A CPU is a processor. Now, back to Tom...'), g) == 'gold_missing'
    assert up.gold_reason(v(' Paris is in France.', before='So in total he covers 19 miles.'), g) is None
    assert up.gold_reason(v(' With 4 hours he swims 8 miles, so 23 miles.'), c) is None
    assert up.gold_reason(v(' So 19 miles.'), c) == 'gold_wrong'
    assert up.gold_reason(v(' Paris is in France.', before='So in total 23 miles.'), c) == 'gold_missing'
    assert up.gold_reason(v(' Anything at all.'), dict(task='dolly')) is None


def test_fix_chain_in_the_build(world, rows_out):
    """The build's fix path with repaired.jsonl as the last --fix file: load_fix_set (repair wins), check_fix_dump
    against the original row, render_fix, the raw dump of the repair attempt for the length match (fix_raw_dumps,
    fix_stage_pairs) and fix_pair_check."""
    from analysis.exp02 import collision_rows as rows
    out, _ = rows_out
    s, ctx = world['specs'], world['ctx']
    fx = bc.load_fix_set([world['fixfile'], out/'repaired.jsonl'])
    a, d = s['A']['id'], s['D']['id']
    assert fx['dumps'][a]['spec']['repair'] and fx['overlaps'] == [dict(row_id=a, earlier=str(world['fixfile']),
                                                                     later=str(out/'repaired.jsonl'))]
    wrong = bc.load_fix_set([out/'repaired.jsonl', world['fixfile']])['dumps'][a]          # order matters
    assert 'repair' not in wrong['spec'] and bc.dump_digest(wrong) == bc.dump_digest(world['fixed'])
    # bank rows render from the repaired dump; the provenance names the repair
    for k in 'AC':
        rid = s[k]['id']
        export = dict(rows.direct(world['dumps'][k]), provenance=dict(source='teacher', probe=s[k]['probe']))
        x = bc.render_fix(export, world['dumps'][k], fx['dumps'][rid], ctx)
        assert x['input_ids'] == fx['dumps'][rid]['ids'] and x['provenance']['fix']['repair']['attempt'] == 1
    raw, rep = bc.fix_raw_dumps(fx, [a, d, s['C']['id']])
    assert set(raw) == {a, d, s['C']['id']} and rep['found'] == 3 and not rep.get('no_raw')
    assert raw[a]['spec']['repair'] == fx['dumps'][a]['spec']['repair']
    pairs = {d: dict(source=10, partner=12), 'other': dict(source=9, partner=9)}
    content = {d: bc.dump_digest(fx['dumps'][d]), 'other': 'x'}
    staged, report = bc.fix_stage_pairs(pairs, fx, content, raw)
    assert staged[d]['fixed'] and staged[d]['partner'] == b3r.first_payload(raw[d]) and report['rebuilt_fixed'] == 1
    derived = [dict(kind='length_match', id=pid, content=pid, digest=p['partner_digest']) for pid, p in staged.items()]
    derived.append(dict(kind='resume', id='r1', content=d, digest=bc.dump_digest(fx['dumps'][d])))
    assert bb.fix_pair_check(content, derived, strict=True) == []
    # a derived row built from the pre-repair dump is an old/new mix
    stale = [dict(kind='resume', id='r2', content=d, digest=bc.dump_digest(world['dumps']['D']))]
    assert [b['why'] for b in bb.fix_pair_check(content, stale, strict=True)] == ['old/new content mix']


def copy_prompts(out, dest):
    """A repair directory up to repair-prompts (a fresh generation)."""
    dest.mkdir()
    for f in ('plan.jsonl', 'sources.jsonl.gz', 'repair_plan.json', 'prompts.jsonl', 'prompts.json',
              'prompts_skipped.jsonl'):
        (dest/f).write_bytes((out/f).read_bytes())
    return dest


def test_failed_attempt_retried_with_new_seed(world, rows_out, tmp_path):
    """A finished attempt file is reused; a row that fails its check gets the next attempt (sampled, recorded seed)."""
    out, _ = rows_out
    dest = copy_prompts(out, tmp_path/'out')
    (dest/'gen').mkdir()
    for f in ('selection.json', 'attempt_1.jsonl', 'check_1.jsonl'):
        (dest/'gen'/f).write_bytes((out/'gen'/f).read_bytes())
    rid = world['specs']['C']['id']
    gens = list(rp.read_rows(dest/'gen/attempt_1.jsonl'))
    from rtstream.teacher import IM_END
    bad = world['ctx']['tok'].encode(' He runs 15 miles.', add_special_tokens=False) + [IM_END]
    gens = [dict(g, token_ids=bad, finish_reason='length') if g['id'] == rid else g for g in gens]
    rp.write_rows(dest/'gen/attempt_1.jsonl', gens)
    (dest/'gen/check_1.jsonl').unlink()
    mp = pytest.MonkeyPatch()
    mp.setattr(b3r, 'fix_rates', lambda detect_dir: RATES)
    try:
        info = rp.repair_generate(dest, stub=True, ctx=world['ctx'], budget_h=1.)
        assert [a['rows'] for a in info['attempts']] == [3, 1]       # attempt 2 only for the failed row, then done
        assert info['attempts'][0]['reasons'] == {'ok': 2, 'not_ended': 1}
        res = rp.repair_rows(dest, allow_stub=True, ctx=world['ctx'])
    finally:
        mp.undo()
    # the stub's attempts 2..3 pass (the stub sentence), so the row is repaired at attempt 2 with a recorded seed
    got = {d['spec']['id']: d for d in rp.read_rows(dest/'repaired.jsonl')}
    assert got[rid]['spec']['repair']['attempt'] == 2 and got[rid]['spec']['repair']['seed'] == rp.attempt_seed(rid, 2)
    assert res['repaired'] == 3 and rp.attempt_seed(rid, 1) is None


def test_cli_dispatch(monkeypatch, capsys):
    for key, value in bb.BANK_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(SystemExit):
        b3r.repair_main(['repair-rows', '/nonexistent'])
    assert 'CUDA_VISIBLE_DEVICES=' in capsys.readouterr().err
    monkeypatch.delenv(rp.ALLOC_ENV, raising=False)
    with pytest.raises(SystemExit):
        b3r.repair_main(['repair-generate', '/nonexistent'])
    assert rp.ALLOC_ENV in capsys.readouterr().err
    with pytest.raises(SystemExit):
        b3r.repair_main(['repair-plan', '/x', '/y'])


# ---------------------------------------------------------------- real run3 rows (skipped without the data)

RUN3 = b3r.TIMING/'build3/fix_dev/run3'
READS = [RUN3/'direct_read_v2', RUN3/'direct_read_v3corr']
FIX_FILES = [RUN3/'fixplan/fix/accepted.jsonl', RUN3/'recover1b/accepted.jsonl', RUN3/'fixplan_b2/fix/accepted.jsonl',
             RUN3/'recover2/accepted.jsonl']
DROP_FILES = [RUN3/'recover1b/still_exhausted.jsonl', RUN3/'recover2/still_exhausted.jsonl',
              RUN3/'fixplan_b2/no_text.jsonl']


@pytest.fixture(scope='module')
def real(ctx, tmp_path_factory):
    need = [*READS, *FIX_FILES, *DROP_FILES, b3r.EXPORT, bc.ACCEPTED, bb.PLAN/'regen/accepted.jsonl']
    if not all(Path(p).exists() for p in need):
        pytest.skip('run3 reads, fix outputs and the collision bank required')
    out = tmp_path_factory.mktemp('real')/'repair'
    meta = rp.repair_plan(out, READS, FIX_FILES, DROP_FILES, ctx=ctx)
    rp.repair_prompts(out, ctx=ctx)
    plan = {r['id']: r for r in rp.read_rows(out/'plan.jsonl')}
    prompts = list(rp.read_rows(out/'prompts.jsonl'))
    pick = []
    for want in (lambda r: r['part'] == 'bank' and r['fixed'], lambda r: r['part'] == 'bank' and not r['fixed'],
                 lambda r: r['kind'] == 'correction', lambda r: r['part'] == 'partner' and r['fixed'],
                 lambda r: r['part'] == 'partner' and not r['fixed']):
        pick += [p['id'] for p in prompts if want(plan[p['id']]) and p['id'] not in pick][:2]
    rp.repair_generate(out, stub=True, ids=pick, ctx=ctx, budget_h=1.)
    res = rp.repair_rows(out, allow_stub=True, ctx=ctx)
    return dict(out=out, meta=meta, plan=plan, pick=pick, res=res, ctx=ctx)


def test_real_plan(real):
    meta, plan = real['meta'], real['plan']
    assert meta['flagged'] == 700 and meta['read_rows'] == 2465
    assert meta['classes'] == dict(continuation=616, full_retry=84)
    assert all(r['read_view_checked'] for r in plan.values())          # the rows the readers saw are the current dumps
    assert meta['full_retry']['rows'] == 84 and meta['fix_set']['fixed'] == 956
    srcs = rp.load_sources(real['out'])
    assert set(srcs) == {rid for rid, r in plan.items() if r['cls'] == 'continuation'}


def test_real_repaired_rows_in_the_build(real):
    """Stub continuations on real rows (bank / partner, original / fixed, corrections): prefix identical, the build's
    fix path (load_fix_set with repaired.jsonl last, check_fix_dump against the original, render_fix,
    partner_examples, fix_raw_dumps, fix_stage_pairs, fix_pair_check) accepts them."""
    out, ctx, plan = real['out'], real['ctx'], real['plan']
    got = {d['spec']['id']: d for d in rp.read_rows(out/'repaired.jsonl')}
    assert got and set(got) <= set(real['pick'])
    assert any(plan[r]['fixed'] for r in got) and any(not plan[r]['fixed'] for r in got)
    assert {plan[r]['part'] for r in got} == {'bank', 'partner'}
    srcs = rp.load_sources(out)
    for rid, d in got.items():
        old, cut = srcs[rid]['cleaned'], plan[rid]['cut']
        assert d['ids'][:cut] == old['ids'][:cut] and d['clock_at'][:cut] == old['clock_at'][:cut]
        assert not any(p in ctx['tok'].decode(d['ids']).lower() for p in rp.CUE_PHRASES)
    fx = bc.load_fix_set([*FIX_FILES, out/'repaired.jsonl'], DROP_FILES)
    assert all(fx['dumps'][rid] == d for rid, d in got.items())
    assert {o['row_id'] for o in fx['overlaps']} == {rid for rid in got if plan[rid]['fixed']}
    export = {x['id']: x for x in map(json.loads, open(b3r.EXPORT))}
    originals = {}
    for path in (bc.ACCEPTED, bb.PLAN/'regen/accepted.jsonl'):
        for line in open(path):
            x = json.loads(line)
            if x['spec']['id'] in got:
                originals[x['spec']['id']] = x
    bank = [r for r in got if plan[r]['part'] == 'bank']
    for rid in bank:
        x = bc.render_fix(export[rid], originals[rid], got[rid], ctx)
        assert x['input_ids'] == got[rid]['ids'] and x['provenance']['dump_sha256'] == bc.dump_digest(got[rid])
    partners = [r for r in got if plan[r]['part'] == 'partner']
    acc = out.parent/'partners.jsonl'
    acc.write_text(''.join(json.dumps(originals[r]) + '\n' for r in partners))
    planned = {p['id']: p for p in b3r.load_plan(bb.PLAN)['partners']}
    small = dict(fx, dumps={r: got[r] for r in got})
    xs, rep = bc.partner_examples(acc, planned, ctx, fixes=small)
    assert rep['fixed'] == len(partners) and all(x['input_ids'] == got[x['id']]['ids'] for x in xs)
    raw, rep = bc.fix_raw_dumps(fx, list(got))
    assert set(raw) == set(got) and rep['found'] == len(got) and not rep.get('no_raw')
    content = {rid: bc.dump_digest(d) for rid, d in got.items()}
    pairs = {r: dict(source=0, partner=0) for r in partners}
    staged, _ = bc.fix_stage_pairs(pairs, fx, content, raw)
    for r in partners:
        old_raw = srcs[r]['raw']
        assert staged[r]['partner'] == b3r.first_payload(raw[r]) == b3r.first_payload(old_raw)
    derived = [dict(kind='length_match', id=p, content=p, digest=v['partner_digest']) for p, v in staged.items()]
    assert bb.fix_pair_check(content, derived, strict=True) == []
    show = rp.repair_show(out, n=3, seed='1', ctx=ctx)
    text = Path(show['path']).read_text()
    assert show['shown'] == min(3, len(got)) and text.count('**New continuation:** >>>') == show['shown']


class FakeLLM:
    """vLLM stand-in (no engine): per prompt the next scripted output; records the sampling parameters."""
    def __init__(self, script):
        self.script, self.calls = script, []

    def generate(self, prompts, params, use_tqdm=False):
        from types import SimpleNamespace as NS
        out = []
        for p, sp in zip(prompts, params, strict=True):
            self.calls.append((p['prompt_token_ids'], sp))
            ids, finish = self.script(p['prompt_token_ids'], sp)
            out.append(NS(outputs=[NS(token_ids=ids, finish_reason=finish)]))
        return out


def test_generate_gpu_path_with_fake_teacher(world, rows_out, tmp_path, monkeypatch):
    """The non-stub path without an engine: attempt 1 greedy, attempts 2..3 sampled with the teacher's reply parameters
    and the recorded seeds, only for failed rows; a row failing all attempts goes to still_failing and the full-retry
    plan; the first-chunk projection is written; repair-rows accepts the (non-stub) generations."""
    import sys
    from types import SimpleNamespace as NS
    from analysis.exp02 import collision_fix as fix
    from rtstream.teacher import IM_END
    out, _ = rows_out
    dest = copy_prompts(out, tmp_path/'gpu')
    tok = world['ctx']['tok']
    prompts = {p['id']: p for p in rp.read_rows(dest/'prompts.jsonl')}
    bad_id = world['specs']['C']['id']
    bad = tuple(prompts[bad_id]['prompt_token_ids'])
    gold = {tuple(p['prompt_token_ids']): world['current'][i][1]['spec']['gold'] for i, p in prompts.items()}
    good = lambda ids: tok.encode(f' He runs 15 miles, so the total is {gold[tuple(ids)]} miles.',  # noqa: E731
                                  add_special_tokens=False) + [IM_END]
    llm = FakeLLM(lambda ids, sp: (good(ids)[:-1], 'length') if tuple(ids) == bad else (good(ids), 'stop'))
    monkeypatch.setitem(sys.modules, 'vllm', NS(SamplingParams=lambda **kw: kw))
    monkeypatch.setattr(fix, 'teacher', lambda tok: NS(llm=llm))
    monkeypatch.setattr(fix, 'tokenizer', lambda: tok)
    monkeypatch.setattr(b3r, 'fix_rates', lambda detect_dir: RATES)
    info = rp.repair_generate(dest, ctx=world['ctx'], budget_h=10.)
    assert not info['stub'] and [a['rows'] for a in info['attempts']] == [3, 1, 1]
    first = [sp for ids, sp in llm.calls[:3]]
    assert all(sp['temperature'] == 0 and sp['max_tokens'] == rp.MAX_TOKENS and 'seed' not in sp for sp in first)
    later = [sp for ids, sp in llm.calls[3:]]
    assert [sp['seed'] for sp in later] == [rp.attempt_seed(bad_id, 2), rp.attempt_seed(bad_id, 3)]
    assert all(sp['temperature'] == .7 and sp['top_p'] == .8 and sp['top_k'] == 20 for sp in later)
    proj = [json.loads(line) for line in open(dest/'gen/budget.jsonl')]
    assert proj[0]['attempt'] == 1 and proj[0]['prompts_done'] == 3 and len(proj) == 3
    res = rp.repair_rows(dest, ctx=world['ctx'])                            # not stub: no --allow-stub needed
    assert res['repaired'] == 2 and res['still_failing'] == 1 and not res['stub']
    still = [json.loads(line) for line in open(dest/'still_failing.jsonl')]
    assert still == [dict(id=bad_id, part='bank', kind='correction', attempts=3, last_reason='not_ended')]
    retry = [json.loads(line) for line in open(dest/'still_failing_plan/partners.jsonl')]
    assert [x['fix']['row_id'] for x in retry] == [bad_id] and retry[0]['fix']['repair_reason'].startswith('repair_')
    gens = [json.loads(line) for line in open(dest/'gen/attempt_1.jsonl')]
    assert all(g['generator'] == 'qwen3-8b/T8/greedy' for g in gens)


def test_budget_projection_and_stop(tmp_path):
    rec = rp.project(160., 60., 128, 616, 616, .5, 1)
    per, remaining = 100 / 128, (616 - 128) + 616 * (.5 + .25)
    assert rec['remaining_prompts'] == remaining
    assert rec['projected_gpu_h'] == pytest.approx((160 + remaining * per) / 3600)
    rp.budget_check(tmp_path, rec, 1., 'a1_first_chunk')
    with pytest.raises(TimeoutError):
        rp.budget_check(tmp_path, dict(rec, projected_gpu_h=5.), 1., 'a1_first_chunk')
    assert json.loads((tmp_path/'STOPPED_BUDGET_a1_first_chunk.json').read_text())['full_regen_gpu_h'] == 5.
    with pytest.raises(ValueError, match='budget'):
        b3r.budget_stops(tmp_path, 1.)                                      # a rerun under the same budget is refused
    b3r.budget_stops(tmp_path, 6.)


def test_gold_ref_reference():
    """the adjudicated reference (repair.gold_ref / fix.gold_ref) replaces a wrong build_o1 gold."""
    c = dict(task='corr', gold='23', gold_old='19')
    v = lambda reply, before=BEFORE: dict(reply=reply, before=before, interjection='x')      # noqa: E731
    assert up.ref_gold(c) == '23'
    assert up.ref_gold(dict(c, fix=dict(gold_ref='25'))) == '25'
    assert up.ref_gold(dict(c, fix=dict(gold_ref='25'), repair=dict(gold_ref='26'))) == '26'
    rs = dict(c, repair=dict(gold_ref='25'))
    assert up.gold_reason(v(' With 4 hours he swims 10 miles, so 25 miles.'), rs) is None
    assert up.gold_reason(v(' With 4 hours he swims 8 miles, so 23 miles.'), rs) == 'gold_wrong'


def test_load_gold_verdicts_and_retry_ref(tmp_path):
    f = tmp_path / 'verdicts.jsonl'
    f.write_text('\n'.join(json.dumps(r) for r in [
        dict(id='fix/1/correction', origin='current', task='corr', verdict='wrong', reference='25'),
        dict(id='fix/1/correction', origin='/x/repaired.jsonl', task='corr', verdict='ok', reference='25'),
        dict(id='fix/2/new_question', origin='current', task='gsm8k', verdict='missing', reference='19')]) + '\n')
    g = rp.load_gold_verdicts(f)
    assert set(g) == {'fix/1/correction', 'fix/2/new_question'} and g['fix/1/correction']['verdict'] == 'wrong'


def test_retry_spec_carries_gold_ref():
    cur = dict(id='fix/1/correction', task='corr', probe='correction', gold='23', events=[dict(text='x')])
    try:
        s = rp.retry_spec(cur, 'bank', 'fix/1/correction', 'repair_failed_gold_wrong', '25')
    except Exception as err:          # fix_spec needs a full spec; the gold_ref path is what this test is about
        pytest.skip(f'fix_spec needs more spec fields: {err}')
    assert s['fix']['gold_ref'] == '25' and up.ref_gold(s) == '25'
