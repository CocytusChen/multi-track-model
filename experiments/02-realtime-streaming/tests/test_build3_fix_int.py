"""Build 3: the collision-fix outputs in the build and in resume-prompts (15 Dec). CPU only; the real-data tests skip
without the bank / the run3 fix outputs. Synthetic tests cover the fix-set reader, the drop closure, the pair check,
the eval-exclusion refusal and the report table."""
import json
import os
from pathlib import Path

import pytest

from analysis.exp02 import build3_build as bb, build3_collision as bc, build3_regen as b3r

RUN3 = b3r.TIMING/'build3/fix_dev/run3'
FIX_FILES = [RUN3/'fixplan/fix/accepted.jsonl', RUN3/'recover1b/accepted.jsonl', RUN3/'fixplan_b2/fix/accepted.jsonl',
             RUN3/'recover2/accepted.jsonl']
DROP_FILES = [RUN3/'recover1b/still_exhausted.jsonl', RUN3/'recover2/still_exhausted.jsonl',
              RUN3/'fixplan_b2/no_text.jsonl']
POOL = RUN3/'confirm_pool_r3/confirm_pool.json'
ADDS = RUN3/'eval_suite_r3/heldout_additions.json'


def lines(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def fake_dump(rid, origin, probe='addition', text='and add a fun fact', **fix):
    ev = dict(kind=probe, label=probe, anchor='reply_start', offset_s=.5, text=text, collision=1, filler=False)
    spec = dict(id=rid, src='x/1', task='dolly', seed=7, probe=probe, offset_s=.5, events=[ev], uptake_cue=True,
                fix=dict(origin=origin, row_id=rid, text=text, verdict='reject', reasons=['ignored'], **fix))
    return dict(spec=spec, ids=[1, 2, 3], roles=['env', 'model', 'model'], clock_at=[0, 1, 2])


# ---------------------------------------------------------------- fix-set reader (synthetic)

def fix_dir(tmp_path):
    """A fix run (shards + partners.jsonl plan) and a recover dir pointing at it, as build3_regen writes them."""
    plan = tmp_path/'fixplan'
    run = plan/'fix'
    (run/'shards/000').mkdir(parents=True)
    lines(plan/'partners.jsonl', [dict(id='fix/9/addition', fix=dict(row_id='fix/9/addition', origin='bank')),
                                  dict(id='b3cp/fix/5/confirm/addition',
                                       fix=dict(row_id='b3cp/fix/5/confirm/addition', origin='partner'))])
    acc = lines(run/'accepted.jsonl', [fake_dump('fix/1/addition', 'bank'),
                                       fake_dump('b3cp/fix/2/confirm/addition', 'partner')])
    rec = tmp_path/'recover'
    rec.mkdir()
    (rec/'recover.json').write_text(json.dumps(dict(source=str(run))))
    racc = lines(rec/'accepted.jsonl', [fake_dump('fix/3/new_question', 'bank', probe='new_question')])
    exh = lines(rec/'still_exhausted.jsonl', [dict(id='fix/9/addition', attempts=8),
                                              dict(id='b3cp/fix/5/confirm/addition', attempts=8)])
    nt = lines(tmp_path/'no_text.jsonl', [dict(id='fix/4/addition', row_id='fix/4/addition', origin='bank',
                                               why='review_no')])
    return acc, racc, exh, nt


def test_fix_set_reader(tmp_path):
    acc, racc, exh, nt = fix_dir(tmp_path)
    fx = bc.load_fix_set([acc, racc], [exh, nt])
    assert set(fx['dumps']) == {'fix/1/addition', 'b3cp/fix/2/confirm/addition', 'fix/3/new_question'}
    assert fx['drops'] == {'fix/9/addition': dict(reason='fix_exhausted', origin='bank', file=str(exh)),
                           'b3cp/fix/5/confirm/addition': dict(reason='fix_exhausted', origin='partner', file=str(exh)),
                           'fix/4/addition': dict(reason='fix_no_text', origin='bank', file=str(nt))}
    assert fx['drop_files'][0]['plan'].endswith('fixplan/partners.jsonl')      # via recover.json -> fix run -> plan
    assert not fx['overlaps']
    assert bc.fix_run_dir(acc) == acc.parent.resolve() and bc.fix_run_dir(racc) == acc.parent
    # order matters for fix files, not for drop lists; contents pinned by sha
    assert bc.load_fix_set([racc, acc], [exh, nt])['sha256'] != fx['sha256']
    assert bc.load_fix_set([acc, racc], [nt, exh])['sha256'] == fx['sha256']
    rec = bc.fix_set_record(fx)
    assert [f['sha256'] for f in rec['files']] == [b3r.sha(acc), b3r.sha(racc)]


def test_fix_set_later_file_wins_and_refusals(tmp_path):
    acc, racc, exh, nt = fix_dir(tmp_path)
    later = lines(tmp_path/'later.jsonl', [fake_dump('fix/1/addition', 'bank', text='and add a recap')])
    fx = bc.load_fix_set([acc, later])
    assert fx['dumps']['fix/1/addition']['spec']['events'][0]['text'] == 'and add a recap'
    assert fx['overlaps'] == [dict(row_id='fix/1/addition', earlier=str(acc), later=str(later))]
    twice = lines(tmp_path/'twice.jsonl', [fake_dump('fix/1/addition', 'bank')] * 2)
    with pytest.raises(ValueError, match='twice'):
        bc.load_fix_set([twice])
    both = lines(tmp_path/'both.jsonl', [dict(id='fix/1/addition', row_id='fix/1/addition', origin='bank')])
    with pytest.raises(ValueError, match='both fixed and drop-listed'):
        bc.load_fix_set([acc], [both])
    keep = lines(tmp_path/'keep.jsonl', [dict(fake_dump('fix/7/confirm', 'bank'),
                                              spec=dict(fake_dump('fix/7/confirm', 'bank')['spec'], probe='confirm'))])
    with pytest.raises(ValueError, match='not a content row'):
        bc.load_fix_set([keep])


def test_check_fix_dump_same_row_rule():
    orig = fake_dump('fix/1/addition', 'bank')
    orig['spec'] = {k: v for k, v in orig['spec'].items() if k not in ('fix', 'uptake_cue')}
    new = fake_dump('fix/1/addition', 'bank')
    assert bc.check_fix_dump(orig, new) is False
    moved = fake_dump('fix/1/addition', 'bank')
    moved['spec']['seed'] = 8
    with pytest.raises(ValueError, match='differs'):
        bc.check_fix_dump(orig, moved)
    texted = fake_dump('fix/1/addition', 'bank', text='and name the river', texted=True, old_text='and add a fun fact')
    assert bc.check_fix_dump(orig, texted) is True
    untexted = fake_dump('fix/1/addition', 'bank', text='and name the river')
    with pytest.raises(ValueError, match='without fix.texted'):
        bc.check_fix_dump(orig, untexted)


# ---------------------------------------------------------------- pairs: no old/new mix (synthetic)

def test_pair_check_catches_old_new_mix():
    old, new = 'a' * 64, 'b' * 64
    content = {'fix/3/correction': new, 'b3cp/fix/2/confirm/addition': new, 'fix/8/addition': old}
    clean = [dict(kind='resume', id='b3rp/fix/3/correction/continue', content='fix/3/correction', digest=new),
             dict(kind='length_match', id='b3cp/fix/2/confirm/addition', content='b3cp/fix/2/confirm/addition',
                  digest=new),
             dict(kind='resume', id='b3rp/fix/8/addition/confirm', content='fix/8/addition', digest=old),
             dict(kind='contrast_source', id='b3cp/fix/2/confirm/addition', content='fix/2/confirm', digest=None)]
    assert bb.fix_pair_check(content, clean, strict=True) == []
    # the mixing cases: a resume partner replaying the old dump of a fixed row; a length-match pair measured on the
    # old partner dump; a contrast source that is itself a content row
    mixed = [dict(clean[0], digest=old), dict(clean[1], digest=old), dict(clean[3], content='fix/8/addition')]
    bad = bb.fix_pair_check(content, mixed, strict=True)
    assert [b['why'] for b in bad] == ['old/new content mix', 'old/new content mix', 'contrast source is a content row']
    # strict (fix builds): a prompt without a content digest or an orphan derived row is refused; lenient otherwise
    loose = [dict(clean[0], digest=None), dict(clean[0], content='fix/99/addition')]
    assert len(bb.fix_pair_check(content, loose, strict=True)) == 2
    assert bb.fix_pair_check(content, loose, strict=False) == []


def test_fix_stage_pairs(monkeypatch):
    monkeypatch.setattr(b3r, 'first_payload', lambda d: d['fp'])
    pairs = {p: dict(partner=10, source=12, partner_id=p, source_id=p.split('/')[2]) for p in ('a/x/s1', 'b/x/s2',
                                                                                              'c/x/s3', 'd/x/s4')}
    fx = dict(dumps={'b/x/s2': fake_dump('b/x/s2', 'partner'), 'c/x/s3': fake_dump('c/x/s3', 'partner')},
              drops={'d/x/s4': dict(reason='fix_exhausted', origin='partner')})
    out, rep = bc.fix_stage_pairs(pairs, fx, {'a/x/s1': 'A'}, {'b/x/s2': dict(fp=40)})
    assert set(out) == {'a/x/s1', 'b/x/s2'}
    assert out['b/x/s2']['partner'] == 40 and out['b/x/s2']['source'] == 12
    assert out['b/x/s2']['partner_digest'] == bc.dump_digest(fx['dumps']['b/x/s2']) and out['a/x/s1']['partner_digest'] == 'A'
    assert rep == dict(kept=1, rebuilt_fixed=1, removed_drop_listed=1, removed_fixed_no_raw=1)


# ---------------------------------------------------------------- drop lists take their derived rows (synthetic)

def mix_rows():
    def r(i, rid, part, **extra):
        return dict(id=rid, item=rid, kind='streaming', input_ids=[1] * 5, labels=[5] + [-100] * 4, positions=[],
                    part=part, **extra)
    return [r(1, 'fix/2/confirm', 'bank', probe='confirm'),
            r(2, 'b3cp/fix/2/confirm/addition', 'partner', probe='addition', link='fix/2/confirm'),
            r(3, 'b3cp/fix/2/confirm/new_question', 'partner', probe='new_question', link='fix/2/confirm'),
            r(4, 'fix/3/correction', 'bank', probe='correction'),
            r(5, 'b3rp/fix/3/correction/continue', 'resume', probe='continue', link='fix/3/correction'),
            r(6, 'fix/4/addition', 'bank', probe='addition'),
            r(7, 'b3rp/fix/4/addition/confirm', 'resume', probe='confirm', link='fix/4/addition'),
            r(8, 'fix/5/new_question', 'bank', probe='new_question'),
            r(9, 'fix/6/stop', 'bank', probe='stop')]


def test_drop_lists_take_derived_rows():
    rows = mix_rows()
    fx = dict(drops={'fix/3/correction': dict(reason='fix_exhausted', origin='bank'),
                     'b3cp/fix/2/confirm/addition': dict(reason='fix_no_text', origin='partner')})
    seeds = bb.fix_drop_seeds(rows, fx)
    assert seeds == {('streaming', 'fix/3/correction'), ('streaming', 'b3cp/fix/2/confirm/addition')}
    dropped = bb.closure(rows, seeds)
    assert set(k[1] for k in dropped) == {'fix/3/correction', 'b3rp/fix/3/correction/continue',
                                          'b3cp/fix/2/confirm/addition', 'fix/2/confirm',
                                          'b3cp/fix/2/confirm/new_question'}
    with pytest.raises(bb.StopBuild, match='listed origin'):
        bb.fix_drop_seeds(rows, dict(drops={'fix/3/correction': dict(reason='fix_exhausted', origin='partner')}))
    with pytest.raises(bb.StopBuild):
        bb.fix_drop_seeds(rows, dict(drops={'fix/77/addition': dict(reason='fix_no_text', origin='bank')}))
    with pytest.raises(bb.StopBuild):      # only content rows can be drop-listed
        bb.fix_drop_seeds(rows, dict(drops={'fix/6/stop': dict(reason='fix_no_text', origin='bank')}))


# ---------------------------------------------------------------- report table (synthetic)

def test_content_table_counts():
    rows = mix_rows()
    fx = dict(drops={'fix/3/correction': dict(reason='fix_exhausted', origin='bank'),
                     'b3cp/fix/2/confirm/addition': dict(reason='fix_no_text', origin='partner')})
    fix_seeds = bb.fix_drop_seeds(rows, fx)
    read_seeds = {('streaming', 'fix/5/new_question')}
    dropped = bb.closure(rows, fix_seeds | read_seeds)
    fixed = {'fix/4/addition', 'b3cp/fix/2/confirm/new_question'}
    t = bb.content_table(rows, dropped, fixed, fx, read_seeds)
    assert set(t) == {'addition/partner', 'new_question/partner', 'correction/bank', 'addition/bank',
                      'new_question/bank'}
    assert t['addition/bank'] == dict(rows=1, old_kept=0, replaced_by_fix=1, fixed_kept=1, dropped_exhausted=0,
                                      dropped_no_text=0, dropped_direct_read=0, dropped_other_old=0,
                                      dropped_other_fixed=0)
    assert t['correction/bank']['dropped_exhausted'] == 1 and t['addition/partner']['dropped_no_text'] == 1
    assert t['new_question/bank']['dropped_direct_read'] == 1
    # a fixed partner that leaves with its source (the drop-listed sibling took the pair)
    assert t['new_question/partner'] == dict(rows=1, old_kept=0, replaced_by_fix=1, fixed_kept=0, dropped_exhausted=0,
                                             dropped_no_text=0, dropped_direct_read=0, dropped_other_old=0,
                                             dropped_other_fixed=1)
    for c in t.values():
        assert c['rows'] == (c['old_kept'] + c['fixed_kept'] + c['dropped_exhausted'] + c['dropped_no_text'] +
                             c['dropped_direct_read'] + c['dropped_other_old'] + c['dropped_other_fixed'])


# ---------------------------------------------------------------- eval exclusions before the build (synthetic)

def eval_ctx(tmp_path, *, on_list=True):
    pool_p = tmp_path/'pool.json'
    pool_p.write_text('{"x": 1}')
    adds_p = tmp_path/'adds.json'
    adds_p.write_text('{"y": 2}')
    pool = dict(eval=['That is the one I heard.'], path=str(pool_p), file_sha256=b3r.sha(pool_p))
    adds = dict(forms=['and name the river too'], path=str(adds_p), file_sha256=b3r.sha(adds_p))
    from analysis.exp02.mix_export_eval import normalize
    texts = pool['eval'] + adds['forms'] if on_list else []
    ex = dict(exact={normalize(t) for t in texts}, masked={b3r.numeric(t) for t in texts})
    return dict(confirm_pool=pool, eval_additions=adds, ex=ex, heldout_extra=texts), pool_p, adds_p


def test_eval_exclusions_required_for_fix(tmp_path, monkeypatch):
    from analysis.exp02 import build3_uptake as up
    ctx, pool_p, adds_p = eval_ctx(tmp_path)
    monkeypatch.setenv(up.CONFIRM_POOL_ENV, str(pool_p))
    monkeypatch.setenv(up.EVAL_ADDITIONS_ENV, str(adds_p))
    rec = bb.check_eval_exclusions(ctx, required=True)
    assert rec['eval_confirm_forms'] == 1 and rec['eval_addition_texts'] == 1 and rec['on_exclusion_list'] == 2
    assert bb.check_eval_exclusions(ctx, required=True, confirm_pool=str(pool_p), eval_additions=str(adds_p))
    # missing: refused for --fix, allowed otherwise
    monkeypatch.delenv(up.CONFIRM_POOL_ENV)
    bare = dict(ctx, confirm_pool=None)
    with pytest.raises(bb.StopBuild, match='B3_CONFIRM_POOL'):
        bb.check_eval_exclusions(bare, required=True)
    assert bb.check_eval_exclusions(bare, required=False)['confirm_pool'] is None
    monkeypatch.setenv(up.CONFIRM_POOL_ENV, str(pool_p))
    # another file named on the command line than the one loaded
    other = tmp_path/'other.json'
    other.write_text('{}')
    with pytest.raises(bb.StopBuild, match='command line names'):
        bb.check_eval_exclusions(ctx, required=True, confirm_pool=str(other))
    # the file changed after loading
    adds_p.write_text('{"y": 3}')
    with pytest.raises(bb.StopBuild, match='changed'):
        bb.check_eval_exclusions(ctx, required=True)
    adds_p.write_text('{"y": 2}')
    # texts not on the exclusion list
    off, _, _ = eval_ctx(tmp_path, on_list=False)
    with pytest.raises(bb.StopBuild, match='not on the exclusion list'):
        bb.check_eval_exclusions(off, required=True)


def test_fix_build_refuses_without_eval_texts(tmp_path, monkeypatch):
    from analysis.exp02 import build3_uptake as up
    acc, racc, exh, nt = fix_dir(tmp_path)
    monkeypatch.delenv(up.CONFIRM_POOL_ENV, raising=False)
    monkeypatch.delenv(up.EVAL_ADDITIONS_ENV, raising=False)
    monkeypatch.setattr(bc, 'context', lambda: dict(confirm_pool=None, eval_additions=None, ex={}, heldout_extra=[]))
    with pytest.raises(bb.StopBuild, match='need --confirm-fit'):
        bb.build(tmp_path/'out', stage='regen', fix=[acc], fix_drop=[nt])
    with pytest.raises(bb.StopBuild, match='need the final confirm pool'):
        bb.build(tmp_path/'out', stage='regen', fix=[acc], fix_drop=[nt], confirm_fit=True)
    with pytest.raises(bb.StopBuild, match='--fix needs the final eval texts'):
        bb.resume_prompts(tmp_path/'resume', fix=[acc], export=[], dumps={})


def test_confirm_forms_check(monkeypatch):
    class Cyc:
        def __init__(self, ctx):
            self.pool = ['That’s the one.', 'I heard you, {value}.']
    monkeypatch.setattr(bc, 'ConfirmCycle', Cyc)
    assert bb.confirm_form_allowed('I heard you, 42.', Cyc(None).pool)
    assert not bb.confirm_form_allowed('I heard you, .', Cyc(None).pool)
    assert not bb.confirm_form_allowed('I got it, the pink phone.', Cyc(None).pool)
    rows = [dict(part='bank', probe='confirm', source='teacher', id='fix/1/confirm', form='That’s the one.'),
            dict(part='bank', probe='confirm', source='on_policy', id='fix/2/confirm', form='I said that.'),
            dict(part='resume', probe='confirm', id='b3rp/fix/3/addition/confirm', form='I heard you, 7.'),
            dict(part='resume', probe='confirm', id='b3rp/fix/4/addition/confirm', form='I got it, the pink phone.'),
            dict(part='resume', probe='continue', id='b3rp/fix/5/addition/continue', form='Go on'),
            dict(part='partner', probe='addition', id='b3cp/fix/6/confirm/addition', form='include a recap')]
    rec = bb.check_confirm_forms(rows, {})
    assert rec['checked'] == {'bank': 1, 'resume': 2} and rec['outside'] == 1
    assert rec['outside_examples'][0].startswith('b3rp/fix/4/') and rec['onpolicy_exempt_ids'] == ['fix/2/confirm']


def test_resume_markdown_pattern():
    assert bc.MARKDOWN.search('x\n### 1. Safe range') and bc.MARKDOWN.search('the **key** point')
    assert bc.MARKDOWN.search('steps:\n- first') and bc.MARKDOWN.search('so \\boxed{4}')
    assert not bc.MARKDOWN.search('Then 8 plus 6 is 14 - so the total is 18 ounces.')


def test_resume_fix_set_check(tmp_path):
    acc, racc, exh, nt = fix_dir(tmp_path)
    fx = bc.load_fix_set([acc], [nt])
    other = bc.load_fix_set([acc, racc], [nt])
    ev = dict(confirm_pool=dict(file_sha256='p'), eval_additions=dict(file_sha256='a'))
    d = tmp_path/'resume'
    d.mkdir()
    bb.write_json(d/'prompts.json', dict(fix_set=bc.fix_set_record(fx), eval_exclusions=ev))
    bb.check_resume_fix(d, fx, ev)
    with pytest.raises(bb.StopBuild, match='fix set'):
        bb.check_resume_fix(d, other, ev)
    with pytest.raises(bb.StopBuild, match='fix set'):
        bb.check_resume_fix(d, None, ev)
    with pytest.raises(bb.StopBuild, match='another eval_additions'):
        bb.check_resume_fix(d, fx, dict(ev, eval_additions=dict(file_sha256='b')))
    bb.write_json(d/'prompts.json', dict(prompts=3))          # prompts made before the fix integration
    bb.check_resume_fix(d, None, ev)
    with pytest.raises(bb.StopBuild, match='fix set'):
        bb.check_resume_fix(d, fx, ev)


# ---------------------------------------------------------------- real data: rendering and resume prompts

@pytest.fixture(scope='module')
def real():
    if not (b3r.EXPORT.is_file() and bc.ACCEPTED.is_file() and all(f.is_file() for f in FIX_FILES)):
        pytest.skip('collision bank and run3 fix outputs required')
    if bb.env_problems():
        pytest.fail(f'source scripts/build3_build_env.sh before the tests: {bb.env_problems()}')
    ctx = bc.context()
    fx = bc.load_fix_set(FIX_FILES, DROP_FILES)
    export = [json.loads(line) for line in open(b3r.EXPORT)]
    by = {x['id']: x for x in export}
    bank_fix = sorted(k for k, d in fx['dumps'].items() if d['spec']['fix']['origin'] == 'bank')
    content = [x for x in export if x['provenance']['probe'] in bc.CONTENT]
    want = set(bank_fix) | {x['id'] for x in content}
    dumps = {}
    for line in open(bc.ACCEPTED):
        d = json.loads(line)
        if d['spec']['id'] in want:
            dumps[d['spec']['id']] = d
    return dict(ctx=ctx, fx=fx, export=export, by=by, bank_fix=bank_fix, dumps=dumps, content=content)


def test_real_fix_set(real):
    fx = real['fx']
    assert len(fx['dumps']) == 956 and not fx['overlaps']
    reasons = {}
    for v in fx['drops'].values():
        reasons[v['reason']] = reasons.get(v['reason'], 0) + 1
    assert reasons == dict(fix_exhausted=30, fix_no_text=36)


def test_bank_row_rendered_from_fix_dump(real):
    fx, by, dumps, ctx = real['fx'], real['by'], real['dumps'], real['ctx']
    texted = [k for k in real['bank_fix'] if fx['dumps'][k]['spec']['fix'].get('texted')][:2]
    plain = [k for k in real['bank_fix'] if not fx['dumps'][k]['spec']['fix'].get('texted')][:2]
    for rid in texted + plain:
        d = fx['dumps'][rid]
        x = bc.render_fix(by[rid], dumps[rid], d, ctx)
        assert x['id'] == rid and x['input_ids'] == d['ids'] != dumps[rid]['ids']
        assert x['label_ids'] == [v if r == 'model' else -100 for v, r in zip(d['ids'], d['roles'])]
        assert x['provenance']['dump_sha256'] == bc.dump_digest(d) and x['provenance']['fixed']
        assert x['provenance']['source'] == 'teacher' and x['provenance']['probe'] == by[rid]['provenance']['probe']
        row = bb.mix_row(x, 'bank', probe=x['provenance']['probe'], source='teacher',
                         **({'form': x['provenance']['form']} if 'form' in x['provenance'] else {}))
        assert row['input_ids'] == d['ids'] and row['id'] == rid
        if rid in texted:
            assert row['form'] and d['spec']['events'][0]['text'].endswith(row['form'])
        else:
            assert 'form' not in row
    # the identity: the original dump renders the export row exactly (the rule the fix rows follow)
    import analysis.exp02.collision_rows as rows
    for rid in plain:
        y = rows.direct(dumps[rid])
        assert y['input_ids'] == by[rid]['input_ids'] and y['label_ids'] == by[rid]['label_ids']


def test_partner_row_rendered_from_fix_dump(real, tmp_path):
    fx, ctx = real['fx'], real['ctx']
    plan = b3r.load_plan(bb.PLAN)
    planned = {p['id']: p for p in plan['partners']}
    part_fix = sorted(k for k, d in fx['dumps'].items() if d['spec']['fix']['origin'] == 'partner')
    texted = next(k for k in part_fix if fx['dumps'][k]['spec']['fix'].get('texted'))
    plain = next(k for k in part_fix if not fx['dumps'][k]['spec']['fix'].get('texted'))
    other = None
    sub = []
    for line in open(bb.PLAN/'regen/accepted.jsonl'):
        d = json.loads(line)
        if d['spec']['id'] in (texted, plain):
            sub.append(d)
        elif other is None and d['spec']['id'] not in fx['dumps'] and d['spec']['id'] not in fx['drops']:
            other = d
            sub.append(d)
    acc = lines(tmp_path/'accepted.jsonl', sub)
    small = dict(fx, dumps={k: fx['dumps'][k] for k in (texted, plain)})
    out, rep = bc.partner_examples(acc, planned, ctx, fixes=small)
    assert rep['fixed'] == 2 and rep['fixed_texted'] == 1
    got = {x['id']: x for x in out}
    for rid in (texted, plain):
        d = fx['dumps'][rid]
        assert got[rid]['input_ids'] == d['ids'] and got[rid]['provenance']['dump_sha256'] == bc.dump_digest(d)
        assert got[rid]['provenance']['fixed'] and got[rid]['provenance']['pair'] == planned[rid]['partner']['source_id']
    ev = fx['dumps'][texted]['spec']['events'][0]
    assert got[texted]['provenance']['surface'] == ev['text'][len(b3r.split_prefix(ev)):]
    assert got[texted]['provenance']['form'] == got[texted]['provenance']['surface']
    assert got[plain]['provenance']['form'] == planned[plain]['partner']['form']
    assert got[other['spec']['id']]['input_ids'] == other['ids'] and not got[other['spec']['id']]['provenance']['fixed']
    # a fix that names no accepted step-4 row is refused
    with pytest.raises(ValueError, match='name no accepted'):
        bc.partner_examples(lines(tmp_path/'one.jsonl', [other]), planned, ctx, fixes=small)


def test_resume_prompts_with_fix(real, tmp_path, monkeypatch):
    """--fix: the fixed row's prompt replays its fix dump; a drop-listed row gets none; the prompts record the fix set,
    and a fixed row paired with a prompt made from its old dump is caught by the pair check."""
    from analysis.exp02 import build3_uptake as up
    if not (POOL.is_file() and ADDS.is_file()):
        pytest.skip('final eval files required')
    fx, ctx, dumps, by = real['fx'], real['ctx'], real['dumps'], real['by']
    monkeypatch.setenv(up.CONFIRM_POOL_ENV, str(POOL))
    monkeypatch.setenv(up.EVAL_ADDITIONS_ENV, str(ADDS))
    pool, adds = up.load_confirm_pool(POOL), up.load_eval_additions(ADDS)
    extra = list(pool['eval']) + list(adds['forms'])
    ctx = dict(ctx, confirm_pool=pool, eval_additions=adds, heldout_extra=extra,
               ex=b3r.exclusions(ctx['words'], extra))
    # a fixed bank row whose fix dump has a valid resume cut, and a drop-listed bank row
    rid = next(k for k in real['bank_fix'] if bc.resume_cut(fx['dumps'][k], ctx))
    gone = next(k for k, v in sorted(fx['drops'].items()) if v['origin'] == 'bank')
    keepers = sorted((x for x in real['content'] if x['id'] not in fx['dumps'] and x['id'] not in fx['drops']),
                     key=lambda x: bc.key('t', x['id']))[:4]
    export = [by[rid], by[gone]] + keepers
    acc = lines(tmp_path/'fix.jsonl', [fx['dumps'][rid]])
    drop = lines(tmp_path/'drop.jsonl', [dict(id=gone, row_id=gone, origin='bank', why='review_no')])
    dest = tmp_path/'resume'
    meta = bb.resume_prompts(dest, fix=[acc], fix_drop=[drop], ctx=ctx, export=export, dumps=dumps)
    prompts = [json.loads(line) for line in open(dest/'prompts.jsonl')]
    by_content = {p['content_id']: p for p in prompts}
    assert gone not in by_content and rid in by_content
    p = by_content[rid]
    new, old = fx['dumps'][rid], dumps[rid]
    assert p['content_sha256'] == bc.dump_digest(new) != bc.dump_digest(old) and p['content_fixed']
    first = bc.replies(new, ctx['tok'].decode)[0]
    assert p['history'][:first['i']] == new['ids'][:first['i']]
    model = [t for t, r in zip(new['ids'][first['i']:p['cut']], new['roles'][first['i']:p['cut']]) if r == 'model']
    assert model and p['prefix_text'] == ctx['tok'].decode([new['ids'][i] for i in first['content'] if i < p['cut']])
    assert meta['fix_set']['sha256'] == bc.load_fix_set([acc], [drop])['sha256']
    assert meta['fixed_rows'] == 1 and meta['fixed_prompts'] == 1 and meta['eval_exclusions']['on_exclusion_list'] == 76
    for k in keepers:
        if k['id'] in by_content:
            assert by_content[k['id']]['content_sha256'] == bc.dump_digest(dumps[k['id']])
    # the build refuses these prompts with another fix set, accepts them with this one
    fx_small = bc.load_fix_set([acc], [drop])
    bb.check_resume_fix(dest, fx_small, meta['eval_exclusions'])
    with pytest.raises(bb.StopBuild):
        bb.check_resume_fix(dest, fx, meta['eval_exclusions'])
    # old prompts (from the old dump) next to the fixed row: the pair check catches the mix
    old_prompts, _ = bc.resume_prompts([by[rid]], dumps, ctx)
    fixed_row = bc.render_fix(by[rid], old, new, ctx)
    content = {rid: fixed_row['provenance']['dump_sha256']}
    for pr, why in ((old_prompts, ['old/new content mix']), (prompts, [])):
        derived = [dict(kind='resume', id=q['id'], content=q['content_id'], digest=q['content_sha256'])
                   for q in pr if q['content_id'] == rid]
        assert derived and [b['why'] for b in bb.fix_pair_check(content, derived, strict=True)] == why


def test_real_eval_texts_on_a19_list(real, monkeypatch):
    from analysis.exp02 import build3_uptake as up
    if not (POOL.is_file() and ADDS.is_file()):
        pytest.skip('final eval files required')
    pool, adds = up.load_confirm_pool(POOL), up.load_eval_additions(ADDS)
    extra = list(pool['eval']) + list(adds['forms'])
    ctx = dict(real['ctx'], confirm_pool=pool, eval_additions=adds, heldout_extra=extra,
               ex=b3r.exclusions(real['ctx']['words'], extra))
    monkeypatch.setenv(up.CONFIRM_POOL_ENV, str(POOL))
    monkeypatch.setenv(up.EVAL_ADDITIONS_ENV, str(ADDS))
    rec = bb.check_eval_exclusions(ctx, required=True, confirm_pool=str(POOL), eval_additions=str(ADDS))
    assert rec['eval_confirm_forms'] == 35 and rec['eval_addition_texts'] == 41
    from rtstream.format import Ids
    sc = bb.A19Scanner(ctx['ex'], ctx['tok'], Ids.of(ctx['tok']), ctx['words'], extra)
    assert bb.check_scanner_covers(sc, ctx) == 76
    # without the eval files the scanner misses at least one of them (why the build refuses)
    bare = bb.A19Scanner(b3r.exclusions(ctx['words']), ctx['tok'], Ids.of(ctx['tok']), ctx['words'], ())
    with pytest.raises(bb.StopBuild, match='escape'):
        bb.check_scanner_covers(bare, ctx)


def test_prefix_check_cli_rejects_fix_with_all(tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, '-m', 'analysis.exp02.build3_prefix_check', str(tmp_path), 'regen',
                        str(tmp_path/'x.json'), '--all', '--fix', 'f'], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    assert r.returncode != 0 and 'accepted check only' in r.stderr


def test_repair_drop_overrides_earlier_fix(tmp_path):
    """(b3rep option A): a repair drop (drop: repair) removes a row even if an earlier fix file holds it;
    a plain no_text drop of a fixed row is still refused."""
    acc, racc, exh, nt = fix_dir(tmp_path)
    rd = lines(tmp_path/'repair_drops.jsonl', [dict(row_id='fix/1/addition', origin='bank', why='repair_failed',
                                                    drop='repair')])
    fx = bc.load_fix_set([acc, racc], [rd])
    assert 'fix/1/addition' not in fx['dumps'] and 'fix/1/addition' not in fx['source']
    assert fx['drops']['fix/1/addition']['reason'] == 'repair_repair_failed'
    assert fx['superseded_by_repair_drop'] == ['fix/1/addition']
    assert bc.fix_set_record(fx)['superseded_by_repair_drop'] == 1
    assert set(fx['dumps']) == {'b3cp/fix/2/confirm/addition', 'fix/3/new_question'}
