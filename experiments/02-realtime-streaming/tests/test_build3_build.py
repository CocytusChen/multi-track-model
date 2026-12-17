"""Build 3 step 5: assembler, length match, ack list, form substitution, stop continuations, resume stages,
N1d repairs, wording gates and the resume launcher. CPU only; real-data tests skip without the inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.exp02 import build3_build as bb, build3_checkin as bk, build3_collision as bc
from analysis.exp02 import build3_regen as b3r

REPO = Path(__file__).resolve().parents[1]
H1 = dict(SURVIVE=0, WINDOW=1, OVERDUE=2, PROBE=3, MASKED=4)


def row(i, n, *, ce=True, kind='streaming', **extra):
    return dict(id=f'r{i}', item=f'it{i}', kind=kind, input_ids=[1] * n,
                labels=([5] + [-100] * (n - 1)) if ce else [-100] * n, positions=[], **extra)


# ---------------------------------------------------------------- assembler (no data)

def fixture_rows():
    rows = [row(i, 10 + i % 50) for i in range(60)]
    rows += [row(100 + i, 20 + i % 30, ce=False, kind='rollout') for i in range(45)]
    rows += [dict(row(200 + i, 30), s_only=True, kind='null') for i in range(5)]
    for i in range(6):            # check-in pairs
        rows += [dict(row(300 + i, 40), id=f'p{i}', item=f'pi{i}', kind=p, part=p, pair=f'pi{i}/{d}')
                 for p in ('checkin', 'twin') for d in range(2)]
    for i in range(7):            # k = 2 draws of one row
        rows += [dict(row(400 + i, 25 + i), part='b2', draw=d) for d in range(2)]
    return rows


def test_assemble_deterministic_and_valid():
    rows = fixture_rows()
    a, b = bb.assemble(rows), bb.assemble([dict(r) for r in rows])
    assert json.dumps(a) == json.dumps(b)
    assert sum(map(len, a)) == len(rows)
    assert sum(len(x) < 8 for x in a) <= 1
    seen = bb.check_batches(a, set())
    assert all(len(seen['streaming', f'r{400 + j}']) == 2 for j in range(7))
    assert all(len(seen[p, f'p{i}']) == 2 for p in ('checkin', 'twin') for i in range(6))
    for batch in a:
        assert any(bb.has_ce(r) for r in batch)
        pairs = [r['pair'] for r in batch if 'pair' in r]
        assert all(pairs.count(p) == 2 for p in pairs)


def test_assemble_tail_quiet_copy_gets_a_ce_row():
    # the last no-CE unit is a copy of a row already in the batch before it -> a lone quiet tail batch
    rows = [row(i, 10) for i in range(5)] + [row(100, 10, ce=False, kind='rollout') for _ in range(2)] + \
           [row(101, 10, ce=False, kind='rollout')]
    batches = bb.assemble(rows)
    bb.check_batches(batches, set())
    assert sum(map(len, batches)) == len(rows)


def test_assemble_other_seed_differs():
    rows = fixture_rows()
    assert json.dumps(bb.assemble(rows)) != json.dumps(bb.assemble(rows, seed='other'))


def test_check_batches_rejects_copies_and_no_ce():
    r = row(1, 5)
    with pytest.raises(ValueError, match='Two copies'):
        bb.check_batches([[r, dict(r)]], set())
    with pytest.raises(ValueError, match='no CE'):
        bb.check_batches([[row(2, 5, ce=False, kind='rollout')]], set())


# ---------------------------------------------------------------- length match (synthetic)

def pairs_with(gap, n=200, spread=40):
    import random
    rnd = random.Random(7)
    out = {}
    for i in range(n):
        s = 400 + rnd.randint(-spread, spread)
        out[f'p{i}'] = dict(partner=s + gap + rnd.randint(-5, 5), source=s, partner_id=f'p{i}', source_id=f's{i}')
    return out


def pairs_tail(n=200, n_long=8, extra=80):
    """No shift except a few sources with a long tail (the longer branch's tail drives the paired gap)."""
    import random
    rnd = random.Random(11)
    out = {}
    for i in range(n):
        s = 400 + rnd.randint(-40, 40)
        out[f'p{i}'] = dict(partner=s + rnd.randint(-5, 5), source=s + (extra if i < n_long else 0),
                            partner_id=f'p{i}', source_id=f's{i}')
    return out


def prefix_check_boot(vals, n=4000, seed=160):
    """build3_prefix_check.boot, copied verbatim (the script runs at import)."""
    import random
    rnd = random.Random(seed); m = sum(vals)/len(vals)
    bs = sorted(sum(rnd.choice(vals) for _ in vals)/len(vals) for _ in range(n))
    return dict(mean=m, lo=bs[int(.025*n)], hi=bs[int(.975*n)])


def test_length_match_ci_is_prefix_check_ci():
    pairs = pairs_with(-3)
    diffs = [p['partner'] - p['source'] for p in pairs.values()]
    assert bc.paired_ci(pairs) == prefix_check_boot(diffs) == bc.boot_ci(diffs)
    assert bc.length_match(pairs)['paired'] == prefix_check_boot(diffs)


def test_length_match_no_drop_when_ci_includes_zero():
    lm = bc.length_match(pairs_with(0))
    assert lm['decision'] == 'ci_includes_0' and lm['dropped'] == [] and lm['dropped_pairs'] == []


def test_length_match_drops_whole_pairs_minimal():
    pairs = pairs_tail()
    lm = bc.length_match(pairs)
    assert lm['longer'] == 'source' and lm['decision'] == 'dropped'
    k = len(lm['dropped_pairs'])
    assert 0 < k <= lm['cap_pairs'] and lm['cap_pairs'] == int(.05 * 2 * len(pairs)) // 2
    # whole pairs: both members of every dropped pair
    assert sorted(lm['dropped']) == sorted([pairs[x]['partner_id'] for x in lm['dropped_pairs']] +
                                           [pairs[x]['source_id'] for x in lm['dropped_pairs']])
    # from the longer branch's tail
    kept = [p['source'] for x, p in pairs.items() if x not in lm['dropped_pairs']]
    assert min(pairs[x]['source'] for x in lm['dropped_pairs']) >= max(kept)
    # re-test with the same paired CI; one fewer pair still excludes 0
    assert lm['after'] == bc.paired_ci(pairs, set(lm['dropped_pairs']))
    assert lm['after']['lo'] <= 0 <= lm['after']['hi']
    ci = bc.paired_ci(pairs, set(lm['dropped_pairs'][:-1]))
    assert not ci['lo'] <= 0 <= ci['hi']
    assert bc.length_match(pairs) == lm


def test_length_match_documented_shift_keeps_all():
    # a uniform shift: dropping the longest-source pairs cannot move the paired mean
    lm = bc.length_match(pairs_with(-3))
    assert lm['decision'] == 'documented_shift' and lm['dropped'] == [] and not lm['at_cap']['hi'] >= 0
    lm = bc.length_match(pairs_with(-60))
    assert lm['decision'] == 'documented_shift' and lm['dropped'] == [] and lm['at_cap']['hi'] < 0


# ---------------------------------------------------------------- ack list and parity

def test_ack_phrases_formula_only():
    from analysis.exp02 import null_v2
    from analysis.exp02.build3_regen import WORDINGS
    from analysis.exp02.build3_suites import V4_ACK, brief_wait_ack
    if not WORDINGS.is_file():
        pytest.skip("requires the unreleased Build 3 v4 wording bank")
    phrases, rejected = bk.ack_phrases()
    assert phrases and len({p['text'] for p in phrases}) == len(phrases)
    for p in phrases:
        assert brief_wait_ack(p['text']) and V4_ACK.fullmatch(null_v2.normalize(null_v2.clean(p['text'])))
        assert null_v2.words(p['text']) <= 7 and not any(c.isdigit() for c in p['text'])
        assert null_v2.normalize(null_v2.clean(p['text'])) == p['formula']
    assert bk.ack_phrases() == (phrases, rejected)


def test_load_acks_requires_approved_sha(tmp_path):
    acks, info = bb.load_acks()
    if acks is None:
        pytest.skip('approved ack list required')
    assert len(acks) == 184 and info['phrases_sha256'] == bb.ACKS_APPROVED_SHA
    body = json.loads(bb.ACKS.read_text())
    body['phrases'][0]['text'] = 'Changed.'
    (tmp_path/'acks.json').write_text(json.dumps(body))
    assert bb.load_acks(tmp_path/'acks.json', bb.ACKS_APPROVED)[0] is None
    assert bb.load_acks(bb.ACKS, tmp_path/'missing.json')[0] is None


def test_regen_refuses_ack_pending():
    with pytest.raises(bb.StopBuild):
        bb.check_acks('regen', dict(ack_pending=['x']))
    bb.check_acks('pilot', dict(ack_pending=['x']))
    bb.check_acks('regen', dict(ack_pending=[]))


def test_ack_index_rule():
    import hashlib
    assert bk.ack_index('a#wcheckin', 184) == int(hashlib.sha256(b'a#wcheckin').hexdigest(), 16) // 2 % 184


def test_parity_is_sha_mod_2():
    import hashlib
    for rid in ('a', 'wait/1#wcheckin', 'x' * 40):
        assert bk.parity(rid) == int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 2


# ---------------------------------------------------------------- A19 and the wording gate

@pytest.fixture(scope='module')
def ex():
    if not b3r.WORDINGS.is_file():
        pytest.skip('wordings required')
    return b3r.exclusions(b3r.load_wordings())


def scanner(ex):
    from analysis.exp02.build3_collision import context
    from rtstream.format import Ids
    tok = context()['tok']
    I = Ids.of(tok)
    return bb.A19Scanner(ex, tok, I, b3r.load_wordings()), tok, I


def user_row(tok, I, text, **extra):
    ids = [1, 2] + [I.in_d[1]] + tok.encode(' ' + text, add_special_tokens=False) + [I.sleep]
    return dict(id='x', kind='streaming', input_ids=ids, labels=[-100] * len(ids), positions=[], **extra)


def test_a19_scanner_three_matchers(ex):
    sc, tok, I = scanner(ex)
    held = sorted(t for t in ex['exact'] if len(t.split()) >= 3)[0]
    assert ['exact', held] in sc.hits(user_row(tok, I, 'well, ' + held + ' and more'))
    digits = next(t for t in sorted(ex['masked']) if '#' in t and len(t.split()) >= 3)
    hit = sc.hits(user_row(tok, I, 'so ' + digits.replace('#', '93') + ' then'))
    assert any(h[0] == 'masked' for h in hit)
    raw = sorted(t for t in bb.heldout_texts(b3r.load_wordings()) if "'" in t and not b3r.SLOTS.search(t))[0]
    assert any(h[0] == 'template' for h in sc.hits(user_row(tok, I, 'ok ' + raw + ' now')))
    assert sc.hits(user_row(tok, I, 'a perfectly ordinary sentence about tables')) == []


def test_a19_word_bounded(ex):
    sc, tok, I = scanner(ex)
    held = sorted(t for t in ex['exact'] if len(t.split()) >= 2 and t[-1].isalpha())[0]
    assert sc.hits(user_row(tok, I, 'the ' + held + 'ish thing')) == []
    assert sc.hits(user_row(tok, I, 'the ' + held + ' thing'))


def test_a19_v2b_list_is_diagnostic_only(ex):
    sc, tok, I = scanner(ex)
    r = user_row(tok, I, 'turn right at the corner')
    assert sc.diagnostic(r) == 'right' and sc.hits(r) == []


def test_a19_inserted_attribution(ex):
    sc, tok, I = scanner(ex)
    held = sorted(t for t in ex['exact'] if len(t.split()) >= 3)[0]
    h = sc.hits(user_row(tok, I, 'please ' + held, part='b2', cue=held))
    assert ['inserted_string', True] in h
    h = sc.hits(user_row(tok, I, held + ' and then ' + 'take a seat', part='b2', cue='take a seat'))
    assert ['inserted_string', False] in h


# ---------------------------------------------------------------- derived drops (point 4)

def drop_rows():
    rows = [dict(row(1, 5), id='fix/1/stop', part='bank'), dict(row(2, 5), id='fix/1/stop#stop_cont', kind='stop_cont',
            part='stop_cont', provenance=dict(stop_row='fix/1/stop')),
            dict(row(3, 5), id='fix/2/confirm', part='bank'),
            dict(row(4, 5), id='b3cp/fix/2/confirm/addition', part='partner', link='fix/2/confirm'),
            dict(row(5, 5), id='b3cp/fix/2/confirm/correction', part='partner', link='fix/2/confirm'),
            dict(row(6, 5), id='fix/3/correction', part='bank'),
            dict(row(7, 5), id='b3rp/fix/3/correction/continue', part='resume', link='fix/3/correction'),
            dict(row(8, 5), id='w1', item='w1', kind='checkin', part='checkin', pair='w1/0'),
            dict(row(9, 5), id='w1', item='w1', kind='twin', part='twin', pair='w1/0'),
            dict(row(10, 5), id='w1', item='w1', kind='rule_A', part='rule_A'),
            dict(row(11, 5), id='w1#b2', item='w1', kind='b2', part='b2', draw=0),
            dict(row(11, 5), id='w1#b2', item='w1', kind='b2', part='b2', draw=1),
            dict(row(12, 5), id='w2#b2', item='w2', kind='b2', part='b2', draw=0),
            dict(row(13, 5), id='n1', kind='streaming')]
    return rows


def test_closure_bank_parent_takes_children():
    d = bb.closure(drop_rows(), {('streaming', 'fix/1/stop')})
    assert set(d) == {('streaming', 'fix/1/stop'), ('stop_cont', 'fix/1/stop#stop_cont')}


def test_closure_whole_pairs_both_ways():
    d = bb.closure(drop_rows(), {('streaming', 'b3cp/fix/2/confirm/addition')})
    assert set(d) == {('streaming', 'b3cp/fix/2/confirm/addition'), ('streaming', 'fix/2/confirm'),
                      ('streaming', 'b3cp/fix/2/confirm/correction')}
    d = bb.closure(drop_rows(), {('streaming', 'fix/3/correction')})
    assert ('streaming', 'b3rp/fix/3/correction/continue') in d


def test_closure_direct_seeds_keep_their_reason():
    d = bb.closure(drop_rows(), {('streaming', 'fix/2/confirm'), ('streaming', 'b3cp/fix/2/confirm/addition')})
    assert d[('streaming', 'fix/2/confirm')] == d[('streaming', 'b3cp/fix/2/confirm/addition')] == 'direct'
    assert d[('streaming', 'b3cp/fix/2/confirm/correction')].startswith('contrast partner')


def test_closure_build_b2_item_takes_derived_rows():
    d = bb.closure(drop_rows(), {('twin', 'w1')})
    assert set(d) == {('twin', 'w1'), ('checkin', 'w1'), ('b2', 'w1#b2')}
    assert bb.closure(drop_rows(), {('b2', 'w2#b2')}) == {('b2', 'w2#b2'): 'direct'}
    assert bb.closure(drop_rows(), {('streaming', 'n1')}) == {('streaming', 'n1'): 'direct'}


# ---------------------------------------------------------------- bank-side real data

@pytest.fixture(scope='module')
def bank():
    if not (b3r.EXPORT.is_file() and bc.ACCEPTED.is_file()):
        pytest.skip('collision bank required')
    if bb.env_problems():
        pytest.fail(f'source scripts/build3_build_env.sh before the tests: {bb.env_problems()}')
    ctx = bc.context()
    export = [json.loads(line) for line in open(b3r.EXPORT)]
    dumps = {}
    for line in open(bc.ACCEPTED):
        d = json.loads(line)
        dumps[d['spec']['id']] = d
    return ctx, export, dumps


def sample(export, probes, sources, n):
    sel = [x for x in export if x['provenance']['probe'] in probes and x['provenance']['source'] in sources]
    return sorted(sel, key=lambda x: bc.key('test', x['id']))[:n]


def test_identity_replay(bank):
    ctx, export, dumps = bank
    for x in sample(export, ('backchannel', 'continue', 'confirm', 'stop'), ('teacher', 'synthetic'), 20):
        d = dumps[x['id']]
        d2 = bc.substitute(d, d['spec']['events'][0]['text'], ctx)
        assert d2['ids'] == d['ids'] and d2['clock_at'] == d['clock_at'] and d2['decisions'] == d['decisions']


def test_substitution_keeps_model_tokens(bank):
    ctx, export, dumps = bank
    sel = sample(export, ('backchannel', 'continue', 'confirm', 'stop'), ('teacher', 'synthetic'), 24)
    out, new, rep = bc.substitute_bank(sel, dumps, ctx)
    assert len(out) == len(sel) and new
    for x, y in zip(sel, out):
        if x['id'] not in new:
            assert y is x
            continue
        d, d2 = dumps[x['id']], new[x['id']]
        model = [(t, c) for t, r, c in zip(d['ids'], d['roles'], d['clock_at']) if r == 'model']
        model2 = [(t, c) for t, r, c in zip(d2['ids'], d2['roles'], d2['clock_at']) if r == 'model']
        if y['provenance'].get('form') and model != model2:     # resleep tail: only trailing [sleep]s differ
            I = ctx['I']
            def trim(m):
                while m and m[-1][0] == I.sleep:
                    m = m[:-1]
                return m
            assert trim(model) == trim(model2)
        assert y['provenance']['bank_text'] == d['spec']['events'][0]['text']
        assert not b3r.violations(d2['spec']['events'][0]['text'], y['provenance']['surface'], ctx['ex'])
        assert y['provenance']['surface'] == b3r.joined(y['provenance']['prefix'], y['provenance']['surface']) \
            if y['provenance']['prefix'] else True
        import analysis.exp02.collision_rows as rows
        assert rows.audit(d2, ctx['tok']) is None


def cut_of(d, tok):
    """The synthetic cut function (collision_rows.synthetic), restated: content positions after the delivery
    end, at most 20 steps later, at a mid-clause word edge; the spec seed picks one. Returns (i, j) or None."""
    from analysis.exp02.collision_metrics import boundary, payload_indices, replies
    first, = replies(d, tok.decode)
    delivery = next(payload_indices(d))
    content = first['content']
    choices = []
    for j, i in enumerate(content):
        if i <= delivery or not j or d['clock_at'][i] - d['clock_at'][delivery] > 20:
            continue
        left = tok.decode([d['ids'][k] for k in content[:j]])
        right = tok.decode([d['ids'][k] for k in content[j:]])
        if right[:1].isspace() and len(right.split()) >= 3 and boundary(left) == 'mid-clause' and left[-1:].isalnum():
            choices.append((i, j))
    return (choices[d['spec']['seed'] % len(choices)], content) if choices else None


def test_synthetic_cut_tracks_delivery(bank):
    """Design test 9 : in a substituted synthetic row the cut follows the new interjection's
    delivery: it is the cut function applied to the new dump, the target is the unchanged reply content from
    that cut, the history before the reply is the new dump's, and nothing else in the target changes."""
    ctx, export, dumps = bank
    tok, I = ctx['tok'], ctx['I']
    sel = sample(export, ('backchannel', 'continue', 'confirm'), ('synthetic',), 40)
    out, new, rep = bc.substitute_bank(sel, dumps, ctx)
    moved = checked = 0
    for x, y in zip(sel, out):
        if x['id'] not in new:
            continue
        d, d2 = dumps[x['id']], new[x['id']]
        (i_old, j_old), content = cut_of(d, tok)
        (i_new, j_new), content2 = cut_of(d2, tok)
        reply = [d['ids'][k] for k in content]
        # the old row obeys the same function on the old delivery
        assert x['label_ids'][x['branch']['target']:] == [I.r] + reply[j_old:] + [I.end]
        # model tokens of the reply unchanged; the new cut is the function of the new delivery
        assert [d2['ids'][k] for k in content2] == reply
        t = y['branch']['target']
        assert y['label_ids'][t:] == [I.r] + reply[j_new:] + [I.end]
        assert set(y['label_ids'][:t]) == {-100}
        assert i_new == content2[j_new] and y['input_ids'][:i_new] == d2['ids'][:i_new]
        moved += j_new != j_old
        checked += 1
    assert checked
    print(f'synthetic rows checked {checked}, cut moved {moved}')


def test_on_policy_rows_untouched(bank):
    ctx, export, dumps = bank
    sel = sample(export, ('backchannel', 'continue', 'confirm'), ('on_policy',), 5)
    out, new, _ = bc.substitute_bank(sel, dumps, ctx)
    assert out == sel and not new


def test_stop_continuation(bank):
    from smodel import joint_head_restricted as rq
    ctx, export, dumps = bank
    tok, markers, _, positions, _ = rq.position_inputs(bb.TIMING, checkin_tail=12)
    for x in sample(export, ('stop',), ('teacher',), 4):
        d = dumps[x['id']]
        r, info = bc.stop_continuation(d, markers, positions, x['id'] + '#stop_cont')
        assert set(r['labels']) == {-100} and r['s_only']
        assert all(p[2] == H1['SURVIVE'] for p in r['positions'])
        start, stop = r['silence']
        assert 8 * 50 <= stop - start <= 30 * 50
        cut = len(d['ids']) - 1
        assert r['input_ids'][:cut] == d['ids'][:cut]
        assert markers.r not in r['input_ids'][cut:]


def test_resume_prompts_and_rows(bank):
    ctx, export, dumps = bank
    content = sample(export, ('correction', 'addition', 'new_question'), ('teacher',), 30)
    prompts, rep = bc.resume_prompts(content, dumps, ctx)
    assert prompts
    tok = ctx['tok']
    for p in prompts:
        d = dumps[p['content_id']]
        first = bc.replies(d, tok.decode)[0]
        n = first['i']
        want = [(t, c) for t, r, c in zip(d['ids'][n:p['cut']], d['roles'][n:p['cut']], d['clock_at'][n:p['cut']])
                if r == 'model']
        assert p['history'][:n] == d['ids'][:n]
        assert p['spec']['probe'] in bc.KEEP and p['spec']['recovery']
        assert 'old' not in p['spec'] and 'corrected_gold' not in p['spec']
        assert tok.decode(p['prompt_token_ids']).endswith(p['prefix_text'])
        assert want
    gens = [dict(id=p['id'], token_ids=tok.encode(' and that gives the final answer.', add_special_tokens=False)
                 + [151645], finish_reason='stop', im_end=151645) for p in prompts]
    out, rep = bc.resume_rows(prompts, gens, ctx)
    import analysis.exp02.collision_rows as rows
    for x in out:
        rows.validate(x)
        assert x['provenance']['source'] == 'on_policy_resume'


def test_assign_keep_cells(bank):
    ctx, export, dumps = bank
    specs = [dumps[x['id']]['spec'] for x in export if x['provenance']['probe'] in bc.CONTENT]
    keep = bc.assign_keep(specs)
    from collections import Counter
    cells = Counter((s['probe'], keep[s['id']]) for s in specs)
    assert len(cells) == 9 and max(cells.values()) - min(cells.values()) <= 2


# ---------------------------------------------------------------- repairs (real data)

@pytest.fixture(scope='module')
def n1d():
    from analysis.exp02 import build3_repairs as br
    if not (bb.TIMING/'b38/N1d/mix.jsonl.gz').is_file():
        pytest.skip('N1d required')
    from smodel import joint_head_restricted as rq
    tok, markers, labels, positions, _ = rq.position_inputs(bb.TIMING, checkin_tail=12)
    batches = br.load_n1d(bb.TIMING)
    return br, tok, markers, labels, positions, batches


def test_repairs_resolve_every_conflict(n1d):
    br, tok, markers, labels, positions, batches = n1d
    original = {(r['kind'], r['id']): r for b in batches for r in b}
    work = [[dict(r) for r in b] for b in batches]
    diffs, rep = br.repair(bb.TIMING, work, tok, markers, positions, labels)
    assert sum(len(b) for b in work) == sum(len(b) for b in batches)
    acts = rep['actions']
    assert acts['null_v2_splice'] == rep['null_v2_streaming_ce']
    n_masks = sum(v for k, v in acts.items() if k.startswith('mask/'))
    resolved = sum(v for k, v in acts.items() if k.startswith('resolved_by_splice/'))
    assert n_masks + acts.get('clamp', 0) + resolved == 644
    after = {(r['kind'], r['id']): r for b in work for r in b}
    for d in diffs:
        r = after[d['kind'], d['id']]
        for a in d['actions']:
            if a['action'] == 'clamp':
                assert {p[0]: p[2] for p in r['positions']}[a['new_index']] == H1['WINDOW']
            if a['action'] == 'mask':
                assert {p[0]: p[2] for p in r['positions']}[a['index']] == H1['MASKED']
    untouched = {k for k in original if k not in {(d['kind'], d['id']) for d in diffs}}
    assert all(after[k] == original[k] for k in sorted(untouched)[:2000])


def test_repack_identity_on_untouched_rows(n1d):
    br, tok, markers, labels, positions, batches = n1d
    traces = br.join(bb.TIMING, batches[:40])
    n = 0
    for (b, i), tr in traces.items():
        r = batches[b][i]
        if r['kind'] == 'streaming':
            packed, _ = br.repack(r, tr, markers, positions)
            assert packed == r
            n += 1
    assert n


# ---------------------------------------------------------------- launcher

def launcher_env(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), TMPDIR=str(tmp_path))
    env.pop('CUDA_VISIBLE_DEVICES', None)
    return env


@pytest.fixture
def prompt_dir(bank, tmp_path):
    ctx, export, dumps = bank
    content = sample(export, ('correction', 'addition', 'new_question'), ('teacher',), 8)
    prompts, rep = bc.resume_prompts(content, dumps, ctx)
    d = tmp_path/'resume'
    d.mkdir()
    bb.write_rows(d/'prompts.jsonl', prompts)
    bb.write_json(d/'prompts.json', dict(rep, prompts=len(prompts), cells={}, prompts_sha256=b3r.sha(d/'prompts.jsonl')))
    return d


def test_launcher_dry_run_creates_nothing(prompt_dir, tmp_path):
    before = sorted(p.name for p in prompt_dir.iterdir())
    r = subprocess.run(['bash', 'scripts/build3_resume.sh', '--dry-run', str(prompt_dir), '3'], cwd=REPO,
                       capture_output=True, text=True, env=launcher_env(tmp_path))
    assert r.returncode == 0, r.stderr
    assert 'gpujob3.sh b3resume 3 timeout --kill-after=60s 1800' in r.stdout
    assert f'build3_regen guard 3 {prompt_dir}/gen' in r.stdout and 'resume-rows' in r.stdout and 'DONE' in r.stdout
    assert r.stdout.index('DONE') < r.stdout.index('resume-rows')
    assert sorted(p.name for p in prompt_dir.iterdir()) == before


def test_launcher_rejects_bad_args(tmp_path):
    for args in (['rel/dir', '1'], ['/abs/dir/', '1'], ['/abs/dir', 'x'], ['/abs/dir']):
        r = subprocess.run(['bash', 'scripts/build3_resume.sh', '--dry-run', *args], cwd=REPO, capture_output=True,
                           text=True, env=launcher_env(tmp_path))
        assert r.returncode == 2


def test_launcher_stub_and_stub_refused(prompt_dir, tmp_path):
    r = subprocess.run(['bash', 'scripts/build3_resume.sh', '--stub', str(prompt_dir), '0'], cwd=REPO,
                       capture_output=True, text=True, env=launcher_env(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    for name in ('gen/generations.jsonl', 'gen/generation.json', 'rows.jsonl', 'rows.json', 'DONE'):
        assert (prompt_dir/name).is_file()
    assert not list(prompt_dir.rglob('*.tmp'))
    assert json.loads((prompt_dir/'rows.json').read_text())['stub'] is True
    with pytest.raises(bb.StopBuild):
        bb.resume_rows_stage(prompt_dir)
    again = subprocess.run(['bash', 'scripts/build3_resume.sh', '--dry-run', str(prompt_dir), '0'], cwd=REPO,
                           capture_output=True, text=True, env=launcher_env(tmp_path))
    assert again.returncode != 0          # preflight refuses a directory with generations
    with pytest.raises(bb.StopBuild, match='never overwrites'):
        bb.resume_prompts(prompt_dir)
    info = bb.resume_ready(prompt_dir)
    assert info['stub'] is True


def test_resume_ready_checks(prompt_dir):
    with pytest.raises(bb.StopBuild, match='missing'):
        bb.resume_ready(prompt_dir)
    bb.resume_generate(prompt_dir, stub=True)
    with pytest.raises(bb.StopBuild, match='DONE'):
        bb.resume_ready(prompt_dir)
    (prompt_dir/'DONE').write_text('x')
    assert bb.resume_ready(prompt_dir)['n'] > 0
    with pytest.raises(bb.StopBuild, match='DONE'):
        (prompt_dir/'DONE').rename(prompt_dir/'DONE.off')
        bb.resume_rows_stage(prompt_dir, allow_stub=True)
    (prompt_dir/'DONE.off').rename(prompt_dir/'DONE')
    with (prompt_dir/'prompts.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(bb.StopBuild, match='prompts_sha256'):
        bb.resume_ready(prompt_dir)
    with pytest.raises(ValueError):
        bb.resume_generate(prompt_dir, stub=True)


def test_cpu_stages_refuse_cuda(tmp_path):
    env = dict(launcher_env(tmp_path), **bb.BANK_ENV, CUDA_VISIBLE_DEVICES='0', PYTHONPATH=str(REPO))
    r = subprocess.run([sys.executable, '-m', 'analysis.exp02.build3_build', 'check', str(tmp_path)], cwd=REPO,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 2 and 'CUDA_VISIBLE_DEVICES=' in r.stderr
    r = subprocess.run([sys.executable, '-m', 'analysis.exp02.build3_build', 'resume-generate', str(tmp_path)],
                       cwd=REPO, capture_output=True, text=True, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    assert r.returncode == 2 and 'build3_resume.sh' in r.stderr
    r = subprocess.run([sys.executable, '-m', 'analysis.exp02.build3_build', 'build', str(tmp_path/'b')],
                       cwd=REPO, capture_output=True, text=True, env=dict(env, CUDA_VISIBLE_DEVICES=''))
    assert r.returncode == 2 and '--stage' in r.stderr


# ---------------------------------------------------------------- dev build (opt-in: B3_DEV_BUILD=<dir>)

def test_dev_build_check():
    out = os.environ.get('B3_DEV_BUILD')
    if not out:
        pytest.skip('set B3_DEV_BUILD to check a finished build')
    rep = json.loads((Path(out)/'report.json').read_text())
    assert bb.check(out)['data_sha256'] == rep['data_sha256']
    assert rep['repairs']['null_v2_branch_ce_stop_for_review'] == []
    assert rep['a19']['share'] <= bb.A19_SHARE or rep['a19']['decision'].startswith('report only')
    assert rep['repairs']['i2']['streaming_late'] == 6
