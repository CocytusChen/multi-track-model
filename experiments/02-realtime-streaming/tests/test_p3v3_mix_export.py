"""CPU fixtures for the P3v3 export replacements and launch gates."""

from rtstream import paths as rtpaths

import json
import os
from pathlib import Path

import pytest

from analysis.exp02 import mix_export as mix, p3v3_mix_export as v3, p3v3_mix_gate as gate, strip_think_box
from analysis.exp02.mix_export_eval import EvalIndex
from rtstream.stub_check import load_tokenizer


@pytest.fixture(scope='module')
def tok():
    storage = Path(rtpaths.root())
    if not (storage / 'runs/rt_base_markers/tokenizer.json').is_file():
        pytest.skip('local marker tokenizer unavailable')
    return load_tokenizer(storage)


@pytest.fixture
def base(tmp_path, tok):
    folder = tmp_path / 'base'
    folder.mkdir()
    source = tmp_path / 'fr_gsm8k_clean_x/episodes.jsonl'
    text = 'There are two apples in a bag and seventeen additional apples sitting on the table.'
    ids = tok.encode('prompt', add_special_tokens=False) + [tok.convert_tokens_to_ids('<|rt_t|>')]
    examples, receipts = [], {}
    for sid in ('clean', 'noise', 'early'):
        tokens = ids + tok.encode('ordinary thinking', add_special_tokens=False)
        origin = mix.provenance('new_p2v2', 'fr_gsm8k', source, dict(id=sid, task='gsm8k'))
        ex = dict(id=sid, task='gsm8k', input_ids=tokens, model=[0] + [1] * (len(tokens) - 1),
                  prompt_len=1, provenance=origin)
        r = mix.receipt('streaming', ex, source, text if sid == 'clean' else f'Question for {sid}', [f'src/{sid}'])
        r['think'] = [[2, len(tokens)]]
        examples.append(ex)
        receipts['streaming', sid] = r
    for kind, filename in mix.KINDS.items():
        mix.write_rows(folder / filename, examples if kind == 'streaming' else [])
    tokenizer_path = Path(tok.name_or_path)
    manifest = dict(env={}, inputs={str(source): {}}, tokenizer=dict(path=str(tokenizer_path),
                    sha256=mix.sha256(tokenizer_path / 'tokenizer.json')))
    return folder, examples, receipts, manifest


def test_size_and_early_only_diff(tmp_path, base):
    folder, examples, receipts, manifest = base
    clean, noise, early = examples
    shared = dict(noise, asr_noise={'level': 'light'})
    versions = {arm: dict(early, input_ids=early['input_ids'][:-1] + [change])
                for arm, change in (('S', 24), ('D', 25))}
    common = {noise['id']: (shared, receipts['streaming', noise['id']])}
    patches = v3.arm_patches({ex['id'] for ex in examples}, common,
                            {arm: {early['id']: (ex, receipts['streaming', early['id']])}
                             for arm, ex in versions.items()})
    for arm in versions:
        out = tmp_path / f'arm_{arm}'
        result = v3.write_arm(out, folder, patches[arm], receipts, {}, {}, manifest, tmp_path)
        assert result['totals']['examples'] == 3
        assert list(mix.rows(out / 'train.jsonl')) == [clean, shared, versions[arm]]
    assert v3.audit_diff(tmp_path, {'early'}) == dict(count=1, ids=['early'], shared_changed=1, s_only=[], d_only=[])
    with pytest.raises(ValueError, match='Unexpected S/D difference'):
        v3.audit_diff(tmp_path, {'noise'})


def test_planted_contamination_and_box_fire(tmp_path, base, tok):
    folder, examples, receipts, manifest = base
    clean = examples[0]
    tokens = clean['input_ids'][:2] + tok.encode(r' $\boxed{17}$', add_special_tokens=False)
    ex = dict(clean, input_ids=tokens, model=[0] + [1] * (len(tokens) - 1))
    key = ('streaming', 'clean')
    r = dict(receipts[key], model=[[1, len(tokens)]], think=[[2, len(tokens)]])
    out = tmp_path / 'arm_S'
    written = v3.write_arm(out, folder, {'clean': (ex, r)}, receipts, {}, {}, manifest, tmp_path)
    text = r['question']
    index = EvalIndex([('fixture', 'eval', text, {'src/clean'})])
    report = gate.audit(out, receipts, written, tok, index, 12288)
    assert not report['ok']
    assert report['failures'] == {'contamination': 1, 'thinking_box': 1}
    assert report['contamination']['fixture'] == dict(eval_items=1, hits=1, source_id=1, exact=1, ngram13=1,
                                                     accepted_residual=0, accepted_response_pair=0, unapproved=1)
    (cleaned, clean_receipt), _, n = strip_think_box.reclean_pair((ex, r), None, tok)
    assert n == 1
    assert gate.box_gate(cleaned['input_ids'], clean_receipt, len(cleaned['input_ids']), tok, set()) == 0


def test_clarification_cap_is_seeded_and_favors_real_asr():
    plan = {f'real-{i}': {'source': 'real_asr'} for i in range(125)}
    plan.update({f'sim-{i}': {'source': 'simulated'} for i in range(350)})
    picked = v3.cap_clarifications(plan, plan, 300, 20261201)
    assert len(picked) == 300
    assert sum(sid.startswith('real-') for sid in picked) == 125
    assert picked == v3.cap_clarifications(reversed(plan), plan, 300, 20261201)
    assert picked != v3.cap_clarifications(plan, plan, 300, 20261202)


def test_noise_gate_identifies_introduced_hits_on_stream_and_branch():
    origin = dict(id='sample', question='Different clean question', source_ids=['sample_source'])
    heard = 'There are two apples in a bag and seventeen additional apples sitting on the table.'
    index = EvalIndex([('fixture', 'clean', origin['question'], set()), ('fixture', 'heard', heard, set())])
    hits = gate.new_noise_hits(index, {}, origin, heard, has_branch=True)
    assert {(h['id'], h['eval_id']) for h in hits} == {('sample', 'heard'), ('sample#branch', 'heard')}


def test_manual_exclusion_overrides_a3_clean_fallback_in_both_arms(tmp_path, base, tok, monkeypatch):
    folder, examples, receipts, manifest = base
    key = ('streaming', 'clean')
    reviewed = dict(id='clean', task='gsm8k', source='new_p2v2', kind='streaming', reason='fixture_contamination')
    inherited, current = (tmp_path / name for name in ('manual_p2v2.jsonl', 'manual_p3v3.jsonl'))
    mix.write_rows(inherited, [])
    mix.write_rows(current, [reviewed])
    monkeypatch.setattr(v3, 'P2V2_EXCLUSIONS', inherited)
    monkeypatch.setattr(v3, 'P3V3_EXCLUSIONS', current)
    manifest['manual_exclusions'] = {'sha256': mix.sha256(inherited)}
    manual, _ = v3.manual_exclusions(manifest)
    assert manual == {key, ('branch', 'clean#branch')}

    # A3's noise exclusion leaves the source in place unless a manual exclusion blocks it.
    plan = {'clean': {'treatment': 'excluded'}}
    regen = {'stub': {}, 'arm_d': {}}
    submitted = {'stub': set(), 'arm_d': set()}
    noise, early, _, unresolved, _, _ = v3.choose_candidates(plan, {}, regen, submitted, {}, {}, 300, 1, tok, None)
    assert not noise and early == {'S': {}, 'D': {}} and unresolved == {'S': {}, 'D': {}}
    dropped = v3.arm_drops(manual, unresolved)
    question = receipts[key]['question']
    index = EvalIndex([('fixture', 'eval', question, {'src/clean'})])
    for arm in ('S', 'D'):
        out = tmp_path / f'arm_{arm}'
        written = v3.write_arm(out, folder, {}, receipts, {}, {}, manifest, tmp_path, dropped=dropped[arm])
        assert list(mix.rows(out / 'train.jsonl')) == examples[1:]
        assert [r['id'] for r in mix.rows(out / 'selection_ids.jsonl')] == ['noise', 'early']
        result = gate.audit(out, receipts, written, tok, index, 12288, dropped=dropped[arm].keys(), manual=manual)
        assert result['ok'] and result['excluded_contamination_ids'] == []
        assert result['receipts'] == dict(expected=2, found=2, matched=2)

    leaked = tmp_path / 'leaked'
    written = v3.write_arm(leaked, folder, {}, receipts, {}, {}, manifest, tmp_path)
    result = gate.audit(leaked, receipts, written, tok, index, 12288, manual=manual)
    assert result['failures']['manual_exclusion'] == 1
    assert result['failures']['manual_exclusion_receipts'] == 1
    assert result['excluded_contamination_ids'] == ['clean']


def test_unresolved_s_rows_are_dropped_only_from_s_and_d_rewrites_are_required(tmp_path, base, tok):
    folder, examples, receipts, manifest = base
    rewritten = dict(examples[0], input_ids=examples[0]['input_ids'][:-1] + [24])
    clean_rewrite = rewritten, receipts['streaming', 'clean']
    regen = {'stub': {}, 'arm_d': {'clean': clean_rewrite}}
    submitted = {'stub': {'early'}, 'arm_d': {'clean', 'noise'}}
    plan = {'clean': {'treatment': 'excluded'}}
    _, early, _, unresolved, _, _ = v3.choose_candidates(plan, {}, regen, submitted, {}, {}, 300, 1, tok, None)
    assert early == {'S': {}, 'D': {'clean': clean_rewrite}}
    assert unresolved == {'S': {'early': 'teacher_yield'}, 'D': {'noise': 'teacher_yield'}}
    dropped = v3.arm_drops(set(), unresolved)
    for arm, expected in (('S', examples[:2]), ('D', [rewritten, examples[2]])):
        out = tmp_path / f'arm_{arm}'
        v3.write_arm(out, folder, early[arm], receipts, {}, {}, manifest, tmp_path, dropped=dropped[arm])
        assert list(mix.rows(out / 'train.jsonl')) == expected
    assert v3.audit_diff(tmp_path, {'clean', 'early', 'noise'}, dropped=dropped) == dict(
        count=3, ids=['clean', 'early', 'noise'], shared_changed=1, s_only=['noise'], d_only=['early'])


def test_response_approvals_accept_only_the_listed_pairs(tmp_path):
    approved_id = 'resp_bound_base/source/resp_heldout/mid_reply_question-hash-0'
    other_id = 'resp_bound_base/source/resp_heldout/repeat_request-hash-0'
    path = tmp_path / 'approved.json'
    path.write_text(json.dumps({'pairs': [dict(kind='streaming', id='sample', eval_id=approved_id)]}))
    approvals = gate.load_response_approvals(path)
    text = 'There are two apples in a bag and seventeen additional apples sitting on the table.'
    source = {'sample_source'}
    index = EvalIndex([('response', approved_id, text, source), ('response', other_id, text, source),
                       ('another_set', approved_id, text, source)])
    for kind, sid in (('streaming', 'sample'), ('branch', 'sample'), ('streaming', 'another_sample')):
        hits = list(gate.contamination_hits(index, {}, sid, kind, [text], source, approvals))
        assert len(hits) == 3
        assert all({'source_ids', 'exact', 'residual_13grams'} <= h.keys() for h in hits)
        accepted = {(h['eval_set'], h['eval_id']) for h in hits if h['accepted']}
        assert accepted == ({('response', approved_id)} if (kind, sid) == ('streaming', 'sample') else set())
    assert len(gate.load_response_approvals()) == 253
