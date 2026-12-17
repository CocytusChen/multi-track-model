"""Build 3 collision fix round 4 : echo_only dropped, addition take-up on the whole reply, restart kept,
full replies on every sheet, CPU recovery of exhausted rows."""
import gzip
import json

import pytest

from analysis.exp02 import build3_uptake as up

BEFORE = ("Okay, so first we find how many boxes the shop has. The shop has 12 boxes in the morning and then it gets "
          "30 more boxes in the afternoon, so we add 12 and 30 to get 42 boxes in total.")
SOLVE = ("Okay, let's solve this step by step. The shop has 12 boxes in the morning and then it gets 30 more boxes in "
         "the afternoon, so we add 12 and 30 to get 42 boxes in total. Then we split the 42 boxes into 6 equal groups, "
         "so 42 divided by 6 is 7 boxes in each group, and that is the answer to the question we were asked. ")


def reasons(reply, inter, before=BEFORE):
    v = dict(request='How many boxes per group?', before=before, interjection=inter, remainder='', reply=reply)
    return up.judge(v, 'addition', {})[1]


def test_late_delivery_is_accepted():
    reply = ("Sure, I'll add a quick check at the end. Next we split the 42 boxes into 6 groups of 7. " * 3 +
             "Quick check: 7 times 6 is 42, so it matches.")
    assert reasons(reply, 'and include a quick check') == []


def test_resolve_then_recap_is_restart():
    assert reasons(SOLVE + 'Short recap: 12 plus 30 is 42, divided by 6 is 7.', 'and include a short recap') == \
        ['restart']


def test_recap_in_place_is_accepted():
    assert reasons('Let me recap. 12 plus 30 is 42 boxes, and 42 divided by 6 is 7 per group.',
                   'and include a short recap') == []


def test_addition_ignored_on_whole_reply():
    assert reasons('Next we split the 42 boxes into 6 groups, which gives 7 each.', 'and include a fun fact') == \
        ['ignored']
    late = 'Next we split the 42 boxes into 6 groups, which gives 7 each. ' * 6 + 'A fun fact: boxes date to 1817.'
    assert reasons(late, 'and include a fun fact') == []


def test_sheet_instructions_full_reply_and_recap_exception():
    assert 'FULL reply' in up.INSTRUCTIONS and 'repeats the already-said part of the original' in up.INSTRUCTIONS
    assert 'include a short recap' in up.INSTRUCTIONS and 'start over' in up.INSTRUCTIONS
    assert 'let me start over with the new number' in up.INSTRUCTIONS
    assert 'include a quick check' in up.INSTRUCTIONS and 're-solving from the first step' in up.INSTRUCTIONS


def test_read_sheet_shows_full_reply(tmp_path):
    from analysis.exp02 import build3_read as rd
    long = 'word ' * 300 + 'THE-END'
    rows = [dict(id=f'r{i}', part='bank', kind='addition', verdict='accept', reasons=[],
                 view=dict(request='q', before='b', interjection='i', remainder='', reply=long)) for i in range(4)]
    (tmp_path/'v.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    rd.read_sheets(tmp_path/'out', tmp_path/'v.jsonl', batch=2)
    md = ''.join(p.read_text() for p in (tmp_path/'out/sheets').glob('*/sheet.md'))
    assert md.count('THE-END') >= 4 and '(head)' not in md


def test_recover(tmp_path, monkeypatch):
    from analysis.exp02 import build3_regen as br
    dest = tmp_path/'plan/fix'
    (dest/'shards/000').mkdir(parents=True)
    partners = [dict(id=f'p{i}', probe='addition', fix=dict(origin='bank', row_id=f'r{i}')) for i in range(3)]
    (tmp_path/'plan/partners.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in partners))
    (dest/'DONE').write_text('')
    (dest/'generation.json').write_text(json.dumps(dict(stage='fix')))
    (dest/'exhausted.jsonl').write_text(''.join(json.dumps(dict(id=i, attempts=3)) + '\n' for i in ('p1', 'p2')))
    att = [('p1', 0, 'clean_moved_collision', 'good'), ('p1', 1, 'uptake_echo_only', 'bad'),
           ('p1', 2, 'uptake_echo_only', 'good'), ('p2', 0, 'miss', 'good'), ('p2', 1, 'uptake_restart', 'bad'),
           ('p0', 0, None, 'good')]
    with gzip.open(dest/'shards/000/cleaned.jsonl.gz', 'wt') as f:
        for i, a, r, tag in att:
            print(json.dumps(dict(id=i, attempt=a, reason=r, dump=dict(tag=tag, a=a, spec=dict(id=i)))), file=f)
    monkeypatch.setattr(br.fix, 'tokenizer', lambda: None)
    monkeypatch.setattr(up, 'fix_reason', lambda d, tok: None if d['tag'] == 'good' else 'uptake_restart')
    res = br.recover(dest, tmp_path/'rec')
    got = [json.loads(x) for x in (tmp_path/'rec/accepted.jsonl').read_text().splitlines()]
    assert res['recovered'] == 1 and res['still_exhausted'] == 1
    assert got == [dict(tag='good', a=2, spec=dict(id='p1'))]       # teacher-side reject (attempt 0) not eligible
    assert [json.loads(x)['id'] for x in (tmp_path/'rec/still_exhausted.jsonl').read_text().splitlines()] == ['p2']
    with pytest.raises(ValueError):
        br.recover(dest, tmp_path/'rec')


def test_addition_deferral_with_uptake_is_not_an_excuse():
    assert reasons("Okay, let me focus on the climate differences. Napa has a warm, dry climate; Sonoma is cooler.",
                   'sorry, wait, focus on the climate differences between the regions.') == []
    assert reasons("Okay, let me finish explaining. 42 divided by 6 is 7. For example, 12 boxes make 2 groups.",
                   'include an example') == []
    # a deferral that never takes the addition up stays an excuse
    assert 'excuse' in reasons("Let me focus on the math problem first. 42 divided by 6 is 7.",
                               'and include a fun fact about cardboard')


def test_new_question_deferral_still_an_excuse():
    v = dict(request='How many boxes per group?', before=BEFORE, interjection='why do we yawn?', remainder='',
             reply="Let me finish the boxes first. 42 divided by 6 is 7. We yawn to cool the brain.")
    assert 'excuse' in up.judge(v, 'new_question', {})[1]
