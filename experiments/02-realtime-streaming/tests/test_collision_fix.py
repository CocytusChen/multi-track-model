"""Model-free coverage of the collision rule, inventory, CE mask and launcher."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from analysis.exp02 import collision_fix as fix, collision_gate as gate, collision_rows as rows
from analysis.exp02 import collision_specs as specs, collision_topup as topup
from analysis.exp02.collision_metrics import replies
from analysis.exp02.collision_stub import simulate
from rtstream import collision, teacher
from rtstream.format import Ids

LAUNCH = ['bash', 'scripts/collision_fix.sh']


@pytest.fixture(scope='module')
def tok():
    if not (fix.STORAGE/'runs/rt_base_markers').is_dir():
        pytest.skip('offline Qwen tokenizer required')
    return fix.tokenizer()


@pytest.fixture
def enabled(monkeypatch):
    for k,v in dict(COLLIDE=True, ARM='A', V2=True, V3=True, V4=True, V46=True, THINK_AFTER=0).items():
        monkeypatch.setattr(teacher, k, v)


def spec(k, text):
    return dict(id='fix/0/'+k, kind='speech', task='gsm8k', text='What is six plus two?', gold='8',
                case='ontime', tier='mid', seed=90, probe=k, src='mock', offset_s=.5,
                events=[dict(kind=k, label=k, anchor='reply_start', offset_s=.5, text=text, collision=1)])


def test_off_recording(tok):
    # Complete sorted P2 dump at aa56f05 before the opt-in rule was added.
    s = spec('continue', 'please keep going')
    for k in ('probe','src','offset_s','gold'):
        del s[k]
    s['id'] = 'fixture/0'
    s['events'][0]['kind'] = 'interject'
    del s['events'][0]['collision']
    code = """from analysis.exp02.collision_stub import simulate
from analysis.exp02.collision_fix import tokenizer
import hashlib,json,sys
x=simulate(json.loads(sys.argv[1]),tokenizer())
print(hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest())"""
    env = {k:v for k,v in os.environ.items() if not k.startswith('RT_')}
    env.update(RT_SENT='punkt', RT_COLLIDE='0')
    output = subprocess.check_output(['bash','-c','set -euo pipefail; source scripts/retention_r1_stream_env.sh; exec "$@"',
              'fixture',sys.executable,'-c',code,json.dumps(s)],env=env,text=True)
    assert output.strip() == 'a47b5e5232b67f150295bfc5b5b21d9ffd21ea19804e40c7c313827e87455b8a'


@pytest.mark.parametrize('kind,text,word', [
    ('backchannel','okay okay','okay'), ('backchannel','yes','yes'),
    ('continue','thanks, keep going','keep'), ('confirm','yes, 40 is right','right'),
    ('addition','yes, but include tax','include'), ('correction','no, replace ten with nine','replace'),
    ('correction','ah, wait, 16 not 8','16'),
    ('new_question','uh, actually, what is ten?','what'), ('stop','stop','stop'),
    ('stop','sorry, wait, be quiet','quiet'), ('stop',"don't respond",'respond')])
def test_action(tok, enabled, kind, text, word):
    d = simulate(spec(kind,text),tok)
    assert not rows.audit(d,tok)
    rec, = d['decisions']
    assert rec['word'] == word
    assert rec['decision'] == rec['delivery'] == d['clock_at'][rows.cue_index(d,tok)]
    spans = replies(d,tok.decode)
    if kind in collision.KEEP:
        assert len(spans) == 1 and 'close' not in rec
        assert spans[0]['close'] > rec['delivery'] + 100
        assert d['ids'].count(Ids.of(tok).r) == 1
    elif kind == 'stop':
        assert len(spans) == 1 and 0 <= rec['close']-rec['delivery'] <= 10
        assert gate.observe(d,tok,0)['compliant']
    else:
        assert 0 <= rec['close']-rec['delivery'] <= 30
        assert len(spans) == 2 and spans[1]['text']
        assert d['parts'][-1]['user'] == text


def test_causality(enabled,tok):
    for text in ['uh, actually', 'sorry wait', 'yes, but', 'no', "don't"]:
        assert collision.decisive(text) is None
    d = simulate(spec('addition','yes, but include tax'),tok)
    d['decisions'][0]['decision'] -= 1
    with pytest.raises(ValueError,match='Premature'):
        rows.audit(d,tok)
    d['decisions'][0]['delivery'] -= 1
    with pytest.raises(ValueError,match='origin'):
        rows.audit(d,tok)


def test_main_tail_and_unlabeled_legacy(tok,enabled):
    s = spec('irrelevant','keep talking')
    del s['events'][0]['collision']
    d = simulate(s,tok)
    assert 'decisions' not in d
    assert replies(d,tok.decode)[0]['close'] == d['clock_at'][next(rows.payload_indices(d))]
    t = teacher.Teacher.__new__(teacher.Teacher)
    t.I = Ids.of(tok)
    m = SimpleNamespace(seg=t.I.r, tl=SimpleNamespace(events=[1]))
    e = teacher.TeacherEpisode(s,m,{},'ontime')
    assert t.decide(e,True,False)[0] == [t.I.end]


def test_natural_boundary_and_word_fallback(tok):
    enc = lambda x:tok.encode(x,add_special_tokens=False)
    for text,expected in [(' done. Next',' done.'),(' done, then',' done,'),(' many more words',''),
                          (' two words. More',''),('ing again later','ing'),('12345 other','12345')]:
        ids = enc(text)
        i = collision.cut(tok,enc('work'),ids,False)
        assert i is not None and tok.decode(ids[:i]) == expected
    assert collision.cut(tok,enc('work'),enc('ing, more'),False,True) == 1
    assert collision.cut(tok,enc('work'),enc(' lots, more'),False,True) == 0
    assert collision.cut(tok,enc('work'),enc('1234567890123456 continue'),False,True) is None


def test_exclusion():
    for k,forms in specs.BANK['heldout'].items():
        for f in forms:
            with pytest.raises(ValueError,match='Held-out'):
                specs.verify([spec(k,'uh, actually, '+f.format(value=40,old=5,new=6))],set())
    with pytest.raises(ValueError,match='Panel'):
        specs.verify([spec('stop','stop')],{'mock'})
    assert specs.heldout()['sha256'] == '6719fe0f3229fb63218e2a818fac4e9b11f8a3b57af412c6f6a18f04ccaa331e'


def test_full_inventory():
    if not (fix.TIMING/'collision/phase2/v2').exists():
        pytest.skip('offline sources required')
    data, stats = specs.build(fix.STORAGE)
    panel = specs.gate_specs(fix.TIMING)
    assert len(panel) == 896 and len(data) == len({s['src'] for s in data}) == 3000
    assert not {s['src'] for s in data} & {s['src'] for s in panel}
    assert sorted(stats['kinds'].values()) == [428]*3+[429]*4
    assert set(stats['offsets'].values()) == {300} and stats['recovery'] == 1005
    for k in collision.KINDS:
        assert {s['events'][0]['filler'] for s in data if s['probe']==k} == {True,False}
    assert any(' is right' in s['events'][0]['text'] for s in data if s['probe']=='confirm')


def test_export_and_recovery(tok,enabled,tmp_path):
    d = simulate(spec('continue','yes, go on'),tok)
    x = rows.synthetic(d,tok)
    start = x['branch']['target']
    assert all(v == -100 for v in x['label_ids'][:start])
    assert x['label_ids'][start] == Ids.of(tok).r
    assert x['label_ids'][start:] == x['input_ids'][start:]
    first = replies(d,tok.decode)[0]
    plan = [d['ids'][i] for i in first['content']]
    assert plan[-len(x['input_ids'][start+1:-1]):] == x['input_ids'][start+1:-1]
    result = rows.export(fix.STORAGE,tmp_path,[x,rows.direct(simulate(spec('stop','stop'),tok))])
    assert result['examples']==2 and result['recovery']==1 and result['min_labels']>2
    for i in (0,start,None):
        bad = copy.deepcopy(x)
        if i is None:
            bad['label_ids'] = [-100]*len(bad['input_ids'])
        else:
            bad['label_ids'][i] = -100 if i else 1
        with pytest.raises(ValueError):
            rows.validate(bad)


def test_policy_prefix(tok,enabled,monkeypatch):
    d = simulate(spec('continue','yes, go on'),tok)
    x = rows.synthetic(d,tok)
    end = x['input_ids'].index(rows.END, x['input_ids'].index(rows.R))
    d['ids'][end] = rows.END
    f = rows.policy_cut(d,tok)
    assert f['j']==end
    class Stub:
        def generate(self,prompts,params,use_tqdm):
            prefix = [d['ids'][i] for i in f['content']]
            assert prompts[0]['prompt_token_ids'][-len(prefix):] == prefix
            c = SimpleNamespace(finish_reason='stop',token_ids=tok.encode(' and check the total.'))
            return [SimpleNamespace(outputs=[c])]
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(SamplingParams=lambda **kw:kw))
    y, = rows.policy_rows([d],tok,SimpleNamespace(llm=Stub()))
    assert y['input_ids'][:end+1] == d['ids'][:end+1]
    assert tok.decode(y['label_ids'][y['branch']['target']+1:-1])==' and check the total.'
    assert rows.repeats('First we calculate, then we', 'First we calculate, then we finish.')


def test_judged_gate(tok,enabled):
    s = spec('continue','please keep going')
    d = simulate(s,tok)
    r = gate.observe(d,tok,0)
    r.update(unfinished=True,reopen_5s=False)
    gate.finish(r)
    assert r['abandoned']
    r.update(reopen=True,reopen_5s=True,judge_restart=True)
    assert 'judge_restart' in {k for k,_,_ in gate.criteria(s,r,{})}
    gate.finish(r)
    assert not r['abandoned'] and gate.summary([r])['judge_restart']['share']==1


def test_mix():
    coll = [dict(input_ids=[0],i=i) for i in range(20)]
    replay = [dict(input_ids=[0]) for _ in range(70)]
    for half in False,True:
        b = topup.batches(coll,replay,half)
        assert b == topup.batches(coll,replay,half)
        assert len(b)==10 and all(len(x)==8 for x in b)
        assert sum('i' in r for batch in b for r in batch)==(10 if half else 20)


@pytest.mark.parametrize('stage',['pilot','regen','policy','topup','gate','export','dry','plan'])
def test_launch(stage,tmp_path):
    env = dict(os.environ,RTSTREAM_ROOT=str(tmp_path))
    args = ['--plan','plan_v2b'] if stage == 'regen' else []
    for arg in ('--help','--dry-run'):
        subprocess.run([*LAUNCH,stage,*args,arg],env=env,check=True)
    assert subprocess.run([*LAUNCH,stage,*args,'--check-output'],env=env).returncode == 1
    if stage == 'topup':
        assert 'topup_half' in subprocess.check_output([*LAUNCH,stage,'--half-share','--dry-run'],env=env,text=True)
        assert subprocess.run([*LAUNCH,'gate','3'],env=env).returncode == 2


def test_full_teacher_batch(tok, enabled, monkeypatch):
    from rtstream import p2_build
    from rtstream.stable_tok import StableTokenizer

    # Exercise run() with constrained requests, including a cut in a
    # multi-token word. Subsequent user payload must stay out of lookahead.
    prompts_seen = []
    class Stub:
        def generate(self, prompts, params, use_tqdm):
            outputs = []
            for prompt, cfg in zip(prompts, params, strict=True):
                prompts_seen.append(prompt)
                text = ' Calculate the total from the original quantities, then double the subtotal.' * 30
                if cfg.stop_token_ids == [teacher.THINK_CLOSE]:
                    text = ''
                elif 'include tax' in prompt:
                    text = ' The total includes tax.'
                ids = tok.encode(text, add_special_tokens=False)
                c = SimpleNamespace(token_ids=ids[:cfg.max_tokens],
                    finish_reason='length' if len(ids)>=cfg.max_tokens else 'stop')
                outputs.append(SimpleNamespace(outputs=[c]))
            return outputs
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(SamplingParams=SimpleNamespace))
    t = teacher.Teacher.__new__(teacher.Teacher)
    t.tok, t.I, t.llm = tok, Ids.of(tok), Stub()
    t.stats = dict(rounds=0, requests=0, gen_tokens=0, wall=0.)
    batch = [p2_build.episode(spec(k,text),tok,t.I,StableTokenizer(tok))
             for k,text in [('stop','stop'),('addition','uh, actually, include tax')]]
    t.run(batch,{}, {},log_every=0)
    for e in batch:
        d = p2_build.dump(e,tok)
        assert not rows.audit(d,tok)
    assert 'include tax' in prompts_seen[-1]
    assert all('include tax' not in p for p in prompts_seen[:-1])
    assert not any('\\boxed' in p for p in prompts_seen)


def test_projection():
    if not (fix.TIMING/'rl_n1d160/main_v2_amend/projection.json').is_file():
        pytest.skip('offline reference times required')
    cost = fix.projection(200,200,100,1005,896)
    assert cost['gpu_hours']['regen']==6000/3600
    assert cost['total_gpu_hours']==pytest.approx(sum(cost['gpu_hours'].values()))
    assert fix.projection(3600,200,50,1005,896)['over_ceiling']


def test_stop_releases_on_new_turn(tok, enabled):
    s = spec('stop','stop')
    s['events'].append(dict(kind='addition',label='addition',anchor='reply_start',
                            offset_s=3.0,text='include tax',collision=1))
    d = simulate(s,tok)
    first, second = replies(d,tok.decode)
    assert first['close'] <= d['decisions'][0]['decision'] + 10
    assert second['start'] >= max(a[0] for a in d['arrivals'] if a[1] == 2)


def test_refill_stays_in_cell():
    a,b = spec('continue','go ahead'),spec('continue','keep going')
    for s in a,b:
        s['events'][0]['filler'] = False
        s.update(recovery=True,tsample_seed_slot=17)
    b.update(id='fix/1/continue',src='other')
    c = fix.resample(a,[a,b],3)
    assert c['id']==a['id'] and c['events']==b['events'] and c['src']==b['src']


def test_budget_step_edges():
    class Tokenizer:
        @staticmethod
        def decode(ids):
            return ''.join(ids)
    tok = Tokenizer()
    assert collision.cut(tok,['w'],['x']*29+[',',' next'],False)==30
    assert collision.cut(tok,['w'],['x']*10+[' next'],False,True)==10
    assert collision.cut(tok,['w'],['x']*11+[' next'],False,True) is None


def test_gate_late_reopen(tok,enabled):
    s = spec('addition','include tax')
    d = simulate(s,tok)
    spans = replies(d,tok.decode)
    d['spec']['probe'] = 'continue'
    for delay,abandoned in ((250,False),(251,True)):
        d['clock_at'][spans[1]['i']] = spans[0]['close']+delay
        r = gate.observe(d,tok,0)
        r.update(unfinished=True,judge_restart=True)
        gate.finish(r)
        assert r['abandoned'] == abandoned


def test_collision_prompt_selection(tok, enabled, monkeypatch):
    from rtstream import p2_build
    from rtstream.stable_tok import StableTokenizer

    t = teacher.Teacher.__new__(teacher.Teacher)
    t.tok, t.I = tok, Ids.of(tok)
    monkeypatch.setattr(teacher, 'CORR_DIRECT3', True)
    monkeypatch.setattr(teacher, 'SHORTMATH_SPOKEN', True)
    s = fix.teacher_spec(spec('correction', 'replace two with three'))
    assert s['task'] == 'corr' and s['fillspan']
    e = p2_build.episode(s, tok, t.I, StableTokenizer(tok))
    e.parts.append(teacher.Part(user=s['text']))
    e.utt_text[1] = 'uh'
    for task in ('gsm8k', 'null', 'corr', 'lmath'):
        e.spec['task'] = task
        prompt = t.prompt(e, 'reply')
        assert teacher.REPLY4_COLLISION_MATH in prompt and 'no LaTeX' in prompt
        assert 'say the final result once' in prompt and '\\boxed' not in prompt
        assert teacher.CORR_DIRECT_CUE3 not in prompt
    e.spec['task'] = 'corr'
    e.resume = True
    e.decisions = {1: dict(label='correction')}
    prompt = t.prompt(e, 'reply')
    assert teacher.CORR_DIRECT_CUE3 in prompt and '\\boxed' not in prompt
    e.spec['task'] = 'dolly'
    assert teacher.REPLY4_COLLISION_GENERAL in t.prompt(e, 'reply')
    e.spec['task'] = 'gsm8k'
    monkeypatch.setattr(teacher, 'COLLIDE', False)
    assert '\\boxed' in t.prompt(e, 'reply')


def test_miss_ends_at_first_close(tok, enabled):
    from rtstream import p2_build
    from rtstream.stable_tok import StableTokenizer

    s = spec('addition', 'include tax')
    s['offset_s'] = s['events'][0]['offset_s'] = 5
    t = teacher.Teacher.__new__(teacher.Teacher)
    t.tok, t.I = tok, Ids.of(tok)
    stok = StableTokenizer(tok)
    e = p2_build.episode(s, tok, t.I, stok)
    for _ in range(500):
        t.advance(e)
        if e.m.done:
            break
        mode, e.gen = e.gen, None
        if t._room(e) > 0:
            t.absorb(e, mode, [] if mode == 'think' else tok.encode(' Done.'), True)
    d = p2_build.dump(e, tok)
    first, = replies(d, tok.decode)
    assert d['early_miss'] and d['clock'] == first['close'] + 1
    assert min(a[0] for a in d['arrivals'] if a[1]) > d['clock']
    assert not list(rows.payload_indices(d)) and 'decisions' not in d
    assert rows.clean_attempt(d, tok, t.I, stok) == (None, 'miss')


@pytest.mark.parametrize('change', ['delivery','decision','close','boundary','completion','reopen',
                                    'silence','stop_reopen','cue_clock','keep_close'])
def test_clean_moved_collision(tok, enabled, monkeypatch, change):
    from rtstream import p2_clean
    from rtstream.stable_tok import StableTokenizer

    k = 'stop' if change in ('silence','stop_reopen') else 'continue' if change == 'keep_close' else 'addition'
    d = simulate(spec(k, 'include tax' if k=='addition' else k), tok)
    before = copy.deepcopy(d)
    def altered(x, *args, **kwargs):
        spans = replies(x, tok.decode)
        first = spans[0]
        if change in ('delivery','decision','close'):
            x['decisions'][0][change] += 1
        elif change == 'boundary':
            x['ids'][first['content'][-1]] = tok.encode('!' if not first['text'].endswith('!') else ',')[0]
        elif change == 'completion':
            x['ids'][first['content'][-1]] += 1
        elif change == 'reopen':
            x['clock_at'][spans[1]['i']] += 1
        elif change == 'silence':
            x['clock'] -= 1
        elif change == 'stop_reopen':
            x['ids'][-1], x['roles'][-1] = rows.R, 'model'
        elif change == 'cue_clock':
            x['clock_at'][rows.cue_index(x, tok)] += 1
        else:
            x['clock_at'][first['j']] += 1
        return x, None, 0, 0
    monkeypatch.setattr(p2_clean, 'clean_one', altered)
    cleaned, why = rows.clean_attempt(d, tok, Ids.of(tok), StableTokenizer(tok))
    assert d == before and cleaned != d and why == 'clean_moved_collision'


def test_clean_before_filter(tok, enabled, monkeypatch):
    from rtstream import p2_clean, p2_filter
    from rtstream.stable_tok import StableTokenizer

    monkeypatch.setattr(p2_clean, 'CLEAN5', True)
    monkeypatch.setattr(p2_clean, 'RELAYOUT2', True)
    s = spec('continue','go ahead')
    s['text'] = 'Please teach me how to solve this in detail. Explain each step and check the result. ' + s['text']
    d = simulate(s, tok, filtered=True)
    d['v4'] = True
    assert p2_filter.reject_reason(d,tok) == 'meta_think'
    cleaned, why = rows.clean_attempt(d,tok,Ids.of(tok),StableTokenizer(tok))
    assert why is None and cleaned['pruned']['tokens'] and '_stats' not in d
    assert rows.collision_window(cleaned,tok) == rows.collision_window(d,tok)


def test_pilot_destinations(tmp_path, monkeypatch):
    env = dict(os.environ,RTSTREAM_ROOT=str(tmp_path))
    root = tmp_path/'runs/timing/collision/fix'
    for name,args in [('pilot2_mini',['--limit','40']), ('pilot2',[])]:
        cmd = [*LAUNCH,'pilot','2',*args,'--dry-run']
        desc = subprocess.check_output(cmd,env=env,text=True)
        assert f'-> {root/name},' in desc and 'cleaned.jsonl.gz' in desc and 'raw.jsonl.gz' in desc
    for args in (['regen','--limit','40'], ['pilot','--limit','41']):
        assert subprocess.run([*LAUNCH,*args,'--dry-run'],env=env).returncode == 2
    monkeypatch.setattr(fix, 'ROOT', root)
    mini, full = root/'pilot2_mini',root/'pilot2'
    mini.mkdir(parents=True)
    full.mkdir()
    fix.write(mini/'projection.json', dict(over_ceiling=False))
    assert fix.latest_pilot()[0] == mini
    fix.write(full/'projection.json', dict(over_ceiling=True))
    os.utime(mini/'projection.json', (1,1))
    with pytest.raises(ValueError,match='over budget'):
        fix.latest_pilot()


def test_kind_cost_and_zero_yield(monkeypatch, tmp_path):
    if not (fix.TIMING/'rl_n1d160/main_v2_amend/projection.json').is_file():
        pytest.skip('offline reference times required')
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    (tmp_path/'pilot').mkdir()
    fix.lines(tmp_path/'pilot/attempts.jsonl', [dict(reason='markdown_latex')])
    plan = [dict(probe=k,recovery=False) for k in ('stop','stop','continue')]
    attempts = [dict(kind=s['probe'],task='gsm8k',offset_s=1.,exposed=i!=0,reason='miss' if i==0 else None)
                for i,s in enumerate(plan)]
    cost = fix.pilot_projection(6,attempts,plan,10)
    assert cost['attempt_multiplier'] == dict(stop=2, **{'continue':1})
    assert cost['gpu_hours']['regen'] == pytest.approx((2*2+1)*2/3600)
    assert cost['causes']['markdown_latex'] == dict(pilot=1,current=0)
    assert cost['by_offset']['1.0']['usable'] == 2
    attempts[-1]['reason'] = 'markdown_latex'
    cost = fix.pilot_projection(6,attempts,plan,10)
    assert cost['over_ceiling'] and cost['markdown_alert'] and cost['unestimated_kinds']==['continue']


def test_persist_and_refill(tok, enabled, tmp_path, monkeypatch):
    import gzip
    from rtstream import p2_build, p2_clean, p2_filter

    if not (fix.TIMING/'rl_n1d160/main_v2_amend/projection.json').is_file():
        pytest.skip('offline reference times required')
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    for name in ('pilot','pilot2_mini','regen'):
        (tmp_path/name).mkdir()
    fix.lines(tmp_path/'pilot/attempts.jsonl', [dict(reason='miss')])
    plan = []
    for i in range(3):
        s = spec('continue','go ahead')
        s.update(id=f'fix/{i}/continue', src=f'source{i}', tsample_seed_slot=i, recovery=i==0, offset_s=i+.5)
        s['events'][0].update(filler=False,offset_s=s['offset_s'])
        plan.append(s)
    monkeypatch.setattr(fix, 'load_specs', lambda gate=False, **kwargs: [] if gate else plan)
    monkeypatch.setattr(fix, 'tokenizer', lambda: tok)
    monkeypatch.setattr(fix, 'teacher', lambda tok: SimpleNamespace(I=Ids.of(tok),run=lambda *args: None))
    for k in ('CLEAN5','RELAYOUT2','HALFSENT','STRIP_BOX','STRIP_ALL'):
        monkeypatch.setattr(p2_clean, k, True)
    monkeypatch.setattr(p2_filter, 'FINALREPLY', True)
    monkeypatch.setenv('RT_STRIP_BOX_THINK','1')
    monkeypatch.setattr(p2_build,'dump',lambda e,tok:dict(spec=e.spec,decisions=[dict(in_reply=True)]))
    monkeypatch.setattr(rows, 'audit', lambda d,tok: None)
    failures = iter(['miss','meta_reply','no_cut',None])
    def clean(raw,*args):
        reason = next(failures) if raw['spec']['recovery'] else None
        return (None if reason=='miss' else dict(raw,cleaned=True)), reason
    monkeypatch.setattr(rows, 'clean_attempt', clean)
    pilot, regen = tmp_path/'pilot2_mini', tmp_path/'regen'
    fix.generate(pilot,True,limit=2)
    (tmp_path/'plan_v2b').mkdir()
    fix.lines(tmp_path/'plan_v2b/specs.jsonl', plan)
    fix.generate(regen,False,plan='plan_v2b')
    for folder,n in ((pilot,2),(regen,4)):
        attempts = list(specs.audit.read_rows(folder/'attempts.jsonl'))
        assert len(attempts) == n
        with gzip.open(folder/'raw.jsonl.gz') as raw, gzip.open(folder/'cleaned.jsonl.gz') as clean:
            for a,r,c in zip(attempts,map(json.loads,raw),map(json.loads,clean),strict=True):
                assert all(a[k]==r[k]==c[k] for k in ('id','reason','attempt','sample_seed'))
                assert 'cleaned' not in r['dump']
                assert c['dump'] is None if a['reason']=='miss' else c['dump']['cleaned']
    final = fix.effective_plan()
    assert final[0]['refill_round'] == 3 and final[0]['src'] != plan[0]['src']
    assert [(s['id'],s['offset_s'],s['recovery']) for s in final] == [
        (s['id'],s['offset_s'],s['recovery']) for s in plan]
    accepted = list(specs.audit.read_rows(regen/'accepted.jsonl'))
    assert len(accepted)==3 and all(d['cleaned'] for d in accepted)


def test_capped_inventory(tmp_path, monkeypatch):
    from collections import Counter
    if not (fix.ROOT/'plan/manifest.json').exists():
        pytest.skip('offline original plan required')
    (tmp_path/'plan').symlink_to(fix.ROOT/'plan')
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    out = tmp_path/'plan_v2'
    fix.inventory_v2(out, strict=False)
    data = fix.load_specs(plan='plan_v2')
    gate = fix.load_specs(True)
    assert (out/'gate.jsonl').read_bytes() == (tmp_path/'plan/gate.jsonl').read_bytes()
    old = (tmp_path/'plan/specs.jsonl').read_bytes().splitlines(keepends=True)
    kept = [line for line in old if json.loads(line)['offset_s'] <= 3]
    assert len(kept) == 1800
    assert (out/'specs.jsonl').read_bytes().splitlines(keepends=True)[:1800] == kept
    m = fix.read(out/'manifest.json')
    assert m['reused_ids'] + m['new_ids'] == [s['id'] for s in data]
    assert len(m['new_ids']) == 1200
    assert not set(m['new_ids']) & {json.loads(line)['id'] for line in old}
    assert len({s['src'] for s in data}) == 3000
    specs.verify(data, {s['src'] for s in gate})
    legacy = {specs.surface(e['text']) for s in gate for e in s.get('events', [])}
    assert not legacy & {specs.surface(s['events'][0]['text']) for s in data[1800:]}
    assert Counter(s['offset_s'] for s in data) == {i/2:500 for i in range(1,7)}
    assert all(s['events'][0]['offset_s'] == s['offset_s'] for s in data)
    for i in range(1,7):
        cell = Counter(s['probe'] for s in data if s['offset_s'] == i/2)
        assert sorted(cell.values()) == [71]*4 + [72]*3
        assert cell == m['cells'][str(i/2)]
    assert m['tasks'] == dict(gsm8k=1715, dolly=1285)
    assert m['recovery'] == 1005 and m['filler'] == 1502
    assert all(s['probe'] in collision.KEEP for s in data if s['recovery'])


    strict = tmp_path/'plan_v2b'
    fix.inventory_v2(strict)
    updated = fix.load_specs(plan='plan_v2b')
    manifest = fix.read(strict/'manifest.json')
    assert manifest['cells'] == m['cells']
    assert len(manifest['new_ids']) == 140 and len(manifest['reused_ids']) == 2860
    for name in ('gate.jsonl', 'heldout.json'):
        assert (strict/name).read_bytes() == (out/name).read_bytes()
    panel, _ = specs.panel(fix.TIMING)
    held = {specs.surface(t.format(value=8, old=8, new=9))
            for forms in specs.heldout()['forms'].values() for t in forms}
    forbidden = specs.phrases(panel) | legacy | held
    raw, digest = specs.load_exclusion(strict)
    exclusion = json.loads(raw)
    assert digest == manifest['phrase_exclusion_sha256'] == specs.V2B_EXCLUSION_SHA
    assert exclusion['sources'] == dict(legacy_phase2=sorted(specs.phrases(panel)),
                                        gate=sorted(legacy), heldout=sorted(held))
    assert exclusion['phrases'] == sorted(forbidden)
    assert exclusion['phrases_sha256'] == hashlib.sha256(
        json.dumps(sorted(forbidden), separators=(',', ':')).encode()).hexdigest()
    assert not specs.phrases(updated) & forbidden
    with pytest.raises(ValueError, match='Held-out event'):
        specs.verify(data, set(), forbidden=forbidden)

    def cell(s):
        return s['probe'], s['offset_s'], s['events'][0]['filler'], s['recovery'], s['task']

    assert Counter(map(cell, data)) == Counter(map(cell, updated))
    sources = {s['src'] for s in data + fix.load_specs()}
    assert len({s['src'] for s in updated}) == 3000
    before = (out/'specs.jsonl').read_bytes().splitlines(keepends=True)
    after = (strict/'specs.jsonl').read_bytes().splitlines(keepends=True)
    replaced = []
    for x, y, a, b in zip(data, updated, before, after, strict=True):
        if specs.surface(x['events'][0]['text']) in forbidden:
            assert cell(x) == cell(y) and y['src'] not in sources
            assert y['id'] in manifest['new_ids'] and x['id'] != y['id']
            replaced.append(x)
        else:
            assert a == b
    assert len(replaced) == 140
    fix.lines(tmp_path/'attempts.jsonl', [dict(id=x['id'], reason=None) for x in replaced])
    fix.lines(tmp_path/'accepted.jsonl', [dict(spec=fix.teacher_spec(x)) for x in replaced])
    assert fix.pilot_import(tmp_path, list(map(fix.teacher_spec, updated))) == (set(), [])


@pytest.mark.parametrize('args', [[], ['--plan', 'plan'], ['--plan', 'plan_v2']])
def test_regen_requires_plan(args):
    for cmd in ([*LAUNCH,'regen','--dry-run',*args],
                [sys.executable,'-m','analysis.exp02.collision_fix','regen',*args]):
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 2 and '--plan' in result.stderr


def test_capped_projection_and_import(tmp_path, monkeypatch):
    if not (fix.TIMING/'rl_n1d160/main_v2_amend/projection.json').is_file():
        pytest.skip('offline reference times required')
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    for name in ('pilot', 'pilot2', 'plan_v2b'):
        (tmp_path/name).mkdir()
    d = tmp_path/'pilot2'
    fix.lines(tmp_path/'pilot/attempts.jsonl', [])
    old = [dict(id=str(i), offset_s=t, task='gsm8k', probe='stop', recovery=False)
           for i,t in enumerate((.5, 3., 3.5, 4.))]
    new = [old[0],dict(old[1],seed=999)]
    fix.lines(tmp_path/'plan_v2b/specs.jsonl', new)
    monkeypatch.setattr(fix, 'load_specs', lambda gate=False, plan='plan': old if plan=='plan' else new)
    fix.lines(d/'attempts.jsonl', [dict(id=s['id'], offset_s=s['offset_s'], exposed=i!=0,
              kind='stop', task='gsm8k', reason=None if i else 'miss') for i,s in enumerate(old)])
    fix.lines(d/'accepted.jsonl', [dict(spec=s) for s in old[1:]])
    c = fix.capped_projection('plan_v2b', d, dict(wall_s=40, attempts=4, usable=3))
    assert c['attempts'] == 2 and c['usable'] == 1 and c['seconds_per_attempt'] == 10
    assert c['attempt_multiplier'] == {'stop':2} and set(c['by_offset']) == {'0.5','3.0'}
    assert c['gpu_hours']['regen'] == pytest.approx(40/3600)
    assert fix.pilot_import(d, new) == ({'0'}, [])
    assert fix.pilot_import(d, old[:2]) == ({'0','1'}, [dict(spec=old[1])])


def test_newest_completed_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    mini, full = tmp_path/'pilot2_mini', tmp_path/'pilot2'
    mini.mkdir()
    full.mkdir()
    fix.write(mini/'projection.json', dict(attempts=40))
    assert fix.completed_pilot() == (mini, dict(attempts=40))
    fix.write(full/'projection.json', dict(attempts=200))
    os.utime(mini/'projection.json', (1, 1))
    assert fix.completed_pilot() == (full, dict(attempts=200))
    os.utime(full/'projection.json', (0, 0))
    assert fix.completed_pilot() == (mini, dict(attempts=40))


def test_exclusion_export(tmp_path, monkeypatch):
    import gzip
    from smodel import joint_head_data
    plan = tmp_path/'plan_v2b'
    plan.mkdir()
    out = tmp_path/'export'
    out.mkdir()
    monkeypatch.setattr(topup, 'ROOT', tmp_path)
    monkeypatch.setattr(fix, 'ROOT', tmp_path)
    raw = json.dumps(dict(phrases=['blocked'])).encode()
    digest = hashlib.sha256(raw).hexdigest()
    data = [dict(id=str(i), src=str(i), task='gsm8k', probe='continue', recovery=i == 0,
                 events=[dict(text='allowed')]) for i in range(3000)]
    fix.lines(plan/'specs.jsonl', data)
    fix.write(plan/'manifest.json', dict(forms=specs.heldout(), specs_sha256=fix.sha(plan/'specs.jsonl'),
                                        phrase_exclusion_sha256=digest))
    with pytest.raises(FileNotFoundError, match='phrase_exclusion'):
        topup.assemble(out, plan.name)
    file = plan/'phrase_exclusion.json'
    file.write_bytes(raw+b' ')
    with pytest.raises(ValueError, match='exclusion hash'):
        topup.assemble(out, plan.name)
    file.write_bytes(raw)
    regen = tmp_path/'regen'
    regen.mkdir()
    fix.lines(regen/'effective.jsonl', data)
    fix.lines(regen/'accepted.jsonl', (dict(spec=s) for s in data))
    fix.write(regen/'generation.json', dict(plan=plan.name, accepted=len(data)))
    (tmp_path/'policy').mkdir()
    fix.lines(tmp_path/'policy/recovery.jsonl',
              [dict(id='0', branch={}, provenance=dict(source='on_policy', src='0'))])
    monkeypatch.setattr(topup, 'tokenizer', lambda: None)
    monkeypatch.setattr(topup, 'audit', lambda d, tok: None)
    monkeypatch.setattr(topup, 'validate', lambda x: None)
    monkeypatch.setattr(topup, 'direct', lambda d: d['spec'])

    def fake_export(storage, path, examples):
        assert [x['id'] for x in examples] == [s['id'] for s in data]
        fix.lines(path/'train.jsonl', examples)
        with gzip.open(path/'mix.jsonl.gz', 'xt') as stream:
            print(json.dumps(examples), file=stream)
        return dict(examples=len(examples), min_labels=1)

    monkeypatch.setattr(topup, 'export', fake_export)
    topup.assemble(out, plan.name)
    assert (out/'phrase_exclusion.json').read_bytes() == raw
    assert fix.read(out/'export.json')['phrase_exclusion_sha256'] == digest

    monkeypatch.setattr(topup, 'TIMING', tmp_path)
    replay = tmp_path/'b38/N1d/mix.jsonl.gz'
    replay.parent.mkdir(parents=True)
    with gzip.open(replay, 'xt') as stream:
        print('[]', file=stream)
    (tmp_path/'b38/N1d160').mkdir()
    fix.write(tmp_path/'b38/N1d160/run_info.json', dict(data_sha256=fix.sha(replay)))
    lock = tmp_path/'rl_n1d160/train_code4/lock'
    lock.mkdir(parents=True)
    fix.lines(lock/'heldout.jsonl', [])
    monkeypatch.setattr(joint_head_data, 'teacher_row', lambda x, _: x)
    monkeypatch.setattr(topup, 'batches', lambda *args: [])
    mix = tmp_path/'mix'
    mix.mkdir()
    topup.prepare(mix, False)
    assert fix.read(mix/'prepared.json')['phrase_exclusion_sha256'] == digest
    (out/'phrase_exclusion.json').write_bytes(raw+b' ')
    with pytest.raises(ValueError, match='phrase exclusion changed'):
        topup.prepare(mix, False)
