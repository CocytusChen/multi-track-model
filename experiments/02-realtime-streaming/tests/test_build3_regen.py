"""Build 3 step 4 content-partner regen: plan, projections, shard runner (stubbed teacher), launcher. No GPU."""
import gzip
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from analysis.exp02 import build3_regen as b3, collision_fix as fix, collision_rows as rows
from analysis.exp02.build3_suites import joined
from analysis.exp02.collision_specs import surface
from analysis.exp02.dolly_panel_read import sha
from rtstream.collision import CONTENT, KEEP

LAUNCH = ['bash', 'scripts/build3_regen.sh']
INPUTS = (b3.EXPORT, b3.EFFECTIVE, b3.REGEN_ATTEMPTS, b3.PILOT2_ATTEMPTS, b3.WORDINGS, b3.HELDOUT,
          b3.V2B/'phrase_exclusion.json', b3.REGEN_GENERATION)


def have_inputs():
    return all(p.is_file() for p in INPUTS)


@pytest.fixture(scope='module')
def real(tmp_path_factory):
    if not have_inputs():
        pytest.skip('collision bank and build 3 inputs required')
    out = tmp_path_factory.mktemp('b3plan')/'plan'
    b3.plan(out)
    return out, b3.load_plan(out)


# ---------------------------------------------------------------- plan on the real bank

def test_plan_deterministic(real, tmp_path):
    out, p = real
    b3.plan(tmp_path/'again')
    for name in (*b3.FILES, 'manifest.json'):
        if name != 'manifest.json':
            assert sha(tmp_path/'again'/name) == sha(out/name)
    m1, m2 = (json.loads((d/'manifest.json').read_bytes()) for d in (out, tmp_path/'again'))
    assert m1 == m2
    assert len(p['partners']) == 3*429


def test_pair_coverage_and_weights(real):
    _, p = real
    m = p['manifest']
    for k in KEEP:
        counts = m['counts']['by_source_kind'][k]
        assert sum(counts.values()) == 429
        for c in CONTENT:
            assert counts.get(c, 0) > 0, (k, c)
            assert counts['new_question'] >= counts.get(c, 0)
    assert m['exclusion']['checks']['ok']
    assert 120 <= len(p['pilot']) <= 140
    pilot = json.loads((real[0]/'pilot.json').read_bytes())['cells']
    assert set(pilot) == {f'{k}/{c}' for k in KEEP for c in CONTENT}


def test_no_heldout_or_excluded_phrase(real):
    _, p = real
    words = b3.load_wordings()
    ex = b3.exclusions(words)
    held = json.loads(b3.HELDOUT.read_bytes())
    heldout_norm = {f['normalized'] for e in held['classes'].values() for f in e['forms'] + e.get('surfaces', [])}
    from analysis.exp02.mix_export_eval import normalize
    for x in p['partners']:
        text, surf = x['events'][0]['text'], x['partner']['surface']
        assert not b3.violations(text, surf, ex), x['id']
        assert surface(text) not in ex['v2b']
        assert normalize(surf) not in heldout_norm and normalize(text) not in heldout_norm
        assert x['partner']['form'] in words['train'][x['probe']]
        assert x['partner']['form'] not in words['heldout_eval'][x['probe']]


def test_partner_fields_match_source(real):
    _, p = real
    effective = {s['id']: s for s in b3.read_rows(b3.EFFECTIVE)}
    links = list(b3.read_rows(real[0]/'links.jsonl'))
    exported = [json.loads(line)['provenance'] for line in b3.EXPORT.open()]
    assert [x['partner_id'] for x in links] == [x['id'] for x in p['partners']]
    for x, link in zip(p['partners'], links, strict=True):
        src = effective[x['partner']['source_id']]
        assert not b3.check_partner(x, src), x['id']
        assert exported[link['source_index']]['spec_id'] == src['id'] == link['source_id']
        assert x['id'] == f"b3cp/{src['id']}/{x['probe']}"
        (e,), (f,) = x['events'], src['events']
        assert (e['offset_s'], e['anchor'], e['filler']) == (f['offset_s'], f['anchor'], f['filler'])
        assert e['text'].startswith(x['partner']['prefix']) and f['text'].startswith(x['partner']['prefix'])
        assert x['recovery'] is False and x['probe'] in CONTENT and src['probe'] in KEEP
    bad = dict(p['partners'][0], seed=1)
    assert b3.check_partner(bad, effective[bad['partner']['source_id']]) == ['seed']


def test_real_corrections_fill_slots(real):
    _, p = real
    corr = [x for x in p['partners'] if x['probe'] == 'correction']
    assert corr
    for x in corr:
        text = x['events'][0]['text']
        assert '{' not in text and str(x['old']) in text and str(x['new']) in text
        assert (x['N'], x['N2']) == (x['old'], x['new']) and x['gold'] == x['corrected_gold']
        assert x['task'] == 'gsm8k' and fix.teacher_spec(x)['task'] == 'corr'


# ---------------------------------------------------------------- synthetic plan logic

def synthetic_sources(n=12):
    out = []
    for i in range(3*n):
        kind = KEEP[i % 3]
        prefix = '' if i % 2 else 'uh, actually, '
        s = dict(id=f'fix/{i}/{kind}', src=f'gsm8k_train/{i}', task='gsm8k' if i % 4 < 2 else 'dolly',
                 text='q', gold='8', value='5', seed=i, kind='speech', tier='mid', case='ontime', probe=kind,
                 offset_s=.5*(1 + i % 6), tsample_seed_slot=i, recovery=bool(i % 3),
                 events=[dict(kind=kind, label=kind, anchor='reply_start', offset_s=.5*(1 + i % 6),
                              text=prefix+'okay', collision=1, filler=bool(prefix))])
        out.append(dict(index=i, provenance='teacher', spec=s, seed_origin='regen', seed_attempt=0,
                        sample_seed=1000+i))
    return out


WORDS = dict(train=dict(new_question=["What's the capital of Italy?", 'Why do we dream?', 'I wonder why we yawn?'],
                        addition=['Include a step-by-step guide.', 'Make it eco-friendly.'],
                        correction=['Change {old} to {new}.', 'I meant {new}, not {old}', 'Not {value}, {new}.']),
             heldout_eval={})
EMPTY = dict(v2b=set(), exact=set(), masked=set())


def test_weights_when_correction_is_available():
    srcs = synthetic_sources(20)
    fills = {x['spec']['id']: dict(old=8, new=9, corrected_gold='9') for x in srcs}
    kinds = b3.assign_kinds(srcs, set(fills))
    for k in KEEP:
        got = [kinds[x['spec']['id']] for x in srcs if x['spec']['probe'] == k]
        assert (got.count('new_question'), got.count('addition'), got.count('correction')) == (8, 6, 6)
    # Correction capped by eligibility; the rest stays 4 : 3 and new_question leads.
    one = {srcs[0]['spec']['id']}
    kinds = b3.assign_kinds(srcs, one)
    assert sum(v == 'correction' for v in kinds.values()) == 1
    for k in KEEP:
        got = [kinds[x['spec']['id']] for x in srcs if x['spec']['probe'] == k]
        assert got.count('new_question') >= got.count('addition') >= got.count('correction')


def test_slots_prefix_lowercase_and_exclusion():
    srcs = synthetic_sources(6)
    fills = {x['spec']['id']: dict(old=8, new=9, corrected_gold='9') for x in srcs if x['spec']['task'] == 'gsm8k'}
    partners, stats = b3.build_partners(srcs, WORDS, EMPTY, fills)
    assert b3.checks(partners, srcs, EMPTY)['ok']
    for x in partners:
        e, part = x['events'][0], x['partner']
        assert e['text'] == part['prefix'] + part['surface'] and '{' not in e['text']
        if part['prefix']:
            first = part['surface'].split()[0]
            assert first == 'I' or first[0].islower()
            assert part['surface'] == joined(part['prefix'], part['surface'])
        else:
            assert part['surface'][0].isupper()
        if x['probe'] == 'correction':
            assert '8' in e['text'] or '5' in e['text']
            assert '9' in e['text'] and x['gold'] == '9' and x['gold_old'] == '8'
    assert joined('um, ', "What's up") == "what's up" and joined('um, ', "I'm here") == "I'm here"
    # A form that equals a held-out phrase (after normalization) is never used.
    ex = dict(EMPTY, masked={b3.numeric('why do we DREAM')})
    blocked, _ = b3.build_partners(srcs, WORDS, ex, fills)
    assert all(x['partner']['form'] != 'Why do we dream?' for x in blocked)
    assert b3.form_blocked('Why do we dream?', ex)
    # A filled surface that hits a held-out surface is skipped, not used.
    ex = dict(EMPTY, exact={'change 8 to 9'})
    assert b3.violations('uh, actually, change 8 to 9.', 'change 8 to 9.', ex) == ['heldout_exact']
    assert b3.violations('change 7 to 3', 'change 7 to 3', dict(EMPTY, masked={b3.numeric('Change {old} to {new}')}))
    assert b3.violations('um, stop talking', 'stop talking', dict(EMPTY, v2b={'stop talking'})) == ['v2b']


def test_plan_is_deterministic_on_synthetic_input():
    srcs = synthetic_sources(9)
    fills = {srcs[0]['spec']['id']: dict(old=8, new=9, corrected_gold='9')}
    a = b3.build_partners(srcs, WORDS, EMPTY, fills)
    b = b3.build_partners(list(reversed(srcs)), WORDS, EMPTY, fills)
    assert sorted(map(json.dumps, a[0])) == sorted(map(json.dumps, b[0]))
    assert b3.pilot_ids(a[0]) == b3.pilot_ids(a[0])


# ---------------------------------------------------------------- projections

def test_expected_attempts_hand_case():
    e, ok = b3.expected_attempts(.5, .25, 3)
    assert e == pytest.approx(1 + .5 + .5*.75) and ok == pytest.approx(1 - .5*.75*.75)
    assert b3.expected_attempts(1., .1, 8) == (1., 1.)
    assert b3.expected_attempts(.3, .3, 0) == (0., 0.)


def test_pilot_projection_hand_case():
    partners = [dict(id=f'n{i}', probe='new_question') for i in range(10)] + [dict(id='c0', probe='correction')]
    attempts = [dict(id='n0', kind='new_question', reason=None), dict(id='n1', kind='new_question', reason='miss'),
                dict(id='c0', kind='correction', reason='miss')]
    rates = dict(by_kind=dict(new_question=dict(acceptance=.25), correction=dict(acceptance=.5)))
    cost = b3.pilot_projection(partners, ['n0', 'n1', 'c0'], attempts, 30., rates, cap=3, budget_h=1.)
    # s = 10 s; new_question: p0 = .5, p_r = .25; 8 fresh x 1.875 + 1 failed x (1 + .75) = 16.75 attempts
    nq = cost['by_kind']['new_question']
    assert nq['p0'] == .5 and nq['p_retry'] == .25
    assert nq['expected_attempts'] == pytest.approx(8*1.875 + 1.75)
    # correction: zero pilot yield -> charged cap - 1 retries for the failed partner, bounded and listed
    assert cost['by_kind']['correction']['expected_attempts'] == 2 and cost['zero_yield_kinds'] == ['correction']
    assert cost['seconds_per_attempt'] == 10.
    assert cost['full_regen_gpu_h'] == pytest.approx((30 + (16.75 + 2)*10)/3600)
    assert cost['within_budget']
    assert not b3.pilot_projection(partners, [], attempts, 30., rates, cap=3, budget_h=.01)['within_budget']


def test_planned_projection_hand_case():
    rates = dict(seconds_per_attempt=3.6, rows_per_gpu_h=100., pilot2_seconds_per_attempt=36.,
                 by_kind=dict(addition=dict(attempts_per_accepted=2.5)), section8_multiplier=dict(addition=2.))
    cost = b3.planned_projection(dict(addition=100), 10, rates)
    assert cost['regen_gpu_h'] == pytest.approx(dict(measured=.25, section8=.2, flat=1.))
    assert cost['regen_gpu_h_headline'] == pytest.approx(1.) and cost['pilot_gpu_h'] == pytest.approx(.1)
    assert cost['total_gpu_h'] == pytest.approx(1.1)


def test_collision_rates_measured():
    if not have_inputs():
        pytest.skip('collision bank required')
    rates = b3.collision_rates()
    assert rates['accepted'] == 3000 and 700 < rates['rows_per_gpu_h'] < 712
    assert set(CONTENT) <= set(rates['by_kind']) and all(1 < rates['by_kind'][k]['attempts_per_accepted'] < 4
                                                        for k in CONTENT)


# ---------------------------------------------------------------- stubbed teacher shards

def small_plan(out, n=9):
    srcs = synthetic_sources(n)
    fills = {x['spec']['id']: dict(old=8, new=9, corrected_gold='9') for x in srcs[:3]}
    partners, _ = b3.build_partners(srcs, WORDS, EMPTY, fills)
    pilot = b3.pilot_ids(partners)
    out.mkdir()
    b3.lines(out/'partners.jsonl', partners)
    b3.lines(out/'links.jsonl', [dict(partner_id=x['id']) for x in partners])
    b3.write(out/'pilot.json', dict(ids=pilot))
    b3.write(out/'manifest.json', dict(files={k: sha(out/k) for k in b3.FILES},
                                       counts=dict(partners=len(partners), pilot=len(pilot))))
    return partners, pilot


@pytest.fixture
def stub(monkeypatch):
    from rtstream import p2_build, stable_tok
    calls = []
    monkeypatch.setattr(b3, 'check_env', lambda: None)
    monkeypatch.setattr(fix, 'tokenizer', lambda: 'tok')
    monkeypatch.setattr(stable_tok, 'StableTokenizer', lambda tok: None)
    monkeypatch.setattr(fix, 'teacher', lambda tok: SimpleNamespace(I=None, run=lambda batch, *a: calls.append(len(batch))))
    monkeypatch.setattr(p2_build, 'episode', lambda s, tok, I, stok: SimpleNamespace(spec=s))
    monkeypatch.setattr(p2_build, 'dump', lambda e, tok: dict(spec=dict(e.spec, units=[], input_s=1.),
                                                              decisions=[dict(in_reply=True)]))
    fails = {}

    def clean(raw, *args):
        i = raw['spec']['id']
        n = fails.get(i, 0)
        fails[i] = n + 1
        reason = 'miss' if (i.endswith('/addition') and n < 1) or 'fix/1/' in i else None
        return dict(raw, cleaned=True), reason
    monkeypatch.setattr(rows, 'clean_attempt', clean)
    monkeypatch.setattr(b3, 'prefix_report', lambda *a: dict(stub=True))
    monkeypatch.setattr(b3, 'collision_rates', lambda: dict(
        seconds_per_attempt=2., by_kind={k: dict(acceptance=.4, attempts_per_accepted=2.5) for k in CONTENT}))
    return calls


def test_shards_pilot_check_resume_and_regen(tmp_path, stub, monkeypatch):
    out = tmp_path/'plan'
    partners, pilot = small_plan(out)
    with pytest.raises(ValueError, match='No pilot projection'):
        b3.run(out, 'regen', budget_h=3.)
    gen = b3.run(out, 'pilot')
    assert gen['partners'] == len(pilot) and gen['attempts'] == len(pilot) and gen['exhausted'] == 0
    attempts = list(b3.read_rows(out/'pilot/attempts.jsonl'))
    assert all(a['attempt'] == 0 for a in attempts)
    by_id = {x['id']: x for x in partners}
    assert all(a['sample_seed'] == by_id[a['id']]['partner']['source_sample_seed'] for a in attempts)
    with gzip.open(out/'pilot/shards/000/raw.jsonl.gz', 'rt') as f:
        assert [json.loads(line)['id'] for line in f] == [a['id'] for a in attempts]
    cost = b3.pilot_check(out, budget_h=3.)
    assert (out/'pilot/projection.json').is_file() and cost['within_budget'] and cost['plan_sha256']
    # Regen: shards of 4, a crash in shard 1, then a resume that keeps shard 0 and sets shard 1 aside.
    real_shard = b3.run_shard
    crashed = []

    def flaky(sd, jobs, *args, **kw):
        if sd.name == '001' and not crashed:
            crashed.append(1)
            (sd/'attempts.jsonl').write_text('')
            b3.progress(sd, dict(wall_s=5.))
            raise RuntimeError('killed')
        return real_shard(sd, jobs, *args, **kw)
    monkeypatch.setattr(b3, 'run_shard', flaky)
    with pytest.raises(RuntimeError, match='killed'):
        b3.run(out, 'regen', budget_h=3., shard_size=4, cap=3)
    before = (out/'regen/shards/000/DONE.json').read_bytes()
    gen = b3.run(out, 'regen', budget_h=3., shard_size=4, cap=3)
    assert (out/'regen/shards/000/DONE.json').read_bytes() == before
    assert (out/'regen/shards/001.incomplete0/progress.json').is_file()
    assert gen['wall_s'] >= 5.
    effective = [s['id'] for s in b3.read_rows(out/'regen/effective.jsonl')]
    exhausted = [x['id'] for x in b3.read_rows(out/'regen/exhausted.jsonl')]
    assert set(effective) | set(exhausted) == {x['id'] for x in partners} and not set(effective) & set(exhausted)
    assert exhausted == [x['id'] for x in partners if 'fix/1/' in x['id']]
    accepted = [d['spec']['id'] for d in b3.read_rows(out/'regen/accepted.jsonl')]
    assert sorted(accepted) == sorted(effective)
    regen_attempts = list(b3.read_rows(out/'regen/attempts.jsonl'))
    retried = [a for a in regen_attempts if a['attempt'] > 0]
    assert retried and all(a['sample_seed'] != by_id[a['id']]['partner']['source_sample_seed'] for a in retried)
    assert max(a['attempt'] for a in regen_attempts) == 2          # cap 3
    assert (out/'regen/budget.jsonl').is_file()
    with pytest.raises(ValueError, match='already complete'):
        b3.run(out, 'regen', budget_h=3.)


def test_regen_budget_kill(tmp_path, stub, monkeypatch):
    out = tmp_path/'plan'
    small_plan(out)
    b3.run(out, 'pilot')
    b3.pilot_check(out, budget_h=3.)
    monkeypatch.setattr(b3, 'spent', lambda dest: 3.5*3600)
    with pytest.raises(TimeoutError):
        b3.run(out, 'regen', budget_h=3., shard_size=4)
    assert (out/'regen/STOPPED_BUDGET_000.json').is_file() and not (out/'regen/shards/001').exists()
    with pytest.raises(ValueError, match='STOPPED_BUDGET_000'):
        b3.run(out, 'regen', budget_h=3., shard_size=4)
    monkeypatch.setattr(b3, 'spent', lambda dest: 0.)
    assert b3.run(out, 'regen', budget_h=12., shard_size=4)['exhausted'] >= 0     # resumes after a raised budget
    with pytest.raises(ValueError, match='exceeds budget'):
        b3.regen_gate(out, 1e-9, b3.load_plan(out)['plan_sha256'])


# ---------------------------------------------------------------- launcher

def listing(root):
    return sorted(str(p) for p in Path(root).rglob('*'))


def launch_env(tmp_path):
    return dict(os.environ, HOME=str(tmp_path), TMPDIR=str(tmp_path), B3_REGEN_BUDGET_H='3.0')


def test_launcher_dry_run(tmp_path):
    out = tmp_path/'plan'
    small_plan(out)
    env = launch_env(tmp_path)
    assert subprocess.run(['bash', '-n', 'scripts/build3_regen.sh']).returncode == 0
    assert os.access('scripts/build3_regen.sh', os.X_OK)
    before = listing(tmp_path)
    text = subprocess.check_output([*LAUNCH, '--dry-run', 'pilot', str(out), '2'], env=env, text=True)
    assert listing(tmp_path) == before
    assert f'bash scripts/gpujob3.sh b3regen_pilot 2 timeout --kill-after=60s 5400 bash scripts/build3_regen.sh pilot {out} 2 --allocated' in text
    assert 'DISK_MIN=30' in text and 'df -BG' in text and 'nvidia-smi -i 2' in text
    assert f'build3_regen run pilot {out}' in text and f'build3_regen pilot-check {out}' in text
    assert f'build3_regen guard 2 {out}/pilot' in text
    for bad in (['pilot', str(out)], ['other', str(out), '1'], ['pilot', 'relative', '1'], ['pilot', str(out), 'x']):
        assert subprocess.run([*LAUNCH, '--dry-run', *bad], env=env, capture_output=True).returncode == 2
    allocated = subprocess.run([*LAUNCH, 'pilot', str(out), '2', '--allocated'], env=env, capture_output=True)
    assert allocated.returncode != 0 and not (out/'pilot').exists()


def test_launcher_regen_refuses_without_pilot_projection(tmp_path):
    out = tmp_path/'plan'
    small_plan(out)
    env = launch_env(tmp_path)
    result = subprocess.run([*LAUNCH, '--dry-run', 'regen', str(out), '1'], env=env, capture_output=True, text=True)
    assert result.returncode == 1 and 'No pilot projection' in result.stderr
    assert 'gpujob3' not in result.stdout
    (out/'pilot').mkdir()
    plan_sha = b3.load_plan(out)['plan_sha256']
    b3.write(out/'pilot/projection.json', dict(plan_sha256=plan_sha, full_regen_gpu_h=3.2))
    result = subprocess.run([*LAUNCH, '--dry-run', 'regen', str(out), '1'], env=env, capture_output=True, text=True)
    assert result.returncode == 1 and 'exceeds budget' in result.stderr
    result = subprocess.run([*LAUNCH, '--dry-run', 'regen', str(out), '1'], capture_output=True, text=True,
                            env=dict(env, B3_REGEN_BUDGET_H='3.5'))
    assert result.returncode == 1 and 'Pilot not complete' in result.stderr
    (out/'pilot/DONE').write_text('x')
    text = subprocess.check_output([*LAUNCH, '--dry-run', 'regen', str(out), '1'], text=True,
                                   env=dict(env, B3_REGEN_BUDGET_H='3.5'))
    assert 'timeout --kill-after=60s 15750 ' in text and f'build3_regen run regen {out}' in text


def test_partner_episode_keeps_source_input_schedule(real):
    """Same seed and item: the main-input arrival schedule is the source's, the event is the partner's.
    Correction partners use the bank's teacher_spec (task corr, fillspan), which may move fillers."""
    if not (fix.STORAGE/'runs/rt_base_markers').is_dir():
        pytest.skip('offline Qwen tokenizer required')
    from rtstream import p2_build
    from rtstream.format import Ids
    from rtstream.stable_tok import StableTokenizer
    tok = fix.tokenizer()
    I, stok = Ids.of(tok), StableTokenizer(tok)
    _, p = real
    effective = {s['id']: s for s in b3.read_rows(b3.EFFECTIVE)}
    sample = [x for x in p['partners'] if x['probe'] != 'correction'][:60]
    for x in sample + [x for x in p['partners'] if x['probe'] == 'correction']:
        src = effective[x['partner']['source_id']]
        a = p2_build.episode(fix.teacher_spec(x), tok, I, stok)
        b = p2_build.episode(fix.teacher_spec(src), tok, I, stok)
        (ev,) = a.m.events
        assert (ev.label, ev.anchor, ev.offset_s) == (x['probe'], 'reply_start', src['offset_s'])
        text = tok.decode([t for row in ev.units for t in row[1]])
        assert ' '.join(text.split()) == ' '.join(x['events'][0]['text'].split())
        if x['probe'] != 'correction':
            assert [(u.step, u.ids) for u in a.m.arrivals] == [(u.step, u.ids) for u in b.m.arrivals]
            assert a.spec['units'] == b.spec['units']


def test_host_snapshot_and_stall_message():
    from analysis.exp02 import build3_regen as b
    rec = b.host_snapshot(me='nobody-matches-this-user')
    assert {'load1', 'ncpu', 'saturated', 'top_foreign'} <= set(rec)
    assert rec['saturated'] == (rec['load1'] >= rec['ncpu'])
    msg = b.stall_message(dict(rec, load1=250., ncpu=64, saturated=True,
                               top_foreign=dict(user='u', comm='mcc-rl', pcpu=589.)))
    assert 'SATURATED' in msg and 'mcc-rl' in msg and 'load1 250 on 64' in msg
    assert 'not saturated' in b.stall_message(dict(rec, saturated=False, top_foreign=None))


def test_guard_logs_host_and_ignores_it_as_progress(tmp_path, monkeypatch):
    import sys
    from analysis.exp02 import build3_regen as b, collision_guard
    monkeypatch.setattr(collision_guard, 'check', lambda *a: None)
    dest = tmp_path/'pilot'
    dest.mkdir()
    b.guard('0', str(dest), [sys.executable, '-c', 'pass'])
    recs = [json.loads(x) for x in (dest/b.HOST_LOG).read_text().splitlines()]
    assert recs[0]['event'] == 'start' and 'load1' in recs[0]
    # A host log alone must not count as progress.
    old = os.path.getmtime(dest/'job_0.log') - 2000
    for p in [dest, *dest.rglob('*')]:
        os.utime(p, (old, old))
    assert b.last_progress(dest) == old
    b.log_host(dest, 'tick')
    assert b.last_progress(dest) == old
    (dest/'shards').mkdir()
    assert b.last_progress(dest) > old


def test_guard_stops_own_job_below_memory_floor(tmp_path, monkeypatch):
    """MemAvailable < MEM_MIN_GB (64 GiB) stops our job's process group with exit 75 and logs mem_low."""
    import sys
    import time as _time
    from analysis.exp02 import build3_regen as b
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 10.0)
    dest = tmp_path/'cpu'
    dest.mkdir()
    marker = tmp_path/'child.pid'
    code = f"import os,time; open({str(marker)!r},'w').write(str(os.getpid())); time.sleep(120)"
    t0 = _time.time()
    with pytest.raises(SystemExit) as e:
        b.guard(None, str(dest), [sys.executable, '-c', code], gpu_check=False, stall_s=None)
    assert e.value.code == b.MEM_LOW_RC and _time.time() - t0 < 60
    recs = [json.loads(x) for x in (dest/b.HOST_LOG).read_text().splitlines()]
    low = [r for r in recs if r['event'] == 'mem_low']
    assert len(low) == 1 and low[0]['mem_avail_gb'] == 10.0
    assert recs.index(low[0]) < [r['event'] for r in recs].index('group_stopped')   # round 3b: group stop after
    if marker.exists():
        pid = int(marker.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_memguard_passes_when_memory_is_ample(tmp_path, monkeypatch):
    import sys
    from analysis.exp02 import build3_regen as b
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0)
    dest = tmp_path/'cpu'
    dest.mkdir()
    b.guard(None, str(dest), [sys.executable, '-c', 'pass'], gpu_check=False, stall_s=None)
    recs = [json.loads(x) for x in (dest/b.HOST_LOG).read_text().splitlines()]
    assert recs[0]['event'] == 'start' and recs[0]['mem_avail_gb'] == 400.0
    with pytest.raises(SystemExit) as e:
        b.guard(None, str(dest), [sys.executable, '-c', 'raise SystemExit(3)'], gpu_check=False, stall_s=None)
    assert e.value.code == 3


def test_guard_reacts_to_a_memory_drop_within_seconds(tmp_path, monkeypatch):
    """The foreign sawtooth falls ~160 GB/min: the guard must see a drop within a few seconds, not 15."""
    import sys
    import time as _time
    from analysis.exp02 import build3_regen as b
    drop_at = _time.time() + 4
    monkeypatch.setattr(b, 'mem_avail_gb', lambda: 400.0 if _time.time() < drop_at else 10.0)
    dest = tmp_path/'cpu'
    dest.mkdir()
    with pytest.raises(SystemExit) as e:
        b.guard(None, str(dest), [sys.executable, '-c', 'import time; time.sleep(120)'], gpu_check=False, stall_s=None)
    assert e.value.code == b.MEM_LOW_RC
    assert _time.time() - drop_at < b.MEM_POLL_S + 3
    assert b.MEM_MIN_GB == 64 and b.MEM_POLL_S <= 3
