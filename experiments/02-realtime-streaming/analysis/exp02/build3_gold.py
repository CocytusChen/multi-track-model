"""Build 3 maths reference check (after fix/3729/correction and the wrong corrected golds).

the rule:
  plain gsm8k rows (new_question / addition): reference = the dataset gold (spec gold)
  corr rows: reference = the teacher's unanimous answer to the corrected question (analysis/exp02/vote8.py run with
             RT_VOTE_N=3: Qwen3-8B, thinking, 3 samples); 2/3 or worse -> the row is dropped (not repaired); a
             non-integer unanimous answer for a countable quantity, or an inconsistent corrected problem -> dropped
             (ill-posed); a unanimous answer != spec gold -> recorded as a wrong corrected gold
  the row's final answer: extracted by the teacher (Qwen3-8B, no thinking, greedy) from the reply, validated on
             hand-labelled rows (accuracy >= 0.95) before use; NONE = missing
  wrong or missing -> repair (continuation where the take-up head is usable)

Modes (vLLM venv; CPU modes with CUDA_VISIBLE_DEVICES=; source env.sh and scripts/build3_build_env.sh):
  items OUT --fix F... [--extra DUMPS.jsonl...]      CPU. OUT/rows.jsonl: every gsm8k / corr content row of the
      current content set (build3_uptake.content_dumps with the fix files) plus extra cleaned dumps (e.g. repaired.jsonl)
      with its problem (corr: the corrected question), the reply before / after the interjection, spec gold;
      OUT/vote/items.jsonl: the unique corrected questions (vote8 items: key 'corr|<src>|<N>|<N2>', question);
      OUT/extract/items.jsonl: one extraction prompt per row (key = row key)
  extract OUT                                        GPU. OUT/extract/answers.jsonl (resumable)
  score OUT [--labels FILE]                          CPU. extraction accuracy on hand labels; with OUT/vote/votes_0.jsonl
      the per-row verdicts (ok / wrong / missing / drop_no_consensus / drop_ill_posed) -> OUT/verdicts.jsonl,
      OUT/score.json
"""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
from fractions import Fraction
import argparse
import json
import os
from pathlib import Path
import re

EXTRACT_MAX_TOKENS = 200
# v2 (15 Dec, after the first validation 25/30: the model solved NONE rows itself and picked an intermediate result):
# quote first, then the number; the quote must occur in the spoken answer.
PROMPT = ('A student asked a maths question and got a spoken answer that was interrupted once by the student.\n\n'
          'Problem: {problem}\n\n'
          'Answer before the interruption: {before}\n\n'
          'Interruption: {interjection}\n\n'
          'Answer after the interruption: {reply}\n\n'
          'Find the sentence of the spoken answer that states its final answer to this problem: the last such '
          'statement (after the interruption if there is one there). Only read; do not solve the problem yourself. '
          'Ignore sentences that answer other questions or side requests, intermediate results, and checks. If the '
          'spoken answer never states a final answer to this problem, the quote is NONE.\n'
          'Reply in exactly two lines:\n'
          'QUOTE: <that sentence copied exactly, or NONE>\n'
          'ANSWER: <the final answer stated in that sentence, in digits, or NONE>')
CORR_NOTE = ' (The student changed a number in the problem during the answer; this is the changed problem.)'
NUM = re.compile(r'-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?')


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    os.replace(tmp, path)


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def corrected_question(spec, raw_items):
    """The corrected question of a corr spec: the question with its single N replaced by N2 (build_o1's own rule);
    (text, how)."""
    from analysis.interaction.build_o1 import build
    q = raw_items[int(spec['src'].split('/')[1])]['question']
    edit = build(raw_items[int(spec['src'].split('/')[1])])
    if edit is not None and (edit['N'], edit['N2']) == (spec['N'], spec['N2']):
        return edit['question_corrected'], 'build_o1'
    hits = list(re.finditer(rf'(?<![\d.]){spec["N"]}(?![\d])', q))
    if len(hits) == 1:
        m = hits[0]
        return q[:m.start()] + str(spec['N2']) + q[m.end():], 'single_replace'
    return None, f'n_occurrences_{len(hits)}'


def items(out, fix, extra=()):
    from analysis.exp02 import build3_collision as bc, build3_regen as b3r, build3_uptake as up
    out = Path(out)
    tok = bc.context()['tok']
    raw_items = b3r.gsm8k_train()[2]
    dumps = [(p, d, 'current') for p, d in up.content_dumps(up.PLAN, list(fix))]
    for f in extra:
        for d in read_rows(f):
            dumps.append((d['spec'].get('fix', {}).get('origin', '?'), d, str(f)))
    rows, votes, skipped = [], {}, Counter()
    for part, d, origin in dumps:
        s = d['spec']
        if s.get('task') not in ('gsm8k', 'corr'):
            continue
        v = up.view(d, tok)
        question = raw_items[int(s['src'].split('/')[1])]['question']
        row = dict(key=f"{origin}|{s['id']}", id=s['id'], origin=origin, part=part, kind=s['probe'], task=s['task'],
                   src=s['src'], gold=str(s['gold']), problem=question, before=v['before'],
                   interjection=v['interjection'], reply=v['reply'], fixed='fix' in s, repaired='repair' in s)
        if s['task'] == 'corr':
            q2, how = corrected_question(s, raw_items)
            if q2 is None:
                skipped[how] += 1
                row.update(problem=None, corrected_how=how)
            else:
                vkey = f"corr|{s['src']}|{s['N']}|{s['N2']}"
                votes[vkey] = dict(key=vkey, question=q2, src=s['src'], N=s['N'], N2=s['N2'], gold=str(s['gold']))
                row.update(problem=q2, corrected_how=how, vote_key=vkey, gold_old=str(s.get('gold_old')))
        rows.append(row)
    write_rows(out/'rows.jsonl', rows)
    write_rows(out/'vote/items.jsonl', sorted(votes.values(), key=lambda x: x['key']))
    write_rows(out/'extract/items.jsonl', [dict(key=r['key'], prompt=extract_prompt(r)) for r in rows if r['problem']])
    res = dict(rows=len(rows), vote_items=len(votes), skipped=dict(skipped),
               cells=dict(Counter(f"{r['part']}/{r['kind']}/{r['origin'] if r['origin'] != 'current' else 'current'}"
                                  for r in rows)))
    (out/'items.json').write_text(json.dumps(res, indent=1))
    return res


def wide(out):
    """audit (i): every corr item whose gold comes from build_o1, once per (source, N, N2), with where it
    is used. OUT/vote/items.jsonl (vote8 items: key, question = the corrected question, gold = the build_o1 gold)
    and OUT/wide_items.json (per key: uses). Sources (inventory 15 Dec):
      train  data/cf/events_train/groups.jsonl + groups_new_corr.jsonl (real branch clean_question / gold_chain)
             used by: the N1d mix (runs/timing/b38/N1d/mix.jsonl.gz items corr/<k>, alloc_v2), the collision bank
             (timing/collision/fix/regen/effective.jsonl), the RL N1d160 monitor panel; the build-3 partners
             (timing/build3/regen/plan/partners.jsonl) via build_o1 directly
      eval   data/t7/o1_items.jsonl (GSM8K test; question_corrected / gold_new), used by the P3 content eval specs
             (runs/rt_p3/eval_specs/specs.jsonl, corr keep gate), P3 retention, the collision suites, Exp 01 T7"""
    import gzip
    from analysis.exp02 import build3_regen as b3r
    S = Path(rtpaths.root())
    T = S/'runs/timing'
    out = Path(out)
    items, uses = {}, defaultdict(set)
    groups = {}
    for f in ('groups.jsonl', 'groups_new_corr.jsonl'):
        for g in read_rows(S/'data/cf/events_train'/f):
            real = next(b for b in g['branches'] if b['src'] == 'real')
            key = f"corr|gsm8k_train/{g['gsm8k_idx']}|{g['N']}|{g['N2']}"
            groups[g['id']] = key
            items.setdefault(key, dict(key=key, question=real['clean_question'], gold=str(real['gold_chain']),
                                       root='train_groups' if f == 'groups.jsonl' else 'train_groups_new_corr'))
    alloc = {r['id']: r for r in read_rows(S/'runs/rt_p2/full/alloc_v2.jsonl') if r.get('task') == 'corr'}
    with gzip.open(T/'b38/N1d/mix.jsonl.gz', 'rt') as f:
        for line in f:
            for r in json.loads(line):
                it = r.get('item') or ''
                if it.startswith('corr/') and not it.startswith('corr/fr_'):
                    uses[groups[alloc[it]['src']]].add(f"n1d_{r['kind']}")
    for s in read_rows(T/'collision/fix/regen/effective.jsonl'):
        if s.get('probe') == 'correction' and s.get('task') == 'corr':
            uses[f"corr|{s['src']}|{s['N']}|{s['N2']}"].add('bank')
    raw = b3r.gsm8k_train()[2]
    for s in read_rows(T/'build3/regen/plan/partners.jsonl'):
        if s.get('probe') == 'correction':
            key = f"corr|{s['src']}|{s['N']}|{s['N2']}"
            if key not in items:
                q2, how = corrected_question(s, raw)
                items[key] = dict(key=key, question=q2, gold=str(s['gold']), root='partner_build_o1')
            uses[key].add('partner')
    for s in read_rows(T/'rl_n1d160/train_code4/lock/heldout.jsonl'):
        if s.get('task') == 'corr' and str(s.get('src', '')).startswith('ev/gsm8k_train/'):
            uses[groups[s['src']]].add('rl_panel')
    for t in read_rows(S/'data/t7/o1_items.jsonl'):
        key = f"corr|gsm8k_test/{t['id']}|{t['N']}|{t['N2']}"
        items[key] = dict(key=key, question=t['question_corrected'], gold=str(t['gold_new']), root='t7_eval')
        uses[key].add('t7')
    for s in read_rows(S/'runs/rt_p3/eval_specs/specs.jsonl'):
        if s.get('task') == 'corr':
            idx = str(s['src']).split('/')[1]
            uses[f"corr|gsm8k_test/{idx}|{s['N']}|{s['N2']}"].add('p3_eval')
    for s in read_rows(T/'collision/fix/gate_n1d160/specs.jsonl'):
        if s.get('probe') == 'correction' and s.get('task') == 'gsm8k':
            uses[f"corr|{s['src']}|{s['N']}|{s['N2']}"].add('collision_suite')
    missing = sorted(k for k in uses if k not in items)
    keep = sorted(k for k in items if uses.get(k))
    write_rows(out/'vote/items.jsonl', [dict(items[k], uses=sorted(uses[k])) for k in keep])
    res = dict(items=len(keep), unused_root_items=len(items) - len(keep), missing_root=missing[:20],
               n_missing_root=len(missing), by_use=dict(Counter(u for k in keep for u in uses[k])),
               by_root=dict(Counter(items[k]['root'] for k in keep)))
    (out/'wide_items.json').write_text(json.dumps(res, indent=1))
    return res


def extract_prompt(r):
    problem = r['problem'] + (CORR_NOTE if r['task'] == 'corr' else '')
    return PROMPT.format(problem=' '.join(problem.split()), before=' '.join((r['before'] or '').split()) or '(nothing)',
                         interjection=r['interjection'], reply=' '.join(r['reply'].split()))


def extract(out):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from analysis.exp02.vote8 import T8
    from rtstream.checkpoint import load_vllm
    if os.environ.get('B3_GOLD_ALLOCATED') != '1':
        raise SystemExit('extract runs under scripts/build3_gold.sh (B3_GOLD_ALLOCATED=1)')
    out = Path(out)
    its = read_rows(out/'extract/items.jsonl')
    path = out/'extract/answers.jsonl'
    done = {r['key'] for r in read_rows(path)} if path.exists() else set()
    todo = [it for it in its if it['key'] not in done]
    print(f'extract: {len(its)} items, {len(todo)} to do', flush=True)
    if not todo:
        return
    model_path = rtpaths.model_snapshot(T8)
    tok = AutoTokenizer.from_pretrained(model_path)
    llm = load_vllm(LLM, model_path, gpu_memory_utilization=float(os.environ.get('GPU_MEM', '0.6')), max_model_len=8192,
                    seed=0)
    sp = SamplingParams(temperature=0, max_tokens=EXTRACT_MAX_TOKENS)
    for k in range(0, len(todo), 256):
        part = todo[k:k + 256]
        prompts = [tok.apply_chat_template([dict(role='user', content=it['prompt'])], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for it in part]
        res = llm.generate(prompts, sp, use_tqdm=False)
        with open(path, 'a') as f:
            for it, o in zip(part, res, strict=True):
                f.write(json.dumps(dict(key=it['key'], text=o.outputs[0].text, finish=o.outputs[0].finish_reason))
                        + '\n')
        print(f'extract: {k + len(part)}/{len(todo)}', flush=True)


def value(x):
    """A number from an answer string ('1,204', '36.84%', '$274.50', '3/4'), or None."""
    if x is None:
        return None
    x = re.sub(r'\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}', r'\1/\2', str(x))   # boxed \dfrac{17}{3}
    m = NUM.search(x.replace('$', ''))
    if not m:
        return None
    t = m.group(0).replace(',', '').replace(' ', '')
    try:
        if '/' in t:
            a, b = t.split('/')
            return Fraction(int(a), int(b))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def parse_extract(text, spoken=None):
    """'NONE', 'UNPARSED', 'UNQUOTED' (the quote is not in the spoken answer) or a Fraction. spoken: the spoken answer
    text (before + after the interruption) the quote must come from."""
    t = (text or '').strip()
    q = re.search(r'QUOTE:\s*(.*)', t)
    a = re.search(r'ANSWER:\s*(.*)', t)
    if not a:
        return 'UNPARSED'
    if re.match(r'^\W*none\b', a.group(1), re.I):
        return 'NONE'
    v = value(a.group(1))
    if v is None:
        from analysis.exp02.build3_uptake import spoken_values
        vals = spoken_values(a.group(1))
        v = vals[-1] if vals else None
    if v is None:
        return 'UNPARSED'
    if spoken is not None:
        # v2b (15 Dec, after the v2 validation 28/30): the number must be grounded in the spoken answer (digits or
        # words); a quote that paraphrases is fine, a number the model computed itself is not.
        if not any(same(v, x) for x in numbers(spoken)):
            return 'UNQUOTED'
    return v


SCALES = {'thousand': 1000, 'million': 10 ** 6, 'billion': 10 ** 9}
CUE = re.compile(r"=|\b(?:is|are|was|equals?|gives?(?: us)?|makes?|leaves?|total(?: of)?|answer|costs?|paid|gets?|that's|that is)\b",
                 re.I)


def numbers(text):
    """Every number in a text (build3_uptake.spoken_values) plus '1 million' style scaled values, in order found."""
    from analysis.exp02.build3_uptake import spoken_values
    out = list(spoken_values(text))
    for m in re.finditer(r'(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion)\b', (text or '').lower()):
        out.append(Fraction(m.group(1).replace(',', '')) * SCALES[m.group(2)])
    return out


def result_values(text):
    """The first number after each result cue ('is', '=', 'gives us', 'total', ...): numbers stated as results."""
    out = []
    for m in CUE.finditer(text or ''):
        vals = numbers(text[m.end():m.end() + 30])
        if vals:
            out.append(vals[0])
    return out


def resolved(r, got):
    """Rules on top of the extraction (15 Dec, each from a validation miss):
    v2c  a non-corr row whose extraction is NONE / UNQUOTED but whose last two sentences before the interruption state
         the gold as a result (holdout 1: answered before the interruption, never came back) has that answer;
    v2d  an addition row whose extraction differs from the gold but whose reply states the gold as a result has it
         (holdout 2: the added request's answer came last and was extracted)."""
    from analysis.exp02.build3_uptake import tail_text
    g = value(r['gold'])
    if r['task'] == 'corr' or g is None:
        return got
    if got in ('NONE', 'UNQUOTED') and any(same(g, x) for x in result_values(tail_text(r.get('before') or '', 2))):
        return g
    if (r.get('kind') == 'addition' and isinstance(got, Fraction) and not same(got, g)
            and any(same(g, x) for x in result_values(r.get('reply') or ''))):
        return g
    return got


def spoken_of(r):
    return (r.get('before') or '') + ' ' + (r.get('reply') or '')


def same(a, b, tol=Fraction(1, 100)):
    """Equal numbers, allowing a rounding difference below 0.01 (e.g. 36.84 vs 36.842)."""
    return a is not None and b is not None and abs(a - b) <= tol


def vote_verdicts(out):
    """vote key -> dict(answers, unanimous value or None, finish)."""
    out = Path(out)
    res = {}
    for f in sorted((out/'vote').glob('votes_*.jsonl')):
        for r in read_rows(f):
            vals = [value(s['answer']) for s in r['samples']]
            una = vals[0] if all(v is not None for v in vals) and all(same(v, vals[0]) for v in vals) else None
            res[r['key']] = dict(answers=[s['answer'] for s in r['samples']], unanimous=una,
                                 finish=[s['finish'] for s in r['samples']])
    return res


def ill_posed(v):
    """A non-integer reference (countable quantities in GSM8K-style corrections; money with cents is still flagged
    for a look: drops non-integer answers for a countable quantity)."""
    return v is not None and v.denominator != 1


def score(out, labels=None, adjudicated=None):
    """adjudicated: JSON vote key -> status after the hand / blind-solver check of the flagged items (wrong_gold_verified,
    gold_ok_model_wrong, ill_posed, ambiguous, ...)."""
    out = Path(out)
    adjudicated = json.loads(Path(adjudicated).read_text()) if adjudicated else {}
    rows = {r['key']: r for r in read_rows(out/'rows.jsonl')}
    ans = {r['key']: r for r in read_rows(out/'extract/answers.jsonl')} if (out/'extract/answers.jsonl').exists() else {}
    result = {}
    if labels:
        lab = json.loads(Path(labels).read_text())
        hits, bad = 0, []
        for rid, want in lab.items():
            key = next((k for k, r in rows.items() if r['id'] == rid and r['origin'] == 'current'), None)
            got = resolved(rows[key], parse_extract(ans[key]['text'], spoken_of(rows[key])) if key in ans else 'MISSING')
            ok = (got in ('NONE', 'UNQUOTED')) if want == 'NONE' else (got not in ('NONE', 'UNPARSED', 'UNQUOTED', 'MISSING') and
                                                          same(got, value(want)))
            hits += ok
            if not ok:
                bad.append(dict(id=rid, want=want, got=str(got), text=ans.get(key, {}).get('text')))
        result['extraction'] = dict(n=len(lab), correct=hits, accuracy=hits/len(lab), errors=bad)
    votes = vote_verdicts(out) if list((out/'vote').glob('votes_*.jsonl')) else None
    if votes is not None and ans:
        verdicts, cells, wrong_gold = [], defaultdict(Counter), {}
        for key, r in rows.items():
            got = resolved(r, parse_extract(ans[key]['text'], spoken_of(r)) if key in ans else 'MISSING')
            if r['task'] == 'corr':
                vv = votes.get(r.get('vote_key'))
                adj = adjudicated.get(r.get('vote_key'))
                if adj == 'gold_ok_model_wrong':          # hand/blind-solver check: the build_o1 gold is right
                    vv = dict(vv, unanimous=value(r['gold']))
                if str(adj).startswith('solver_ref:'):     # no-consensus item, two blind solvers agree
                    vv = dict(vv or {}, unanimous=value(adj.split(':', 1)[1]))
                if adj == 'solvers_disagree':
                    verdict, ref = 'drop_no_reference', None
                elif adj == 'ambiguous':
                    verdict, ref = 'drop_ambiguous', None
                elif adj == 'ill_posed':
                    verdict, ref = 'drop_ill_posed', None
                elif vv is None:
                    verdict, ref = 'drop_no_reference', None
                elif vv['unanimous'] is None:
                    verdict, ref = 'drop_no_consensus', None
                elif ill_posed(vv['unanimous']):
                    verdict, ref = 'drop_ill_posed', vv['unanimous']
                else:
                    ref = vv['unanimous']
                    verdict = None
                if (verdict is None and vv is not None and vv['unanimous'] is not None
                        and not same(vv['unanimous'], value(r['gold']))):
                    wrong_gold[r['vote_key']] = dict(spec_gold=r['gold'], unanimous=str(vv['unanimous']))
            else:
                ref, verdict = value(r['gold']), None
            if verdict is None:
                verdict = ('missing' if got in ('NONE', 'UNPARSED', 'UNQUOTED', 'MISSING') else
                           'ok' if same(got, ref) else 'wrong')
            spec_gold_match = got not in ('NONE', 'UNPARSED', 'UNQUOTED', 'MISSING') and same(got, value(r['gold']))
            verdicts.append(dict(key=key, id=r['id'], origin=r['origin'], part=r['part'], kind=r['kind'],
                                 task=r['task'], fixed=r['fixed'], extracted=str(got), reference=str(ref),
                                 verdict=verdict, matches_spec_gold=spec_gold_match))
            cells[f"{r['part']}/{r['kind']}/{'fix' if r['fixed'] else 'old'}"][verdict] += 1
        write_rows(out/'verdicts.jsonl', verdicts)
        keys = {r['vote_key'] for r in rows.values() if r.get('vote_key')}
        una = sum(votes[k]['unanimous'] is not None for k in keys if k in votes)
        result['corr_reference'] = dict(items=len(keys), voted=sum(k in votes for k in keys), unanimous=una,
                                        wrong_spec_gold=len(wrong_gold),
                                        wrong_gold_rate_of_unanimous=len(wrong_gold)/una if una else None)
        result['cells'] = {k: dict(v) for k, v in sorted(cells.items())}
        (out/'wrong_golds.json').write_text(json.dumps(wrong_gold, indent=1))
    (out/'score.json').write_text(json.dumps(result, indent=1, default=str))
    return result


def wide_score(out):
    """Audit (i)-(iii) over OUT/vote (wide items + votes): per item status against its build_o1 gold
    (agree / wrong_gold / no_consensus / ill_posed / not_voted), rates by use, and the N1d mix rows per item status.
    Writes OUT/wide_score.json and OUT/wide_flags.jsonl (every item that is not 'agree')."""
    import gzip
    out = Path(out)
    S = Path(rtpaths.root())
    items = {r['key']: r for r in read_rows(out/'vote/items.jsonl')}
    votes = vote_verdicts(out)
    status = {}
    for k, it in items.items():
        vv = votes.get(k)
        if vv is None:
            status[k] = 'not_voted'
        elif vv['unanimous'] is None:
            status[k] = 'no_consensus'
        elif ill_posed(vv['unanimous']):
            status[k] = 'ill_posed'
        elif same(vv['unanimous'], value(it['gold'])):
            status[k] = 'agree'
        else:
            status[k] = 'wrong_gold'
    by_use = defaultdict(Counter)
    for k, it in items.items():
        for u in it['uses']:
            by_use[u][status[k]] += 1
    rates = {}
    for u, c in by_use.items():
        una = c['agree'] + c['wrong_gold'] + c['ill_posed']
        rates[u] = dict(c, wrong_gold_rate_of_unanimous=round(c['wrong_gold'] / una, 4) if una else None,
                        not_agree_rate_of_voted=round((sum(c.values()) - c['agree'] - c['not_voted']) /
                                                      max(1, sum(c.values()) - c['not_voted']), 4))
    # (iii) N1d mix rows (training) per item status
    groups = {}
    for f in ('groups.jsonl', 'groups_new_corr.jsonl'):
        for g in read_rows(S/'data/cf/events_train'/f):
            groups[g['id']] = f"corr|gsm8k_train/{g['gsm8k_idx']}|{g['N']}|{g['N2']}"
    alloc = {r['id']: r for r in read_rows(S/'runs/rt_p2/full/alloc_v2.jsonl') if r.get('task') == 'corr'}
    mix_rows = Counter()
    with gzip.open(S/'runs/timing/b38/N1d/mix.jsonl.gz', 'rt') as f:
        for line in f:
            for r in json.loads(line):
                it = r.get('item') or ''
                if it.startswith('corr/') and not it.startswith('corr/fr_'):
                    mix_rows[(status[groups[alloc[it]['src']]], r['kind'])] += 1
    flags = [dict(key=k, status=status[k], gold=it['gold'], answers=votes.get(k, {}).get('answers'), uses=it['uses'],
                  root=it['root'], question=it['question']) for k, it in items.items() if status[k] != 'agree']
    write_rows(out/'wide_flags.jsonl', flags)
    res = dict(items=len(items), status=dict(Counter(status.values())), by_use=rates,
               n1d_mix_corr_rows={f'{a}/{b}': n for (a, b), n in sorted(mix_rows.items())})
    (out/'wide_score.json').write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('items', 'wide', 'extract', 'score', 'wide-score'))
    p.add_argument('out')
    p.add_argument('--fix', nargs='*', default=[])
    p.add_argument('--extra', nargs='*', default=[])
    p.add_argument('--labels', default=None)
    p.add_argument('--adjudicated', default=None)
    a = p.parse_args(argv)
    if a.mode == 'items':
        r = items(a.out, a.fix, a.extra)
    elif a.mode == 'wide':
        r = wide(a.out)
    elif a.mode == 'wide-score':
        r = wide_score(a.out)
    elif a.mode == 'extract':
        r = extract(a.out)
    else:
        r = score(a.out, a.labels, a.adjudicated)
    if r is not None:
        print(json.dumps(r, indent=1, default=str)[:4000])


if __name__ == '__main__':
    main()
