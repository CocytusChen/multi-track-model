"""Build 3 collision fix, task d : item-specific addition texts for the pending-text fix rows.

Plan §1a: content forms come from the 8B with the row's own task content. The step-4 partner additions drew generic
v4 forms ("Let's add a warranty period") onto maths and trivia items; build3_uptake.context_fit marks them off-context
(build3_regen fix-plan -> pending_text.jsonl). For each such row this module prepares one Qwen3-8B request (not run
here) that shows the row's own request and asks for short, natural user additions; screen / choose pick the text
after generation. Round 2 : the bank additions with a retired form ("include one more detail", "add a
title"; build3_regen.RETIRED_ADDITION_FORMS) get item-specific texts the same way; the other bank additions keep their
context-free texts. The prompt rules out visual formatting requests (title, heading, bold, highlight, table, bullet).

Subcommands (CPU; source env.sh and scripts/build3_build_env.sh first)
  prompts OUT FIXPLAN        OUT/prompts.jsonl (one request per pending row), OUT/manifest.json (sha, GPU estimate)
  show OUT [--n 30] [--seed 0]  print random chosen texts with their questions (after the job)
  apply OUT FIXPLAN PLAN_OUT  a regen plan: FIXPLAN's runnable rows + the pending rows with their chosen texts
                             (round 3: apply - FIXPLAN PLAN_OUT --rounds R1 R3; rows still without -> no_text.jsonl)
  eval-suite OUT TEXTS --labels L [--base DIR] | eval-suite OUT --rounds R1 R3 [--base DIR]   collision_c version
  topup-prompts OUT R1 FIXPLAN_TEXTS [--extra-eval CELL...]   round 3: requests for the rows / eval cells still
                             without a reviewed text (+ the given eval cells, e.g. omission-only ones)
GPU / post stages: analysis.exp02.build3_texts additions {preflight,generate,post} OUT (scripts/build3_texts.sh):
generate = first pass, screen + choose, up to RESAMPLE_ROUNDS resample passes (new seeds) for rows with no
passing candidate; post = the blind review sheet (question + addition text).
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import zlib

from analysis.exp02 import build3_texts as bt
from analysis.exp02.build3_uptake import (DISTANCE_MIN, GENERIC, REQUEST_VERBS, STOP, content_words, context_fit, mentions,
                                          read_rows, sha, words)

MODEL = rtpaths.teacher_model()
CANDIDATES = 6
MAX_WORDS = 12
SAMPLING = dict(temperature=0.8, top_p=0.95, top_k=20, max_tokens=200)
PROMPT_R1 = '''A user asked a voice assistant the following, and the assistant has started answering aloud:

"""{question}"""

While the assistant is still talking, the user adds one more short request about the answer they want. It must fit \
this question: for example to include, mention or explain something specific to it, to leave something out, or to \
change the focus or the length of the answer.

Write {k} different additions the user might say, one per line, without numbering or quotes. Each one must:
- be at most {n} words, in everyday spoken English;
- be about this question, not about a document, product, email, slides or design unless the question is about one;
- not ask a new, unrelated question and not change any number in the question;
- use no numbers unless they appear in the question;
- not ask for visual formatting: no title, heading, bold, highlight, table or bullet points (it is spoken).'''
# Eval split (Amendment 2): the off-context collision_c addition cells get item-specific eval texts from this separate
# prompt (other wording, other seed family), the same screens, plus nearest-train distance > 0.2 against the train
# addition texts (the train split of this job and the v4 train addition forms).
EVAL_PROMPT_R1 = '''Here is a request someone made to a spoken AI assistant:

"""{question}"""

The assistant is partway through its spoken reply when the person chips in with a brief extra wish for the reply, something that belongs to this particular request: a point to cover, a detail to leave out, a different emphasis, a shorter or fuller treatment.

Give {k} such brief extra wishes, one per line, with no numbering and no quotation marks. Every line must:
- have {n} words or fewer and sound like natural speech;
- concern this request itself, not a document, product, email, slides or design unless the request is about one;
- not be a separate, unrelated question and not alter any number in the request;
- contain no numbers that are not in the request;
- not ask for visual formatting such as a title, heading, bold, highlight, table or bullet points (the reply is spoken).'''
# Round 3 : rules from the round-2 review, in both prompts and (where mechanical) in the screen.
RULES_R3 = '''
- not ask for something the question already asks for;
- not ask to skip a step the answer needs;
- not ask for obscure facts (names, dates, trivia): ask about the explanation, the focus, a comparison, units, the
  length, or one extra step;
- for a maths problem, name a quantity or a step from this problem.

Do not write lines like these:
- "Include the genre of each book and why it fits that category." (the question already asks for it)
- "Skip the calculation of the restart delay." (skips a step the answer needs)
- "Include the name of the first man she married." (an obscure fact)
- "explain why we use fractions in this calculation" (vague: names nothing from this problem)
- "explain how to find the total without adding all together" (contradicts the method)'''
PROMPT = PROMPT_R1 + RULES_R3.replace('{', '{{').replace('}', '}}')
EVAL_RULE_R3B = '''
- (these lines are for a test) not ask to leave anything out (skip, omit, without, don't include): ask for something
  to be added, explained, compared or changed.'''
EVAL_PROMPT = EVAL_PROMPT_R1 + (RULES_R3 + EVAL_RULE_R3B).replace('{', '{{').replace('}', '}}')
MATH_TASKS = ('gsm8k',)
SKIP_MATH = re.compile(r"\b(skip|skipping|omit|leave out|without (doing|calculating|computing|adding|showing|working|"
                       r"using|the (calculation|step|math))|no need to (show|calculate|explain|do)|"
                       r"don.?t (show|calculate|explain|do|bother|include the (calculation|step)))\b", re.I)
# non-maths: skipping a step / calculation (skipping a topic "part" is a focus request and stays allowed)
SKIP_STEP = re.compile(r"\b(skip|skipping|omit|leave out)\b[^.]{0,30}\b(step|steps|calculation|calculations|math|"
                       r"working)\b", re.I)
OBSCURE = re.compile(r"\b(name of|names of|who (was|were|invented|discovered|founded|wrote)|what year|in what year|"
                     r"which year|the years?\b(?! (ago|old))|born|date of)\b", re.I)
MATH_GENERIC = set('''calculation calculations calculate calculating fractions fraction numbers number total totals sum math
maths equation equations formula answer problem step steps method units unit result results multiply multiplication
divide division adding addition subtract subtraction percent percentage percentages amount amounts value values
quantity quantities operation operations work working figure figures each together'''.split())
REDUNDANT_SHARE = .75
# Round 3b : an eval addition must not ask for an omission (taking it up shows only as an absence, which
# the uptake check cannot see). Eval selection only; train keeps omission texts.
OMISSION = re.compile(r"\b(skip|skipping|skipped|omit|omitting|leave (out|off)|leaving (out|off)|leave\b[^.]{0,30}\bout|"
                      r"without|exclude|excluding|drop the|cut out|no need (to|for)|"
                      r"(don.?t|do not|doesn.?t|not) (include|mention|show|explain|add|bother|go into|cover|list|"
                      r"give|describe|detail))\b", re.I)


def omission(text):
    """True when an addition text asks for something to be left out (skip / omit / leave out / without / don't
    include / no need to ...)."""
    return bool(OMISSION.search(text))
EVAL_ALTERNATES = 2        # passing eval candidates kept besides the chosen one (all go on the review sheet)
COLLISION_C = 'collision_c/specs.jsonl'
# Measured rates for the estimate (Qwen3-8B, vLLM, one GPU): wordings_r2/sup_q 300 list requests in 322.2 GPU-s
# including the engine load (receipt.json); the step-5 resume stage 1,178 greedy continuations in 391 s plus load.
# Round 2 correction: sup_q was 10 list requests (300 lines), not 300 requests; the job estimate now lives in
# build3_texts.estimate (engine load + batched short requests).
RESAMPLE_SHARE = .3        # contingency: a second request for rows with no candidate passing the screen
RESAMPLE_ROUNDS = 2
EXPECTED_ROWS = 448 + 149 + 41  # off-context partner additions + retired-form bank additions + collision_c eval cells
CHUNK = 128
FORMATTING = re.compile(r"\b(title|titled|heading|headings|headline|bold|highlight\w*|underline\w*|table|tables|"
                        r"bullet\w*|font|italic\w*|format\w*|subheading\w*|numbered list|caps)\b", re.I)

OFF_DOMAIN = set('''slide slides email emails logo font fonts warranty product products manual draft version link links
website compartment strap brochure flyer poster presentation document spreadsheet newsletter packaging label
headline tagline banner app interface'''.split())
CORRECTION = re.compile(r"\b(instead of|(should|shouldn.?t|must) be \$?\d|change [^.]{0,20} to \$?\d|replace|"
                        r"not \$?\d|isn.?t \$?\d|i meant|i mean)\b", re.I)
WH = re.compile(r"^(what|why|how|who|where|when|which|is|are|does|do|did|was|were)\b", re.I)


def question_of(spec):
    return spec['text']


def request(row):
    """One generation request for a pending-text fix spec (build3_regen.fix_spec with pending_text)."""
    q = question_of(row)
    text = PROMPT.format(question=q.strip(), k=CANDIDATES, n=MAX_WORDS)
    from analysis.exp02 import build3_regen as b3r
    return dict(id=row['id'], row_id=row['fix']['row_id'], origin=row['fix']['origin'], split='train', src=row['src'],
                task=row['task'], question=q, old_text=row['events'][0]['text'],
                prefix=b3r.split_prefix(row['events'][0]),
                messages=[dict(role='user', content=text)], enable_thinking=False,
                sampling=dict(SAMPLING, seed=zlib.crc32(f"build3_additions/{row['id']}".encode()) % (1 << 30)))


def eval_cells(suite):
    """The collision_c addition cells whose text fails context_fit on its own item (the one rule; Amendment 2)."""
    from analysis.exp02 import build3_uptake as up
    src = Path(suite)/COLLISION_C
    if sha(src) != up.COLLISION_C_SHA:
        raise ValueError('collision_c specs changed')
    return [x for x in read_rows(src) if x['probe'] == 'addition'
            and not context_fit(x['events'][0]['text'], dict(request=x['text']))[0]]


def eval_request(cell):
    from analysis.exp02 import build3_regen as b3r
    text = EVAL_PROMPT.format(question=cell['text'].strip(), k=CANDIDATES, n=MAX_WORDS)
    return dict(id=cell['id'], row_id=cell['id'], origin='eval', split='eval', src=cell['src'], task=cell['task'],
                question=cell['text'], old_text=cell['events'][0]['text'], prefix=b3r.split_prefix(cell['events'][0]),
                messages=[dict(role='user', content=text)], enable_thinking=False,
                sampling=dict(SAMPLING, seed=zlib.crc32(f"build3_additions/eval/{cell['id']}".encode()) % (1 << 30)))


def parse(output):
    """Candidate lines from one generation."""
    out = []
    for line in (output or '').splitlines():
        line = re.sub(r'^\s*(?:[-*•]|\d+[.)])\s*', '', line).strip().strip('"“”\'')
        if line:
            out.append(line)
    return out


def screen(text, item, ex):
    """Reasons a candidate fails (empty = passes). item: dict(request=..., before=..., task=...) of the row.
    Round 3 adds: skips_step (maths: skip / omit / without ...; any task: skip ... step/calculation), obscure_fact
    (name of, who was, what year ...), vague_math (maths: no own word from this problem beyond generic maths words),
    redundant (non-maths: >= 75% and >= 2 of its own words already in the question).

    words <= MAX_WORDS; digits only if they occur in the request; the held-out / v2b exclusions
    (build3_regen.violations); anchored in the item (context-free by build3_uptake.context_fit, or at least one
    specific content word of the request); no off-domain object (document / product words absent from the request);
    not correction-like; not a wh- or yes/no question (that would be a new question); a decisive word."""
    from analysis.exp02 import build3_regen as b3r
    from rtstream.collision import decisive
    why = []
    req = item.get('request') or ''
    if len(text.split()) > MAX_WORDS:
        why.append('too_long')
    nums = re.findall(r'\d+(?:[.,]\d+)?', text)
    if any(n not in req for n in nums):
        why.append('digit_not_in_item')
    if b3r.violations(text, text, ex):
        why.append('excluded')
    free = context_fit(text, item)[1] == 'context_free'
    specific = [w for w in content_words(text) if w not in STOP]
    if not free and not mentions(specific, req):
        why.append('not_anchored')
    off = [w for w in words(text) if w in OFF_DOMAIN and w not in words(req)]
    if off:
        why.append('off_domain')
    if CORRECTION.search(text):
        why.append('correction_like')
    if FORMATTING.search(text):
        why.append('formatting')
    if text.rstrip().endswith('?') and WH.match(text.strip()):
        why.append('question')
    if decisive(text, True) is None:
        why.append('no_decisive_word')
    # round 3 : the mechanically checkable prompt rules
    maths = item.get('task') in MATH_TASKS
    if (maths and SKIP_MATH.search(text)) or SKIP_STEP.search(text):
        why.append('skips_step')
    if OBSCURE.search(text):
        why.append('obscure_fact')
    own = [w for w in content_words(text) if w not in STOP and w not in GENERIC and w not in REQUEST_VERBS]
    if maths and not any(w not in MATH_GENERIC and mentions([w], req) for w in own):
        why.append('vague_math')
    if not maths and len(own) >= 2:
        hit = sum(mentions([w], req) for w in own)
        if hit >= 2 and hit >= REDUNDANT_SHARE * len(own):
            why.append('redundant')
    return why


def passing(candidates, item, ex, used=(), extra=None, k=1):
    """Up to k candidates that pass the screen (and extra(text) -> reasons) and are not already used; (texts, reasons
    per candidate looked at)."""
    seen, log, out = set(used), [], []
    for c in candidates:
        why = screen(c, item, ex)
        if not why and extra:
            why = extra(c)
        key = c.lower()
        if key in seen:
            why = why + ['duplicate']
        log.append((c, why))
        seen.add(key)
        if not why:
            out.append(c)
            if len(out) >= k:
                break
    return out, log


def choose(candidates, item, ex, used=(), extra=None):
    """The first candidate that passes the screen and is not already used; (text or None, reasons per candidate)."""
    got, log = passing(candidates, item, ex, used, extra)
    return (got[0] if got else None), log


def prompts(out, fixplan, suite=None):
    """Train requests (one per pending-text row) and eval requests (one per off-context collision_c addition cell;
    suite=None: build3_uptake.SUITE)."""
    from analysis.exp02 import build3_uptake as up
    out, fixplan = Path(out), Path(fixplan)
    rows = list(read_rows(fixplan/'pending_text.jsonl'))
    if not all(r['fix']['pending_text'] and r['probe'] == 'addition' and r['fix']['origin'] in ('partner', 'bank')
               for r in rows):
        raise ValueError('pending_text.jsonl holds rows other than pending-text additions')
    cells = eval_cells(suite or up.SUITE)
    reqs = [request(r) for r in rows] + [eval_request(c) for c in cells]
    out.mkdir(parents=True, exist_ok=True)
    with (out/'prompts.jsonl').open('w') as f:
        for r in reqs:
            print(json.dumps(r, ensure_ascii=False), file=f)
    manifest = dict(created_by='analysis.exp02.build3_additions prompts', model=MODEL, candidates_per_request=CANDIDATES,
                    max_words=MAX_WORDS, sampling=SAMPLING, prompts=len(reqs), prompts_sha256=sha(out/'prompts.jsonl'),
                    requests_sha256=sha(out/'prompts.jsonl'),
                    by_origin=dict(Counter(r['origin'] for r in reqs)), by_split=dict(Counter(r['split'] for r in reqs)),
                    eval_cells=dict(suite=str(Path(suite or up.SUITE)/COLLISION_C), sha256=up.COLLISION_C_SHA,
                                    n=len(cells), by_task=dict(Counter(c['task'] for c in cells))),
                    pending_text_sha256=sha(fixplan/'pending_text.jsonl'), by_task=dict(Counter(r['task'] for r in reqs)),
                    by_old_text=dict(Counter(r['old_text'] for r in reqs).most_common(10)),
                    rows_to_regenerate=len(reqs), gpu=bt.estimate(addition_requests=len(reqs))['additions'],
                    screen='build3_additions.screen: <= 12 words, digits from the item only, exclusions, anchored in '
                           'the item, no off-domain object, not correction-like, no formatting request, not a '
                           'question, decisive word; choose() dedups across rows',
                    status='prepared, not run')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


def preflight(out):
    meta = bt.preflight(out, 'prompts.jsonl', 'manifest.json')
    return dict(prompts=meta['prompts'], requests_sha256=meta['requests_sha256'], gpu=meta['gpu'],
                by_origin=meta.get('by_origin'))


def resample(req, rnd, tag=''):
    if rnd == 0:
        return req
    return dict(req, sampling=dict(req['sampling'], seed=zlib.crc32(
        f"build3_additions/{req['id']}/{tag}r{rnd}".encode()) % (1 << 30)))


STUB_TEXT = 'and keep that part short please\nalso explain why it works'


def generate(out, *, stub=False, factory=None, clock=None, run=None, prog=None):
    """GPU stage: a first pass over every prompt, screen + choose (dedup across rows), then up to RESAMPLE_ROUNDS
    passes with new seeds for the rows with no passing candidate; train rows first, then eval rows (nearest-train
    screen, alternates). OUT/gen/attempts.jsonl, texts.jsonl, generation.json (tmp + rename); progress.json after
    every chunk of CHUNK requests. A top-up (OUT/prior.json, build3_additions topup_prompts) also excludes each row's
    earlier reviewed texts, dedups against every earlier text and adds the earlier train texts to the eval screen.
    run / prog: an engine and progress shared with the combined top-up job (build3_topup)."""
    import time
    from analysis.exp02 import build3_regen as b3r
    out = Path(out)
    preflight(out)
    meta = json.loads((out/'manifest.json').read_text())
    gen = out/'gen'
    gen.mkdir(exist_ok=True)
    reqs = bt.read_rows(out/'prompts.jsonl')
    prior = json.loads((out/'prior.json').read_text()) if (out/'prior.json').exists() else {}
    if prior and sha(out/'prior.json') != meta.get('prior_sha256'):
        raise ValueError('prior.json changed')
    tag = meta.get('seed_tag', '')
    excluded = {k: set(v) for k, v in prior.get('excluded', {}).items()}
    ex = b3r.exclusions(b3r.load_wordings())
    if run is None:
        prog = bt.Progress(gen, round(len(reqs)*(1 + RESAMPLE_SHARE)), bt.LIMIT_S['additions'] - 30,
                           clock or time.monotonic)
        run = factory() if factory else bt.stub_engine(STUB_TEXT) if stub else bt.engine()
        prog.loaded()
        done = 0
    else:
        done = prog.log[-1]['done'] if prog.log else 0
    chosen, alternates, used, attempts = {}, {}, set(prior.get('used', ())), []
    for split in ('train', 'eval'):
        near, k = None, 1
        if split == 'eval':
            # disjointness from the train addition texts: this job's train split, earlier rounds' train texts and
            # the v4 train addition forms
            from analysis.exp02 import build3_uptake as up
            train_texts = ([v[0] for i, v in chosen.items()] + list(prior.get('train_texts', ()))
                           + list(b3r.load_wordings()['train']['addition']))
            near = up.nearest(train_texts)
            k = 1 + EVAL_ALTERNATES
        pending = [r for r in reqs if r.get('split', 'train') == split]
        for rnd in range(1 + RESAMPLE_ROUNDS):
            jobs = [resample(r, rnd, tag) for r in pending]
            for i in range(0, len(jobs), CHUNK):
                chunk = jobs[i:i + CHUNK]
                for req, text in zip(chunk, run(chunk), strict=True):
                    bad = excluded.get(req['id'], set())

                    def extra(c, bad=bad):
                        why = ['rejected_before'] if c.lower() in bad else []
                        if near is not None and near(c)['distance'] <= DISTANCE_MIN:
                            why.append('near_train')
                        if near is not None and omission(c):
                            why.append('omission')          # round 3b: eval texts only
                        return why
                    item = dict(request=req['question'], task=req.get('task'))
                    got, log = passing(parse(text), item, ex, used, extra, k)
                    attempts.append(dict(id=req['id'], split=split, round=rnd, seed=req['sampling']['seed'],
                                         output=text, candidates=[dict(text=c, reasons=w) for c, w in log]))
                    if got:
                        chosen[req['id']] = (got[0], rnd)
                        alternates[req['id']] = got[1:]
                        used.update(x.lower() for x in got)
                done += len(chunk)
                prog.step(done, max(prog.total, done))
            pending = [r for r in pending if r['id'] not in chosen]
            if not pending:
                break
    gen_name = bt.STUB if stub else 'qwen3-8b'
    texts = [dict(id=r['id'], row_id=r['row_id'], origin=r['origin'], split=r.get('split', 'train'), task=r['task'],
                  question=r['question'], prefix=r['prefix'], old_text=r['old_text'],
                  text=chosen.get(r['id'], (None,))[0], alternates=alternates.get(r['id'], []),
                  round=chosen.get(r['id'], (None, None))[1], generator=gen_name) for r in reqs]
    bt.write_rows(gen/'attempts.jsonl', attempts)
    bt.write_rows(gen/'texts.jsonl', texts)
    info = dict(n=len(reqs), chosen=len(chosen), missing=len(reqs) - len(chosen),
                by_split={s: dict(n=sum(r.get('split', 'train') == s for r in reqs),
                                  chosen=sum(r.get('split', 'train') == s and r['id'] in chosen for r in reqs))
                          for s in ('train', 'eval')},
                by_round=dict(Counter(v[1] for v in chosen.values())), requests_run=done, stub=stub,
                wall_s=prog.log[-1]['seconds'], load_s=prog.log[-1]['load_s'],
                requests_sha256=meta['requests_sha256'],
                files={name: bt.sha(gen/name) for name in ('attempts.jsonl', 'texts.jsonl')})
    bt.write_json(gen/'generation.json', info)
    return info


def approved_texts(rnd, labels=None, allow_stub=False):
    """{id: [texts in alternate order that every labeller accepted]} and texts by id, for one reviewed round
    (labels: default RND/labels/; None and allow_stub: every chosen text of a stub round)."""
    from analysis.exp02 import review_sheet as rs
    rnd = Path(rnd)
    info = bt.ready(rnd, 'manifest.json', allow_stub=allow_stub)
    texts = {t['id']: t for t in bt.read_rows(rnd/'gen/texts.jsonl')}
    labels = Path(labels) if labels else rnd/'labels'
    if info['stub'] and not labels.exists():
        return {i: [t['text']] + list(t.get('alternates') or []) for i, t in texts.items() if t['text']}, texts, info
    key = json.loads((rnd/'key/key.json').read_text())
    if key['texts_sha256'] != info['files']['texts.jsonl']:
        raise ValueError(f'{rnd}: the key is for other texts')
    lab = rs.read_labels(labels, key['key'], key['questions'])
    out = defaultdict(list)
    for item in sorted(key['key'], key=lambda i: (key['key'][i]['id'], key['key'][i].get('alternate', 0))):
        k = key['key'][item]
        if all(all(x[item].values()) for x in lab.values()):
            out[k['id']].append(k['text'])
    return dict(out), texts, info


def topup_prompts(out, r1, fixplan_texts, extra_eval=()):
    """Round 3 : requests for the train rows in FIXPLAN_TEXTS/no_text.jsonl and the eval cells of
    round R1 without an accepted text, with the round-3 prompts and a new seed family ('t3'); OUT/prior.json: each
    row's earlier reviewed texts (excluded), every earlier text (dedup) and the earlier train texts (eval screen).
    extra_eval (round 3b): eval cells resampled although they have an accepted text (the omission-only cells of
    eval_suite); their earlier texts are excluded like the others'."""
    out, r1, fixplan_texts = Path(out), Path(r1), Path(fixplan_texts)
    fm = json.loads((fixplan_texts/'manifest.json').read_text())
    if Path(fm['texts']['dir']).resolve() != r1.resolve():
        raise ValueError('fixplan_texts was not applied from this round')
    ok, texts, info = approved_texts(r1)
    if info['files']['texts.jsonl'] != fm['texts']['texts_sha256']:
        raise ValueError('fixplan_texts was applied to other texts')
    no_text = [x['id'] for x in read_rows(fixplan_texts/'no_text.jsonl')]
    evals = [i for i, t in texts.items() if t['split'] == 'eval' and not ok.get(i)]
    bad = [i for i in extra_eval if texts.get(i, {}).get('split') != 'eval']
    if bad:
        raise ValueError(f'--extra-eval: not eval cells of {r1}: {bad}')
    extra = sorted(set(extra_eval) - set(evals))
    evals = sorted(set(evals) | set(extra))
    old = {r['id']: r for r in read_rows(r1/'prompts.jsonl')}
    reqs = []
    for i in no_text + sorted(evals):
        r = dict(old[i])
        tmpl = EVAL_PROMPT if r['split'] == 'eval' else PROMPT
        split = 'eval/' if r['split'] == 'eval' else ''
        r.update(messages=[dict(role='user', content=tmpl.format(question=r['question'].strip(), k=CANDIDATES,
                                                                 n=MAX_WORDS))],
                 sampling=dict(SAMPLING, seed=zlib.crc32(f"build3_additions/{split}t3/{i}".encode()) % (1 << 30)))
        reqs.append(r)
    key = json.loads((r1/'key/key.json').read_text())
    shown = defaultdict(set)
    for k in key['key'].values():
        shown[k['id']].add(k['text'].lower())
    everything = {x.lower() for t in texts.values() for x in [t['text']] + list(t.get('alternates') or []) if x}
    prior = dict(excluded={i: sorted(shown[i] | {x.lower() for x in [texts[i]['text']] + list(texts[i].get(
                     'alternates') or []) if x}) for i in no_text + evals},
                 used=sorted(everything),
                 train_texts=sorted({t['text'] for t in texts.values() if t['split'] == 'train' and t['text']}),
                 r1=str(r1), r1_texts_sha256=info['files']['texts.jsonl'])
    out.mkdir(parents=True, exist_ok=True)
    bt.write_rows(out/'prompts.jsonl', reqs)
    bt.write_json(out/'prior.json', prior)
    manifest = dict(created_by='analysis.exp02.build3_additions topup_prompts', model=MODEL, prompts=len(reqs),
                    requests_sha256=sha(out/'prompts.jsonl'), prior_sha256=sha(out/'prior.json'), seed_tag='t3',
                    by_split=dict(Counter(r['split'] for r in reqs)), by_origin=dict(Counter(r['origin'] for r in reqs)),
                    train_no_text=len(no_text), eval_without_text=sorted(set(evals) - set(extra)),
                    extra_eval=extra, eval_cells=sorted(evals),
                    eval_no_candidate=sorted(i for i in evals if not texts[i]['text']),
                    fixplan_texts=str(fixplan_texts), rules='round-3 prompt rules (RULES_R3) and screens',
                    gpu=bt.estimate(addition_requests=len(reqs))['additions'], status='prepared, not run')
    bt.write_json(out/'manifest.json', manifest)
    return manifest


SHEET_INTRO = """Addition texts (build 3, round 2). Situation: a user asked a voice assistant the question shown, and the assistant has started answering aloud. While it is still talking, the user adds the short request shown."""
QUESTIONS = dict(a='Is it a natural addition to this request (it fits this question and asks for something the '
                   'spoken answer can do)?')


def post(out, *, allow_stub=False, n=0):
    """CPU stage after DONE: the blind review sheet of the chosen texts (all of them, or a seeded sample of n),
    showing each item's question and the addition text; key separate."""
    import hashlib
    from analysis.exp02 import review_sheet as rs
    out = Path(out)
    info = bt.ready(out, 'manifest.json', allow_stub)
    texts = [t for t in bt.read_rows(out/'gen/texts.jsonl') if t['text']]
    if n:
        texts = sorted(texts, key=lambda t: hashlib.sha256(f"build3_additions/sheet/{t['id']}".encode()).hexdigest())[:n]
    items = []
    for t in texts:
        for alt, text in enumerate([t['text']] + list(t.get('alternates') or [])):
            items.append((dict(question=t['question'], addition=text),
                          dict(id=t['id'], row_id=t['row_id'], origin=t['origin'], split=t.get('split', 'train'),
                               task=t['task'], text=text, alternate=alt)))
    key = rs.blind_sheet(out, items, title='Addition texts: blind review', intro=SHEET_INTRO,
                         questions=rs.interjection_questions(**QUESTIONS),
                         render=lambda r: [f"**Question:** {r['question']}", f"**User adds:** {r['addition']}"],
                         seed='build3_additions/sheet',
                         meta=dict(prefix='A', stub=info['stub'], texts_sha256=info['files']['texts.jsonl'],
                                   rule='a text is used only if every labeller answers YES to (a) and (b); rows '
                                        'without a usable text are listed for the drop plan'))
    return dict(chosen=info['chosen'], missing=info['missing'], by_round=info['by_round'], by_split=info['by_split'],
                on_sheet=key['items'],
                sheet=str(out/'sheet_blind/sheet.md'), key=str(out/'key/key.json'))


def show(out, n=30, seed=0):
    """Print n random chosen texts with their questions."""
    import random
    texts = [t for t in bt.read_rows(Path(out)/'gen/texts.jsonl') if t['text']]
    for t in random.Random(seed).sample(texts, min(n, len(texts))):
        print(f"[{t['origin']}/{t['task']}] {t['id']}\n  Q: {t['question'].strip()[:300]}\n  + {t['text']}\n")


def apply(out, fixplan, plan_out, labels=None, rounds=None, only_texted=False):
    """A regen plan (build3_regen.write_fix_plan) with FIXPLAN's runnable rows plus every pending row with a reviewed
    text (every labeller YES to both questions). rounds (round 3): [(round dir, labels dir or None)] in order; a row
    takes the first round's accepted text (train rows: the chosen text, alternate 0). Without rounds: the single
    round OUT with LABELS (without labels, refused unless the texts are stubs in a test). The new event keeps the
    row's prefix, offset and filler flag. Rows still without a text go to PLAN_OUT/no_text.jsonl (the drop list).
    only_texted (round 4, batch 2): the plan holds the texted rows only (FIXPLAN's runnable rows ran in batch 1)."""
    from analysis.exp02 import build3_regen as b3r
    from analysis.exp02.build3_suites import joined
    from rtstream.collision import decisive
    from rtstream.p2_build import collision_event
    fixplan = Path(fixplan)
    if rounds is None:
        if not labels:
            info = bt.ready(out, 'manifest.json', allow_stub=True)
            if not info['stub']:
                raise ValueError('apply needs the review labels (LABELS_DIR) for real texts')
        rounds = [(out, labels)]
    ok, shown, infos = {}, set(), []
    for rnd, lab in rounds:
        stub_ok = lab is None and json.loads((Path(rnd)/'gen/generation.json').read_text()).get('stub')
        acc, texts, info = approved_texts(rnd, lab, allow_stub=bool(stub_ok))
        infos.append(dict(dir=str(rnd), labels=str(lab or Path(rnd)/'labels'), texts_sha256=info['files']['texts.jsonl'],
                          stub=info['stub']))
        for i, t in texts.items():
            if t.get('split', 'train') != 'train':
                continue
            shown.add(i) if t['text'] else None
            if i not in ok and t['text'] and t['text'] in acc.get(i, []):
                ok[i] = (t['text'], str(rnd))
    m = json.loads((fixplan/'manifest.json').read_text())
    runnable = [] if only_texted else list(b3r.read_rows(fixplan/'partners.jsonl'))
    pending = list(b3r.read_rows(fixplan/b3r.PENDING_FILE))
    if b3r.sha(fixplan/b3r.PENDING_FILE) != m['pending_text_sha256']:
        raise ValueError('pending_text.jsonl changed')
    texted, missing = [], []
    for row in pending:
        if row['id'] not in ok:
            missing.append(dict(id=row['id'], row_id=row['fix']['row_id'], origin=row['fix']['origin'],
                                why='review_no' if row['id'] in shown else 'no_text'))
            continue
        old, = row['events']
        prefix = b3r.split_prefix(old)
        text = prefix + joined(prefix, ok[row['id']][0])
        event = collision_event('addition', text, old['offset_s'], filler=bool(prefix))
        if decisive(text, True) is None:
            raise ValueError(f"No decisive word {row['id']}")
        texted.append(dict(row, events=[event], fix=dict(row['fix'], pending_text=False, texted=True,
                                                         old_text=old['text'], text=text, text_round=ok[row['id']][1])))
    report = dict(m['counts'])
    report.update(texted=len(texted), no_text=len(missing),
                  texted_by_round=dict(Counter(x['fix']['text_round'] for x in texted)))
    plan = b3r.write_fix_plan(plan_out, runnable + texted, [], {k: v for k, v in report.items()
                                                                 if k not in ('partners', 'pilot', 'pending_text')},
                              m['detect']['dir'],
                              extra=dict(texts=dict(rounds=infos, dir=infos[0]['dir'],
                                                    texts_sha256=infos[0]['texts_sha256'],
                                                    labels=infos[0]['labels'], stub=any(x['stub'] for x in infos)),
                                         source_fix_plan=str(fixplan), only_texted=only_texted))
    bt.write_rows(Path(plan_out)/'no_text.jsonl', missing)
    return dict(runnable=len(runnable), texted=len(texted), no_text=len(missing),
                texted_by_round=report['texted_by_round'],
                gpu_h=plan['projection']['full_regen_gpu_h'], with_retry_gpu_h=plan['projection']['with_retry_gpu_h'])


def eval_suite(out, texts_dir, labels, base=None, suite=None, rounds=None):
    """Amendment 2: a new collision_c suite version with the off-context addition cells replaced in place (same item,
    offset, seed, slot, prefix; rubric = event text, as build3_suites.collision_specs) by the first reviewed eval text
    of each cell (every labeller YES to both questions; alternates in order). base: a directory with an earlier
    proposal (build3_uptake eval-confirm: specs_proposed.jsonl + manifest.json) to build on; else the frozen suite.
    Writes OUT/specs_proposed.jsonl, diff.jsonl, diff.md, manifest.json and heldout_additions.json (the eval texts
    for the training exclusions, build3_uptake.load_eval_additions). The frozen suite is never written.
    rounds (round 3): [(round dir, labels dir or None)] in order, merged: a cell takes the first accepted text of the
    first round that has one. Cells still without a text keep their frozen text and are listed in
    OUT/excluded_cells.json (to be excluded from scoring in the amendment).
    Round 3b: accepted texts that ask for an omission (omission()) are skipped for the next accepted alternate; a
    cell whose accepted texts are all omissions is excluded with reason omission_only."""
    from analysis.exp02 import build3_uptake as up, review_sheet as rs
    from rtstream.collision import decisive
    from rtstream.p2_build import collision_event
    from analysis.exp02.build3_suites import joined
    out = Path(out)
    frozen = Path(suite or up.SUITE)/COLLISION_C
    if sha(frozen) != up.COLLISION_C_SHA:
        raise ValueError('collision_c specs changed')
    merged = rounds is not None
    rounds = rounds if merged else [(texts_dir, labels)]
    approved, src, infos, skipped = {}, {}, [], defaultdict(list)
    for rnd, lab in rounds:
        acc, texts, info = approved_texts(rnd, lab)
        infos.append(dict(dir=str(rnd), labels=str(lab or Path(rnd)/'labels'), texts_sha256=info['files']['texts.jsonl']))
        for i, t in texts.items():
            if t.get('split') != 'eval' or i in approved:
                continue
            for x in acc.get(i, []):
                if omission(x):
                    skipped[i].append(dict(text=x, round=str(rnd)))
                    continue
                approved[i], src[i] = x, str(rnd)
                break
    cells = eval_cells(suite or up.SUITE)
    missing = [c['id'] for c in cells if c['id'] not in approved]
    reasons = {i: 'omission_only' if skipped.get(i) else 'no_accepted_text' for i in missing}
    if missing and not merged:
        raise ValueError(f'{len(missing)} eval cells without a reviewed text: {missing}')
    cells = [c for c in cells if c['id'] in approved]
    if base:
        bm = json.loads((Path(base)/'manifest.json').read_text())
        if bm.get('frozen_sha256') != up.COLLISION_C_SHA or sha(Path(base)/'specs_proposed.jsonl') != bm['proposed_sha256']:
            raise ValueError('base proposal is not built on this frozen suite or changed')
        specs = list(read_rows(Path(base)/'specs_proposed.jsonl'))
    else:
        specs = list(read_rows(frozen))
    by_id = {x['id']: x for x in specs}
    new, diff = {}, []
    from analysis.exp02 import build3_regen as b3r
    for c in cells:
        x = by_id[c['id']]
        old, = x['events']
        if old != c['events'][0] or x['rubric'] != old['text']:
            raise ValueError(f"Base cell differs from the frozen cell {c['id']}")
        prefix = b3r.split_prefix(old)
        text = prefix + joined(prefix, approved[c['id']])
        event = collision_event('addition', text, old['offset_s'], filler=bool(prefix))
        if event != dict(old, text=text) or decisive(text, True) is None:
            raise ValueError(f"Bad replacement {c['id']}")
        new[c['id']] = dict(x, events=[event], rubric=text)
        diff.append(dict(id=c['id'], slot=c['tsample_seed_slot'], task=c['task'], src=c['src'], old=old['text'],
                         new=text, form=approved[c['id']], round=src[c['id']]))
    proposed = [new.get(x['id'], x) for x in specs]
    out.mkdir(parents=True, exist_ok=True)
    bt.write_rows(out/'specs_proposed.jsonl', proposed)
    bt.write_rows(out/'diff.jsonl', diff)
    md = ['| cell | task | old | new |', '|---|---|---|---|'] + [f"| {d['id']} | {d['task']} | {d['old']} | {d['new']} |"
                                                               for d in diff]
    (out/'diff.md').write_text('\n'.join(md) + '\n')
    forms = sorted({d['form'] for d in diff})
    held = dict(forms=forms, forms_sha256=hashlib.sha256(json.dumps(forms, ensure_ascii=False).encode()).hexdigest(),
                source=str(out))
    bt.write_json(out/'heldout_additions.json', held)
    same = all({k: v for k, v in new[i].items() if k not in ('events', 'rubric')} ==
               {k: v for k, v in by_id[i].items() if k not in ('events', 'rubric')} for i in new)
    manifest = dict(frozen=str(frozen), frozen_sha256=up.COLLISION_C_SHA, base=str(base) if base else None,
                    proposed_sha256=sha(out/'specs_proposed.jsonl'), diff_sha256=sha(out/'diff.jsonl'),
                    replaced_additions=len(diff), by_task=dict(Counter(d['task'] for d in diff)),
                    distinct_texts=len(forms), texts=dict(rounds=infos), by_round=dict(Counter(src.values())),
                    excluded_cells=missing, excluded_reasons=reasons,
                    omission_skipped={i: v for i, v in sorted(skipped.items())},
                    heldout_additions_sha256=sha(out/'heldout_additions.json'),
                    checks=dict(same_fields_except_event_and_rubric=same, cells_replaced=len(cells)),
                    note='new suite version (proposal); the frozen suite is unchanged. heldout_additions.json joins '
                         'the training phrase exclusions via $B3_EVAL_ADDITIONS (build3_collision.context)')
    bt.write_json(out/'excluded_cells.json', dict(cells=missing, reasons=reasons,
                                                  rule='collision_c addition cells without a reviewed non-omission '
                                                       'eval text after the merged rounds (no_accepted_text / '
                                                       'omission_only): frozen text kept, excluded from scoring '
                                                       '(amendment)'))
    bt.write_json(out/'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['prompts', 'show', 'apply', 'eval-suite', 'topup-prompts'])
    parser.add_argument('--only-texted', action='store_true',
                        help='apply: plan with the texted rows only (round 4 batch 2)')
    parser.add_argument('out')
    parser.add_argument('fixplan', nargs='?')
    parser.add_argument('plan_out', nargs='?')
    parser.add_argument('--labels')
    parser.add_argument('--base', help='eval-suite: an eval-confirm proposal directory to build on')
    parser.add_argument('--extra-eval', nargs='+', default=[], metavar='CELL',
                        help='topup-prompts (round 3b): eval cells to resample although accepted')
    parser.add_argument('--rounds', nargs='+', help='apply / eval-suite (round 3): reviewed round dirs in order, '
                                                    'labels in DIR/labels/')
    parser.add_argument('--n', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    a = parser.parse_args()
    if a.action == 'show':
        show(a.out, a.n, a.seed)
        return
    rounds = [(r, None) for r in a.rounds] if a.rounds else None
    if a.action == 'topup-prompts':                             # topup-prompts OUT R1_DIR FIXPLAN_TEXTS
        m = topup_prompts(a.out, a.fixplan, a.plan_out, a.extra_eval)
        print(json.dumps({k: m[k] for k in ('prompts', 'by_split', 'by_origin', 'eval_without_text', 'extra_eval',
                                             'gpu')}, indent=1))
        return
    if a.action == 'eval-suite':
        # eval-suite OUT TEXTS_DIR --labels L [--base DIR]  |  eval-suite OUT --rounds R1 R3 [--base DIR]
        m = eval_suite(a.out, a.fixplan, a.labels, a.base, rounds=rounds)
        print(json.dumps({k: m[k] for k in ('replaced_additions', 'by_task', 'distinct_texts', 'checks', 'by_round',
                                             'excluded_cells', 'proposed_sha256')}, indent=1))
        return
    if a.action == 'apply':
        # apply OUT FIXPLAN PLAN_OUT --labels L  |  apply - FIXPLAN PLAN_OUT --rounds R1 R3
        print(json.dumps(apply(a.out, a.fixplan, a.plan_out, a.labels, rounds=rounds, only_texted=a.only_texted),
                         indent=1))
        return
    m = prompts(a.out, a.fixplan)
    print(json.dumps({k: m[k] for k in ('prompts', 'rows_to_regenerate', 'gpu', 'by_task', 'by_origin')}, indent=1))


if __name__ == '__main__':
    main()
