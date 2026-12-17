"""Build 3 collision fix, round 2 : a confirm-only Qwen3-8B wording round.

The context-fit switch left the confirm pool with few context-free train forms and four eval forms. This round asks
the 8B for confirmations in the situation they are used in: the assistant is explaining an answer aloud and the user
briefly signals that what was just said is right, or matches what they expected (no new content, no object names).
Train and eval have separate prompts, variations and seeds.

Screens (post stage, CPU): length 2-10 words, no digit, no question, the held-out exclusions
(build3_regen.violations / form_blocked), build3_uptake.context_fit context-free, a decisive word
(rtstream.collision.decisive), no stop/wait/repeat/continue wording, not a v4 form of another class, not a v4 or
removed confirm form, dedup (mix_export_eval.normalize) across both pools; train: nearest-held-out distance > 0.2
(frozen held-out confirm forms + reservation); eval: nearest-train distance > 0.2 against every train confirm form
(v4 train pool, the train survivors of this round, the value templates).

Then a blind review sheet of the survivors (train and eval mixed, no split shown, key separate; review_sheet), and
`finalize` builds the final pool from the labels: a form stays only if every labeller answers YES to both questions.
The pool joins: ConfirmCycle (train), the collision_c eval cells (eval), the held-out exclusions (eval).

Subcommands (CPU; source env.sh and scripts/build3_build_env.sh first)
  requests OUT                 OUT/requests.jsonl, OUT/requests.json (sha, GPU estimate)
  finalize OUT LABELS_DIR      OUT/pool/confirm_pool.json (only if the targets are met after review)
  finalize-rounds POOL_OUT --rounds R2 R3 [--whole-pool]   round 3: merge reviewed rounds (labels in R/labels/)
GPU / post stages: analysis.exp02.build3_texts confirm {preflight,generate,post} OUT (scripts/build3_texts.sh).
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zlib

from analysis.exp02 import build3_texts as bt

MODEL = rtpaths.teacher_model()
LINES = 30
REQUESTS = dict(train=16, eval=8)        # 480 + 240 lines; targets after screening: >= 40 train, >= 15 eval
TARGETS = dict(train=40, eval=15)
SHEET_CAP = dict(train=70, eval=30)      # survivors put on the review sheet (seeded order), the rest kept on file
MIN_WORDS, MAX_WORDS = 2, 10
SAMPLING = dict(temperature=1.0, top_p=0.95, max_tokens=1000)
SEED_TAG = 'build3_confirm_words'

PROMPTS = dict(
    train=("A person asked a voice assistant a question. The assistant is now explaining its answer out loud. While "
           "it is talking, the person briefly cuts in to signal that what the assistant just said is right, or that it "
           "matches what they expected.\n\n"
           "Write {n} different short things the person might say at that moment. {variation}\n\n"
           "Rules for every line:\n"
           "- at most 8 words of everyday spoken English;\n"
           "- it only confirms or agrees with what was just said: no new information, no question, no request;\n"
           "- it names no object, person, place, number or topic, so it fits any answer;\n"
           "- it does not ask the assistant to stop, wait, slow down, repeat or go on.\n\n"
           "Write one per line, starting with '- ', and nothing else."),
    eval=("You are writing lines for a listener in a spoken conversation. Someone is hearing a voice assistant work "
          "through the answer to their question. Partway through, they interject to say the assistant has it right, "
          "or that this is what they expected to hear.\n\n"
          "Give {n} different interjections like that. {variation}\n\n"
          "Each must:\n"
          "- be short (8 words or fewer), natural speech;\n"
          "- only confirm what the assistant just said, adding nothing new and asking nothing;\n"
          "- mention no thing, person, place, number or subject, so it works in any answer;\n"
          "- not tell the assistant to stop, wait, repeat or continue.\n\n"
          "One per line, each starting with '- '. Nothing else."))
VARIATIONS = dict(
    train=("Mix very short ones and slightly longer ones.", "Some agree with the reasoning, some with the result.",
           "Some sound relaxed and casual, some more careful.",
           "Some say it matches what they had worked out themselves.",
           "Some start with a short sound like 'mm' or 'oh', some do not.", "Vary the opening word from line to line.",
           "Some sound pleased, some matter-of-fact.", "Some say they thought so too."),
    eval=("Vary how each one begins.", "Include some that say it matches their own result.",
          "Include both terse and fuller ones.", "Include some that sound mildly surprised but agreeing."))
# Round 3 : one eval top-up round (round 2 kept 13 eval forms; 8 requests gave 21 screen survivors, 183
# duplicates). Same eval prompt, new variations and a new seed family; screens as before plus disjointness from every
# round-2 candidate and distance > 0.2 from every train form (incl. the round-2 train survivors) and template.
TOPUP_REQUESTS = 16
TOPUP_VARIATIONS = ("Make each one sound like a different person.", "Some are only three or four words long.",
                    "Some mention that they worked it out the same way.", "Some sound relieved, some confident.",
                    "Avoid starting with 'That's'.", "Some are a little informal, some polite.",
                    "Some say the reasoning matches theirs.", "Use a different verb in each line.")
OTHER_KIND = re.compile(r"\b(stop|wait|hold on|hang on|repeat|again|slow|pause|go on|continue|keep going|carry on|"
                        r"go ahead|next|what about|but)\b", re.I)


def seed(pool, i):
    return zlib.crc32(f'{SEED_TAG}/{pool}/{i}'.encode()) % (1 << 30)


def build_requests():
    jobs = []
    for pool, n in REQUESTS.items():
        for i in range(n):
            text = PROMPTS[pool].format(n=LINES, variation=VARIATIONS[pool][i % len(VARIATIONS[pool])])
            jobs.append(dict(id=f'{pool}/{i:02d}', pool=pool, messages=[dict(role='user', content=text)],
                             enable_thinking=False, sampling=dict(SAMPLING, seed=seed(pool, i))))
    return jobs


def topup_requests():
    jobs = []
    for i in range(TOPUP_REQUESTS):
        text = PROMPTS['eval'].format(n=LINES, variation=TOPUP_VARIATIONS[i % len(TOPUP_VARIATIONS)])
        s = zlib.crc32(f'{SEED_TAG}/topup/eval/{i}'.encode()) % (1 << 30)
        jobs.append(dict(id=f'topup/eval/{i:02d}', pool='eval', messages=[dict(role='user', content=text)],
                         enable_thinking=False, sampling=dict(SAMPLING, seed=s)))
    return jobs


def requests(out, jobs=None, prior=None):
    """OUT/requests.jsonl + requests.json. jobs: default build_requests() (round 2); the top-up passes
    topup_requests() and prior (the round-2 directory: its candidates are screened against)."""
    out = Path(out)
    if (out/'gen/generation.json').exists() or (out/'DONE').exists():
        raise ValueError(f'{out} already has generations')
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs if jobs is not None else build_requests()
    bt.write_rows(out/'requests.jsonl', jobs)
    meta = dict(created_by='analysis.exp02.build3_confirm_words requests', model=MODEL, requests=len(jobs),
                by_pool=dict(Counter(j['pool'] for j in jobs)), lines_per_request=LINES,
                targets_after_screening=TARGETS, sheet_cap=SHEET_CAP,
                sampling=SAMPLING, requests_sha256=bt.sha(out/'requests.jsonl'),
                prior=str(prior) if prior else None,
                prior_screen_log_sha256=bt.sha(Path(prior)/'screen_log.jsonl') if prior else None,
                gpu=bt.estimate(confirm_requests=len(jobs))['confirm'], status='prepared, not run')
    bt.write_json(out/'requests.json', meta)
    return meta


def preflight(out):
    meta = bt.preflight(out, 'requests.jsonl', 'requests.json')
    return dict(requests=meta['requests'], requests_sha256=meta['requests_sha256'], gpu=meta['gpu'])


STUB_TEXT = "- Yes, that's right.\n- Exactly what I expected.\n- Mm, that matches what I got."


def generate(out, *, stub=False, factory=None, clock=None, run=None, prog=None):
    """GPU stage: every request in one batch; OUT/gen/raw.jsonl and generation.json (tmp + rename). run / prog: an
    engine and progress shared with the combined top-up job (build3_topup)."""
    import time
    out = Path(out)
    meta = preflight(out)
    gen = out/'gen'
    gen.mkdir(exist_ok=True)
    jobs = bt.read_rows(out/'requests.jsonl')
    if run is None:
        prog = bt.Progress(gen, len(jobs), bt.LIMIT_S['confirm'] - 30, clock or time.monotonic)
        run = factory() if factory else bt.stub_engine(STUB_TEXT) if stub else bt.engine()
        prog.loaded()
        done0 = 0
    else:
        done0 = prog.log[-1]['done'] if prog.log else 0
    texts = run(jobs)
    prog.step(done0 + len(jobs))
    bt.write_rows(gen/'raw.jsonl', [dict(id=j['id'], pool=j['pool'], seed=j['sampling']['seed'], text=t,
                                         generator=bt.STUB if stub else 'qwen3-8b') for j, t in zip(jobs, texts,
                                                                                                    strict=True)])
    info = dict(n=len(jobs), stub=stub, wall_s=prog.log[-1]['seconds'], load_s=prog.log[-1]['load_s'],
                requests_sha256=meta['requests_sha256'], files={'raw.jsonl': bt.sha(gen/'raw.jsonl')})
    bt.write_json(gen/'generation.json', info)
    return info


# ---------------------------------------------------------------- screens (CPU)

def context():
    from analysis.exp02 import build3_regen as b3r, build3_uptake as up
    from analysis.exp02.mix_export_eval import normalize
    words = b3r.load_wordings()
    ex = b3r.exclusions(words)
    train_v4 = [f for f in words['train']['confirm'] if f not in up.CONFIRM_EVAL_RESERVED]
    held = list(words['heldout_eval']['confirm']) + list(up.CONFIRM_EVAL_RESERVED)
    others = {normalize(f) for pool in words.values() for k, fs in pool.items() if k != 'confirm' for f in fs}
    known = {normalize(f) for pool in words.values() for f in pool['confirm']}
    pools = up.confirm_pools(words, ex)
    return dict(words=words, ex=ex, train_v4=train_v4, held=held, others=others, known=known,
                templates=pools['templates'], train_free=pools['train_free'], normalize=normalize)


def screen_text(text, c):
    """Reasons a candidate fails the class-independent screens (empty = passes)."""
    from analysis.exp02 import build3_regen as b3r, build3_uptake as up
    from rtstream.collision import decisive
    why = []
    n = len(text.split())
    if n > MAX_WORDS:
        why.append('too_long')
    if n < MIN_WORDS:
        why.append('too_short')
    if re.search(r'\d', text):
        why.append('digit')
    if '?' in text:
        why.append('question')
    if b3r.violations(text, text, c['ex']) or b3r.form_blocked(text, c['ex']):
        why.append('excluded')
    if up.context_fit(text)[1] != 'context_free':
        why.append('not_context_free')
    if decisive(text, True) is None:
        why.append('no_decisive_word')
    if OTHER_KIND.search(text):
        why.append('other_kind_wording')
    key = c['normalize'](text)
    if key in c['others']:
        why.append('other_class_form')
    if key in c['known']:
        why.append('v4_confirm_form')
    return why


def prior_of(prior_dir):
    """What a top-up is screened against: every text the earlier round looked at (screen_log.jsonl, normalized) and
    the earlier round's train survivors."""
    from analysis.exp02.mix_export_eval import normalize
    prior_dir = Path(prior_dir)
    log = bt.read_rows(prior_dir/'screen_log.jsonl')
    cand = json.loads((prior_dir/'candidates.json').read_text())
    return dict(seen={normalize(x['text']) for x in log}, train=list(cand['passed']['train']), dir=str(prior_dir))


def screen(raw, c, prior=None):
    """(survivors {pool: [text]}, log rows, counts) from the raw generations. prior (prior_of): texts already seen
    count as duplicates; the earlier train survivors join the eval distance screen."""
    from analysis.exp02 import build3_uptake as up
    from rtstream.p3_wait_pilot import cue_lines
    lines = {p: [] for p in REQUESTS}
    for r in raw:
        lines[r['pool']] += [(r['id'], x) for x in cue_lines(r['text'])]
    seen, log = set((prior or {}).get('seen', ())), []
    counts = {p: Counter() for p in REQUESTS}
    passed = {p: [] for p in REQUESTS}
    near_held = up.nearest(c['held'])
    for pool in ('train', 'eval'):
        if pool == 'eval':
            near_train = up.nearest(list(dict.fromkeys(c['train_v4'] + passed['train'] + (prior or {}).get('train', [])
                                                       + c['templates'])))
        for rid, text in lines[pool]:
            text = text.strip()
            counts[pool]['parsed'] += 1
            why = screen_text(text, c)
            key = c['normalize'](text)
            if key in seen:
                why.append('duplicate')
            seen.add(key)
            if not why and pool == 'train':
                d = near_held(text)
                if d['distance'] <= up.DISTANCE_MIN:
                    why.append('near_heldout')
            if not why and pool == 'eval':
                d = near_train(text)
                if d['distance'] <= up.DISTANCE_MIN:
                    why.append('near_train')
            for w in why:
                counts[pool][w] += 1
            log.append(dict(request=rid, pool=pool, text=text, reasons=why))
            if not why:
                passed[pool].append(text)
                counts[pool]['passed'] += 1
    return passed, log, {p: dict(c_) for p, c_ in counts.items()}


def order_key(text):
    return hashlib.sha256(f'{SEED_TAG}/sheet/{text}'.encode()).hexdigest()


SHEET_INTRO = """Confirm forms for spoken answers (build 3, round 2). Situation: a voice assistant is explaining an \
answer aloud. Partway through, the user briefly cuts in with the line shown. Judge the line on its own; it must fit \
any answer, so it should not name anything."""
QUESTIONS = dict(a='Is this a confirmation of what the assistant just said (it is right, or matches what the user '
                   'expected), adding nothing new?')


def post(out, *, allow_stub=False):
    """CPU stage after DONE: screens -> OUT/candidates.json, screen_log.jsonl; the blind sheet of the survivors
    (up to SHEET_CAP per pool, seeded order) -> OUT/sheet_blind/, key -> OUT/key/key.json. A top-up (requests.json
    prior) is screened against the earlier round."""
    from analysis.exp02 import review_sheet as rs
    out = Path(out)
    info = bt.ready(out, 'requests.json', allow_stub)
    meta = json.loads((out/'requests.json').read_text())
    prior = None
    if meta.get('prior'):
        if bt.sha(Path(meta['prior'])/'screen_log.jsonl') != meta['prior_screen_log_sha256']:
            raise ValueError('prior screen_log.jsonl changed')
        prior = prior_of(meta['prior'])
    raw = bt.read_rows(out/'gen/raw.jsonl')
    c = context()
    passed, log, counts = screen(raw, c, prior)
    bt.write_rows(out/'screen_log.jsonl', log)
    chosen = {p: sorted(passed[p], key=order_key)[:SHEET_CAP[p]] for p in passed}
    cand = dict(passed=passed, on_sheet=chosen, counts=counts, stub=info['stub'],
                targets_after_screening=TARGETS, meets_targets={p: len(passed[p]) >= TARGETS[p] for p in TARGETS},
                existing_train_context_free=c['train_free'], templates=c['templates'],
                raw_sha256=info['files']['raw.jsonl'])
    bt.write_json(out/'candidates.json', cand)
    items = [(dict(text=t), dict(pool=p, text=t)) for p in ('train', 'eval') for t in chosen[p]]
    key = rs.blind_sheet(out, items, title='Confirm forms: blind review', intro=SHEET_INTRO,
                         questions=rs.interjection_questions(**QUESTIONS),
                         render=lambda r: [f"**User cuts in:** {r['text']}"], seed=f'{SEED_TAG}/sheet',
                         meta=dict(prefix='C', candidates_sha256=bt.sha(out/'candidates.json'), stub=info['stub'],
                                   pass_rule='a form stays only if every labeller answers YES to (a) and (b)'))
    return dict(counts=counts, passed={p: len(v) for p, v in passed.items()},
                on_sheet={p: len(v) for p, v in chosen.items()}, meets_targets=cand['meets_targets'],
                sheet=str(out/'sheet_blind/sheet.md'), key=str(out/'key/key.json'), items=key['items'])


def kept_forms(rnd, labels=None):
    """{pool: [text]} kept in one reviewed round (every labeller YES to both questions; labels in LABELS or
    RND/labels/)."""
    from analysis.exp02 import review_sheet as rs
    rnd = Path(rnd)
    key = json.loads((rnd/'key/key.json').read_text())
    if key.get('stub'):
        raise ValueError(f'{rnd}: Stub sheet, never a pool')
    if bt.sha(rnd/'sheet_blind/sheet.jsonl') != key['sheet_sha256']:
        raise ValueError(f'{rnd}: sheet.jsonl changed')
    labels = rs.read_labels(Path(labels) if labels else rnd/'labels', key['key'], key['questions'])
    keep = {i for i in key['key'] if all(all(lab[i].values()) for lab in labels.values())}
    kept = {p: [key['key'][i]['text'] for i in sorted(keep) if key['key'][i]['pool'] == p] for p in ('train', 'eval')}
    return kept, dict(on_sheet=dict(Counter(v['pool'] for v in key['key'].values())),
                      kept={p: len(v) for p, v in kept.items()}, labellers=sorted(labels),
                      sheet_sha256=key['sheet_sha256'], candidates_sha256=key.get('candidates_sha256'))


def finalize_rounds(pool_out, rounds, whole_pool=False):
    """The final pool from one or more reviewed rounds (round 2, then the top-up): POOL_OUT/confirm_pool.json.

    whole_pool : the train target counts the whole train pool (v4 context-free + reviewed + value
    templates), not the reviewed forms alone. Eval: if the reviewed eval forms alone reach the eval target, the two old
    reserved forms are dropped; otherwise they stay. Raises (and writes nothing) below a target."""
    from analysis.exp02 import build3_regen as b3r, build3_uptake as up
    new, per_round = {'train': [], 'eval': []}, []
    for rnd in rounds:
        rnd, lab = rnd if isinstance(rnd, (tuple, list)) else (rnd, None)
        kept, info = kept_forms(rnd, lab)
        per_round.append(dict(dir=str(rnd), **info))
        for p in new:
            new[p] += [t for t in kept[p] if t not in new[p]]
    c = context()
    train = list(dict.fromkeys(c['train_free'] + sorted(new['train'])))
    reserved = [] if len(new['eval']) >= TARGETS['eval'] else list(up.CONFIRM_EVAL_RESERVED)
    pool = dict(train=train, templates=list(c['templates']), eval=reserved + sorted(new['eval']), reserved=reserved)
    counts = dict(train_v4_context_free=len(c['train_free']), train_reviewed=len(new['train']),
                  templates=len(c['templates']), train_whole=len(train) + len(c['templates']),
                  eval_reviewed=len(new['eval']), eval_reserved_kept=len(reserved), eval_total=len(pool['eval']),
                  whole_pool=whole_pool)
    train_n = counts['train_whole'] if whole_pool else counts['train_reviewed']
    short = {k: n for k, n in (('train', train_n), ('eval', counts['eval_total'])) if n < TARGETS[k]}
    if short:
        raise ValueError(f'Below the targets {TARGETS}: {short}; counts {counts}')
    pool['forms_sha256'] = up.pool_digest(pool)
    words = b3r.load_wordings()
    checks = up.confirm_pools(words, b3r.exclusions(words, pool['eval']), pool)['checks']
    pool.update(counts=counts, rounds=per_round, checks=checks,
                removed=dict(dropped=list(up.CONFIRM_DROPPED), train=list(up.CONFIRM_TRAIN_REMOVED),
                             reserved_dropped=[f for f in up.CONFIRM_EVAL_RESERVED if f not in reserved]),
                rule='kept: YES to (a) and (b) from every labeller, per round; train = v4 context-free train forms '
                     '(minus reservation and removals) + reviewed train forms (+ value templates); eval = reviewed '
                     'eval forms, plus the reserved forms only if the reviewed ones miss the eval target')
    pool_out = Path(pool_out)
    pool_out.mkdir(parents=True, exist_ok=True)
    bt.write_json(pool_out/'confirm_pool.json', pool)
    return dict(counts=counts, path=str(pool_out/'confirm_pool.json'),
                file_sha256=bt.sha(pool_out/'confirm_pool.json'), forms_sha256=pool['forms_sha256'])


def finalize(out, labels_dir):
    """Round-2 form: one round, labels in LABELS_DIR, reviewed train forms alone counted (kept for the record)."""
    out = Path(out)
    return finalize_rounds(out/'pool', [(out, labels_dir)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['requests', 'finalize', 'finalize-rounds'])
    parser.add_argument('out')
    parser.add_argument('labels', nargs='?')
    parser.add_argument('--rounds', nargs='+', help='finalize-rounds: reviewed round dirs (labels in DIR/labels)')
    parser.add_argument('--whole-pool', action='store_true', help='train target counts the whole train pool')
    a = parser.parse_args()
    if a.action == 'requests':
        r = requests(a.out)
    elif a.action == 'finalize':
        r = finalize(a.out, a.labels)
    else:
        r = finalize_rounds(a.out, a.rounds, a.whole_pool)
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
