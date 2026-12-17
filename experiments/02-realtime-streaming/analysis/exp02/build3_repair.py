"""Build 3 content repair by continuation (b3rep).

The direct read of the content rows that pass the detector rejects about 27%: mostly replies that take the
interjection up and then re-say or re-solve the original from its first step, or open with an unasked "let's start
over". The repair rule: regenerate from the cut onward. A flagged row keeps its dump up to and including its
take-up sentence; only the continuation after it is regenerated, with a prompt-only cue that is never in the row.

Stages (source env.sh and scripts/build3_build_env.sh first; CPU stages with CUDA_VISIBLE_DEVICES=):
  build3_regen repair-plan OUT --reads DIR... [--extra-reads DIR...] [--gold] [--fix FILE...] [--fix-drop FILE...] [--plan PLAN] [--detect DIR]
      CPU. Flagged rows = rows any reader rejected (later read directory wins per row). Per row: the take-up sentence k
      (build3_uptake.takeup_sentence; corrections: the first sentence with the corrected value), the cut after it,
      the raw dump of the attempt behind the row's current dump, and a splice identity check (the row's own
      continuation spliced at the cut reproduces its raw dump). OUT/plan.jsonl (every flagged row and its class),
      OUT/sources.jsonl.gz (current cleaned + raw dump of each continuation row), OUT/full_retry/ (build3_regen
      fix-plan format), OUT/repair_plan.json (counts per part / kind / class, input shas, reads, code commit).
  build3_regen repair-prompts OUT
      CPU. OUT/prompts.jsonl: per continuation row the teacher's own reply request at the cut (rtstream.teacher
      Teacher.prompt on the episode state rebuilt from the raw dump: system prompt, earlier parts, the interjection
      turn with the teacher's cues) with the reply tokens up to the cut as the assistant's partial turn, plus the
      prompt-only repair cue (CUE / CUE_CORR) at the end of the user turn. OUT/prompts.json.
  build3_regen repair-generate OUT [--stub] [--limit N | --ids FILE]
      GPU (B3_REPAIR_ALLOCATED=1 unless --stub). Qwen3-8B teacher (collision_fix.teacher), max_tokens 512, stop at
      <|im_end|>; attempt 1 greedy, attempts 2..3 sampled with the teacher's reply parameters and a new recorded seed
      (crc32('<row id>|b3rep|<attempt>')), only for rows whose previous attempt failed the repair-rows check.
      OUT/gen/: attempt_K.jsonl and check_K.jsonl per attempt (tmp + rename; a finished attempt is reused on a
      rerun), progress.json per chunk of 128 prompts, projection.json after the first chunk and after each attempt
      ($B3_REGEN_BUDGET_H stop: STOPPED_BUDGET_*.json blocks a rerun under the same budget), generation.json.
  build3_regen repair-rows OUT [--allow-stub]
      CPU. Splice (the raw dump replayed through the EpisodeMachine to the cut, then the generated continuation,
      [end] and the teacher's closing [sleep]: the timing the simulator gives the same tokens), the same cleaning
      a regenerated dump gets (collision_rows.clean_attempt), then the check: clean, the kept prefix token-identical to
      the row's dump up to the cut, judge accept with the re-solve rule, no cue leak (p2_filter.cue_leak and the
      repair cue's own phrases), a non-empty continuation that ends (<|im_end|>). OUT/repaired.jsonl (cleaned dumps in
      the fix-dump format: spec.fix (origin, row_id), spec.repair (cut, attempt, seed, cue_sha256, ...)),
      OUT/shards/000/{cleaned,raw}.jsonl.gz (every attempt; the raw dumps serve the length match through
      build3_collision.fix_raw_dumps), OUT/still_failing.jsonl and OUT/still_failing_plan/ (fix-plan format),
      OUT/repair.json. Refuses stub generations unless --allow-stub.
  build3_regen repair-show OUT [--n 10] [--seed S]
      CPU. OUT/show_<seed>.md: per sampled repaired row the interjection, the kept reply up to the cut, the new
      continuation (marked) and the old continuation.
The build consumes OUT/repaired.jsonl as the LAST --fix file (a later file wins on a row id); resume-prompts --fix too.
"""
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
import zlib

from analysis.exp02 import build3_regen as b3r

CUE = 'You already said: "{before}". Continue from where you stopped; don\'t repeat those steps.'
CUE_CORR = ('You already said: "{before}". Continue with the corrected value from the first step that uses it; '
            'don\'t repeat the steps before it.')
# The repair cue's own wording: a reply that speaks it leaks the cue (p2_filter.cue_leak reads only rtstream.teacher).
CUE_PHRASES = ('you already said', 'continue from where you stopped', "don't repeat those steps",
               'continue with the corrected value', 'from the first step that uses it', "don't repeat the steps before it")
HEAD_REASONS = ('excuse', 'ignored', 'no_new_value')    # a usable take-up head has none of these
ATTEMPTS = 3
MAX_TOKENS = 512
TEACHER_MAX_LEN = 16384      # collision_fix.teacher: rtstream.teacher.Teacher's default max_model_len
CHUNK = 128
SEED_TAG = 'b3rep'
RETRY = 2                     # full-retry seed family: build3_regen.sample_seed 'b3fix-retry2'
FAIL_GUESS = .5               # attempt failure share assumed by the first projection (re-projected after each attempt)
REPLY_PARAMS = dict(temperature=.7, top_p=.8, top_k=20)    # the teacher's reply sampling (build3_regen.run_shard)
STUB = 'stub'
STUB_TEXT = ' Then we keep going from where we stopped, and that completes the stub continuation.'
ALLOC_ENV = 'B3_REPAIR_ALLOCATED'
_ID = re.compile(r'^\{"id":\s*"([^"]+)"')
CLOSERS = ' \t\n"\'”’)]*'


class SpliceError(ValueError):
    pass


def sha(path):
    return b3r.sha(path)


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows, *, gz=False):
    """tmp + rename."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    opener = gzip.open if gz else open
    with opener(tmp, 'wt') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, separators=(',', ':')), file=f)
    tmp.replace(path)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + '\n')
    tmp.replace(path)


def code_record():
    return dict(git_head=b3r.git_head(), module_sha256=sha(Path(__file__)),
                uptake_sha256=sha(Path(__file__).with_name('build3_uptake.py')))


def stratum(r):
    return f"{r['part']}/{r['kind']}"


# ---------------------------------------------------------------- reads

def load_reads(dirs, extra=()):
    """row id -> read row (part, kind, first, second, verdict, read) over the read directories in order; a later
    directory replaces an earlier one per row (e.g. a correction-only re-read supersedes the corrections of the main
    read). A directory's rows come from its read_verdicts.jsonl (read-merge output, checked against merge.json), else
    they are merged in memory from key/ and labels/ (build3_read.merge_reads). A row's verdict is REJECT if any reader
    rejected it (double reads included).
    extra: further read directories (second / third reads, decoys included) that only add rejects: a REJECT there
    flags the row (recorded in the row's 'extra'), an ACCEPT never clears an earlier reject. Every extra row must be a
    row of the main reads."""
    from analysis.exp02 import build3_read as rd
    out, files = {}, []
    nmain = len(list(dirs))
    for n, d in enumerate([*dirs, *extra]):
        d = Path(d)
        is_extra = n >= nmain
        man = json.loads((d/'manifest.json').read_text())
        if (d/'read_verdicts.jsonl').is_file():
            m = json.loads((d/'merge.json').read_text())
            if sha(d/'read_verdicts.jsonl') != m['read_verdicts_sha256']:
                raise ValueError(f'{d}/read_verdicts.jsonl changed since read-merge')
            rows, how, labels = list(read_rows(d/'read_verdicts.jsonl')), 'read_verdicts', m['labels_sha256']
        else:
            rows, lf = rd.merge_reads(d, d/'labels')
            how, labels = 'merged_from_labels', {n: sha(p) for n, p in sorted(lf.items())}
        for r in rows:
            labs = [r['first']] + ([r['second']] if r.get('second') else [])
            if (r['verdict'] == 'REJECT') != ('REJECT' in labs):
                raise ValueError(f"{d}: {r['id']} verdict {r['verdict']} disagrees with its reads {labs}")
            prev = out.get(r['id'])
            if is_extra:
                if prev is None:
                    raise ValueError(f"{d}: {r['id']} is not a row of the main reads")
                if prev['part'] != r['part'] or prev['kind'] != r['kind']:
                    raise ValueError(f"{d}: {r['id']} is {r['part']}/{r['kind']} there, {prev['part']}/{prev['kind']} "
                                     'in the main reads')
                if r['verdict'] == 'REJECT':
                    out[r['id']] = dict(prev, verdict='REJECT', extra=[*(prev.get('extra') or []), str(d)])
                continue
            out[r['id']] = dict(r, read=str(d), superseded=prev['read'] if prev else None)
        files.append(dict(dir=str(d), role='extra' if is_extra else 'main', how=how, rows=len(rows),
                          rejects=sum(r['verdict'] == 'REJECT' for r in rows),
                          key_sha256=man['key_sha256'], labels_sha256=labels, verdicts=man.get('verdicts'),
                          verdicts_sha256=man.get('verdicts_sha256')))
    return out, files


def read_views(files, ids):
    """row id -> the reply text the readers saw (the verdicts file the read sheets were made from), for the rows in
    `ids`, from the latest read that covers each row; rows whose verdicts file is missing or changed are absent."""
    out, owner = {}, {}
    for f in files:
        p = Path(f['verdicts']) if f.get('verdicts') else None
        if p is None or not p.is_file() or sha(p) != f['verdicts_sha256']:
            continue
        for v in read_rows(p):
            if v['id'] in ids:
                out[v['id']] = v['view']['reply']
                owner[v['id']] = f['dir']
    return out, owner


# ---------------------------------------------------------------- the cut

def sentence_spans(text):
    """[(start, end)] character spans of build3_uptake.sentences(text) in text (end: just after the punctuation)."""
    from analysis.exp02 import build3_uptake as up
    spans, pos = [], 0
    for m in re.finditer(r'(?<=[.!?])\s+', text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    spans = [(a, b) for a, b in spans if text[a:b].strip()]
    if [text[a:b].strip() for a, b in spans] != up.sentences(text):
        raise ValueError('sentence spans differ from build3_uptake.sentences')
    return spans


def takeup(v, kind, spec):
    """(k, found) for a content row view: build3_uptake.takeup_sentence for new_question / addition; for a
    correction, the first sentence that carries the corrected value."""
    from analysis.exp02 import build3_uptake as up
    ss = up.sentences(v['reply'])
    if kind == 'correction':
        new = spec.get('new', spec.get('N2'))
        k = next((i for i, s in enumerate(ss) if new is not None and up.has_value(s, new)), None)
        return (0, False) if k is None else (k, True)
    return up.takeup_sentence(ss, up.interjection_terms(v['interjection'], kind), v['interjection'])


def cut_of(d, kind, tok):
    """The repair cut of a cleaned content dump: (dict(cut, j, takeup, sentences, prefix_ids, prefix_text,
    old_text, before, interjection), None) or (None, reason). The cut follows the take-up sentence k of the reply after
    the interjection (the episode's last reply span, the only non-empty one after the first): cut = the dump index of
    the first reply token after sentence k (a token that also holds text after the sentence end may hold only
    whitespace or closing quotes / brackets). Refused: no explicit take-up sentence, k the reply's last sentence, a
    head (sentences 0..k) with an excuse / ignored / no_new_value reason, an unasked start-over in the head
    (new_question / addition)."""
    from analysis.exp02 import build3_uptake as up
    from analysis.exp02.collision_metrics import replies
    spec = d['spec']
    spans = replies(d, tok.decode)
    later = [s for s in spans[1:] if s['text']]
    if not later:
        return None, 'no_reply_after'
    if len(later) != 1 or later[0] is not spans[-1]:
        return None, 'multi_span'
    sp = spans[-1]
    v = up.view(d, tok)
    if v['reply'] != sp['text']:
        return None, 'view_mismatch'
    ss = up.sentences(v['reply'])
    k, found = takeup(v, kind, spec)
    if not found:
        return None, 'no_takeup'
    if k >= len(ss) - 1:
        return None, 'takeup_is_last'
    _, reasons, _ = up.judge(dict(v, reply=' '.join(ss[:k + 1])), kind, spec)
    bad = [r for r in reasons if r in HEAD_REASONS]
    if bad:
        return None, 'head_' + '+'.join(bad)
    if kind != 'correction' and not up.asked_rewalk(v['interjection']) and any(
            up.STARTOVER.search(s) for s in ss[:k + 1]):
        return None, 'startover_in_head'
    ids = [d['ids'][i] for i in sp['content']]
    full = tok.decode(ids)
    lead = len(full) - len(full.lstrip())
    target = lead + sentence_spans(v['reply'])[k][1]
    j = None
    for n in range(1, len(ids) + 1):
        kept = tok.decode(ids[:n])
        if len(kept) >= target:
            j = n
            break
    if j is None or j >= len(ids):
        return None, 'takeup_is_last'
    kept = tok.decode(ids[:j])
    if not full.startswith(kept) or kept[target:].strip(CLOSERS):
        return None, 'cut_inside_token'
    if not tok.decode(ids[j:]).strip():
        return None, 'takeup_is_last'
    return dict(cut=sp['content'][j], j=j, takeup=k, sentences=len(ss), prefix_ids=ids[:j], prefix_text=kept,
                old_text=tok.decode(ids[j:]), before=v['before'], interjection=v['interjection'],
                asked=up.asked_rewalk(v['interjection'])), None


# ---------------------------------------------------------------- raw dumps of the current versions

def run_dirs(path):
    """Directories holding cleaned.jsonl.gz + raw.jsonl.gz of a run: its shards (sorted), or the directory itself."""
    p = Path(path)
    if (p/'shards').is_dir():
        return sorted(s for s in (p/'shards').iterdir()
                      if (s/'cleaned.jsonl.gz').is_file() and (s/'raw.jsonl.gz').is_file())
    return [p] if (p/'cleaned.jsonl.gz').is_file() and (p/'raw.jsonl.gz').is_file() else []


def candidate_dirs(rid, part, fx, plan):
    """Where the attempt behind a row's current dump was generated: its fix run (build3_collision.fix_run_dir of the
    fix file that holds it), else the bank regen / pilot2 (bank) or the step-4 regen / pilot (partner)."""
    from analysis.exp02 import build3_collision as bc
    if fx is not None and rid in fx['dumps']:
        run = bc.fix_run_dir(fx['source'][rid])
        return run_dirs(run) if run else []
    if part == 'bank':
        return run_dirs(b3r.FIX/'regen') + run_dirs(b3r.FIX/'pilot2')
    return run_dirs(Path(plan)/'regen') + run_dirs(Path(plan)/'pilot')


def find_raw(want):
    """want: row id -> (dump digest, run dirs). Returns row id -> (raw dump, ref): the cleaned record of that id whose
    dump has the digest, then the raw record with the same (id, attempt) in the same directory."""
    from analysis.exp02 import build3_collision as bc
    by_dir = defaultdict(dict)
    for rid, (digest, dirs) in want.items():
        for dd in dirs:
            by_dir[Path(dd)][rid] = digest
    found = {}
    for dd in sorted(by_dir):
        todo = {r: g for r, g in by_dir[dd].items() if r not in found}
        if not todo:
            continue
        hit = {}
        with gzip.open(dd/'cleaned.jsonl.gz', 'rt') as f:
            for line in f:
                m = _ID.match(line)
                if not m or m[1] not in todo or m[1] in hit:
                    continue
                r = json.loads(line)
                if r.get('dump') and bc.dump_digest(r['dump']) == todo[r['id']]:
                    hit[r['id']] = (int(r['attempt']), r.get('sample_seed'))
        if not hit:
            continue
        with gzip.open(dd/'raw.jsonl.gz', 'rt') as f:
            for line in f:
                m = _ID.match(line)
                if not m or m[1] not in hit or m[1] in found:
                    continue
                r = json.loads(line)
                if int(r['attempt']) == hit[r['id']][0]:
                    found[r['id']] = (r['dump'], dict(dir=str(dd), attempt=int(r['attempt']),
                                                       sample_seed=r.get('sample_seed')))
    return found


# ---------------------------------------------------------------- splice (the simulator's timing)

def splice(raw, cut, cont, ctx):
    """The raw dump the simulator writes when the teacher's reply continues with `cont` at raw index `cut` and then
    closes. The raw dump's model tokens from its first [r] up to the cut are replayed through the EpisodeMachine on
    the dump's own spec (build3_collision.replay_from_reply: the identity replay reproduces a raw dump token for
    token), the replay must equal the dump up to the cut, and no user input may remain after it (no arrival or
    event pending); then the machine takes cont (one clock step per token), [end] and the plain [sleep] the teacher
    writes after its last reply, until the episode ends (the environment tokens, e.g. <now s>, come from the
    machine). Returns a new raw dump (ids, roles, clock_at, kinds, events, clock, done, arrivals, the last part's
    reply text updated; everything before the cut is the dump's own)."""
    from analysis.exp02 import build3_collision as bc
    from analysis.exp02.collision_phase1 import T
    I, tok = ctx['I'], ctx['tok']
    if not 0 < cut < len(raw['ids']) or raw['roles'][cut] != 'model':
        raise SpliceError('cut_not_model')
    try:
        m, first = bc.replay_from_reply(raw, raw['spec'], ctx, upto=cut)
    except bc.ReplayError as err:
        raise SpliceError(f'replay_{err}') from err
    m.pending_env()
    n, k = m.tl.prompt_len, first['i']
    if not k < cut:
        raise SpliceError('cut_before_reply')
    got = (raw['ids'][:k] + m.tl.ids[n:], raw['roles'][:k] + m.tl.roles[n:], raw['clock_at'][:k] + m.tl.clock_at[n:])
    if got != (raw['ids'][:cut], raw['roles'][:cut], raw['clock_at'][:cut]) or m.tl.clock != raw['clock_at'][cut]:
        raise SpliceError('replay_diverged')
    if m.nxt < len(m.arrivals) or m.pending_events:
        raise SpliceError('input_after_cut')
    if m.seg != I.r or m.done:
        raise SpliceError('cut_outside_reply')
    for t in cont:
        if t >= T:
            raise SpliceError('marker_in_continuation')
        m.pending_env()
        if m.done:
            raise SpliceError('episode_ended')
        m.on_model(t)
    m.pending_env()
    if m.done:
        raise SpliceError('episode_ended')
    m.on_model(I.end)
    m.pending_env()
    for _ in range(64):
        if m.done:
            break
        m.on_model(I.sleep)
        m.pending_env()
    if not m.done:
        raise SpliceError('not_done')
    ids, roles = raw['ids'][:k] + m.tl.ids[n:], raw['roles'][:k] + m.tl.roles[n:]
    kinds = list(raw['kinds'][:cut])
    for i in range(cut, len(ids)):
        kinds.append(None if roles[i] != 'model' else ('reply' if ids[i] < T else 'marker'))
    start = raw['clock_at'][k]
    out = copy.deepcopy({key: v for key, v in raw.items() if key not in ('ids', 'roles', 'clock_at', 'kinds')})
    out.update(ids=ids, roles=roles, clock_at=raw['clock_at'][:k] + m.tl.clock_at[n:], kinds=kinds,
               events=[list(e) for e in raw['events'] if e[1] < start] + [list(e) for e in m.tl.events],
               clock=m.tl.clock, done=bool(m.done), arrivals=[[a.step, a.utt, a.idx, len(a.ids), a.onset]
                                                              for a in m.arrivals],
               synthetic_sleep=[p for p in raw.get('synthetic_sleep', []) if p < cut])
    if out.get('parts'):
        from analysis.exp02.collision_metrics import replies
        last = replies(dict(ids=ids, roles=roles, clock_at=out['clock_at']), tok.decode)[-1]
        out['parts'][-1]['reply'] = tok.decode([ids[i] for i in last['content']])
    return out


def same_dump(a, b, keys=('ids', 'roles', 'clock_at', 'kinds', 'events', 'clock', 'done', 'arrivals')):
    """The fields that differ between two raw dumps (JSON-normalised)."""
    norm = lambda x: json.loads(json.dumps(x))       # noqa: E731 (tuples -> lists)
    return [k for k in keys if norm(a.get(k)) != norm(b.get(k))]


def raw_cut_of(raw, d, plan_cut, tok):
    """The raw index of a cleaned dump's cut: the j-th reply token of the raw dump's last reply span, if the raw span
    holds the same reply tokens as the cleaned span up to the cut. (cut, None) or (None, reason)."""
    from analysis.exp02.collision_metrics import replies
    sr, sc = replies(raw, tok.decode), replies(d, tok.decode)
    if len(sr) != len(sc):
        return None, 'raw_spans_differ'
    rc, cc = sr[-1]['content'], sc[-1]['content']
    j = plan_cut['j']
    if len(rc) <= j or [raw['ids'][i] for i in rc[:j]] != [d['ids'][i] for i in cc[:j]]:
        return None, 'raw_prefix_differs'
    if raw.get('parts') and raw['parts'][-1]['reply'] != tok.decode([raw['ids'][i] for i in rc]):
        return None, 'parts_mismatch'
    return rc[j], None


def old_continuation(raw, raw_cut, tok):
    from analysis.exp02.collision_metrics import replies
    sp = replies(raw, tok.decode)[-1]
    return [raw['ids'][i] for i in sp['content'] if i >= raw_cut]


# ---------------------------------------------------------------- stage 1: plan

def fix_record(cur, part, rid):
    """spec.fix for a repaired row: the current fix record (a fix dump's), else a new one for an original row."""
    f = dict(cur.get('fix') or dict(verdict='reject', reasons=['direct_read'], text=cur['events'][0]['text'],
                                    pending_text=False))
    if f.get('row_id', rid) != rid or f.get('origin', part) != part:
        raise ValueError(f'{rid}: fix record names {f.get("row_id")} / {f.get("origin")}')
    f.update(origin=part, row_id=rid)
    return f


def load_gold_verdicts(path):
    """build3_gold score verdicts.jsonl -> row id -> dict(verdict, reference, task), current rows only."""
    out = {}
    for r in read_rows(Path(path)):
        if r.get('origin') == 'current':
            out[r['id']] = dict(verdict=r['verdict'], reference=r.get('reference'), task=r.get('task'))
    if not out:
        raise ValueError(f'{path}: no current-row gold verdicts')
    return out


def retry_spec(cur, part, rid, reason, gold_ref=None):
    """One more full regen spec for a row (build3_regen.fix_spec; the texted interjection, if any, is kept)."""
    s = b3r.fix_spec({k: v for k, v in cur.items() if k != 'repair'}, part,
                     dict(verdict='reject', reasons=['direct_read', reason]))
    old = cur.get('fix') or {}
    if old.get('texted'):
        s['fix'].update(texted=True, old_text=old['old_text'])
    s['fix'].update(retry=RETRY, row_id=rid, repair_reason=reason)
    gold_ref = gold_ref or (cur.get('fix') or {}).get('gold_ref')
    if gold_ref not in (None, ''):
        s['fix']['gold_ref'] = str(gold_ref)
    return s


def detect_dir_of(files, detect=None):
    if detect:
        return Path(detect)
    for f in files:
        if f.get('verdicts') and (Path(f['verdicts']).parent/'verdicts.jsonl').is_file():
            return Path(f['verdicts']).parent
    return None


def write_retry_plan(dest, specs, detect_dir, extra):
    """The full-retry rows in the build3_regen fix-plan format (run by `build3_regen run fix DEST`)."""
    if not specs:
        return None
    if detect_dir is None:
        raise ValueError('full retry rows need a detect directory (--detect) for the fix-plan projection')
    cells = defaultdict(Counter)
    for s in specs:
        cells[f"{s['fix']['origin']}/{s['probe']}"]['full_retry'] += 1
        cells[f"{s['fix']['origin']}/{s['probe']}"][s['fix']['repair_reason']] += 1
    plan = b3r.write_fix_plan(dest, specs, [], dict(by_cell={k: dict(c) for k, c in sorted(cells.items())}),
                              detect_dir, extra=extra)
    return dict(dir=str(dest), rows=len(specs), gpu_h=plan['projection']['full_regen_gpu_h'],
                partners_sha256=plan['files']['partners.jsonl'])


def repair_plan(out, reads, fix=(), fix_drop=(), plan=None, detect=None, ctx=None, dumps=None, extra_reads=(),
                gold=False):
    """Stage 1 (CPU). ctx / dumps (row id -> (part, cleaned dump)): test injection only."""
    from analysis.exp02 import build3_collision as bc, build3_uptake as up
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is not empty')
    plan = Path(plan) if plan else up.PLAN
    ctx = ctx or bc.context()
    tok = ctx['tok']
    read, files = load_reads(reads, extra_reads)
    fx = bc.load_fix_set(fix, fix_drop) if (fix or fix_drop) else None
    if dumps is None:
        dumps = {d['spec']['id']: (part, d) for part, d in up.content_dumps(plan, list(fix))}
    gv = load_gold_verdicts(gold) if gold not in (None, False, True) else {}
    drops = fx['drops'] if fx is not None else set()
    if gv:
        # (build3_gold verdicts): wrong / missing final answers (extraction against the adjudicated
        # reference) are flagged for repair; drop_* rows (ill-posed, ambiguous, no reference) are dropped.
        for rid, r in list(read.items()):
            g = gv.get(rid)
            if g is None or rid in drops:
                continue
            if g['verdict'].startswith('drop_') or (r['verdict'] == 'ACCEPT' and g['verdict'] in ('wrong', 'missing')):
                read[rid] = dict(r, verdict='REJECT', gold=g['verdict'])
    elif gold:
        # rows every reader accepted whose final answer misses the gold (build3_uptake.gold_reason) are
        # flagged too, as continuation repairs where the take-up head is usable.
        for rid, r in list(read.items()):
            if r['verdict'] == 'ACCEPT' and rid in dumps and rid not in drops:
                d = dumps[rid][1]
                why = up.gold_reason(up.view(d, tok), d['spec'])
                if why:
                    read[rid] = dict(r, verdict='REJECT', gold=why)
    flagged = sorted(rid for rid, r in read.items() if r['verdict'] == 'REJECT')
    views, view_owner = read_views(files, set(flagged))
    rows, todo = [], {}
    for rid in flagged:
        r = read[rid]
        row = dict(id=rid, part=r['part'], kind=r['kind'], read=r['read'], first=r['first'], second=r.get('second'),
                   extra=r.get('extra'), gold=r.get('gold'))
        if fx is not None and rid in fx['drops']:
            rows.append(dict(row, cls='skip', reason='drop_listed'))
            continue
        if str(r.get('gold') or '').startswith('drop_'):
            rows.append(dict(row, cls='skip', reason='gold_' + r['gold']))
            continue
        g = gv.get(rid)
        if g and g['task'] == 'corr' and g['reference'] not in (None, 'None'):
            row['gold_ref'] = g['reference']
        if rid not in dumps:
            raise ValueError(f'{rid}: read row with no current content dump')
        part, d = dumps[rid]
        if part != r['part'] or d['spec']['probe'] != r['kind']:
            raise ValueError(f'{rid}: read says {r["part"]}/{r["kind"]}, the dump is {part}/{d["spec"]["probe"]}')
        row.update(origin=part, content_sha256=bc.dump_digest(d), fixed='fix' in d['spec'])
        v = up.view(d, tok)
        if rid in views and views[rid] != v['reply']:
            rows.append(dict(row, cls='skip', reason='stale_read', read_view=view_owner[rid]))
            continue
        row['read_view_checked'] = rid in views
        c, why = cut_of(d, r['kind'], tok)
        if c is None:
            rows.append(dict(row, cls='full_retry', reason=why))
            continue
        row.update(cut=c['cut'], j=c['j'], takeup=c['takeup'], sentences=c['sentences'], asked=c['asked'],
                   kept_text=c['prefix_text'], prefix_ids=c['prefix_ids'], before=c['before'],
                   interjection=c['interjection'], old_text=c['old_text'])
        rows.append(row)
        todo[rid] = row
    found = find_raw({rid: (bc.dump_digest(dumps[rid][1]), candidate_dirs(rid, row['part'], fx, plan))
                      for rid, row in todo.items()})
    sources = []
    for rid, row in todo.items():
        d = dumps[rid][1]
        if rid not in found:
            row.update(cls='full_retry', reason='no_raw')
            continue
        raw, ref = found[rid]
        raw_cut, why = raw_cut_of(raw, d, row, tok)
        if raw_cut is None:
            row.update(cls='full_retry', reason=why)
            continue
        try:
            same = splice(raw, raw_cut, old_continuation(raw, raw_cut, tok), ctx)
            bad = same_dump(same, raw)
        except SpliceError as err:
            bad = [str(err)]
        if bad:
            row.update(cls='full_retry', reason='splice_identity_' + '+'.join(bad))
            continue
        row.update(cls='continuation', reason='takeup_present', raw_cut=raw_cut, raw_ref=ref)
        sources.append(dict(id=rid, part=row['part'], kind=row['kind'], cleaned=d, raw=raw, raw_ref=ref))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out/'plan.jsonl', rows)
    write_rows(out/'sources.jsonl.gz', sources, gz=True)
    detect_dir = detect_dir_of(files, detect)
    specs = [retry_spec(dumps[r['id']][1]['spec'], r['part'], r['id'], r['reason'], r.get('gold_ref'))
             for r in rows if r['cls'] == 'full_retry']
    retry = write_retry_plan(out/'full_retry', specs, detect_dir,
                             dict(repair=str(out), repair_rule='b3rep plan: flagged rows without a usable take-up head'))
    counts = defaultdict(Counter)
    for r in rows:
        counts[stratum(r)]['flagged'] += 1
        counts[stratum(r)][r['cls']] += 1
        counts[stratum(r)][f"{r['cls']}/{r['reason']}"] += 1
    result = dict(
        rows=len(rows), flagged=len(flagged), read_rows=len(read),
        gold_flagged=dict(Counter(f"{stratum(r)}/{r['gold']}" for r in rows if r.get('gold'))),
        classes=dict(Counter(r['cls'] for r in rows)), reasons=dict(Counter(f"{r['cls']}/{r['reason']}" for r in rows)),
        counts={k: dict(sorted(c.items())) for k, c in sorted(counts.items())},
        reads=files, fix_set=bc.fix_set_record(fx), plan=str(plan),
        inputs={str(p): sha(p) for p in [*map(Path, fix), *map(Path, fix_drop),
                                          plan/'regen/accepted.jsonl', b3r.FIX/'regen/accepted.jsonl'] if p.is_file()},
        detect=str(detect_dir) if detect_dir else None, full_retry=retry,
        files=dict(plan=sha(out/'plan.jsonl'), sources=sha(out/'sources.jsonl.gz')),
        rule=dict(flagged='REJECT by any reader (double reads included); a later --reads directory wins per row; '
                          '--extra-reads directories only add rejects; --gold: reader-accepted rows failing '
                          'build3_uptake.gold_reason',
                  cut='after the take-up sentence k (build3_uptake.takeup_sentence; corrections: the first sentence '
                      'with the corrected value)', head=f'judge on sentences 0..k has none of {HEAD_REASONS}; no '
                      'unasked start-over in the head', continuation='a raw dump of the current version whose '
                      'own continuation spliced at the cut reproduces it (splice identity)'),
        code=code_record())
    write_json(out/'repair_plan.json', result)
    return result


def load_plan_out(out):
    out = Path(out)
    meta = json.loads((out/'repair_plan.json').read_text())
    for name, f in (('plan', 'plan.jsonl'), ('sources', 'sources.jsonl.gz')):
        if sha(out/f) != meta['files'][name]:
            raise ValueError(f'{out/f} changed since repair-plan')
    return meta


def load_sources(out):
    return {s['id']: s for s in read_rows(Path(out)/'sources.jsonl.gz')}


# ---------------------------------------------------------------- stage 2: prompts

def cue_text(kind, before):
    return (CUE_CORR if kind == 'correction' else CUE).format(before=' '.join((before or '').split()))


def repair_leak(text):
    low = re.sub(r'\s+', ' ', (text or '').lower().replace('’', "'"))
    return any(p in low for p in CUE_PHRASES)


def teacher_prompt(raw, prefix_ids, tok):
    """The teacher's reply request at the cut: rtstream.teacher.Teacher.prompt(e, 'reply') on the episode state
    rebuilt from the raw dump (its parts: user text, thought and reply of every part; the last part's reply = the
    reply tokens up to the cut; the collision decisions; e.resume, as for the reply after an interjection)."""
    from rtstream import teacher as T
    from rtstream.format import Ids
    t = T.Teacher.__new__(T.Teacher)
    t.tok, t.I = tok, Ids.of(tok)
    spec = raw['spec']
    e = T.TeacherEpisode(spec=spec, m=None, unit_meta={}, case=spec.get('case'))
    enc = lambda s: tok.encode(s, add_special_tokens=False) if s else []      # noqa: E731
    parts = raw['parts']
    e.parts = [T.Part(user=p['user'], think=enc(p['think']), reply=enc(p['reply']), think_closed=True)
               for p in parts[:-1]]
    last = parts[-1]
    e.parts.append(T.Part(user=last['user'], think=enc(last['think']), reply=list(prefix_ids), think_closed=True))
    decisions = raw.get('decisions') or []
    e.decisions = {i + 1: dict(r) for i, r in enumerate(decisions)}
    e.utt_text = {0: ' '.join(p['user'] for p in parts[:-1]), **{i + 1: r.get('text', '') for i, r in
                                                                  enumerate(decisions)}}
    e.resume, e.event_turn, e.main_done, e.answered = True, True, True, False
    return t.prompt(e, 'reply')


ASSISTANT_OPEN = '<|im_end|>\n<|im_start|>assistant\n'


def with_cue(prompt, cue):
    """The cue at the end of the last user turn (after the teacher's own cues)."""
    i = prompt.rfind(ASSISTANT_OPEN)
    if i < 0:
        raise ValueError('no assistant turn in the prompt')
    return prompt[:i] + '\n\n' + cue + prompt[i:]


def repair_prompts(out, ctx=None):
    """Stage 2 (CPU)."""
    from analysis.exp02 import build3_collision as bc
    from rtstream import teacher as T
    out = Path(out)
    for f in (out/'prompts.jsonl', out/'gen'):
        if f.exists():
            raise ValueError(f'{f} exists: repair-prompts never overwrites')
    meta = load_plan_out(out)
    ctx = ctx or bc.context()
    tok = ctx['tok']
    plan = {r['id']: r for r in read_rows(out/'plan.jsonl') if r['cls'] == 'continuation'}
    sources = load_sources(out)
    prompts, skipped = [], []
    for rid in sorted(plan):
        r, src = plan[rid], sources[rid]
        if bc.dump_digest(src['cleaned']) != r['content_sha256']:
            raise ValueError(f'{rid}: source dump differs from the plan')
        base = teacher_prompt(src['raw'], r['prefix_ids'], tok)
        if not base.endswith('</think>\n\n' + tok.decode(r['prefix_ids'])):
            raise ValueError(f'{rid}: the teacher prompt does not end with the kept reply')
        cue = cue_text(r['kind'], r['before'])
        text = with_cue(base, cue)
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) + MAX_TOKENS > TEACHER_MAX_LEN - T.CTX_MARGIN:      # the teacher's context guard
            skipped.append(dict(id=rid, part=r['part'], kind=r['kind'], reason='too_long', prompt_tokens=len(ids)))
            continue
        prompts.append(dict(id=rid, part=r['part'], kind=r['kind'], cut=r['cut'], raw_cut=r['raw_cut'],
                            prefix_ids=r['prefix_ids'], prefix_text=r['kept_text'], cue=cue, cue_sha256=text_sha(cue),
                            prompt=text, prompt_sha256=text_sha(text), prompt_token_ids=ids,
                            content_sha256=r['content_sha256']))
    write_rows(out/'prompts.jsonl', prompts)
    write_rows(out/'prompts_skipped.jsonl', skipped)
    result = dict(prompts=len(prompts), skipped=len(skipped), cells=dict(Counter(stratum(p) for p in prompts)),
                  prompts_sha256=sha(out/'prompts.jsonl'), plan_sha256=meta['files']['plan'],
                  sources_sha256=meta['files']['sources'], max_tokens=MAX_TOKENS,
                  cue=dict(default=CUE, correction=CUE_CORR, where='end of the last user turn (prompt-only)'),
                  code=code_record())
    write_json(out/'prompts.json', result)
    return result


def load_prompts(out):
    out = Path(out)
    meta = json.loads((out/'prompts.json').read_text())
    if sha(out/'prompts.jsonl') != meta['prompts_sha256']:
        raise ValueError('prompts.jsonl changed since repair-prompts')
    return meta, list(read_rows(out/'prompts.jsonl'))


# ---------------------------------------------------------------- the per-attempt check

def original_of(d):
    """The original (unfixed) row behind a cleaned dump, as far as build3_collision.check_fix_dump reads it: the spec
    without the fix-only keys (FIX_SPEC_EXTRA) and, for a texted fix, the original interjection text. The build checks a
    repaired dump against the original row (chain original -> fix -> repair); so does repair-rows."""
    from analysis.exp02 import build3_collision as bc
    spec = {k: v for k, v in d['spec'].items() if k not in bc.FIX_SPEC_EXTRA}
    f = d['spec'].get('fix') or {}
    if f.get('texted'):
        spec['events'] = [dict(spec['events'][0], text=f['old_text'])]
    return dict(d, spec=spec)


def repaired_spec(src, row, attempt, seed, cue_sha):
    cur = src['cleaned']['spec']
    spec = dict(src['raw']['spec'])
    spec['fix'] = fix_record(cur, src['part'], src['id'])
    spec['repair'] = dict(cut=row['cut'], raw_cut=row['raw_cut'], attempt=attempt, seed=seed, cue_sha256=cue_sha,
                          previous_sha256=row['content_sha256'], previous_fixed='fix' in cur)
    if row.get('gold_ref') not in (None, ''):
        spec['repair']['gold_ref'] = str(row['gold_ref'])
    return spec


def check_attempt(src, row, gen, ctx):
    """Splice one generation into the row's raw dump, clean it, check it. Returns (cleaned, raw, reason)."""
    from analysis.exp02 import build3_collision as bc, build3_uptake as up, collision_rows as rows
    from analysis.exp02.collision_metrics import replies
    from rtstream import p2_filter
    from rtstream.teacher import IM_END
    tok = ctx['tok']
    ids = [t for t in gen['token_ids'] if t != IM_END]
    if gen['finish_reason'] != 'stop':
        return None, None, 'not_ended'
    if not tok.decode(ids).strip():
        return None, None, 'empty'
    if any(t >= 151643 for t in ids):
        return None, None, 'special_token'
    try:
        raw = splice(src['raw'], row['raw_cut'], ids, ctx)
    except SpliceError as err:
        return None, None, f'splice_{err}'
    raw['spec'] = repaired_spec(src, row, gen['attempt'], gen.get('seed'), row['cue_sha256'])
    d, why = rows.clean_attempt(raw, tok, ctx['I'], ctx['stok'])
    if why:
        return d, raw, why
    old, cut = src['cleaned'], row['cut']
    if (d['ids'][:cut], d['roles'][:cut], d['clock_at'][:cut]) != (old['ids'][:cut], old['roles'][:cut],
                                                                   old['clock_at'][:cut]):
        return d, raw, 'prefix_changed'
    try:
        bc.check_fix_dump(original_of(old), d)
    except ValueError:
        return d, raw, 'spec_changed'
    last = replies(d, tok.decode)[-1]
    if not [i for i in last['content'] if i >= cut]:
        return d, raw, 'empty_after_clean'
    v = up.view(d, tok)
    verdict, reasons, _ = up.judge(v, row['kind'], d['spec'])
    if verdict != 'accept':
        return d, raw, 'uptake_' + '+'.join(reasons)
    if p2_filter.cue_leak(v['reply']) or repair_leak(v['reply']):
        return d, raw, 'cue_leak'
    return d, raw, up.gold_reason(v, d['spec'])          # a wrong final answer is a reject


# ---------------------------------------------------------------- stage 3: generate (GPU)

def attempt_seed(rid, attempt):
    return None if attempt == 1 else zlib.crc32(f'{rid}|{SEED_TAG}|{attempt}'.encode()) % (1 << 30)


def select(prompts, limit=None, ids=None):
    if ids is not None:
        want = set(ids)
        missing = want - {p['id'] for p in prompts}
        if missing:
            raise ValueError(f'{len(missing)} ids have no prompt: {sorted(missing)[:3]}')
        return [p for p in prompts if p['id'] in want]
    return prompts[:limit] if limit else prompts


def read_ids(path):
    text = Path(path).read_text().strip()
    if text.startswith('['):
        return json.loads(text)
    return [x.strip() for x in text.splitlines() if x.strip()]


def project(spent_s, load_s, done, todo_now, n, failed_share, attempt):
    """GPU-h projection: spent wall (teacher load included) + remaining prompts x the measured seconds per prompt
    (load excluded). Remaining: the rest of this attempt, then the later attempts at the failure share (measured once
    an attempt is checked, FAIL_GUESS before)."""
    per = (spent_s - load_s) / done if done else 0.
    later = sum(n * failed_share ** a for a in range(1, ATTEMPTS - attempt + 1))
    remaining = (todo_now - done) + later
    return dict(spent_s=spent_s, load_s=load_s, seconds_per_prompt=per, prompts_done=done, remaining_prompts=remaining,
                failed_share=failed_share, attempt=attempt, projected_gpu_h=(spent_s + remaining * per) / 3600)


def budget_check(gen, rec, budget_h, tag):
    rec = dict(rec, budget_h=budget_h)
    write_json(gen/'projection.json', rec)
    with (gen/'budget.jsonl').open('a') as f:
        print(json.dumps(rec), file=f)
    if rec['projected_gpu_h'] > budget_h:
        write_json(gen/f'STOPPED_BUDGET_{tag}.json', dict(rec, full_regen_gpu_h=rec['projected_gpu_h']))
        raise TimeoutError(f"Projected repair {rec['projected_gpu_h']:.2f} GPU-h exceeds the budget {budget_h}")


def repair_generate(out, *, stub=False, limit=None, ids=None, ctx=None, budget_h=None):
    """Stage 3. Writes OUT/gen/ (the guard watches it)."""
    from analysis.exp02 import build3_collision as bc
    from rtstream.teacher import IM_END
    out = Path(out)
    gen = out/'gen'
    meta, prompts = load_prompts(out)
    sel = select(prompts, limit, ids)
    if (gen/'generation.json').exists():
        raise ValueError(f'{gen} is complete')
    gen.mkdir(exist_ok=True)
    layout = dict(prompts_sha256=meta['prompts_sha256'], ids=[p['id'] for p in sel], stub=stub, attempts=ATTEMPTS,
                  max_tokens=MAX_TOKENS)
    if (gen/'selection.json').is_file():
        if json.loads((gen/'selection.json').read_text()) != layout:
            raise ValueError('Selection or stub flag changed; refuse to resume')
    else:
        write_json(gen/'selection.json', layout)
    budget_h = b3r.budget_env() if budget_h is None else budget_h
    b3r.budget_stops(gen, budget_h)
    ctx = ctx or bc.context()
    tok = ctx['tok']
    plan = {r['id']: r for r in read_rows(out/'plan.jsonl') if r['cls'] == 'continuation'}
    sources = load_sources(out)
    by_id = {p['id']: p for p in sel}
    start = time.monotonic()
    loads = 0.
    teacher = None
    accepted, summary = {}, []
    def stub_ids(rid):
        # the stub closes with the row's maths gold (gsm8k / corr), so the stub path runs the gold check too
        gold = plan[rid].get('gold_ref') or sources[rid]['cleaned']['spec'].get('gold')
        text = STUB_TEXT + (f' So the answer is {gold}.' if gold not in (None, '') and
                            sources[rid]['cleaned']['spec'].get('task') in ('gsm8k', 'corr') else '')
        return tok.encode(text, add_special_tokens=False) + [IM_END]
    for attempt in range(1, ATTEMPTS + 1):
        todo = [p for p in sel if p['id'] not in accepted]
        if not todo:
            break
        path = gen/f'attempt_{attempt}.jsonl'
        if path.is_file():
            gens = list(read_rows(path))
            if [g['id'] for g in gens] != [p['id'] for p in todo]:
                raise ValueError(f'{path} covers other rows than this attempt')
        else:
            gens = []
            t0 = time.monotonic()
            for i in range(0, len(todo), CHUNK):
                chunk = todo[i:i + CHUNK]
                if stub:
                    gens += [dict(id=p['id'], attempt=attempt, seed=attempt_seed(p['id'], attempt), token_ids=stub_ids(p['id']),
                                  finish_reason='stop', generator=STUB) for p in chunk]
                else:
                    from vllm import SamplingParams
                    from analysis.exp02 import collision_fix as fix
                    if teacher is None:
                        began = time.monotonic()
                        teacher = fix.teacher(fix.tokenizer())
                        loads += time.monotonic() - began
                    params = []
                    for p in chunk:
                        seed = attempt_seed(p['id'], attempt)
                        kw = dict(temperature=0) if attempt == 1 else dict(REPLY_PARAMS, seed=seed)
                        params.append(SamplingParams(max_tokens=MAX_TOKENS, stop_token_ids=[IM_END],
                                                     detokenize=False, **kw))
                    res = teacher.llm.generate([dict(prompt_token_ids=p['prompt_token_ids']) for p in chunk], params,
                                               use_tqdm=False)
                    gens += [dict(id=p['id'], attempt=attempt, seed=attempt_seed(p['id'], attempt),
                                  token_ids=list(r.outputs[0].token_ids), finish_reason=r.outputs[0].finish_reason,
                                  generator='qwen3-8b/T8/' + ('greedy' if attempt == 1 else 'sampled'))
                             for p, r in zip(chunk, res, strict=True)]
                write_json(gen/'progress.json', dict(stage='generate', attempt=attempt, done=len(gens),
                                                     total=len(todo), wall_s=time.monotonic() - start))
                if not stub and attempt == 1 and i == 0:
                    budget_check(gen, project(time.monotonic() - start, loads, len(gens), len(todo), len(sel),
                                              FAIL_GUESS, attempt), budget_h, f'a{attempt}_first_chunk')
            write_rows(path, gens)
            print(f'attempt {attempt}: {len(gens)} generations in {time.monotonic() - t0:.0f} s', flush=True)
        cpath = gen/f'check_{attempt}.jsonl'
        if cpath.is_file():
            checks = list(read_rows(cpath))
        else:
            checks = []
            for n, g in enumerate(gens, 1):
                _, _, reason = check_attempt(sources[g['id']], dict(plan[g['id']], **by_id[g['id']]), g, ctx)
                checks.append(dict(id=g['id'], attempt=attempt, reason=reason))
                if n % 50 == 0:
                    write_json(gen/'progress.json', dict(stage='check', attempt=attempt, done=n, total=len(gens),
                                                         wall_s=time.monotonic() - start))
            write_rows(cpath, checks)
        for c in checks:
            if c['reason'] is None:
                accepted[c['id']] = attempt
        failed = sum(c['reason'] is not None for c in checks)
        summary.append(dict(attempt=attempt, rows=len(checks), accepted=len(checks) - failed, failed=failed,
                            reasons=dict(Counter(c['reason'] or 'ok' for c in checks))))
        if not stub and attempt < ATTEMPTS and failed:
            # re-projection: the next attempts run on the failed rows only, at this attempt's failure share
            share, spent = failed / len(checks), time.monotonic() - start
            done = sum(x['rows'] for x in summary)
            per = (spent - loads) / done
            remaining = sum(failed * share ** a for a in range(ATTEMPTS - attempt))
            budget_check(gen, dict(spent_s=spent, load_s=loads, seconds_per_prompt=per, prompts_done=done,
                                   remaining_prompts=remaining, failed_share=share, attempt=attempt,
                                   projected_gpu_h=(spent + remaining * per) / 3600), budget_h, f'a{attempt}_checked')
    info = dict(rows=len(sel), accepted=len(accepted), still_failing=len(sel) - len(accepted), attempts=summary,
                stub=stub, wall_s=time.monotonic() - start, load_s=loads, prompts_sha256=meta['prompts_sha256'],
                files={p.name: sha(p) for p in sorted(gen.glob('attempt_*.jsonl')) + sorted(gen.glob('check_*.jsonl'))},
                code=code_record())
    write_json(gen/'generation.json', info)
    return info


# ---------------------------------------------------------------- stage 4: rows

def still_failing_plan(out, dest):
    """Rebuild OUT's still-failing retry plan into DEST from OUT/still_failing.jsonl (fix 15 Dec: the first build of
    the plan dropped the corr gold_ref)."""
    out = Path(out)
    sources = load_sources(out)
    by_src = {r['id']: r for r in read_rows(out/'plan.jsonl')}
    meta = json.loads((out/'repair_plan.json').read_text())
    still = read_rows(out/'still_failing.jsonl')
    return write_retry_plan(Path(dest), [
        retry_spec(sources[s['id']]['cleaned']['spec'], s['part'], s['id'], f"repair_failed_{s['last_reason']}",
                   by_src[s['id']].get('gold_ref'))
        for s in still], Path(meta['detect']) if meta.get('detect') else None,
        dict(repair=str(out), repair_rule='b3rep rows: continuation rows that failed every repair attempt'))


def repair_rows(out, *, allow_stub=False, ctx=None):
    """Stage 4 (CPU)."""
    from analysis.exp02 import build3_collision as bc
    out = Path(out)
    gen = out/'gen'
    for f in (out/'repaired.jsonl', out/'shards', out/'repair.json'):
        if f.exists():
            raise ValueError(f'{f} exists: repair-rows never overwrites')
    info = json.loads((gen/'generation.json').read_text())
    meta, prompts = load_prompts(out)
    if info['prompts_sha256'] != meta['prompts_sha256']:
        raise ValueError('Generations were made from other prompts')
    for name, digest in info['files'].items():
        if sha(gen/name) != digest:
            raise ValueError(f'{gen/name} changed since repair-generate')
    gens = defaultdict(list)
    for path in sorted(gen.glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1])):
        for g in read_rows(path):
            gens[g['id']].append(g)
    stub = info.get('stub') or any(g.get('generator') == STUB for gs in gens.values() for g in gs)
    if stub and not allow_stub:
        raise ValueError('Stub generations: refusing to build repaired rows (--allow-stub for tests only)')
    ctx = ctx or bc.context()
    tok = ctx['tok']
    plan_meta = load_plan_out(out)
    plan = {r['id']: r for r in read_rows(out/'plan.jsonl')}
    sources = load_sources(out)
    by_prompt = {p['id']: p for p in prompts}
    skipped = {r['id']: r for r in read_rows(out/'prompts_skipped.jsonl')}
    repaired, still, cleaned_recs, raw_recs, counts = [], [], [], [], defaultdict(Counter)
    mismatch = 0
    earlier = {}
    for path in sorted(gen.glob('check_*.jsonl')):
        for c in read_rows(path):
            earlier[c['id'], c['attempt']] = c['reason']
    for rid in sorted(r['id'] for r in plan.values() if r['cls'] == 'continuation'):
        row = plan[rid]
        cell = counts[stratum(row)]
        cell['continuation'] += 1
        if rid in skipped or rid not in gens:
            why = skipped[rid]['reason'] if rid in skipped else None
            if why:
                still.append(dict(id=rid, part=row['part'], kind=row['kind'], attempts=0, last_reason=why))
                cell['still_failing'] += 1
            else:
                cell['not_generated'] += 1
            continue
        prow = dict(row, **by_prompt[rid])
        done = None
        last = None
        for g in gens[rid]:
            d, raw, reason = check_attempt(sources[rid], prow, g, ctx)
            mismatch += earlier.get((rid, g['attempt']), reason) != reason
            rec = dict(id=rid, attempt=g['attempt'], sample_seed=g.get('seed'), reason=reason)
            cleaned_recs.append(dict(rec, dump=d))
            raw_recs.append(dict(rec, dump=raw))
            last = reason
            if reason is None:
                done = (d, g)
                break
        if done:
            repaired.append(done[0])
            cell['repaired'] += 1
            cell[f"repaired_attempt_{done[1]['attempt']}"] += 1
        else:
            still.append(dict(id=rid, part=row['part'], kind=row['kind'], attempts=len(gens[rid]), last_reason=last))
            cell['still_failing'] += 1
            cell[f'last/{last}'] += 1
    sd = out/'shards/000'
    sd.mkdir(parents=True)
    write_rows(sd/'cleaned.jsonl.gz', cleaned_recs, gz=True)
    write_rows(sd/'raw.jsonl.gz', raw_recs, gz=True)
    write_json(sd/'DONE.json', dict(ids=sorted({r['id'] for r in cleaned_recs}), attempts=len(cleaned_recs),
                                    accepted=[d['spec']['id'] for d in repaired]))
    write_rows(out/'repaired.jsonl', repaired)
    write_rows(out/'still_failing.jsonl', still)
    by_src = {r['id']: r for r in read_rows(out/'plan.jsonl')}
    retry = write_retry_plan(out/'still_failing_plan', [
        retry_spec(sources[s['id']]['cleaned']['spec'], s['part'], s['id'], f"repair_failed_{s['last_reason']}",
                   by_src[s['id']].get('gold_ref'))
        for s in still], Path(plan_meta['detect']) if plan_meta.get('detect') else None,
        dict(repair=str(out), repair_rule='b3rep rows: continuation rows that failed every repair attempt'))
    result = dict(repaired=len(repaired), still_failing=len(still), stub=stub,
                  counts={k: dict(sorted(c.items())) for k, c in sorted(counts.items())},
                  check_mismatch_vs_generate=mismatch, still_failing_plan=retry,
                  plan_rows=len(by_src), files=dict(repaired=sha(out/'repaired.jsonl'),
                                                    still_failing=sha(out/'still_failing.jsonl'),
                                                    cleaned=sha(sd/'cleaned.jsonl.gz'), raw=sha(sd/'raw.jsonl.gz')),
                  generation_sha256=sha(gen/'generation.json'), prompts_sha256=meta['prompts_sha256'],
                  use='build3_build build/resume-prompts --fix <earlier fix files> ' + str(out/'repaired.jsonl') +
                      ' (last: a later file wins on a row id)', code=code_record())
    write_json(out/'repair.json', result)
    return result


# ---------------------------------------------------------------- stage 5: show

def repair_show(out, n=10, seed='0', ctx=None):
    from analysis.exp02 import build3_collision as bc
    from analysis.exp02.collision_metrics import replies
    out = Path(out)
    rows = list(read_rows(out/'repaired.jsonl'))
    plan = {r['id']: r for r in read_rows(out/'plan.jsonl')}
    rows.sort(key=lambda d: d['spec']['id'])
    random.Random(f'build3_repair/show/{seed}').shuffle(rows)
    tok = (ctx or bc.context())['tok']
    md = [f'# Repaired rows: {min(n, len(rows))} of {len(rows)} (seed {seed})', '']
    for d in rows[:n]:
        rid, cut = d['spec']['id'], d['spec']['repair']['cut']
        r = plan[rid]
        last = replies(d, tok.decode)[-1]
        new = tok.decode([d['ids'][i] for i in last['content'] if i >= cut])
        md += [f"## {rid} ({r['part']}/{r['kind']}, attempt {d['spec']['repair']['attempt']})",
               f"**Interjection:** {r['interjection']}", '',
               f"**Kept reply up to the cut:** {r['kept_text'].strip()}", '',
               f'**New continuation:** >>> {new.strip()} <<<', '',
               f"**Old continuation:** {r['old_text'].strip()}", '']
    path = out/f'show_{seed}.md'
    path.write_text('\n'.join(md) + '\n')
    return dict(path=str(path), shown=min(n, len(rows)), repaired=len(rows))


# ---------------------------------------------------------------- CLI (dispatched from build3_regen)

ACTIONS = ('repair-plan', 'repair-prompts', 'repair-generate', 'repair-rows', 'repair-show')


def cli(a, parser):
    from analysis.exp02.build3_build import env_problems
    if len(a.args) != 1:
        parser.error(f'{a.action} OUT')
    out = a.args[0]
    if env_problems():
        parser.error(f'source scripts/build3_build_env.sh first (bank generation environment): {env_problems()}')
    gpu = a.action == 'repair-generate' and not a.stub
    if gpu and not os.environ.get(ALLOC_ENV):
        parser.error(f'repair-generate runs on a GPU only with {ALLOC_ENV}=1 set by its launcher (or --stub)')
    if not gpu and os.environ.get('CUDA_VISIBLE_DEVICES', None) != '':
        parser.error('CPU stage: run with CUDA_VISIBLE_DEVICES=')
    if a.action == 'repair-plan':
        if not a.reads:
            parser.error('repair-plan needs --reads DIR...')
        r = repair_plan(out, a.reads, a.fix, a.fix_drop, a.plan, a.detect, extra_reads=a.extra_reads, gold=a.gold)
        return {k: r[k] for k in ('flagged', 'classes', 'reasons', 'counts', 'full_retry')}
    if a.action == 'repair-prompts':
        return repair_prompts(out)
    if a.action == 'repair-generate':
        if a.limit and a.ids:
            parser.error('--limit or --ids, not both')
        b3r.check_env()
        return repair_generate(out, stub=a.stub, limit=a.limit, ids=read_ids(a.ids) if a.ids else None)
    if a.action == 'repair-rows':
        return repair_rows(out, allow_stub=a.allow_stub)
    return repair_show(out, a.n, a.seed)
