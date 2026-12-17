"""Audit delivered decisions and render N1d CE examples without changing arrival order."""
from collections import Counter
from copy import deepcopy
import gzip
import json

from analysis.exp02.collision_metrics import boundary, payload_indices, replies
from analysis.exp02.collision_phase1 import END, R, T
from rtstream import collision, p2_build
from rtstream.format import Ids
from rtstream.stable_tok import StableTokenizer


def cue_index(d, tok):
    """First decisive stable unit, reconstructed from the delivered environment ledger."""
    payload = list(payload_indices(d))
    ids, pos = [], 0
    units = [a for a in d['arrivals'] if a[1] == 1]
    for j, a in enumerate(units):
        n = a[3]
        if not n:
            continue
        if pos+n > len(payload):
            return None
        ids.extend(d['ids'][i] for i in payload[pos:pos+n])
        pos += n
        if collision.decisive(tok.decode(ids), j == len(units)-1):
            return payload[pos-1]
    return None


def audit(d, tok):
    if d.get('early_miss'):
        return 'miss'
    i = cue_index(d, tok)
    records = d.get('decisions', [])
    if i is None:
        if records:
            raise ValueError('Decision before delivered cue')
        return 'no_cue'
    rec, = records
    collision.check(rec)
    if rec['delivery'] != d['clock_at'][i] or rec['label'] != d['spec']['probe']:
        raise ValueError('Wrong decision origin')
    spans = replies(d, tok.decode)
    if not d['done'] or d['overlong'] or d['synthetic_sleep'] or len(d['ids']) > 12288:
        return 'invalid'
    if not rec['in_reply'] or not spans or not spans[0]['i'] < i < spans[0]['j'] or not spans[0]['text']:
        return 'miss'
    close = spans[0]['close']
    if close is None or any(s['close'] is None for s in spans):
        return 'censored'
    if rec['label'] in collision.KEEP:
        if len(spans) != 1 or 'close' in rec:
            raise ValueError('Interrupted keep')
    else:
        stop = rec['label'] == 'stop'
        if close != rec['close'] or not 0 <= close-rec['delivery'] <= (10 if stop else 30):
            raise ValueError('Close outside budget')
        if stop and len(spans) != 1:
            raise ValueError('Reopened stop')
        if not stop and not any(s['text'] for s in spans[1:]):
            return 'no_resume'
    return None


def collision_window(d, tok):
    """Reconstruct the window from delivered tokens. clean_one copies decisions verbatim."""
    i = cue_index(d, tok)
    spans = replies(d, tok.decode)
    if i is None or not spans:
        return None
    first = spans[0]
    start = first['i']
    # Freeze the entire interrupted reply (including the pre-cue prefix),
    # all intervening arrivals and waits, and the actual restart. For stops
    # this includes every sleep and the terminal clock. A later answer may
    # still undergo P2's ordinary markdown cleanup.
    end = len(d['ids'])
    if d['spec']['probe'] in collision.CONTENT and len(spans) > 1 and spans[1]['content']:
        end = spans[1]['content'][0] + 1
    return dict(decisions=d.get('decisions'), origin=d['clock_at'][i], cue=i-start,
                close=first['close'], position=boundary(first['text']),
                reopen=[s['start'] for s in spans[1:]], reply_start=d['reply_start'],
                terminal=d['clock'] if d['spec']['probe'] == 'stop' else None,
                arrivals=[tuple(a) for a in d['arrivals'] if a[1]],
                stream=[d[k][start:end] for k in ('ids', 'clock_at', 'roles', 'kinds')])


def clean_attempt(raw, tok, I, stok):
    """Return a cleaned dump when available, even on a downstream rejection."""
    from rtstream import p2_clean, p2_filter
    if raw.get('early_miss'):
        return None, 'miss'
    before = collision_window(raw, tok)
    # P2 annotates its input and may return that very object.
    candidate = deepcopy(raw)
    if candidate['spec']['task'] == 'dolly':
        candidate['spec'].setdefault('constraints', [])
    d, why, _, _ = p2_clean.clean_one(candidate, tok, I, stok, [], pin_reply=True)
    if d is None:
        if why == 'relayout_open_cut':
            return None, 'clean_moved_collision'
        return None, 'clean_' + why
    d.pop('_stats', None)
    d.pop('_pre_tokens', None)
    try:
        after = collision_window(d, tok)
    except (ValueError, IndexError):
        return d, 'clean_moved_collision'
    if before != after:
        return d, 'clean_moved_collision'
    reason = audit(d, tok)
    if not reason:
        # A stop or a new question need not contain the original math gold.
        # Dolly has P2's final-reply constraint check in addition to structure.
        if d['spec']['task'] == 'dolly':
            if not p2_filter.accept(d, tok):
                reason = p2_filter.reject_reason(d, tok) or 'dolly_constraints'
        else:
            reason = p2_filter.reject_reason(d, tok)
    if not reason:
        # BT mix assembly also checked notation outside the P2 box. Here
        # even a surviving box is disallowed in a clocked spoken answer.
        reply = p2_filter.stream_text(d, tok, 'reply')
        if '\\boxed' in reply or p2_filter.latex_ext_hits(p2_filter.final_reply(d, tok) or reply):
            reason = 'markdown_latex'
    if not reason and d['spec'].get('recovery') and not synthetic(d, tok):
        reason = 'no_cut'
    return d, reason


def example(s, ids, labels, source, start=None):
    row = dict(id=s['id'], provenance=dict(spec_id=s['id'], source=source, src=s['src'],
               probe=s['probe']), input_ids=ids, label_ids=labels)
    if start is not None:
        row['branch'] = dict(target=start)
    validate(row)
    return row


def validate(row):
    ids, labels = row['input_ids'], row['label_ids']
    if len(ids) != len(labels) or not any(y != -100 for y in labels[1:]):
        raise ValueError('Zero or misaligned CE coverage')
    if 'branch' in row:
        i = row['branch']['target']
        if (i <= 0 or any(y != -100 for y in labels[:i]) or labels[i:] != ids[i:]
                or len(ids)-i < 3 or ids[i] != R or ids[-1] != END or not all(0 <= v < T for v in ids[i+1:-1])):
            raise ValueError('Invalid recovery target or unmasked history')


def direct(d):
    return example(d['spec'], d['ids'], [v if r == 'model' else -100 for v, r in
                   zip(d['ids'], d['roles'], strict=True)], 'teacher')


def synthetic(d, tok):
    """A phase-2 quick stop, 0..20 steps after first payload, at a mid-clause word edge."""
    s = d['spec']
    first, = replies(d, tok.decode)
    delivery = next(payload_indices(d))
    content = first['content']
    choices = []
    for j, i in enumerate(content):
        if i <= delivery or not j or d['clock_at'][i]-d['clock_at'][delivery] > 20:
            continue
        left = tok.decode([d['ids'][k] for k in content[:j]])
        right = tok.decode([d['ids'][k] for k in content[j:]])
        if (right[:1].isspace() and len(right.split()) >= 3 and boundary(left) == 'mid-clause'
                and left[-1:].isalnum()):
            choices.append((i, j))
    if not choices:
        return None
    i, j = choices[s['seed'] % len(choices)]
    return recover(d, tok, i, [d['ids'][k] for k in content[j:]], 'synthetic')


def recover(d, tok, cut, remainder, source):
    """Replay the actual first reply to the cut. Preserve the observed prefix byte for byte."""
    s = d['spec']
    if s['probe'] not in collision.KEEP or s.get('heldout') or not s['id'].startswith('fix/'):
        raise ValueError('Recovery requires non-stopping training input')
    first = replies(d, tok.decode)[0]
    if not first['i'] < next(payload_indices(d)) < cut <= first['j']:
        raise ValueError('Cut outside exposed reply')
    I = Ids.of(tok)
    m = p2_build.episode(s, tok, I, StableTokenizer(tok)).m
    if first['start'] < m.main_last:
        return None
    # The main input has ended. Recreate the relative event schedule at [r],
    # then replay model actions to recover outstanding arrivals and <now>.
    m.nxt = len(m.arrivals)
    m.input_end = m.last_word = m.last_event = m.last_input = m.main_last
    m.input_complete = True
    m.tl.clock = first['start']
    for i in range(first['i'], cut):
        if d['roles'][i] == 'model':
            m.pending_env()
            m.on_model(d['ids'][i])
    m.pending_env()
    if (m.tl.clock != d['clock_at'][cut] or
            m.tl.ids[m.tl.prompt_len:] != d['ids'][first['i']:cut]):
        raise ValueError('Reply replay diverged')
    m.on_model(I.end)
    m.pending_env()
    while m.nxt < len(m.arrivals):
        m.on_model(I.sleep)
        m.pending_env()
    if m.done:
        return None
    history = d['ids'][:first['i']] + m.tl.ids[m.tl.prompt_len:]
    target = [I.r, *remainder, I.end]
    if len(history)+len(target) > 12288:
        return None
    return example(s, history+target, [-100]*len(history)+target, source, len(history))


def policy_cut(d, tok):
    spans = replies(d, tok.decode)
    if not spans or not spans[0]['text']:
        return None
    first = spans[0]
    i = next(payload_indices(d), None)
    if (i is None or not first['i'] < i < first['j'] or first['close'] is None
            or d['ids'][first['j']] != END or first['start'] < d['input_end']
            or boundary(first['text']) != 'mid-clause' or first['close']-d['clock_at'][i] > 146):
        return None
    return first


def policy_rows(traces, tok, teacher):
    """Teacher-force the model's actual prefix. A separately sampled solution may be incompatible."""
    from vllm import SamplingParams
    from rtstream.teacher import IM_END
    jobs = []
    for d in traces:
        first = policy_cut(d, tok)
        if first:
            # One continuous assistant turn. No separate prompt to re-answer.
            question = ''.join(u[1] for u in p2_build.episode(
                d['spec'], tok, Ids.of(tok), StableTokenizer(tok)).spec['units'])
            prompt = tok.apply_chat_template([dict(role='user', content=question)],
                                             add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
            prefix = [d['ids'][i] for i in first['content']]
            jobs.append((d, first, dict(prompt_token_ids=list(prompt)+prefix)))
    if not jobs:
        return
    outs = teacher.llm.generate([p for _, _, p in jobs], SamplingParams(
        temperature=0, max_tokens=1024, stop_token_ids=[IM_END], detokenize=False), use_tqdm=False)
    for (d, first, _), out in zip(jobs, outs, strict=True):
        c = out.outputs[0]
        ids = [v for v in c.token_ids if v != IM_END]
        rest = tok.decode(ids)
        if (c.finish_reason != 'stop' or len(rest.split()) < 3 or '\ufffd' in rest
                or any(v >= 151643 for v in ids) or boundary(rest) != 'sentence'):
            continue
        # Reject reciting an already spoken clause or starting over.
        if repeats(first['text'], rest):
            continue
        row = recover(d, tok, first['j'], ids, 'on_policy')
        if row:
            yield row


def repeats(before, rest):
    import re
    clauses = re.split(r'[.!?,;:—]', before.lower())
    words = ' '.join(rest.lower().split())
    return any(len(c.split()) >= 3 and ' '.join(c.split()) in words for c in clauses[:-1]) or (
        len(before.split()) >= 5 and words.startswith(' '.join(before.lower().split()[:5])))


def export(storage, path, examples):
    from analysis.exp02.p3v3_mix_export import verify_sft_loader
    from smodel import joint_head_data as data
    from smodel.train import P2Dataset
    path.mkdir(parents=True, exist_ok=True)
    file = path/'train.jsonl'
    with file.open('x') as out:
        for x in examples:
            validate(x)
            print(json.dumps(x), file=out)
    result = verify_sft_loader(storage, file, len(examples))
    ds = P2Dataset(file, data.MAX_LEN)
    counts, coverage = Counter(), []
    with gzip.open(path/'mix.jsonl.gz', 'xt') as out:
        for i in range(0, len(examples), 8):
            batch = []
            for j, ex in enumerate(examples[i:i+8], i):
                row = data.teacher_row(ex, [])
                if row['labels'] != ds[j]['labels'] or row['labels'] != ex['label_ids'][1:]+[-100]:
                    raise ValueError('SFT label mismatch')
                if 'branch' in ex:
                    coverage.append(sum(y != -100 for y in row['labels']))
                counts[ex['provenance']['source']] += 1
                batch.append(row)
            data.validate_rows(batch, set())
            packed = data.collate(batch, 0)
            if not (packed.tokens['labels'] != -100).any(dim=1).all():
                raise ValueError('Batch has an unlabeled example')
            print(json.dumps(batch), file=out)
    return dict(result, rows=counts, recovery=len(coverage), min_labels=min(coverage, default=None),
                total_recovery_labels=sum(coverage))
