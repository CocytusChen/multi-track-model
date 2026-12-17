"""Opt-in P2 collision events. Decisions see stable payloads, never the scheduled suffix."""
import re

KEEP = ('backchannel', 'continue', 'confirm')
CONTENT = ('correction', 'addition', 'new_question')
KINDS = KEEP + CONTENT + ('stop',)
FILLERS = ('uh', 'um', 'ah', 'hmm', 'actually', 'sorry', 'wait', 'erm')
# Shared prefixes carry no action. In particular "don't" alone isn't a stop.
HOLD = FILLERS + ('yes', 'yeah', 'no', 'but', 'and', 'also', 'please', 'thanks',
                  'be', "don't", 'do', 'not', 'right', 'i', 'my', 'it', 'that', "that's", 'can', 'you', 'is', 'the')


def decisive(text, end=False):
    words = re.findall(r"[\w]+(?:['’\-]\w+)*", text.lower().replace("’", "'"))
    content = [word for word in words if word not in FILLERS]
    for word in content:
        # A leading value is content ("ah, wait, 16 not 8"). After
        # "yes", the same value still needs confirmation or correction.
        if word not in HOLD and not (word.isnumeric() and content[0] in ('yes', 'yeah')):
            return word
    return words[-1] if end and content else None


def check(record):
    if record['decision'] < record['delivery'] or record.get('close', record['decision']) < record['decision']:
        raise ValueError(f'Premature collision decision {record}')


def cut(tok, prefix, ids, stopped, stop=False):
    """Plan against the teacher's own continuation, before seeing any further user input.

    Require a complete UTF-8 prefix and a whitespace edge (or EOS). This keeps
    contractions, hyphenated words and multi-token numbers intact.
    """
    cap = 10 if stop else 30
    first = None
    for i in range(min(len(ids), cap) + 1):
        more = tok.decode(ids[:i])
        left = tok.decode(prefix[-16:] + ids[:i])
        if not left or left.endswith('\ufffd'):
            continue
        right = tok.decode(ids[i:i+1])
        if stop and right.startswith((',', '.', '!', '?', ';', ':')) and not left[-1].isdigit():
            return i
        if not (right[:1].isspace() or left[-1].isspace() or (stopped and i == len(ids))):
            continue
        if first is None:
            first = i
        if stop:
            return first
        if len(more.split()) * .4 > .6:
            break
        if left.rstrip().rstrip('"\'”)]}*').endswith(('.', '?', '!', ',', ':', ';', '—')):
            return i
    return first


def fold(e, a, tok):
    """Consume one labeled arrival. A running reply's prompt stays frozen through its cut."""
    m = e.m
    if not a.ids:
        return
    e.collision_ids.setdefault(a.utt, []).extend(a.ids)
    text = tok.decode(e.collision_ids[a.utt])
    rec = e.decisions.get(a.utt)
    if rec is None:
        word = decisive(text, a.turn_end)
        if word is None:
            return
        label = e.spec['events'][a.utt-1]['label']
        if label not in KINDS:
            raise ValueError(label)
        rec = dict(label=label, word=word, delivery=m.tl.clock, decision=m.tl.clock,
                   unit=a.idx, in_reply=m.seg == m.ids.r)
        check(rec)
        e.decisions[a.utt] = rec
    if rec['label'] in KEEP:
        return
    e.interrupt = a.utt
    rec.update(text=text, complete=a.turn_end)


def action(e):
    """Return a Teacher.decide triple, or None to defer to the ordinary opening rule."""
    m, I = e.m, e.m.ids
    if not e.interrupt:
        # Continuing a reply does not need another [r].
        if m.seg == I.r and e.collision_ids:
            return [], 'reply', False
        return None
    rec = e.decisions[e.interrupt]
    if m.seg == I.r:
        return [], 'reply', False
    if rec['label'] == 'stop':
        e.answered = True
        return [I.sleep], None, False
    if not rec['complete']:
        return [I.sleep], None, False
    # The complete event, including words delivered during the boundary
    # completion, now becomes a new user turn. Reuse P2's resume prompt.
    e.pending, e.pending_since = rec['text'], m.tl.clock
    e.event_turn, e.answered, e.interrupt = True, False, None
    return [I.r], 'reply', False


def absorb(teacher, e, ids, stopped):
    m, I = e.m, e.m.ids
    rec = e.decisions[e.interrupt]
    if e.completion is None:
        n = cut(teacher.tok, e.cur.reply, ids, stopped, rec['label'] == 'stop')
        if n is None:
            # E.g. an unbroken URL longer than the stop deadline. Reject
            # this attempt instead of supervising a broken or late close.
            e.stalled = m.done = True
            rec['rejected'] = 'no_safe_boundary'
            return
        e.completion = ids[:n]
    while e.completion and teacher._room(e) > 0:
        token = e.completion.pop(0)
        teacher._write(e, token, 'reply')
        e.cur.reply.append(token)
    if teacher._room(e) <= 0:
        return
    rec['close'] = m.tl.clock
    check(rec)
    if rec['close'] - rec['delivery'] > (10 if rec['label'] == 'stop' else 30):
        raise ValueError('Late collision close')
    teacher._write(e, I.end, 'marker')
    e.completion = None
    e.reply_stopped = rec['label'] != 'stop'
    e.answered = not e.reply_stopped
