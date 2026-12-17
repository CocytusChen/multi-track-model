"""Review samples for any built mix : 10 random decoded rows per new or changed block.

Each row shows the user's interjection (or cue) and the assistant's spoken reply after it, as text. Review
from this output.

Usage (CPU; source env.sh first):
  python -m analysis.exp02.build3_review_samples MIX [--ref REF_MIX] [--n 10] [--seed 0] [--blocks b1,b2]
    MIX      a mix.jsonl.gz (micro-batches of rows, as build3_build writes it)
    --ref    a reference mix: only rows that are new or whose tokens changed are sampled, per block
             (without --ref: every block of build-3 rows, i.e. rows with a 'part')
Decoding: a token is the model's if it is a training target (labels[i-1] == ids[i]); an untargeted token after
<|rt_in_d|> is user payload up to the next marker or the next word the model starts itself (heuristic for
masked history); <|rt_t|> opens thinking (not shown), <|rt_r|> opens the spoken reply. Trained reply text is
wrapped in [[...]] when the row also has untrained (history) reply text after the interjection.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import random

INTERJECTION_CHARS = 300
REPLY_CHARS = 500


def rows_of(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            batch = json.loads(line)
            yield from (batch if isinstance(batch, list) else [batch])


def block_of(r):
    from analysis.exp02.build3_build import block_of as b
    return b(r)


def digest(r):
    return hashlib.sha256(json.dumps(r['input_ids']).encode()).hexdigest()


def segments(r, tok):
    """[(who, text, trained)] with who in user / think / reply / marker, in stream order."""
    ids, labels = r['input_ids'], r['labels']
    names = tok.convert_ids_to_tokens(ids)
    pad = tok.pad_token_id
    n = len(ids)
    while n and ids[n-1] == pad and labels[n-2] == -100:
        n -= 1
    out, mode, payload = [], None, False
    for i in range(n):
        name = names[i]
        trained = i > 0 and labels[i-1] == ids[i]
        if name.startswith('<|rt_') or name.startswith('<|im_'):
            if name.startswith('<|rt_in_'):
                payload = True
            elif name == '<|rt_t|>':
                mode, payload = 'think', False
            elif name == '<|rt_r|>':
                mode, payload = 'reply', False
            elif name in ('<|rt_end|>', '<|im_end|>') or name.startswith('<|rt_sleep'):
                mode, payload = (None if name != '<|im_end|>' else mode), False
            elif name == '<|im_start|>':
                mode, payload = 'prompt', False
            out.append(('marker', name, trained))
            continue
        if payload and not trained:
            prev = out[-1] if out else None
            piece = tok.convert_tokens_to_string([name])
            last = prev[1][-1:] if prev else ''
            glued_digit = piece.strip().isdigit() and last.strip() and not last.isdigit() and last not in '$£€(-'
            if prev and prev[0] == 'user' and ((name.startswith('Ġ') and name != 'Ġ') or glued_digit):
                payload = False          # a new word (or digits after a word) after the unit: the model continues
            else:
                out.append(('user', tok.convert_tokens_to_string([name]), False))
                continue
        if mode in ('think', 'reply'):
            out.append((mode, tok.convert_tokens_to_string([name]), trained))
    return out


def view(r, tok):
    """(interjection, reply after it) of a row. Collision rows: every user word after the first <|rt_r|> (the
    interjection), and the spoken reply from its first word on ('‖' where a new reply opens). Rows with a cue or remark
    field: that field and every spoken reply of the row. Other rows: the last 200 characters of user speech and the
    spoken reply after the last user word.
    Masked history is split from user payload by a heuristic (see the module docstring)."""
    seg = segments(r, tok)
    first_reply = next((k for k, s in enumerate(seg) if s[0] == 'marker' and s[1] == '<|rt_r|>'), None)
    start = None
    if first_reply is not None and not (r.get('cue') or r.get('remark')):
        start = next((k for k in range(first_reply, len(seg)) if seg[k][0] == 'user'), None)
    if start is not None:
        user = ''.join(t for w, t, _ in seg[start:] if w == 'user')
    else:
        users = [k for k, s in enumerate(seg) if s[0] == 'user']
        spoken = ''.join(seg[k][1] for k in users)
        meta = r.get('cue') or r.get('remark')
        user = f'[cue] {meta}' if meta else ('…' + spoken[-200:] if len(spoken) > 200 else spoken)
        # cue rows: every spoken reply of the row (a check-in during the wait, then the answer); else after the last word
        start = (users[0] if meta else users[-1] + 1) if users else 0
    parts, untrained_any = [], False
    for k in range(start, len(seg)):
        who, text, trained = seg[k]
        if who == 'marker' and text == '<|rt_r|>' and parts:
            parts.append((' ‖ ', None))
        elif who == 'reply':
            parts.append((text, trained))
            untrained_any |= not trained
    body, cur = '', False
    for text, trained in parts:
        mark = bool(trained) and untrained_any
        if trained is not None and mark != cur:
            body += '[[' if mark else ']]'
            cur = mark
        body += text
    if cur:
        body += ']]'
    return ' '.join(user.split()), ' '.join(body.split()) or '(no spoken reply in the row)'


def sample(mix, tok, *, ref=None, n=10, seed=0, blocks=None):
    """{block: [(row id, interjection, reply)]} for n random rows per new or changed block."""
    old = {}
    if ref:
        for r in rows_of(ref):
            old[r['kind'], r['id']] = digest(r)
    groups = defaultdict(list)
    for r in rows_of(mix):
        b = block_of(r)
        if blocks and b not in blocks:
            continue
        if ref:
            if old.get((r['kind'], r['id'])) == digest(r):
                continue
        elif not r.get('part'):
            continue
        groups[b].append(r)
    out = {}
    for b in sorted(groups):
        rng = random.Random(f'{seed}/{b}')
        pick = rng.sample(groups[b], min(n, len(groups[b])))
        out[b] = dict(rows=len(groups[b]), samples=[(r['id'], *view(r, tok)) for r in pick])
    return out


def render(result):
    lines = []
    for b, g in result.items():
        lines.append(f"=== {b}  ({g['rows']} rows{' new or changed' if g.get('changed') else ''})")
        for rid, user, reply in g['samples']:
            lines.append(f'- {rid}')
            lines.append(f'  USER: {user[:INTERJECTION_CHARS]}')
            lines.append(f'  ASSISTANT: {reply[:REPLY_CHARS]}')
        lines.append('')
    return '\n'.join(lines)


def tokenizer():
    from analysis.exp02 import collision_fix as fix
    return fix.tokenizer()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mix')
    p.add_argument('--ref')
    p.add_argument('--n', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--blocks')
    a = p.parse_args()
    res = sample(a.mix, tokenizer(), ref=a.ref, n=a.n, seed=a.seed,
                 blocks=set(a.blocks.split(',')) if a.blocks else None)
    print(render(res))


if __name__ == '__main__':
    main()
