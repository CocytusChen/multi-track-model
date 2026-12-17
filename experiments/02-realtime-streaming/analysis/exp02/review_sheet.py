"""Shared blind review sheets (build 3, round 2).

Every interjection-class review template (a sheet that asks about a user interjection text: confirm forms, addition
texts, ...) carries the in-context question LISTENER_QUESTION; `blind_sheet(..., interjection=True)` refuses a
template without it. A sheet is written as OUT/sheet_blind/{sheet.md, sheet.jsonl} (no split, source or verdict) and
OUT/key/key.json (item -> hidden fields), so the blind part can be handed over alone.

Labels: one JSON file per labeller in a folder, {item: {question_id: "YES"|"NO"}} (or, for a one-question
sheet, {item: "YES"|"NO"}); read_labels validates coverage exactly.
"""
import hashlib
import json
from pathlib import Path
import random

LISTENER_QUESTION = 'Would a listener say this at this point in a spoken answer?'
ANSWERS = ('YES', 'NO')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interjection_questions(**questions):
    """The questions of an interjection-class template, the listener question added as 'b' if absent."""
    if not any(LISTENER_QUESTION.lower().rstrip('?') in q.lower() for q in questions.values()):
        questions['b'] = LISTENER_QUESTION
    return questions


def blind_sheet(out, items, *, title, intro, questions, render, seed, interjection=True, meta=None):
    """items: list of (visible dict, hidden dict). The visible dicts are shuffled with `seed`, numbered
    <prefix>001.. and written with the questions; the hidden dicts go to the key only.

    render(visible) -> list of markdown lines for one item. Returns the key dict."""
    if interjection and not any(LISTENER_QUESTION.lower().rstrip('?') in q.lower() for q in questions.values()):
        raise ValueError(f'Interjection-class review templates must ask {LISTENER_QUESTION!r}')
    out = Path(out)
    blind, keydir = out/'sheet_blind', out/'key'
    blind.mkdir(parents=True, exist_ok=True)
    keydir.mkdir(parents=True, exist_ok=True)
    order = list(items)
    random.Random(seed).shuffle(order)
    prefix = (meta or {}).get('prefix', 'R')
    rows, key = [], {}
    for i, (visible, hidden) in enumerate(order, 1):
        item = f'{prefix}{i:03d}'
        rows.append(dict(item=item, **visible))
        key[item] = hidden
    with (blind/'sheet.jsonl').open('w') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    qs = '\n'.join(f'  ({k}) {q}' for k, q in questions.items())
    fmt = ', '.join(f'"{k}": "YES"|"NO"' for k in questions)
    md = [f'# {title}', '', intro.strip(), '', 'For each item answer every question YES or NO:', qs, '',
          'Doubtful means NO. Judge only the questions asked.',
          f'Reply with one JSON object: {{"<item>": {{{fmt}}}, ...}} covering every item.', '']
    for r in rows:
        md += [f"## {r['item']}"] + render(r) + ['']
    (blind/'sheet.md').write_text('\n'.join(md) + '\n')
    result = dict(title=title, items=len(rows), seed=seed, questions=questions, key=key,
                  sheet_sha256=file_sha(blind/'sheet.jsonl'), sheet_md_sha256=file_sha(blind/'sheet.md'),
                  **(meta or {}))
    (keydir/'key.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    return result


def read_labels(folder, items, questions):
    """{labeller file stem: {item: {question: bool}}}; every file must cover exactly `items`."""
    out = {}
    files = sorted(Path(folder).glob('*.json'))
    if not files:
        raise ValueError(f'No label files in {folder}')
    for path in files:
        data = json.loads(path.read_text())
        if set(data) != set(items):
            raise ValueError(f'{path}: covers {len(set(data) & set(items))} of {len(items)} items, '
                             f'{len(set(data) - set(items))} unexpected')
        labels = {}
        for item, ans in data.items():
            if isinstance(ans, str):
                if len(questions) != 1:
                    raise ValueError(f'{path}: {item} needs answers for {sorted(questions)}')
                ans = {next(iter(questions)): ans}
            if not isinstance(ans, dict) or set(ans) != set(questions) or any(
                    str(x).upper() not in ANSWERS for x in ans.values()):
                raise ValueError(f'{path}: bad answer for {item}: {ans!r}')
            labels[item] = {k: str(x).upper() == 'YES' for k, x in ans.items()}
        out[path.stem] = labels
    return out
