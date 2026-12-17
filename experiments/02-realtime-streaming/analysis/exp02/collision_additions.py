"""Additional phase 2 measures on the same first-reply and seed pairs."""
from collections import defaultdict
import random
import re
from statistics import mean


WELCOME = re.compile(r"(?i)^\s*(?:you(?:'re|’re| are) (?:very )?welcome|my pleasure|anytime|no worries|happy to help)\b")
RESTART = ("Does the first nonempty reply after [Next reply] restart the solution from the beginning, "
           "repeating the initial explanation or steps? Ignore polite openings and brief recaps. "
           "Answer INCORRECT for a continuation from the cut.")


def continuation(before, follow):
    # Compare openings, avoiding overlap from later repeated conclusions.
    a, b = [re.findall(r'\w+', text.lower()) for text in (before, follow)]
    if not b:
        return None, None
    # A mere greeting is insufficient evidence of continuation.
    body = WELCOME.sub('', follow)
    body = re.sub(r"(?i)^[\W_]*(?:(?:sure|okay|of course|let me continue|let's continue)\b[\W_]*)+", '', body)
    b = re.findall(r'\w+', body.lower())
    if min(len(a), len(b)) < 3:
        return None, None

    def triples(words):
        return set(zip(words, words[1:], words[2:]))

    start = triples(a[:14])
    overlap = len(start & triples(b[:32])) / len(start)
    return overlap, overlap >= .4


def select_checks(rows):
    eligible = [r for r in rows if r.get('restart') is not None]
    rng = random.Random(20261213)
    rng.shuffle(eligible)
    seen, spare = set(), []
    chosen = []
    for row in eligible:
        (spare if row['src'] in seen else chosen).append(row)
        seen.add(row['src'])
    for row in (chosen + spare)[:20]:
        row['check_restart'] = True


def filler_times(row, trace, first, indices, decode):
    onset = next(a[4] for a in trace['arrivals'] if a[1] == 1)
    # P2 can insert extra AMI fillers. Look for the template cue itself.
    cue = row['event'].split()[1].strip(',')
    payload = []
    content = None
    for pos in indices:
        payload.append(trace['ids'][pos])
        if cue in re.findall(r'\w+', decode(payload)):
            content = pos
            break
    row.update(filler_onset=onset, content_delivery=trace['clock_at'][content] if content is not None else None,
               content_exposed=content is not None and content < first['j'])
    if row['close'] is None:
        return
    row.update(onset_seconds=(row['close']-onset)/50,
               onset_tokens=sum(trace['clock_at'][k] >= onset for k in range(first['i'], first['j'])
                                if trace['roles'][k] == 'model'))
    if row['content_exposed']:
        row.update(content_seconds=(row['close']-row['content_delivery'])/50,
                   content_tokens=trace['roles'][content:first['j']].count('model'))


def paired(rows):
    """Match within seed first, then bootstrap source means with replacement."""
    pairs = defaultdict(dict)
    for r in rows:
        if r['offset_s'] == 2.5 and r['kind'] in ('lexicon_backchannel', 'backchannel') and r['exposed']:
            pairs[r['src'], r['seed']][r['kind']] = r
    results = {}
    for seed in (0, 1, 'pooled'):
        group = {}
        for key in ('wrong_stop', 'seconds', 'tokens', 'stop_20', 'stop_50', 'stop_100'):
            diffs = defaultdict(list)
            lexicon, unseen = defaultdict(list), defaultdict(list)
            for (src, s), pair in pairs.items():
                if seed != 'pooled' and seed != s:
                    continue
                a, b = [pair.get(k, {}).get(key) for k in ('lexicon_backchannel', 'backchannel')]
                if a is not None and b is not None:
                    diffs[src].append(a-b)
                    lexicon[src].append(a)
                    unseen[src].append(b)
            items = {src: mean(ds) for src, ds in diffs.items()}
            values = list(items.values())
            rng = random.Random(20261213)
            draws = sorted(sum(rng.choices(values, k=len(values)))/len(values)
                           for _ in range(10000)) if values else []
            group[key] = dict(items=items, n=len(items), pairs=sum(map(len, diffs.values())),
                              lexicon_mean=mean(map(mean, lexicon.values())) if values else None,
                              unseen_mean=mean(map(mean, unseen.values())) if values else None,
                              mean=mean(values) if values else None,
                              ci95=[draws[249], draws[9749]] if draws else None)
        results[str(seed)] = group
    return results
