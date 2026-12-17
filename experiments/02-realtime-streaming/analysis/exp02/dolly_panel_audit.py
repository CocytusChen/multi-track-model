"""Reconstruct the keep-rule inventory, then test raw and rendered inputs."""
from collections import Counter, defaultdict
from functools import lru_cache
import ast
import gzip
import json
import re

from smodel.sa_tx2 import CATS, MATH

PRIMARY = """data/stage_b/**/general_*.jsonl data/stage_b/timing*.jsonl data/stage_c/c2*json*
data/sa/*.jsonl data/p2v2/*dolly.jsonl runs/rt_p3/chat_mix/prompts*.jsonl"""
EXTRA = """data/stage_b/b4*.jsonl data/stage_c/*.jsonl data/p2v2/clean*.jsonl data/p2v2/pilot*/pilot*.jsonl
data/eval/*.jsonl runs/rt_p2/full/alloc*.jsonl runs/rt_p3/data/*.jsonl runs/rt_p3/final_tests/specs*.jsonl
runs/rt_p3/ood_probes/p*/specs*.jsonl runs/rt_p3/null_remarks*/specs*.jsonl runs/rt_p3/eval_specs/specs.jsonl
runs/dolly_v2/specs/specs.jsonl runs/fullrun_specs/fr_*/*.jsonl runs/p2v2_sft_data/mix_*/train.jsonl
runs/p2v2_rm/dataset*/*.jsonl runs/p2v2_rm/placeholder_check/aux_train.jsonl
runs/p3v3/regen/specs*/*/*dolly.jsonl runs/p3v3/asr/*/items/*.jsonl runs/p3v3/noise/alloc.jsonl
runs/p3v3/regen/think_strip/**/train.jsonl runs/p3v3/mix_v3/final/*/train.jsonl
runs/p3v3/*/specs*.jsonl runs/p3v3/ami_split/pool*.jsonl runs/p3v3/rl_pool/**/pool.jsonl
runs/p3v3/rl_pool/*items.jsonl runs/p3v3/remarks/**/pool.jsonl runs/mixfix/specs/*.jsonl
runs/mixfix/fixed2/*/train.jsonl runs/turnstate/export/*/train.jsonl runs/rt_p4/pool/*.jsonl
runs/rl_eot/optA/export/*/train.jsonl runs/timing/b*/export*/*/train.jsonl runs/timing/b*/export*/train.jsonl
runs/timing/b27/r*/export*/train.jsonl runs/timing/b35/option_off/train.jsonl runs/timing/b35/mix.jsonl.gz
runs/timing/b35/rq_data/base.jsonl.gz runs/timing/b36/mix/*.jsonl.gz runs/timing/b38/N*/mix.jsonl.gz
runs/timing/b38/N*/heldout_positions.jsonl.gz runs/timing/b38/b38/*/previous/mix.jsonl.gz
runs/timing/b22/*/pool.jsonl runs/timing/rl_n1d160/math_train.jsonl runs/timing/b*/slice/specs*.jsonl
runs/timing/b35/roll/slice/specs*.jsonl runs/timing/b18/replanned/eval_context.jsonl"""


ADDITIONAL = """runs/timing/b34/positions.jsonl.gz runs/timing/b35/roll/positions.jsonl.gz
runs/retention/r1/specs/specs*.jsonl runs/retention/r1/N1d160/exact_h270/specs*.jsonl
runs/rt_p2/*dolly*/episodes.jsonl runs/rt_p2/*/*dolly*/episodes.jsonl*
runs/rl_eot/optA/evals/native_check/*/*/specs.jsonl runs/turnstate*/**/dolly/specs.jsonl
runs/timing/b22/W*/audit/native/*/*/specs.jsonl runs/p3v3/rl_pool/screen*/checks/*/*/*/specs.jsonl
runs/rt_p3/eval_p2v2/*/specs_dolly*.jsonl data/t7/*items*.jsonl data/cf/*/*.jsonl"""


def norm(s):
    return ' '.join(s.casefold().split())


def prompt(row):
    return '\n\n'.join(filter(None, (row['instruction'].strip(), row['context'].strip())))


def inventory(raw, sources):
    seen, used, stats = set(), set(), {}
    for name, keys in sources.items():
        before = len(seen)
        seen.update(norm(raw[i]['instruction']) for i in keys)
        stats[name] = dict(keys=len(keys), new_keys=len(keys-used), new_instructions=len(seen)-before)
        used.update(keys)
    pool = []
    unique = 0
    for i, row in enumerate(raw):
        key = norm(row['instruction'])
        if key in seen:
            continue
        seen.add(key)
        unique += 1
        if row['category'] in CATS and len(prompt(row)) <= 1500:
            pool.append(i)
    return pool, stats, (len(used), unique, len(pool), sum(not MATH.search(prompt(raw[i])) for i in pool))


def grams(s):
    return {s[i:i+5] for i in range(len(s)-4)} or {s}


class Index:
    def __init__(self, raw, pool):
        self.exact = {norm(raw[i]['instruction']): i for i in pool}
        self.sets = {i: grams(norm(prompt(raw[i]))) for i in pool}
        freq = Counter(g for gs in self.sets.values() for g in gs)
        self.freq = freq
        self.postings = defaultdict(list)
        for i, gs in self.sets.items():
            # A match can omit at most floor(.2 * |gs|) candidate grams.
            for g in sorted(gs, key=lambda g: (freq[g], g))[:len(gs)//5+1]:
                self.postings[g].append(i)

    def near(self, text):
        gs = grams(norm(text))
        # Use the same global prefix order on the other side. The
        # first common gram must lie in both prefixes of any matching pair.
        known = [g for g in gs if g in self.freq]
        count = len(gs)//5 + 1 - (len(gs) - len(known))
        if count <= 0:
            return
        prefix = sorted(known, key=lambda g: (self.freq[g], g))[:count]
        possible = {i for g in prefix for i in self.postings.get(g, ())}
        for i in sorted(possible):
            other = self.sets[i]
            if 4*len(gs) <= 5*len(other) and 4*len(other) <= 5*len(gs):
                common = len(gs & other)
                union = len(gs) + len(other) - common
                if 5*common >= 4*union:
                    yield i, common/union


def representatives(index, raw, pool):
    parent = {i: i for i in pool}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    edges = []
    for i in sorted(pool):
        for j, score in index.near(prompt(raw[i])):
            if j in parent and j < i:
                edges.append((i, j, score))
                a, b = sorted((root(i), root(j)))
                parent[b] = a
    return sorted(i for i in pool if root(i) == i), edges


def records(path):
    if path.suffix == '.json':
        yield json.loads(path.read_bytes())
        return
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as f:
        for line in f:
            row = json.loads(line)
            yield from row if isinstance(row, list) else [row]


def inputs(row, tokenizer):
    if not isinstance(row, dict):
        return
    if isinstance(row.get('spec'), dict):
        yield from inputs(row['spec'], tokenizer)
    for k in ('instruction', 'text', 'prompt', 'q', 'question', 'problem', 'request'):
        if isinstance(row.get(k), str):
            yield row[k]
    if 'instruction' in row and row.get('context'):
        yield prompt(row)
    for k in ('rounds', 'material'):
        parts = row.get(k)
        if isinstance(parts, list) and all(isinstance(s, str) for s in parts):
            yield ' '.join(parts)
    if isinstance(row.get('text_full'), str):
        for line in row['text_full'].splitlines():
            if line.startswith('the complete request as finally stated: '):
                yield ast.literal_eval(line.split(': ', 1)[1])
    if 'input_ids' in row:
        ids = row['input_ids']
        if isinstance(row.get('model'), list):
            ids = [t for t, m in zip(ids, row['model'], strict=True) if not m]
        elif isinstance(row.get('labels'), list):
            ids = [t for t, m in zip(ids, row['labels'], strict=True) if m == -100]
        text = tokenizer.decode(ids)
        yield text.split('assistant\n', 1)[-1].removeprefix('user\n').strip()


def audit(storage, raw):
    from tokenizers import Tokenizer
    from analysis.exp02.timing_prepare import eval_paths
    tokenizer = Tokenizer.from_file(str(storage/'runs/timing/b38/N1d160/final/tokenizer.json'))

    def paths(patterns):
        return {p.relative_to(storage).as_posix() for pat in patterns.split() for p in storage.glob(pat)
                if "pytest" not in str(p) and "scratch" not in str(p)}

    primary = {}
    for name in sorted(paths(PRIMARY)):
        with (storage/name).open() as f:
            primary[name] = {int(i) for line in f for i in re.findall(r'dolly/(\d+)', line)}
    pool, stats, counts = inventory(raw, primary)
    if counts != (9861, 5081, 1811, 0):
        raise ValueError(f'Inventory changed {counts}')
    index = Index(raw, pool)
    remaining = set(pool)
    matches = []
    general = {r['id']: int(r['key'].split('/')[1]) for split in ('train', 'eval')
               for r in records(storage/f'data/stage_b/general_{split}.jsonl')}
    alloc = {r['id']: general[r['src']] for r in records(storage/'runs/rt_p2/full/alloc.jsonl')
             if r['src'] in general}

    @lru_cache(maxsize=250000)
    def hits(text):
        return list(index.near(text))

    def exclude(name, n, keys, texts):
        exact, near = set(), set()
        for j in sorted(keys):
            key = norm(raw[j]['instruction'])
            if key in index.exact:
                exact.add(index.exact[key])
            for i, sim in hits(norm(prompt(raw[j]))):
                if i in remaining:
                    matches.append((name, i, j, sim))
                near.add(i)
        for text in sorted(texts):
            if text in index.exact:
                exact.add(index.exact[text])
            for i, sim in hits(text):
                if i in remaining and i not in near:
                    matches.append((name, i, text[:120], sim))
                near.add(i)
        removed = remaining & (exact | near)
        stats.setdefault(name, {}).update(rows=n, resolved=len(keys), exact=sorted(exact & remaining),
                                         near=sorted((near-exact) & remaining), removed=len(removed))
        remaining.difference_update(removed)
        print(name, n, len(removed), flush=True)

    extra = paths(EXTRA)
    extra.update(str(p.relative_to(storage)) for p in eval_paths(storage).values())
    for name in [*primary, *sorted(extra-primary.keys())]:
        keys = set(primary.get(name, ()))
        texts = set()
        n = 0
        for row in records(storage/name):
            n += 1
            texts.update(norm(s) for s in inputs(row, tokenizer) if s)
            if not isinstance(row, dict):
                continue
            keys.update(general[k] for k in row.get('general_keys_used', []))
            # 'dolly/N' in allocation and export IDs is an episode ordinal.
            for k in ('src', 'alloc_src', 'heldout_key', 'key', 'source', 'item', 'id'):
                val = row.get(k)
                if not isinstance(val, str):
                    continue
                if val in general:
                    keys.add(general[val])
                elif k in ('item', 'id') and val.split('#')[0] in alloc and ('input_ids' in row or 'ids' in row):
                    keys.add(alloc[val.split('#')[0]])
                elif k not in ('item', 'id') and re.fullmatch(r'dolly/\d+', val):
                    keys.add(int(val.split('/')[1]))
                elif re.fullmatch(r'chat/dolly/\d+', val):
                    keys.add(int(val.split('/')[-1]))
        exclude(name, n, keys, texts)

    # Recover the two retired generation inputs conservatively, before
    # acceptance filtering. The recorded tx3 run never used relaxed extras.
    from smodel.sa_tx2 import prompts
    from smodel.sa_tx3 import dolly_multi
    sources = {str(p.relative_to(storage)): records(p)
               for pattern in ADDITIONAL.split() for p in sorted(storage.glob(pattern))
               if 'pytest' not in str(p) and 'scratch' not in str(p)}
    sources['smodel/sa_tx2.py prompts()'] = prompts()
    sources['smodel/sa_tx3.py dolly_multi(False, set())'] = dolly_multi(False, set())
    alloc = {r['id']: general[r['src']] for r in records(storage/'runs/rt_p2/full/alloc_v2.jsonl')
             if r['src'] in general}
    for name, stream in sources.items():
        keys, texts = set(), set()
        n = 0
        for row in stream:
            n += 1
            if not isinstance(row, dict):
                continue
            sp = row.get('spec') or row
            if sp.get('src') in general:
                keys.add(general[sp['src']])
            if sp.get('item') in alloc:
                keys.add(alloc[sp['item']])
            if str(sp.get('key')).startswith('dolly/'):
                keys.add(int(sp['key'].split('/')[1]))
            for k in ('text', 'question', 'prompt', 'q'):
                if isinstance(sp.get(k), str):
                    texts.add(norm(sp[k]))
            if sp.get('segments') and all(isinstance(s, str) for s in sp['segments']):
                texts.add(norm(' '.join(sp['segments'])))
        exclude(name, n, keys, texts)
    kept, edges = representatives(index, raw, remaining)
    return kept, dict(inventory=dict(used=counts[0], unused_unique=counts[1], short=counts[2], original=counts[3]),
                      sources=stats, raw_matches=matches, internal_edges=edges,
                      internal_removed=sorted(remaining-set(kept)))
