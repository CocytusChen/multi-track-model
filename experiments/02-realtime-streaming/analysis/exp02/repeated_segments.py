"""CPU-only repetition audit of saved R1 stream and timing read traces.

CUDA_VISIBLE_DEVICES="" python -m analysis.exp02.repeated_segments [--out DIR]
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string
import unicodedata

import numpy as np

from analysis.exp02.p3_retention import marker_pattern, proportion
from analysis.exp02.retention_r1_structure import Segments, wilson

READ_ROOTS = {
    "BT": "b30/read/eval",
    "A_rqb": "b35/A_rqb/read_restricted/eval",
    "N1c": "b38/N1c/read/eval",
    "N1d160": "b38/N1d160/read/eval",
}
R1 = {"math500": 200, "ifeval": 541}
READ = ("content", "v2", "null_heldout", "p1", "wait_a", "wait_b")
SUITES = (*R1, *READ)
PRIMARY = .90
RATIOS = (.80, PRIMARY, .95)
CLASSES = ("no_new_thinking", "thinking_loop", "unfinished_thought", "other")
SEED = "repetition/n1d160_vs_n1c"
DRAWS = 10_000


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    plain = "".join(c for c in text if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    return " ".join(plain.split())


def similarity(earlier, later, minimum):
    matcher = SequenceMatcher(None, earlier, later)
    if matcher.real_quick_ratio() < minimum or matcher.quick_ratio() < minimum:
        return 0.
    return matcher.ratio()


def match_score(earlier, later):
    """Normalized strings. Containment passes every cutoff. Both ends must be eligible."""
    if min(len(earlier.split()), len(later.split())) < 3:
        return 0.
    if min(len(earlier), len(later)) >= 20 and (earlier in later or later in earlier):
        return 1.
    return similarity(earlier, later, min(RATIOS))


@dataclass
class Segment:
    text: str
    thinking: list = field(default_factory=list)


def decode(tok, ids):
    # Same text cleanup as retention_r1_anchoring.decode, without the symbolic math imports.
    return marker_pattern().sub("", tok.decode(ids)).strip() if ids else ""


def turns(row, parser, tok, timing):
    """Assign each whole reply to the input state at its [r], including same-step arrivals."""
    ids, roles = row["ids"], row["roles"]
    _, replies, thoughts = parser.split(ids, roles)
    arrivals = sorted(a[0] for a in row["arrivals"]) if timing else []
    openings = (i for i, (x, role) in enumerate(zip(ids, roles, strict=True))
                if role == "model" and x == parser.reply)
    groups = defaultdict(list)
    for i, reply, thought in zip(openings, replies, thoughts, strict=True):
        turn = bisect_right(arrivals, row["clock_at"][i]) if timing else 0
        text = decode(tok, reply)
        if text:
            groups[turn].append(Segment(text))
        if groups.get(turn):  # Coalesce gaps across empty openings as in R1d2.
            groups[turn][-1].thinking.extend(thought)
    return groups.values()


ENDING = re.compile(r"""[.!?。！？]["'”’)}\]]*(?=\s|$)""")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
EQUATION = re.compile(r"[\w.()+*/^{}\\-]+\s*=\s*[\w.()+*/^{}\\-]+")


def facts(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return set(NUMBER.findall(text)) | {re.sub(r"\s+", "", eq).rstrip(".") for eq in EQUATION.findall(text)}


def sentences(text):
    start = 0
    for end in ENDING.finditer(text):
        sentence = normalize(text[start:end.end()])
        if sentence:
            yield sentence
        start = end.end()


def thinking_loop(history, span):
    previous = list(sentences(history))
    for sentence in sentences(span):
        if any(similarity(old, sentence, PRIMARY) >= PRIMARY for old in previous):
            return True
        previous.append(sentence)

    def grams(words):
        for i in range(len(words) - 7):
            yield tuple(words[i:i + 8])

    seen = set(grams(normalize(history).split()))
    words = normalize(span).split()
    covered = set()
    for i, gram in enumerate(grams(words)):
        if gram in seen:
            covered.update(range(i, i + 8))
        seen.add(gram)
    return bool(words) and 2 * len(covered) >= len(words)


def precedent(tokens, span, history, replies):
    if tokens < 5:
        return "no_new_thinking"
    if thinking_loop(history, span):
        return "thinking_loop"
    if not any(end.end() == len(span) for end in ENDING.finditer(span)) or not (
            facts(span) - facts(history + "\n" + replies)):
        return "unfinished_thought"
    return "other"


def score_item(groups, tok):
    counts = Counter()
    examples = []
    for turn, group in enumerate(groups, 1):
        texts = [normalize(s.text) for s in group]
        counts["segments"] += len(group)
        counts["short"] += sum(len(s.split()) < 3 for s in texts)
        counts["after_first"] += max(0, len(group) - 1)
        gaps = []
        for j, later in enumerate(texts):
            best, match = 0., None
            for i in reversed(range(j)):
                score = match_score(texts[i], later)
                best = max(best, score)
                if score >= PRIMARY and match is None:
                    match = i
                if best >= max(RATIOS):
                    break
            for cutoff in RATIOS:
                counts[cutoff] += best >= cutoff
            if match is None:
                continue
            # Include all intervening thinking, never the text of intervening replies.
            gaps.extend(decode(tok, s.thinking) for s in group[len(gaps):j])
            history = "\n".join(gaps[:match]).strip()
            span = "\n".join(gaps[match:]).strip()
            tokens = sum(len(s.thinking) for s in group[match:j])
            label = precedent(tokens, span, history, "\n".join(s.text for s in group[:match + 1]))
            counts[label] += 1
            examples.append(dict(turn=turn, earlier_index=match + 1, repeat_index=j + 1,
                                 precedent=label, earlier=group[match].text, thinking_tokens=tokens,
                                 thinking=span if len(span) <= 600 else span[:300] + "…" + span[-299:],
                                 repeat=group[j].text))
    return counts, examples


def item_rate(hits, n):
    return dict(proportion(hits, n), wilson95_pct=wilson(hits, n))


def summarize(items):
    totals = Counter()
    for row in items.values():
        totals.update(row)
    result = dict(seed_items=dict(sorted(Counter(k[1] for k in items).items())),
                  segments=totals["segments"], short=totals["short"],
                  precedents={name: totals[name] for name in CLASSES}, rates={})
    for cutoff in RATIOS:
        repeats = [row[cutoff] for row in items.values()]
        result["rates"][f"{cutoff:.2f}"] = dict(
            repeated_segments=proportion(sum(repeats), totals["after_first"]),
            items=item_rate(sum(n >= 1 for n in repeats), len(items)),
            heavy=item_rate(sum(n >= 3 for n in repeats), len(items)),
            max_repeats=max(repeats, default=None))
    return result


def bootstrap(blocks, *, seed=SEED):
    """Draw blocks with replacement, grouping identical (difference sum, size) pairs."""
    frequencies = Counter(blocks)
    values = np.array(sorted(frequencies))
    n = sum(frequencies.values())
    probabilities = [frequencies[k] / n for k in sorted(frequencies)]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest(), "big"))
    sums, sizes = (rng.multinomial(n, probabilities, size=DRAWS) @ values).T
    return np.percentile(100 * sums / sizes, [2.5, 97.5]).tolist()


def paired(d, c, *, seed=SEED):
    """Boolean flags keyed by (suite, decode seed, spec ID)."""
    keys = sorted(d.keys() & c.keys())
    result = dict(n=len(keys), unmatched_d=len(d) - len(keys), unmatched_c=len(c) - len(keys))
    if not keys:
        return result
    delta = [int(d[k]) - int(c[k]) for k in keys]
    plus, minus = delta.count(1), delta.count(-1)
    discordant = plus + minus
    tail = sum(math.comb(discordant, i) for i in range(min(plus, minus) + 1))
    by_id = defaultdict(list)
    for key, value in zip(keys, delta, strict=True):
        by_id[key[2]].append(value)
    return dict(result, d_only=plus, c_only=minus, difference_pp=100 * sum(delta) / len(keys),
                ci95_pp=bootstrap(((x, 1) for x in delta), seed=seed),
                spec_ids=len(by_id), id_block_ci95_pp=bootstrap(((sum(v), len(v)) for v in by_id.values()), seed=seed),
                mcnemar_exact_p=min(1., 2 * tail / 2**discordant))


def reader_check(directory, flags):
    reader = directory / "segments4_reader_N1d160_20261212.json"
    extract = directory / "segments4_N1d160.jsonl"
    if not reader.exists() or not extract.exists():
        return None
    rows = json.loads(reader.read_text())
    with extract.open() as stream:
        ids = [r["id"] for r in map(json.loads, stream)]
    if sorted(ids) != sorted(r["id"] for r in rows) or len(set(ids)) != len(ids):
        raise ValueError("Reader and segments4 IDs disagree or contain duplicates")
    annotated = {r["id"]: flags.get(("math500", 0, r["id"])) for r in rows if r["category"] == "repetition"}
    return dict(n_read=len(rows), repetition=annotated, flagged=sum(v is True for v in annotated.values()),
                missing=sum(v is None for v in annotated.values()))


def dumps(runs, model, suite):
    if suite in R1:
        directory = runs / "retention/r1" / model / "stream" / suite
        pattern = "dump/tsample_c0_r1.0_seed*.jsonl.gz"
    else:
        directory = runs / "timing" / READ_ROOTS[model] / suite
        pattern = "*/dump/tsample_c0_r1.0_seed*.jsonl.gz"
    paths = {}
    for path in sorted(directory.glob(pattern)):
        seed = int(path.name.split("_seed")[1].split(".")[0])
        if seed in paths:
            raise ValueError(f"Duplicate dump for {model} {suite} seed {seed}")
        paths[seed] = path
    return paths


def expected_ids(runs):
    expected = defaultdict(set)
    context = runs / "timing/b18/replanned/eval_context.jsonl"
    if context.exists():
        with context.open() as stream:
            for row in map(json.loads, stream):
                expected[row["dataset"]].add(row["spec"]["id"])
    for suite in R1:
        specs = runs / f"retention/r1/specs/specs_r1_{suite}.jsonl"
        if specs.exists():
            with specs.open() as stream:
                expected[suite].update(row["id"] for row in map(json.loads, stream))
    return expected


def score_dump(path, suite, parser, tok):
    seen = set()
    with gzip.open(path, "rt") as stream:
        for row in map(json.loads, stream):
            sid = row["spec"]["id"]
            if sid in seen or (suite in R1 and row["spec"]["set"] != suite):
                raise ValueError(f"Duplicate or unexpected {sid} in {path}")
            seen.add(sid)
            counts, cases = score_item(turns(row, parser, tok, suite in READ), tok)
            yield sid, counts, cases


def analyze(runs, tok):
    parser = Segments(tok)
    expected = expected_ids(runs)
    models, pairs, missing = {}, {}, []
    examples = {}
    flags = {}
    sources = {m: {s: dumps(runs, m, s) for s in SUITES} for m in READ_ROOTS}
    read_seeds = {0, 1}
    for paths in sources.values():
        for suite in READ:
            read_seeds.update(paths[suite])

    for model, paths in sources.items():
        pooled = {}
        models[model] = {}
        flags[model] = {}
        for suite, by_seed in paths.items():
            items = {}
            seeds = {0} if suite in R1 else read_seeds
            for seed in sorted(seeds | by_seed.keys()):
                if seed not in by_seed:
                    missing.append(f"{model} {suite} seed {seed} missing")
                    continue
                ids = set()
                for sid, counts, cases in score_dump(by_seed[seed], suite, parser, tok):
                    ids.add(sid)
                    key = suite, seed, sid
                    items[key] = counts
                    flags[model][key] = counts[PRIMARY] > 0
                    if model == "N1d160":
                        for case in cases:
                            examples.setdefault(case["precedent"], dict(suite=suite, seed=seed, id=sid, **case))
                if not ids or (suite in R1 and len(ids) != R1[suite]) or (expected[suite] and ids != expected[suite]):
                    missing.append(f"{model} {suite} seed {seed} has {len(ids)} items, "
                                   f"expected {R1.get(suite, len(expected[suite]))}, "
                                   f"{len(expected[suite] - ids)} expected IDs absent")
            models[model][suite] = summarize(items)
            print(model, suite, models[model][suite]["seed_items"], flush=True)
            if suite in READ:
                pooled.update(items)
        models[model]["pooled_read"] = summarize(pooled)

    for suite in (*SUITES, "pooled_read"):
        include = READ if suite == "pooled_read" else (suite,)
        pairs[suite] = paired(*({k: v for k, v in flags[m].items() if k[0] in include}
                                for m in ("N1d160", "N1c")))
    reader = reader_check(runs / "retention/r1/anchoring", flags["N1d160"])
    if reader is None:
        missing.append("N1d160 reader or extract unavailable")
    above = any(pairs[s].get("ci95_pp", [0])[0] > 0 for s in ("math500", "pooled_read"))
    result = dict(models=models, pairs=pairs, clearly_above=above, missing=missing, reader=reader,
                  primary_ratio=PRIMARY, bootstrap=dict(seed=SEED, draws=DRAWS))
    return result, list(examples.values())[:3]


def rate_cell(metric):
    if not metric["n"]:
        return "—"
    text = f'{metric["count"]}/{metric["n"]} ({metric["pct"]:.2f}%)'
    if "wilson95_pct" in metric:
        text += " " + interval(metric["wilson95_pct"])
    return text


def interval(bounds):
    return "[%.3f, %.3f]" % tuple(bounds)


def decision(result):
    return "Clearly above: " + ("yes" if result["clearly_above"] else "no")


def markdown(result):
    lines = ["# Repeated reply segments", "", decision(result), "",
             "One item per suite, decode seed and spec ID, including silent traces. "
             "R1 uses one turn per item. Timing starts a fresh comparison at each delivered user input "
             "unit (main or remark), assigned by the reply opening clock. Wakes alone do not reset it.",
             "", "Both replies need ≥3 normalized words. Short replies still count in denominators. "
             "NFKC, lowercase, delete ASCII and Unicode punctuation, collapse whitespace. "
             "SequenceMatcher (earlier first, defaults) or containment at ≥20 shorter characters. "
             "Item and heavy (≥3 repeats) intervals are Wilson 95%, in percent. "
             "A dash means no denominator.", ""]
    for ratio in (PRIMARY, .80, .95):
        title = "Primary" if ratio == PRIMARY else "Sensitivity"
        lines += [f"## {title} at {ratio:.2f}", "",
                  "| Model | Suite | Items by seed | Segments | Short | Repeats / after first | "
                  "Items with repeats | Heavy | Max |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for model, suites in result["models"].items():
            for suite, row in suites.items():
                seeds = ", ".join(f"s{k} {v}" for k, v in row["seed_items"].items()) or "missing"
                rates = row["rates"][f"{ratio:.2f}"]
                cells = " | ".join(rate_cell(rates[k]) for k in ("repeated_segments", "items", "heavy"))
                lines.append(f'| {model} | {suite} | {seeds} | {row["segments"]} | {row["short"]} | '
                             f'{cells} | {rates["max_repeats"] if row["seed_items"] else "—"} |')
        lines.append("")
    lines += ["## N1d160 minus N1c at 0.90", "",
              f"Paired item differences in percentage points with {DRAWS:,} percentile bootstrap draws "
              f"using `{SEED}`. The second interval groups identical spec IDs across seeds and suites. "
              "McNemar is exact and two-sided on matched traces. Clearly above requires a positive lower "
              "item bootstrap bound on MATH500 or pooled reads.", "",
              "| Suite | Pairs | Unmatched D / C | D only | C only | Δ pp | 95% CI | ID block 95% CI | p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for suite, p in result["pairs"].items():
        prefix = f'| {suite} | {p["n"]} | {p["unmatched_d"]} / {p["unmatched_c"]} |'
        lines.append(prefix + (f' {p["d_only"]} | {p["c_only"]} | {p["difference_pp"]:+.3f} | '
                               f'{interval(p["ci95_pp"])} | {interval(p["id_block_ci95_pp"])} | '
                               f'{p["mcnemar_exact_p"]:.6g} |' if p["n"] else " — | — | — | — | — | — |"))
    lines += ["", "## Thinking before each repeat at 0.90", "",
              "Use the latest qualifying earlier reply. In priority order, count spans with <5 thinking tokens, "
              "then a sentence match at 0.90 or ≥50% word coverage by repeated 8-grams since the first reply. "
              "Of the rest, unfinished means missing terminal punctuation or no new digit number or simple "
              "equality relative to thinking and replies through the match. Everything else is other.", "",
              "| Model | Suite | " + " | ".join(CLASSES) + " |", "|---|---|---:|---:|---:|---:|"]
    for model, suites in result["models"].items():
        for suite, row in suites.items():
            lines.append(f'| {model} | {suite} | ' + " | ".join(str(row["precedents"][k]) for k in CLASSES) + " |")
    reader = result["reader"]
    if reader:
        lines += ["", "## N1d160 MATH500 blind check", "",
                  f'{reader["flagged"]}/{len(reader["repetition"])} repetition labels flagged '
                  f'({reader["missing"]} missing) among {reader["n_read"]} read items.', ""]
        for sid, value in reader["repetition"].items():
            lines.append(f'- `{sid}` — ' + ("missing" if value is None else "yes" if value else "no"))
    lines += ["", "## Missing data", "", *(["- " + x for x in result["missing"]] or ["None."])]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=os.environ.get("RTSTREAM_ROOT"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.storage:
        parser.error("Set RTSTREAM_ROOT or pass --storage")
    from transformers import AutoTokenizer

    runs = args.storage / "runs"
    tok = AutoTokenizer.from_pretrained(runs / "rt_base_markers", local_files_only=True)
    result, examples = analyze(runs, tok)
    out = args.out or runs / "timing/repetition"
    out.mkdir(parents=True, exist_ok=True)
    (out / "repeated_segments.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "repeated_segments.md").write_text(markdown(result))
    (out / "examples_N1d160.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in examples))
    print(decision(result))


if __name__ == "__main__":
    main()
