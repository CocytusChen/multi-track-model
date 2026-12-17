"""CPU follow-up to B35h. Run with python -m analysis.exp02.timing_b35_cases."""

from rtstream import paths as rtpaths

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re

import numpy as np

from analysis.exp02 import p3_metrics, timing_b35_pool as pool, timing_eval as ev, timing_policy as policy
from analysis.exp02.timing_policy import RATE, R_ID
from analysis.exp02.turnstate_stats import T_ID
from rtstream.format import Ids, STEPS_PER_TICK, TS_IDS
from rtstream.p3_wait_pilot import checkin_ok

GAPS = ("<0.6", "[0.6,1)", ">=1")
FIXED = round(.88 * RATE)
REASONS = ("word count", "digit", "CHECKIN_WORDS miss", "content-word overlap")


def percentiles(values):
    return dict(n=len(values), p10_p50_p90=np.percentile(values, pool.QUANTILES).tolist() if values else None)


def fraction(hits, n):
    return dict(hits=hits, n=n, value=100 * (hits / n) if n else None)


def gap_bin(steps):
    return GAPS[0 if steps < policy.MIN_OPEN else 1 if steps < RATE else 2]


def floors(gap, timer):
    # The next delivery preempts both clocks on a tie.
    return dict(fixed=FIXED < gap, seeded=timer < gap)


def gap_events(row, states, trace, labels, spec):
    """Emit the full partition and, independently, the input-wins subset."""
    due = {a["prefix"]: a["step"] for a in row["policy"] if a["kind"] == "open"}
    markers = policy.opening_clocks(trace)
    if sorted(row["openings"] + row["checkins"]) != markers:
        raise ValueError(f"{row['id']}: trace and score disagree on [r]")
    texts = list(policy.prefixes(spec["units"]))
    for s, following in zip(states, states[1:]):
        gap = following.start - s.start
        if gap >= policy.MIN_OPEN and s.kind != "R":
            continue
        band = gap_bin(gap)
        times = row["openings"] if s.kind == "R" else markers
        first = next((t for t in times if s.start <= t < following.start), None)
        # Every possible seeded timer loses in the raw sub-minimum gaps.
        timer = policy.draw(spec["id"], s.index, "open") if s.kind == "R" else policy.MIN_OPEN
        flags = dict(open=first is not None, early=first is not None and
                     ev.is_too_early(True, s.kind, first - s.start), **floors(gap, timer))
        if gap < policy.MIN_OPEN:
            yield "raw", flags
            if labels.get(texts[s.index], -1) >= .5:
                yield "raw_label", flags
        if s.kind == "R":
            if due.get(s.index) != (s.start + timer if flags["seeded"] else None):
                raise ValueError(f"{spec['id']}: policy timer mismatch")
            yield band, flags
            if s.index not in due:
                yield "short " + band, flags
                yield "short", flags


def bootstrap(items):
    """Match pool.summarize's sorted whole-ID draws, including IDs with zero events."""
    groups = [*GAPS, "raw", "raw_label", *("short " + b for b in GAPS), "short"]
    names = ("open", "early", "fixed", "seeded")
    totals = np.array([[[items[sid][g][k] for k in ("n", *names)] for g in groups]
                       for sid in sorted(items)], dtype=float)
    rng = np.random.default_rng(pool.BOOT_SEED)
    draws = np.empty((pool.REPLICATES, *totals.shape[1:]))
    for draw in draws:
        w = np.bincount(rng.integers(len(items), size=len(items)), minlength=len(items))
        draw[:] = (w @ totals.reshape(len(items), -1)).reshape(draw.shape)
    result = {}
    for i, (n, *hits) in enumerate(totals.sum(axis=0).astype(int).tolist()):
        group = result[groups[i]] = {}
        den = draws[:, i, 0]
        for j, k in enumerate(names, 1):
            rates = np.divide(100 * draws[:, i, j], den, out=np.full(len(den), np.nan), where=den > 0)
            group[k] = dict(**fraction(hits[j - 1], n), **pool.interval(rates))
    return result


def detector(text, heard):
    overlap = sorted(ev.content_words(text) & ev.content_words(heard))
    tests = [not 0 < len(text.split()) <= 20, bool(re.search(r"\d", text)),
             not ev.CHECKIN_WORDS.search(text), bool(overlap)]
    reasons = [reason for reason, failed in zip(REASONS, tests) if failed]
    passed = ev.checkin_text(text, heard)
    if passed != (not reasons):
        raise ValueError("Detector predicates changed")
    return dict(text=text, heard=heard, passed=passed, reasons=reasons, overlap=overlap)


def token_counts(trace, left, right):
    lo, hi = (bisect_left(trace["clock_at"], step) for step in (left, right))
    counts = Counter()
    for i in range(lo, hi):
        role, kind = trace["roles"][i], trace["kinds"][i]
        counts[f"{role}/{kind or 'untyped'}"] += 1
    return counts, [i for i in range(lo, hi) if trace["roles"][i] == "model"]


def classify_bin(trace, left, right):
    counts, model = token_counts(trace, left, right)
    tokens = [trace["ids"][i] for i in model]
    return dict(kinds=counts, sleep=any(t in pool.SLEEPS for t in tokens), opening=R_ID in tokens,
                thinking=bool(counts["model/think"] or T_ID in tokens), nothing=not model)


def thinking_runs(trace, left, right):
    """Include [t] refreshes and ignore zero-step environment insertions."""
    runs = []
    current = []
    for i, (t, role, kind, step) in enumerate(zip(trace["ids"], trace["roles"], trace["kinds"],
                                                 trace["clock_at"], strict=True)):
        if role != "model":
            continue
        if kind != "think" and t != T_ID:
            current = []
            continue
        if not current or step != current[-1][0] + 1:
            current = []
            runs.append(current)
        current.append((step, i))
    return [run for run in runs if run[-1][0] >= left and run[0][0] < right]


def identity(row):
    return {k: row[k] for k in ("suite", "id", "seed")}


def residual(row, trace, start, stop, tok, ids):
    left, right = start + 20 * RATE, min(stop, trace["clock"] + 1)
    counts, model = token_counts(trace, left, right)
    runs = thinking_runs(trace, left, right)
    previous = next((i for i in reversed(range(bisect_left(trace["clock_at"], left)))
                     if trace["roles"][i] == "model"), None)
    carry = False
    sleep_start = wake = None
    if previous is not None and trace["ids"][previous] in pool.SLEEPS:
        sleep_start = trace["clock_at"][previous]
        wake = sleep_start + 1 + ids.sleep_ticks(trace["ids"][previous]) * STEPS_PER_TICK
        carry = wake >= right and not model
    spans = []
    for run in runs:
        spans.append(dict(start_s=(run[0][0] - start) / RATE, tokens=len(run), seconds=len(run) / RATE,
                          text_tokens=sum(trace["kinds"][i] == "think" for _, i in run),
                          bin_seconds=sum(left <= t < right for t, _ in run) / RATE,
                          bin_tokens=sum(left <= t < right for t, _ in run)))
    continuous = len(spans) == 1 and spans[0]["bin_tokens"] == len(model) == right - left
    text = tok.decode([trace["ids"][i] for i in model], skip_special_tokens=True)
    full_text = tok.decode([trace["ids"][i] for run in runs for _, i in run], skip_special_tokens=True)
    return dict(**identity(row), start=start, stop=stop, left=left, right=right, trace_end=trace["clock"],
                ends_inside=left <= trace["clock"] < stop, bin_seconds=(right - left) / RATE,
                kinds=counts, model_tokens=len(model), continuous=continuous, runs=spans,
                prior_sleep=sleep_start, scheduled_wake=wake, covered_by_sleep=carry,
                text=text[:300], run_text=full_text[:300])


def checkin_windows(row, context, states, trace, tok, *, clip):
    """Union across due prefixes per episode. Also retain a literal wall-clock view across resumptions."""
    spec = context["spec"]
    arrivals = ev.score_arrivals(trace, context)
    nulls = ev.null_intervals(spec, arrivals, states, min(context["clock"], trace["clock"]))
    intervals = {s.index: (s.start, s.stop) for s in states if s.kind == "N"}
    intervals.update({p: (a, b) for p, a, b in nulls})
    windows = []
    for action in row["policy"]:
        if action["kind"] != "checkin":
            continue
        p = action["prefix"]
        start, stop = intervals[p]
        if start + policy.draw(spec["id"], p, "checkin") != action["step"]:
            raise ValueError(f"{spec['id']}: N onset mismatch")
        left = start + 8 * RATE
        right = min(start + 12 * RATE, trace["clock"] + 1)
        if clip:
            right = min(right, stop)
        windows.append(dict(prefix=p, onset=start, stop=stop, left=left, right=right))
    if not windows:
        raise ValueError(f"{spec['id']}: eligibility without a due timer")
    indices = set()
    for w in windows:
        _, model = token_counts(trace, w["left"], w["right"])
        indices.update(model)
    kinds = Counter(trace["kinds"][i] for i in indices)
    tokens = [trace["ids"][i] for i in sorted(indices)]
    texts = list(policy.prefixes(spec["units"]))
    starts = [s.start for s in states]
    openings = []
    if R_ID in tokens:
        replies = list(ev.segments(trace, tok, opening_positions=indices))
        flags = ev.opening_flags(spec, arrivals, states, nulls, replies, include_context=True)
        for (t, text), f in zip(replies, flags, strict=True):
            i = bisect_right(starts, t) - 1
            heard = texts[states[i].index] if i >= 0 else ""
            openings.append(dict(step=t, state=f["kind"], elapsed_s=f["elapsed"] / RATE, **detector(text, heard)))
    if len(openings) != tokens.count(R_ID):
        raise ValueError("Missing opening text")
    return dict(**identity(row), windows=windows, observed=any(w["left"] < w["right"] for w in windows),
                openings=openings, kinds=kinds, sleep=any(t in pool.SLEEPS for t in tokens),
                thinking=bool(kinds["think"]), think_marker=T_ID in tokens, nothing=not indices,
                continuing_reply=bool(kinds["reply"] and not openings),
                text=tok.decode(tokens, skip_special_tokens=True)[:300])


def episodes(timing):
    """Join all dumps, including short raw gaps and eligible content outside the pool's case 5."""
    suites = pool.eval_paths(timing.parents[1])
    contexts = {(x["dataset"], x["spec"]["id"]): x for x in pool.rows(timing / "b18/replanned/eval_context.jsonl")}
    for rel, seeds in (("A_rqb/read_restricted", (0, 1)), ("b35h_checks/read_restricted_s23", (2, 3))):
        root = timing / "b35" / rel
        for name in ("full.DONE", "h1_head.sha256"):
            if (root / name).read_text().strip() != pool.HEAD:
                raise ValueError(f"{root}: wrong {name}")
        expected = {(suite, seed, sid) for suite, sid in contexts if suite in suites for seed in seeds}
        scores = {}
        for row in pool.rows(root / "vs_timing_w2/candidate.jsonl"):
            key = row["suite"], row["seed"], row["id"]
            expected.remove(key)
            scores[key] = row
        if expected:
            raise ValueError(f"{root}: missing {len(expected)} scores")
        for suite, path in suites.items():
            for seed in seeds:
                dump = root / "eval" / suite / path.stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
                for trace in pool.rows(dump):
                    sid = trace["spec"]["id"]
                    yield scores.pop((suite, seed, sid)), contexts[suite, sid], trace
        if scores:
            raise ValueError(f"{root}: missing {len(scores)} traces")


def window_summary(records):
    openings = [o for r in records for o in r["openings"]]
    failed = Counter(reason for o in openings for reason in o["reasons"])
    return dict(episodes=len(records), windows=sum(len(r["windows"]) for r in records),
                opening_episodes=sum(bool(r["openings"]) for r in records), openings=len(openings),
                with_text=sum(bool(o["text"]) for o in openings), rejected=sum(not o["passed"] for o in openings),
                reasons={k: failed[k] for k in REASONS}, states=Counter(o["state"] for o in openings),
                **{k: sum(r[k] for r in records) for k in
                   ("observed", "sleep", "thinking", "think_marker", "continuing_reply", "nothing")})


def wait_summary(counts, records):
    n = counts.total()
    kinds = sum((r["kinds"] for r in records), Counter())
    spans = [s for r in records for s in r["runs"]]
    return dict(observed=n, sleep=counts["sleep"] + counts["both"], opening=counts["opening"] + counts["both"],
                covering_sleep_steps=Counter(r["scheduled_wake"] - r["prior_sleep"] for r in records
                                             if r["covered_by_sleep"]),
                both=counts["both"], neither=len(records), kinds=kinds, tokens=kinds.total(),
                **{k: sum(r[k] for r in records) for k in ("covered_by_sleep", "continuous", "ends_inside")},
                no_tokens=sum(not r["kinds"] for r in records),
                distributions={**{k: percentiles([r[k] for r in records]) for k in ("bin_seconds", "model_tokens")},
                               **{k: percentiles([s[k] for s in spans])
                                  for k in ("start_s", "tokens", "text_tokens", "seconds", "bin_tokens")}})


def evaluate(timing, tok, ids):
    labels, _ = pool.label_cache(None, [timing / "b18/strict.json"], threshold=.5)
    items = defaultdict(lambda: defaultdict(Counter))
    counts, suites = Counter(), Counter()
    pool_total = 0
    residuals, eligible, wall = [], [], []
    for row, ctx, trace in episodes(timing):
        spec, suite = ctx["spec"], row["suite"]
        suites[suite] += 1
        pool_total += suite in ("wait_a", "wait_b") or spec["task"] == "null"
        states = list(policy.states(spec, ctx["arrivals"], labels, end=ctx["clock"], threshold=.5))
        events = defaultdict(list)
        for k, v in pool.case_events(row, ctx, labels, trace):
            events[k].append(v)
        item = items[row["id"]]
        short = []
        for key, flags in gap_events(row, states, trace, labels, spec):
            item[key].update(n=1, **flags)
            if key == "short":
                short.append((flags["open"], flags["early"]))
        if short != list(zip(events["short_open"], events["short_early"], strict=True)):
            raise ValueError(f"{row['id']}: different short events")
        if row["checkin_eligible"] or events["opening_20"]:
            p3_metrics.derive_kinds(trace, tok)
        if row["checkin_eligible"]:
            for clip, target in ((True, eligible), (False, wall)):
                record = checkin_windows(row, ctx, states, trace, tok, clip=clip)
                record.update(pooled=bool(events["checkin_present"]), present=row["checkin_present"])
                target.append(record)
        if events["opening_20"]:
            start, stop = policy.wait_window(spec)
            flags = classify_bin(trace, start + 20 * RATE, min(stop, trace["clock"] + 1))
            opening, sleep = events["opening_20"][0], events["sleep_20"][0]
            if (flags["opening"], flags["sleep"]) != (opening, sleep):
                raise ValueError("Pool bin mismatch")
            counts["both" if sleep and opening else "sleep" if sleep else "opening" if opening else "neither"] += 1
            if not (sleep or opening):
                residuals.append(residual(row, trace, start, stop, tok, ids))

    gaps = bootstrap(items)
    waits = wait_summary(counts, residuals)
    pooled = [r for r in eligible if r["pooled"]]
    check = json.loads((timing / "b35/b35h_checks/pool/pooled.json").read_bytes())
    ref = check["columns"]["pooled"]
    if (len(items) != check["items"] or gaps["short"]["open"] != ref["short_open"]
            or gaps["short"]["early"] != ref["short_early"]):
        raise ValueError("Short gap bootstrap differs from pool")
    for k, hits, n in (("sleep_20", waits["sleep"], waits["observed"]),
                       ("opening_20", waits["opening"], waits["observed"]),
                       ("checkin_present", sum(r["present"] for r in pooled), len(pooled))):
        if (hits, n) != (ref[k]["hits"], ref[k]["n"]):
            raise ValueError(f"{k} differs from pool")
    evaluation = {}
    for key in [*suites, "all", "pool"]:
        def select(r):
            return key == "all" or (key == "pool" and r["pooled"]) or r["suite"] == key
        subset = [r for r in eligible if select(r)]
        evaluation[key] = dict(total=suites.total() if key == "all" else suites.get(key, pool_total),
                               present=sum(r["present"] for r in subset), silence=window_summary(subset),
                               wall=window_summary([r for r in wall if select(r)]))
    return dict(items=len(items), gaps=gaps), evaluation, waits, eligible, wall, residuals


def source_delay(receipt, ordinal):
    """Resolve a sleep interrupted by input reordered across it by a BT boundary edit."""
    for episode in pool.rows(Path(receipt["input"])):
        if episode["spec"]["id"] == receipt["id"]:
            clock = policy.opening_clocks(episode)[ordinal]
            onset = max(a[0] for a in episode["arrivals"] if a[0] <= clock)
            edit = next(e for e in receipt["boundary_edits"] if e["ordinal"] == ordinal)
            return clock + edit["delay_steps"] - onset
    raise ValueError(f"{receipt['id']}: missing original clock")


def heard_input(tokens, mask, arrivals, stop, prior, special, tok):
    """Keep delivered units, excluding masked branch history. Separate post-opening input."""
    parts = [[], []]
    for pos in arrivals:
        if pos >= stop:
            break
        for i in range(pos + 1, stop):
            if mask[i] or tokens[i] in special:
                break
            parts[int(pos > prior)].append(tokens[i])
    return " ".join(tok.decode(part).strip() for part in parts if part)


def training_openings(row, tok, ids, receipt=None):
    """Enumerate supervised [r] only. Reconstruct elapsed silence locally after the last <in>.

    Charge the full timer even on an unmatched sleep as an upper bound. Check
    ambiguous long intervals against the source before counting them.
    """
    tokens, mask = row["input_ids"], row["model"]
    inputs = set(ids.in_d.values())
    wakes = set(ids.wake_k.values())
    env = inputs | wakes | set(ids.now_s.values())
    controls = set(ids.modes + [ids.end, *TS_IDS])
    arrivals = [i for i, t in enumerate(tokens) if t in inputs]
    timing = row.get("timing_policy") or (receipt or {}).get("timing_policy") or {}
    previous = -1
    for ordinal, i in enumerate(i for i, t in enumerate(tokens) if t == R_ID):
        prior, previous = previous, i
        if not mask[i]:
            continue
        j = bisect_left(arrivals, i)
        last = arrivals[j - 1] if j else -1
        rule_b = timing.get("treatment") == "checkin" and prior < 0
        # A superset of possible N/null cases. A completed non-null request is R.
        possible = j < len(arrivals) or row["task"] == "null" or row.get("incomplete_request")
        if not (rule_b or possible):
            yield None
            continue
        elapsed = 0
        unmatched = False
        user_text = True
        for k in range(last + 1, i):
            token = tokens[k]
            if token in controls or mask[k]:
                user_text = False
            if token in env or token in TS_IDS or user_text:
                continue
            elapsed += 1
            if token in pool.SLEEPS:
                elapsed += ids.sleep_ticks(token) * STEPS_PER_TICK
                unmatched |= tokens[k + 1] not in wakes
        resolved = False
        if rule_b:
            elapsed = timing["checkin"] - timing["window"][0]
        elif unmatched and elapsed >= 8 * RATE:
            elapsed = source_delay(receipt, ordinal)
            resolved = True
        reply = []
        for k in range(i + 1, len(tokens)):
            if tokens[k] in controls:
                break
            if mask[k]:
                reply.append(tokens[k])
        text = tok.decode(reply).strip()
        heard = heard_input(tokens, mask, arrivals, i, prior, env | controls, tok)
        # A separate text audit includes immediate acknowledgements. Detector
        # acceptance is never a requirement for counting a timed target.
        yield dict(id=row["id"], task=row["task"], position=i, delay_s=elapsed / RATE, rule_b=rule_b,
                   followup_null=row["task"] == "null" and 0 <= prior < last,
                   timed=rule_b or elapsed >= 8 * RATE, resolved=resolved, unmatched=unmatched,
                   **detector(text, heard))


def summarize_targets(records):
    return dict(count=len(records), passed=fraction(sum(r["passed"] for r in records), len(records)),
                delay_s=percentiles([r["delay_s"] for r in records]))


def training(path, tok, ids):
    manifest = json.loads((path / "manifest.json").read_bytes())
    policy_info = manifest["timing_policy"]
    families = defaultdict(Counter)
    receipts = {r["id"]: {k: r.get(k) for k in ("id", "kind", "timing_policy", "input", "boundary_edits")}
                for r in pool.rows(path / "selection_ids.jsonl")}
    targets, incidental, resolved, null_replies = [], [], [], []
    for row in pool.rows(path / "train.jsonl"):
        receipt = receipts.pop(row["id"])
        kind, treatment = receipt["kind"], (receipt["timing_policy"] or {}).get("treatment")
        rule = {"checkin": "B", "explicit_wait": "A"}.get(treatment)
        if rule and policy_info["no_wait"]:
            raise ValueError("Wait receipt in a no_wait export")
        key = row["task"], row.get("wait_cat"), rule, row["task"] == "null"
        counts = families[key]
        counts[kind] += 1
        counts["rows"] += 1
        for opening in training_openings(row, tok, ids, receipt):
            counts["openings"] += 1
            if opening is None:
                continue
            counts["screened"] += 1
            if opening["resolved"]:
                resolved.append(opening)
            if opening["followup_null"]:
                null_replies.append(opening)
            if opening["timed"]:
                opening["family"] = key
                counts["targets"] += 1
                targets.append(opening)
            elif opening["passed"]:
                counts["early_matches"] += 1
                incidental.append(opening)
    total = sum(families.values(), Counter())
    if receipts or total["rows"] != manifest["totals"]["examples"]:
        raise ValueError(f"{path}: training rows and selection receipts disagree")
    target_ids = {r["id"] for r in targets}
    null_matches = [r for r in incidental if r["followup_null"]]
    form = [r for r in null_replies if checkin_ok(r["text"], r["heard"], []) is None]
    report = dict(no_wait=policy_info["no_wait"], added=len(policy_info["added"]), resolved=resolved,
                  rows=fraction(len(target_ids), total["rows"]), openings=fraction(len(targets), total["openings"]),
                  targets=summarize_targets(targets), screened=total["screened"],
                  early_matches=summarize_targets(incidental),
                  null_replies=summarize_targets(null_replies), teacher_filter=summarize_targets(form),
                  followup_null=summarize_targets(null_matches), families=[])
    for key, c in sorted(families.items()):
        task, cat, rule, null = key
        report["families"].append(dict(task=task, wait_cat=cat, wait_rule=rule, null=null,
                                       delay_s=percentiles([r["delay_s"] for r in targets if r["family"] == key]),
                                       **{k: c[k] for k in ("rows", "streaming", "branch", "chat", "openings",
                                                             "targets", "early_matches", "screened")}))
    return report, targets, incidental, form


def wording_control(timing):
    """Frozen teacher wording selected before export, kept out of both training denominators."""
    return [dict(id=r["id"], **detector(r["spec"]["checkin_text"], r["spec"]["heard"]))
            for r in pool.rows(timing / "b19/wait_ready/wait_selection.jsonl") if r["rule"] == "B"]


def pct(m):
    if not m["n"]:
        return "— (n=0)"
    ci = " [%.3f, %.3f]" % tuple(m["ci"]) if m.get("ci") else ""
    return f"{m['hits']:,}/{m['n']:,} ({m['value']:.3f}%{ci})"


def quantiles(q):
    values = q["p10_p50_p90"]
    return (" / ".join(f"{v:.3f}" for v in values) if values else "—") + f" (n={q['n']})"


def clean(text):
    return " ".join(text.split()).replace("|", r"\|")


def describe_counts(counts):
    return ", ".join(f"{n} {key}" for key, n in counts.items()) or "none"


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    for row in rows:
        lines.append("| " + " | ".join(clean(str(v)) for v in row) + " |")
    lines.append("")


def examples_by_result(records):
    passed = [r for r in records if r["passed"]]
    failed = [r for r in records if not r["passed"]]
    return (failed[:3] + passed + failed[3:])[:5]


def example_episodes(records):
    filters = [lambda r: r["openings"], lambda r: r["continuing_reply"], lambda r: r["nothing"],
               lambda r: r["thinking"] and not r["sleep"], lambda r: r["sleep"] and r["suite"] == "wait_b"]
    return [next(r for r in records if keep(r)) for keep in filters]


def markdown(report):
    case2, case5, w = report["case2"], report["case5"], report["case6"]
    g = case2["gaps"]
    n_r = sum(g[k]["open"]["n"] for k in GAPS)
    lines = ["# B35i · A_rqb, seeds 0–3", "", "## 1. Case 2 · Next main arrival", "",
             f"**{g[GAPS[0]]['open']['n']}/{n_r} R gaps below 0.6 s.** At threshold 0.5, states() suppresses "
             "intermediate labels below MIN_OPEN (30 steps). The raw row uses every adjacent pair of main "
             "arrivals and actual model [r] markers. The cached-positive subset ignores the eligibility mask "
             "only when looking up the text label. Neither row enters the R denominator.", "",
             f"Cells give hits/events and percentages with 95% intervals. Each of {pool.REPLICATES:,} draws "
             f"resampled {case2['items']:,} entire spec IDs across suites and seeds, with seed {pool.BOOT_SEED}. "
             "Arrival wins ties. Too early uses the first opening and the eval state, with a 0.5 s cutoff "
             "on R and 8 s on N. The clocks show the share where the timer alone beats the next arrival."]
    table(lines, ["Gap in seconds", "Opened", "Too early", "Fixed 0.88 s", "Seeded"],
          [[label, *(pct(g[k][m]) for m in ("open", "early", "fixed", "seeded"))]
           for label, k in [("R <0.6", GAPS[0]), ("Raw <0.6", "raw"), ("Raw <0.6, cached ≥0.5", "raw_label"),
                            ("R [0.6, 1)", GAPS[1]), ("R ≥1, context", GAPS[2]), ("Pool short_open", "short")]])
    mid, short = g[GAPS[1]], g["short"]
    lines += ["The pool keeps only R gaps where input wins or ties the seeded draw. All "
              f"{short['open']['n']} of these are in [0.6, 1) s. The other {mid['seeded']['hits']} of "
              f"{mid['open']['n']} reach the seeded timer and contribute "
              f"{mid['open']['hits'] - short['open']['hits']} openings. The teacher rate is zero on the "
              "input-wins subset by construction. The all-gap rows also include case 1. "
              "Both short estimates and bootstrap intervals match pooled.json.", "",
              "## 2. Case 5 · Training and detection", "", "### Exported supervision", "",
              "Count each train.jsonl row once, including chat and branches. Count only loss-bearing [r] tokens. "
              "Both manifests set no_wait=true and add zero wait rows. Selection receipts contain no rule A or B. "
              "For other timed targets, screen all null openings and all openings with further input, regardless "
              "of wording. Neither export has a screened opening at ≥8 s. Final ordinary requests are R.", "",
              "Timing starts at the last input, at 50 steps/s including timer jumps. "
              "An unmatched sleep gives an upper bound. For bounds reaching 8 s, source arrival and opening "
              "clocks plus the recorded boundary edit give the actual delay."]
    training_data = case5["training"]
    for name, t in training_data.items():
        for r in t["resolved"]:
            lines.append(f"{name} {r['id']} resolved to {r['delay_s']:.2f} s.")
    table(lines, ["Export", "Rows with targets", "Targets / all [r]", "Screened [r]", "Delay p10/p50/p90 s", "Pass"],
          [[name, pct(t["rows"]), pct(t["openings"]), t["screened"], quantiles(t["targets"]["delay_s"]),
            pct(t["targets"]["passed"])] for name, t in training_data.items()])
    lines += ["Family counts below use each export's totals above. Dashes mean no wait category or rule. "
              "With zero timed targets, delay and detector pass rate are undefined in every family."]
    table(lines, ["Export", "Task", "Category / rule", "Null", "Rows", "[r]", "Screened", "Timed", "Early text matches"],
          [[name, f["task"], f"{f['wait_cat'] or '—'} / {f['wait_rule'] or '—'}", f["null"], f["rows"],
            f["openings"], f["screened"], f["targets"], f["early_matches"]]
           for name, t in training_data.items() for f in t["families"]])
    lines += ["### Earlier replies and separate wording control", "",
              "A null follow-up here has another input after a previous [r] on a null task. This broad screen "
              "includes acknowledgements and resumed answers. Its delay starts at the last delivered unit. "
              "The teacher wording filter uses checkin_ok with an empty prior list and all delivered text. "
              "Passing it alone does not "
              "establish a check-in. The family table also includes pre-final text matches outside null."]
    table(lines, ["Export", "Detector / null follow-ups", "Detector / teacher-filter subset", "Matched delay p10/p50/p90 s",
                  "Matched rows / all rows", "Matches / all [r]"],
          [[name, pct(t["null_replies"]["passed"]), pct(t["teacher_filter"]["passed"]),
            quantiles(t["followup_null"]["delay_s"]), pct(t["matched_rows"]), pct(t["matched_openings"])]
           for name, t in training_data.items()])
    control = case5["wording_control"]
    lines += [f"**No timed training examples exist to sample.** As a separate text control, checkin_text passed "
              f"{pct(control['passed'])} of the selected rule-B texts in {control['source']}. "
              "These are outside both exports. Each test uses the recorded heard prefix. "
              f"Failure counts among {control['passed']['n'] - control['passed']['hits']} rejected texts "
              "can overlap. " + describe_counts(control["reasons"]) + "."]
    for title, sample in [("Rule-B control", control["examples"]), ("BT early null follow-ups passing checkin_ok",
                                                                    case5["early_examples"])]:
        lines += ["", "#### " + title]
        table(lines, ["ID", "Heard", "Reply", "Result", "Failures"],
              [[r["id"], r["heard"], r["text"], "pass" if r["passed"] else "fail", ", ".join(r["reasons"]) or "—"]
               for r in sample])
    lines += ["### A_rqb on eligible episodes", "",
              "The first view ends at input resumption or the end of the null interval. The second keeps the "
              "literal [8, 12) s clock even after resumption. Both stop at the trace horizon. Eval presence "
              "includes exactly 12 s. The pool uses wait suites and null tasks. Multiple due prefixes are "
              "counted once per episode for each behavior. Sleep, thinking text, continuing reply without a new [r], and no model "
              "tokens count episodes out of eligible episodes and may overlap. Rejections count markers."]
    for view, title in [("silence", "During the eligible silence"), ("wall", "Full [8, 12) s")]:
        lines += ["", "#### " + title]
        rows = []
        for name, e in case5["evaluation"].items():
            m = e[view]
            rows.append([name, f"{m['episodes']}/{e['total']}", m["windows"], e["present"], m["openings"],
                         m["with_text"], m["rejected"], m["sleep"], m["thinking"], m["continuing_reply"], m["nothing"]])
        table(lines, ["Suite", "Eligible / total", "Timers", "Eval present", "[r]", "With text", "Rejected",
                      "Sleep", "Think", "Continuing", "Nothing"], rows)
    lines += ["Every opening in the full clock view is shown below. The one after resumption belongs to a "
              "new prefix. With only one opening during eligible silence, a text filter could accept at most "
              "one episode. No earlier model read was needed for this comparison."]
    table(lines, ["Episode", "During silence", "Time from eligible onset (s)", "Reply", "Detector failures"],
          [[f"{r['id']} s{r['seed']}", r["during_silence"], r["from_due_onset_s"], r["text"], ", ".join(r["reasons"])]
           for r in case5["openings"]])
    lines += ["#### Five eligible episodes during silence"]
    table(lines, ["Episode", "Model kinds", "Sleep", "Text (up to 300 characters)"],
          [[f"{r['id']} s{r['seed']}", describe_counts(r["kinds"]), r["sleep"], r["text"] or "∅"]
           for r in case5["examples"]])
    n, rem = w["observed"], w["neither"]
    lines += ["## 3. Case 6 · Explicit wait at ≥20 s", "",
              f"Of {n} observed windows, sleep occurs in {pct(fraction(w['sleep'], n))}, opening in "
              f"{pct(fraction(w['opening'], n))} and both in {w['both']}/{n}. **Neither occurs in "
              f"{pct(fraction(rem, n))}.** The two marginals match pooled.json.", "",
              f"An earlier sleep covers {w['covered_by_sleep']}/{rem} residual bins through their right edge. "
              f"Those bins have no tokens ({w['no_tokens']}/{rem}). The other {w['continuous']}/{rem} have "
              f"one continuous thinking run each. Traces ending inside the bin number {w['ends_inside']}/{rem}. "
              f"Across {w['tokens']} tokens in {rem} bins, counts by role and kind are {describe_counts(w['kinds'])}. "
              "Kinds are derived with the eval parser, which leaves environment tokens untyped.", "",
              "Bins use the pool bounds [start + 20 s, min(wait end, trace clock + 1 step)). "
              "Runs extend in both directions across the bin boundaries, including after the wait ends. "
              "They require consecutive model steps in thinking mode. Repeated [t] counts as a model step, "
              "and zero-step environment insertions do not interrupt a run."]
    table(lines, ["Measure", "p10 / p50 / p90"], [[k, quantiles(v)] for k, v in w["distributions"].items()])
    lines += ["bin_seconds and model_tokens cover all residual bins. Other measures cover intersecting runs. "
              "start_s is relative to wait onset. text_tokens excludes [t].", "",
              "#### Five residual windows", "",
              "Only three bins contain text. The two empty examples show the previous sleep and scheduled wake "
              "in seconds from wait onset. Longer decoded run excerpts are in examples/residuals.jsonl."]
    table(lines, ["Episode", "Bin s", "Run start / tokens / seconds or sleep → wake", "Decoded bin text"],
          [[f"{r['id']} s{r['seed']}", r["bin_seconds"],
            " / ".join(str(s[k]) for k in ("start_s", "tokens", "seconds") for s in r["runs"]) if r["runs"] else
            f"{(r['prior_sleep'] - r['start']) / RATE:.2f} → {(r['scheduled_wake'] - r['start']) / RATE:.2f}",
            r["text"] or "∅"] for r in w["examples"]])
    lines += ["All example dumps are relative to this report. cases.json contains the file index and full counts."]
    return "\n".join(lines) + "\n"


def main():
    from transformers import AutoTokenizer

    timing = Path(rtpaths.root()) / "runs/timing"
    out = timing / "b35/b35i"
    (out / "examples").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(timing / "b30/sft_bt_s0/final", local_files_only=True)
    ids = Ids.of(tok)
    if ids.r != R_ID:
        raise ValueError("Wrong tokenizer")
    files = {}

    def dump(name, records):
        files[name] = f"examples/{name}.jsonl"
        with (out / files[name]).open("w") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    gaps, evaluation, waits, eligible, wall, residuals = evaluate(timing, tok, ids)
    gaps.update(replicates=pool.REPLICATES, seed=pool.BOOT_SEED, unit="spec ID", fixed_s=FIXED / RATE)
    waits["examples"] = sorted(residuals, key=lambda x: not x["model_tokens"])[:5]
    dump("residuals", residuals)
    dump("silence", eligible)
    dump("wall", wall)
    print("Validated short_open, short_early, checkin_present, sleep_20 and opening_20 against B35h", flush=True)
    openings = [dict(**identity(r), **o, during_silence=o in clipped["openings"],
                     from_due_onset_s=next((o["step"] - w["onset"]) / RATE for w in r["windows"]
                                           if w["left"] <= o["step"] < w["right"]))
                for r, clipped in zip(wall, eligible, strict=True) for o in r["openings"]]
    checkins = dict(evaluation=evaluation, examples=example_episodes(eligible), openings=openings, training={})
    for name, path in (("BT", "b30/export_bt4"), ("W2", "b21/export_w2")):
        data, targets, matches, filtered = training(timing / path / "arm_S", tok, ids)
        null = [r for r in matches if r["followup_null"]]
        data.update(matched_rows=fraction(len({r["id"] for r in null}), data["rows"]["n"]),
                    matched_openings=fraction(len(null), data["openings"]["n"]))
        checkins["training"][name] = data
        dump(name + "_targets", targets)
        dump(name + "_early_matches", matches)
        dump(name + "_null_teacher_filter", filtered)
        if name == "BT":
            checkins["early_examples"] = examples_by_result(filtered)
        print(name, data["rows"], data["openings"], flush=True)
    control = wording_control(timing)
    dump("wording_control", control)
    checkins["wording_control"] = dict(source="b19/wait_ready/wait_selection.jsonl",
                                      passed=fraction(sum(r["passed"] for r in control), len(control)),
                                      reasons={k: sum(k in r["reasons"] for r in control) for k in REASONS},
                                      examples=examples_by_result(control))
    report = dict(case2=gaps, case5=checkins, case6=waits, files=files)
    text = markdown(report)
    (out / "cases.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (out / "cases.md").write_text(text)
    print(out / "cases.md")


if __name__ == "__main__":
    main()
