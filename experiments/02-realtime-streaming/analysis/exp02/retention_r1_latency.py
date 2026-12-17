"""R1 MATH500 greedy cuts, matched comparisons and wait-time curves."""
from bisect import bisect_right
from collections import Counter
import gzip
import json
import math

from analysis.exp02 import p3_metrics, p3_retention as chat, retention_r1_judge as judge
from analysis.exp02.retention_r1_structure import DUMP, distribution, opening_delay, relative_delay, wilson

DEADLINES = (1, 5, 30, 90)
STREAMS = ("BT", "N1d160", "N1c", "B3_final", "A_rqb", "S")
SPEC = "specs/specs_r1_math500.jsonl"


def chat_rows(path, specs, *, exact=False):
    with path.open() as f:
        rows = list(map(json.loads, f))
    if exact and len(rows) != len(specs):
        raise ValueError(f"Expected only the R1 sample in {path}")
    return {row["id"]: row for row in chat.select_math500(rows, specs)}


def cut_item(row, cap):
    """Keep the visible prefix for agreement, even when it cannot earn credit."""
    n = min(row["n_tokens"], cap)
    k = row["think_tokens"]
    closed = row["closed"] and k < n
    truncated = row["truncated"] or row["n_tokens"] > cap
    reply = ""
    if closed and k + 1 < n:
        reply = row["reply"] if n == row["n_tokens"] else row["partial_replies"][str(cap)]
    item = judge.chat_item(dict(row, closed=closed, reply=reply))
    if closed and truncated:
        item["no_answer"] = "answer_truncated"
    return dict(item, cap=cap, n_tokens=n, think_tokens=min(k, n), closed=closed,
                truncated=truncated, reply=reply, answered=not item["no_answer"])


def cuts(out, specs):
    full = chat_rows(out / "chat16k/base.jsonl", specs, exact=True)
    for row in full.values():
        n, k = row["n_tokens"], row["think_tokens"]
        if not (0 <= k <= n <= chat.CUTS[-1]) or row["closed"] != (k < n):
            raise ValueError(f"Invalid chat16k lengths for {row['id']}")
    return [cut_item(row, cap) for cap in chat.CUTS for row in full.values()]


def judge_cuts(items):
    # A complete answer is identical at every later cut. Deduplicate across
    # problem IDs too, but never share a verdict on reply text alone.
    unique = {}
    for item in items:
        if item["answered"]:
            unique.setdefault(judge.PROMPT.format(**item), item)
    judged, summary = judge.evaluate(list(unique.values()), max_model_len=chat.CUTS[-1] + 2048)
    by_prompt = dict(zip(unique, judged, strict=True))
    rows = []
    for item in items:
        result = by_prompt[judge.PROMPT.format(**item)] if item["answered"] else {}
        rows.append(dict(item, raw=result.get("raw"), judge_verdict=result.get("judge_verdict", "NO_ANSWER")))
    return rows, summary


def agreement(out, specs, rows):
    path = out / "chat/base.jsonl"
    if not path.exists():
        path = out / "base/chat/base.jsonl"
    old = chat_rows(path, specs)
    sample = [r for r in rows if r["cap"] == chat.CUTS[0]]
    result = {}
    for field in ("closed", "reply"):
        diff = [r["id"] for r in sample if r[field] != old[r["id"]][field]]
        result[field] = dict(chat.proportion(len(sample) - len(diff), len(sample)),
                             mismatches=len(diff), mismatch_ids=diff)
    both = [r for r in sample if r["closed"] and old[r["id"]]["closed"]]
    result["reply_both_closed"] = chat.proportion(sum(r["reply"] == old[r["id"]]["reply"] for r in both), len(both))
    return result


def cut_metrics(rows):
    results = {}
    for cap in chat.CUTS:
        sample = [row for row in rows if row["cap"] == cap]
        n = len(sample)
        counts = Counter(row["judge_verdict"] for row in sample)
        hits = counts["CORRECT"]
        results[str(cap)] = dict(acc=dict(chat.proportion(hits, n), wilson95_pct=wilson(hits, n)),
                                 unclosed=chat.proportion(sum(not row["closed"] for row in sample), n),
                                 no_answer=counts["NO_ANSWER"], parse_failures=counts["PARSE_FAILURE"])
    return results


def read_cuts(out, specs):
    with (out / "chat16k/judge_math500.jsonl").open() as f:
        rows = list(map(json.loads, f))
    expected = {(item["cap"], item["id"]): item for item in cuts(out, specs)}
    for row in rows:
        key = row["cap"], row["id"]
        item = expected.pop(key, None)
        verdict = judge.parse_verdict(row["raw"]) if row["answered"] else "NO_ANSWER"
        if not item or row != dict(item, raw=row["raw"], judge_verdict=verdict):
            raise ValueError(f"Duplicate or stale chat16k verdict {key}")
    if expected:
        raise ValueError("Missing chat16k verdicts")
    return rows


def verdicts(out, specs, model, mode):
    path = out / model / f"judge/{mode}_math500.jsonl"
    stream = mode == "stream"
    ids = {spec["id"] if stream else key: key for key, spec in specs.items()}
    result = {}
    with path.open() as f:
        for row in map(json.loads, f):
            if not stream and row["id"] not in ids:
                continue
            key = ids.get(row["id"])
            if (key is None or key in result or row["problem"] != specs[key]["text"]
                    or row["gold"] != specs[key]["gold"]
                    or row["judge_verdict"] not in (*judge.VERDICTS, "PARSE_FAILURE", "NO_ANSWER")):
                raise ValueError(f"Invalid or mismatched {model} {mode} verdict {row['id']}")
            result[key] = row
    if result.keys() != specs.keys():
        raise ValueError(f"Incomplete {model} {mode} verdicts")
    return result


def paired(rows, baseline):
    hits = {key for key, row in rows.items() if row["judge_verdict"] == "CORRECT"}
    base = {key for key, row in baseline.items() if row["judge_verdict"] == "CORRECT"}
    return dict(correct=len(hits), no_answer=sum(r["judge_verdict"] == "NO_ANSWER" for r in rows.values()),
                only_model=len(hits - base), only_base=len(base - hits), both=len(base & hits),
                neither=len(rows) - len(base | hits))


def stream_times(run, specs, judged, tok):
    reply_id = tok.convert_tokens_to_ids("<|rt_r|>")
    ids = {spec["id"]: key for key, spec in specs.items()}
    times = []
    with gzip.open(run / DUMP, "rt") as f:
        for row in map(json.loads, f):
            spec = row["spec"]
            key = ids.pop(spec["id"], None)
            if key is None or any(spec[k] != specs[key][k] for k in ("set", "text", "gold")):
                raise ValueError(f"Unexpected or duplicate {run.name} dump item {spec['id']}")
            if len(row["ids"]) != len(row["roles"]) or len(row["ids"]) != len(row["clock_at"]):
                raise ValueError(f"Misaligned dump clocks for {key}")
            first = opening_delay(row, reply_id)
            segments = p3_metrics.reply_segments(p3_metrics.derive_kinds(row, tok), tok)
            last = next(((end, text) for _, end, raw, _ in reversed(segments)
                         if (text := judge.marker_pattern().sub("", raw).strip())), None)
            reply = judge.final_reply(row, tok)
            if reply != judged[key]["reply"] or (reply and (not last or last[1] != reply)):
                raise ValueError(f"Judge reply differs from {run.name} dump for {key}")
            # A trailing empty opening keeps its original NO_ANSWER verdict.
            final = relative_delay(last[0], row["input_end"]) if last else None
            times.append((first, final, judged[key]["judge_verdict"] == "CORRECT"))
    if ids:
        raise ValueError(f"Incomplete {run.name} MATH500 dump")
    return times


def base_times(rows):
    times = []
    for row in rows:
        if row["cap"] == chat.CUTS[-1]:
            started = row["closed"] and chat.empty_class(row) is None
            first = (row["think_tokens"] + 1) / p3_metrics.R if started else None
            final = row["n_tokens"] / p3_metrics.R if row["answered"] else None
            times.append((first, final, row["judge_verdict"] == "CORRECT"))
    return times


def latency(times, grid):
    first = sorted(t for t, _, _ in times if t is not None)
    final = sorted(t for _, t, _ in times if t is not None)
    correct = sorted(t for _, t, hit in times if hit and t is not None)
    n = len(times)
    points = {str(x): dict(started=chat.proportion(bisect_right(first, x), n),
                           acc=chat.proportion(bisect_right(correct, x), n)) for x in DEADLINES}
    return dict(first_s=dict(distribution(first), n=len(first)), final_s=dict(distribution(final), n=len(final)),
                points=points, curve=dict(started_pct=[100 * bisect_right(first, x) / n for x in grid],
                                          acc_pct=[100 * bisect_right(correct, x) / n for x in grid]))


def latency_accuracy(out, tok):
    specs = chat.math500_specs(out / SPEC)
    rows = read_cuts(out, specs)
    base = verdicts(out, specs, "base", "chat")
    pairs = {"base chat": paired(base, base), "S chat": paired(verdicts(out, specs, "S", "chat"), base)}
    # Resolve fast openings to 100 ms, then sample every half second through the base cap.
    horizon = math.ceil(chat.CUTS[-1] / p3_metrics.R)
    grid = [i / 10 for i in range(51)] + [i / 2 for i in range(11, 2 * horizon + 1)]
    models = {"base chat 16k": latency(base_times(rows), grid)}
    for model in STREAMS:
        run = out / model
        if model not in ("BT", "N1d160") and not (run / DUMP).exists() and not (run / "judge/stream_math500.jsonl").exists():
            continue
        judged = verdicts(out, specs, model, "stream")
        pairs[f"{model} stream"] = paired(judged, base)
        models[f"{model} stream"] = latency(stream_times(run, specs, judged, tok), grid)
    return dict(n=len(specs), steps_per_s=p3_metrics.R, same_items=pairs, cuts=cut_metrics(rows),
                agreement_4096=agreement(out, specs, rows), grid_s=grid, models=models)


def markdown(data):
    lines = ["## Same items: turn-based vs streaming", "",
             f"All rows use the same {data['n']} MATH500 questions. Paired counts compare correct answers "
             "with the original base chat run at 4,096 tokens.", "",
             "| Run | CORRECT | No answer | Only this run | Only base | Both correct | Neither |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in data["same_items"].items():
        lines.append(f"| {name} | {row['correct']} | {row['no_answer']} | {row['only_model']} | "
                     f"{row['only_base']} | {row['both']} | {row['neither']} |")
    lines += ["", "### Base greedy cuts", "",
              "Each cut requires a closed thought and a complete, nonempty answer. The original chat judge "
              "could score partial replies. Unclosed counts only missing think closures.", "",
              "| Token cap | CORRECT | Accuracy % [95% Wilson CI] | Unclosed % | No answer | Parse failures |",
              "|---:|---:|---:|---:|---:|---:|"]
    for cap, row in data["cuts"].items():
        acc = row["acc"]
        lo, hi = acc["wilson95_pct"]
        lines.append(f"| {int(cap):,} | {acc['count']} | {acc['pct']:.2f} [{lo:.2f}, {hi:.2f}] | "
                     f"{row['unclosed']['pct']:.2f} | {row['no_answer']} | {row['parse_failures']} |")
    check = data["agreement_4096"]
    lines += ["", "At 4,096 tokens, agreement with original base chat was "
              f"{check['closed']['count']}/{data['n']} on closure and {check['reply']['count']}/{data['n']} "
              f"on exact stripped reply text, including partial replies. Among pairs with both thoughts closed, "
              f"{check['reply_both_closed']['count']}/{check['reply_both_closed']['n']} replies matched.", "",
              "### Accuracy by wait time", "",
              "Each cell shows **correct and finished % / started %** over all questions by the inclusive deadline. "
              "At 50 steps/s, base starts after thinking plus one token and finishes at its total token count. "
              "Streaming starts at the first model [r] and finishes at the end of the last nonempty reply. "
              "Times are relative to input end and include negative delays. An empty last opening still scores "
              "as no answer. Medians and p90s use observed times only.", "",
              "| Run | " + " | ".join(f"{x} s" for x in DEADLINES) + " |", "|---|" + "---:|" * len(DEADLINES)]
    for name, model in data["models"].items():
        points = model["points"]
        cells = [f"{points[str(x)]['acc']['pct']:.1f} / {points[str(x)]['started']['pct']:.1f}" for x in DEADLINES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "| Run | Started n | Median s | p90 s | Finished n | Median s | p90 s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, model in data["models"].items():
        cells = [name]
        for timing in (model["first_s"], model["final_s"]):
            cells.append(str(timing["n"]))
            cells.extend(f"{timing[k]:.2f}" if timing[k] is not None else "—" for k in ("median", "p90"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
