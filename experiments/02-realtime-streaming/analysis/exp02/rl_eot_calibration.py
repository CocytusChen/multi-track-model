"""Compare teacher first reply tokens with model first-opening hazards by task."""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from rtstream.drivers.steprule import tempered
from rtstream.p3_data import open_jsonl

R = 50
HORIZONS = (0.5, 1, 2, 3)
TEACHER_METHOD = (
    "Empirical delay to the first spoken reply token, using exact source episode clocks. "
    "Streaming and recovery-branch examples count once per export row. "
    "Negative delays are included. Chat and streaming rows without a measurable reply are excluded."
)
MODEL_METHOD = (
    "Conditional on reaching the main-input end unopened. At each clock, divide the sum of "
    "sampled-split opening probabilities by the number of episodes still at risk. Episodes asleep "
    "remain at risk with zero hazard until the next decision. Multiply one minus these hazards "
    "to get survival. Observed openings exit after their opening step. No-reply episodes are "
    "right-censored at their final clock. The median is missing if the CDF never reaches 50%."
)


def rows(path):
    stream = gzip.open(path, "rt") if str(path).endswith(".gz") else open_jsonl(str(path))
    with stream:
        yield from map(json.loads, stream)


def main_end(row):
    return row.get("main_last", max((a[0] for a in row["arrivals"] if a[1] == 0),
                                    default=row.get("input_end")))


def token_digest(ids):
    return sha256(array("I", ids)).digest()


def replay_source(export):
    with export.with_name("manifest.json").open() as stream:
        paths = {Path(path) for path in json.load(stream)["inputs"]}
    candidates = [p for p in paths if p.name == "episodes.jsonl" and p.with_name("streaming.jsonl") in paths
                  and p.with_name("ids_failed.jsonl") in paths]
    if len(candidates) != 1:
        raise ValueError(f"{export} must identify exactly one CPU replay episode file in its manifest")
    return str(candidates[0])


def episode_sources(export, *, only_tasks=None, only_ids=None, unresolved=None):
    receipts = {r["id"]: r for r in rows(export.with_name("selection_ids.jsonl")) if r["kind"] == "streaming"}
    wanted = defaultdict(dict)
    tasks, branches, chat = {}, [], 0
    ambiguous = set()
    replay = None
    for ex in rows(export):
        sid, task = ex["id"], ex["task"]
        if ex["provenance"]["source"] == "chat":
            chat += 1
        elif "branch" in ex:
            branch = ex["branch"]
            steps = branch.get("delay_steps", branch["delay_s"] * R)
            branches.append((sid.rsplit("#", 1)[0], task, steps))
        elif (only_tasks is not None and task not in only_tasks) or (only_ids is not None and sid not in only_ids):
            continue
        else:
            try:
                receipt = receipts[sid]
                path = receipt["input"]
                if receipt.get("treatment") == "reuse":
                    if replay is None:
                        replay = replay_source(export)
                    path = replay
                p = receipt["provenance"]
                key = p["spec_id"], p["round"], p["cand"]
                # Box stripping can rewrite thought tokens while keeping the spoken reply intact.
                ids = ex["input_ids"]
                reply = token_digest(tid for start, stop in receipt["reply"] for tid in ids[start:stop])
            except (KeyError, OSError, ValueError, IndexError) as error:
                if unresolved is None:
                    raise
                unresolved[sid] = "streaming receipt missing from export" if sid not in receipts else (
                    f"invalid export receipt: {error}")
                continue
            if unresolved is not None:
                address = path, key
                if key in wanted[path]:
                    other, _ = wanted[path].pop(key)
                    unresolved[other] = f"ambiguous source episode in {path}: {key}"
                    ambiguous.add(address)
                if address in ambiguous:
                    unresolved[sid] = f"ambiguous source episode in {path}: {key}"
                    continue
            wanted[path][key] = sid, reply
            tasks[sid] = task

    return wanted, tasks, branches, chat


def selected_episodes(wanted, *, unresolved=None, normalize_reply=None):
    """Yield the source rows matching exported examples and their spoken reply digests."""
    for path, matches in wanted.items():
        for episode in rows(path):
            sp = episode["spec"]
            key = sp["id"], sp.get("round", 0), sp.get("cand", 0)
            # Source files can also contain variants that were not used by the export.
            if key not in matches:
                continue
            sid, digest = matches[key]
            reply_tokens = [i for i, kind in enumerate(episode["kinds"]) if kind == "reply"]
            if token_digest(episode["ids"][i] for i in reply_tokens) != digest:
                if normalize_reply is None:
                    continue
                episode = normalize_reply(sid, episode)
                reply_tokens = [i for i, kind in enumerate(episode["kinds"]) if kind == "reply"]
                if token_digest(episode["ids"][i] for i in reply_tokens) != digest:
                    continue
            matches.pop(key)
            yield sid, episode, reply_tokens
            if not matches:
                break
        if matches and unresolved is not None:
            for sid, _ in matches.values():
                unresolved[sid] = f"source episode or reply digest missing from {path}"
        elif matches:
            example = next(iter(matches.values()))[0]
            raise ValueError(f"{path} is missing {len(matches)} exported episodes, including {example}")


def post_end_tokens(episode, first_reply, end):
    """Model tokens before the first reply content, with clocks relative to main input end."""
    clock, ids = episode["clock_at"], episode["ids"]
    model_ix = [i for i in range(first_reply) if episode["roles"][i] == "model"]
    start = next((i for i in reversed(model_ix) if clock[i] < end), None)
    return dict(end=end, first_reply_clock=clock[first_reply],
                last_before=(clock[start], ids[start]) if start is not None else None,
                post=[(clock[i] - end, ids[i]) for i in model_ix if clock[i] >= end])


def teacher_data(export, keep_values=False):
    """Join P3 examples to the episode rows whose kinds and clocks P2 uses."""
    wanted, tasks, branches, chat = episode_sources(export)
    measured, post_tokens = {}, {}
    for sid, episode, reply_tokens in selected_episodes(wanted):
        end = main_end(episode)
        delay = None if end is None or not reply_tokens else episode["clock_at"][reply_tokens[0]] - end
        measured[sid] = delay
        if keep_values and delay is not None and delay >= 0:
            post_tokens[sid] = post_end_tokens(episode, reply_tokens[0], end)

    delays, missing = defaultdict(list), Counter()
    base_delays, branch_delays = defaultdict(list), defaultdict(list)
    for sid, task in tasks.items():
        delay = measured[sid]
        if delay is None:
            missing[task] += 1
        else:
            delays[task].append(delay)
            base_delays[task].append(delay)
    for parent, task, steps in branches:
        delay = measured[parent]
        if delay is None:
            raise ValueError(f"Recovery branch has no first reply token after its splice in {parent}")
        delays[task].append(delay + steps)
        branch_delays[task].append(delay + steps)

    out = {}
    for task in sorted(set(tasks.values())):
        values = sorted(delays[task])
        n = len(values)
        out[task] = dict(n=n, missing=missing[task], early=sum(v < 0 for v in values),
                         cdf={str(t): bisect_right(values, t * R) / n if n else None for t in HORIZONS},
                         median_s=values[(n - 1) // 2] / R if n else None)
        if keep_values:   # 3 Dec (pause / hazard analyses): the raw delays in seconds, also split base vs branch
            out[task]["values_s"] = [v / R for v in values]
            out[task]["base_values_s"] = sorted(v / R for v in base_delays[task])
            out[task]["branch_values_s"] = sorted(v / R for v in branch_delays[task])
            out[task]["post_end_tokens"] = [post_tokens[sid] for sid, t in tasks.items() if t == task and sid in post_tokens]
    return out, chat


def model_data(trace, temperature):
    expected, exits = defaultdict(Counter), defaultdict(Counter)
    counts = defaultdict(Counter)
    for row in rows(trace):
        task = row["spec"]["task"]
        count = counts[task]
        end = main_end(row)
        log = row["rule_log"]
        opens = log.get("opens") or []
        opening = opens[0][0] if opens else None
        if end is None or row["clock"] < end:
            count["before_end"] += 1
        elif opening is not None and opening < end:
            count["early"] += 1
        else:
            stop = opening if opening is not None else row["clock"]
            count["n"] += 1
            count["censored"] += opening is None
            exits[task][stop - end] += 1
            # Multiple draws at the same clock, if present, compound within the episode.
            no_open = defaultdict(lambda: 1.0)
            for clock, p, _ in log["trace"]:
                if end <= clock <= stop:
                    no_open[clock - end] *= 1 - tempered(p, temperature)
            for clock, p_no in no_open.items():
                expected[task][clock] += 1 - p_no

    out = {}
    for task, count in sorted(counts.items()):
        n = at_risk = count["n"]
        survival, median, curve = 1.0, None, {}
        for clock in sorted(expected[task].keys() | exits[task].keys()):
            survival *= 1 - expected[task][clock] / at_risk
            curve[clock] = 1 - survival
            if median is None and survival <= 0.5:
                median = clock / R
            at_risk -= exits[task][clock]
        grid = list(curve)
        cdf = {}
        for t in HORIZONS:
            i = bisect_right(grid, t * R)
            cdf[str(t)] = (curve[grid[i - 1]] if i else 0.0) if n else None
        out[task] = dict(n=n, censored=count["censored"], early=count["early"],
                         before_end=count["before_end"], cdf=cdf, median_s=median)
    return out


def markdown(report):
    lines = ["# Post-end opening calibration", "", f"Teacher. {TEACHER_METHOD}", "",
             f"Model (T_r = {report['T_r']:g}). {MODEL_METHOD}", "",
             f"Excluded chat examples. {report['teacher_chat_excluded']:,}", "",
             "| Task | Source | N | Censored or missing | Early | CDF 0.5 s | CDF 1 s | CDF 2 s | CDF 3 s | Median (s) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task in sorted(report["teacher"].keys() | report["model"].keys()):
        for source in ("teacher", "model"):
            result = report[source].get(task)
            values = [None] * 8 if result is None else [
                result["n"], result.get("censored", result.get("missing")), result["early"],
                *[result["cdf"][str(t)] for t in HORIZONS], result["median_s"],
            ]
            cells = [f"{v:.3f}" if isinstance(v, float) else str(v) if v is not None else "—" for v in values]
            lines.append("| " + " | ".join([task, source, *cells]) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="arm S train.jsonl next to selection_ids.jsonl")
    parser.add_argument("--trace", required=True, type=Path, help="RT_STEP_TRACE JSONL or JSONL.gz")
    parser.add_argument("--out", required=True, type=Path, help="output stem for .json and .md")
    parser.add_argument("--T_r", type=float, default=1.0, help="split temperature used in the trace")
    args = parser.parse_args()
    if not 0 < args.T_r < float("inf"):
        parser.error("--T_r must be finite and positive")
    model = model_data(args.trace, args.T_r)
    teacher, chat = teacher_data(args.teacher)
    report = dict(teacher_path=str(args.teacher), trace_path=str(args.trace), T_r=args.T_r,
                  teacher_method=TEACHER_METHOD, model_method=MODEL_METHOD, teacher_chat_excluded=chat,
                  teacher=teacher, model=model)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.out.with_suffix(".md").write_text(markdown(report))


if __name__ == "__main__":
    main()
