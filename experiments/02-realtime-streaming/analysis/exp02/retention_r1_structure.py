"""R1 streaming opening metrics and CPU reply-structure diagnosis."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics

from analysis.exp02 import p3_metrics
from analysis.exp02.p3_retention import proportion
from rtstream.format import STEPS_PER_TICK, TS_IDS

MATH_TASKS = ("lmath", "gsm8k")
DUMP = "stream/math500/dump/tsample_c0_r1.0_seed0.jsonl.gz"
OPTIONAL_MODELS = ("N1c", "N1d160", "B3_final")


def opening_step(row, reply_id):
    """First model [r], including an opening with zero content tokens."""
    for token, role, clock in zip(row["ids"], row["roles"], row["clock_at"], strict=True):
        if role == "model" and token == reply_id:
            return clock
    return None


def relative_delay(step, input_end):
    return None if step is None else (step - input_end) / p3_metrics.R


def opening_delay(row, reply_id):
    return relative_delay(opening_step(row, reply_id), row["input_end"])


def within(delay, seconds):
    return 0 <= delay <= seconds


def pre_end_metric(scores):
    """Read both current scores and the deprecated R1 'premature' key."""
    return scores.get("pre_end", scores.get("premature"))


def opening_metrics(delays, n):
    pre_end = proportion(sum(d < 0 for d in delays), n)
    result = dict(empty=proportion(n - len(delays), n),
                  pre_end=pre_end, premature=pre_end,
                  median_opening_delay_s=statistics.median(delays) if delays else None)
    for seconds in (1, 2, 5):
        count = sum(within(d, seconds) for d in delays)
        result[f"within_{seconds}s"] = proportion(count, len(delays))
        result[f"within_{seconds}s_all"] = proportion(count, n)
    return result


def wilson(count, n):
    if not n:
        return None
    z = 1.959963984540054
    centre = count + z**2 / 2
    radius = z * math.sqrt(count * (1 - count / n) + z**2 / 4)
    return [max(0, min(100, 100 * bound / (n + z**2))) for bound in (centre - radius, centre + radius)]


class Segments:
    """Parse only model positions. Match final_reply's RT and turn-state exclusions."""

    def __init__(self, tok):
        self.reply, self.end, self.think = map(tok.convert_tokens_to_ids, ("<|rt_r|>", "<|rt_end|>", "<|rt_t|>"))
        self.markers = {i for t, i in tok.get_added_vocab().items() if t.startswith("<|rt_")} | set(TS_IDS)

    def split(self, ids, roles, *, indices=False):
        """Return pre-opening count and parallel reply/thought lists of IDs or dump indices."""
        before, replies, thoughts = 0, [], []
        speaking = False
        for i, (token, role) in enumerate(zip(ids, roles, strict=True)):
            if role != "model":
                continue
            if token == self.reply:
                replies.append([])
                thoughts.append([])
                speaking = True
            elif token in (self.think, self.end):
                speaking = False
            elif token in self.markers:
                continue
            elif speaking:
                replies[-1].append(i if indices else token)
            elif replies:
                thoughts[-1].append(i if indices else token)
            else:
                before += 1
        return before, replies, thoughts

    def parse(self, ids, roles):
        before, replies, thoughts = self.split(ids, roles)
        return dict(before=before, after=sum(map(len, thoughts)), replies=len(replies),
                    later_answer=len(replies) > 1 and bool(replies[-1]))


def teacher_rows(export, tasks=MATH_TASKS):
    """train is the concatenated export, including masked recovery branches."""
    rows = {}
    with (export / "train.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["task"] in tasks:
                if row["id"] in rows:
                    raise ValueError(f"Duplicate teacher row {row['id']}")
                rows[row["id"]] = row
    if not rows:
        raise ValueError("No teacher math rows")
    return rows


def model_rows(run, expected=200):
    path = run / "judge/stream_math500.jsonl"
    verdicts = {}
    if run.name not in OPTIONAL_MODELS or path.exists():
        with path.open() as f:
            for row in map(json.loads, f):
                key = row["id"]
                if key in verdicts or row["judge_verdict"] not in ("CORRECT", "INCORRECT", "NO_ANSWER", "PARSE_FAILURE"):
                    raise ValueError(f"Duplicate or invalid judge verdict for {key}")
                verdicts[key] = row["judge_verdict"]
    items = set()
    with gzip.open(run / DUMP, "rt") as f:
        for row in map(json.loads, f):
            key = row["spec"]["id"]
            if row["spec"]["set"] != "math500" or key in items:
                raise ValueError(f"Duplicate or unexpected streaming item {key}")
            items.add(key)
            yield row, verdicts.get(key)
    if len(items) != expected or (path.exists() and verdicts.keys() != items):
        raise ValueError(f"Incomplete dump or mismatched verdict IDs for {run.name}")


def model_items(run, parser, expected=200):
    return [dict(parser.parse(row["ids"], row["roles"]), delay=opening_delay(row, parser.reply),
                 correct=None if verdict is None else verdict == "CORRECT")
            for row, verdict in model_rows(run, expected)]


def distribution(values):
    if not values:
        return dict(mean=None, median=None, p90=None)
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                p90=sorted(values)[math.ceil(.9 * len(values)) - 1])


def latency_bucket(delay):
    if delay is None:
        return "unopened"
    if delay < 0:
        return "pre_end"
    if within(delay, 1):
        return "within_1s"
    return "1_to_5s" if within(delay, 5) else "over_5s"


def accuracy(items):
    hits = sum(item["correct"] for item in items)
    return dict(proportion(hits, len(items)), wilson95_pct=wilson(hits, len(items)))


def summarize(items, *, teacher=False):
    n = len(items)
    delays = [x["delay"] for x in items if x["delay"] is not None]
    replies = [x["replies"] for x in items]
    result = dict(n=n, thought_after=proportion(sum(x["after"] > 0 for x in items), n),
                  thinking_before=distribution([x["before"] for x in items]),
                  thinking_after=distribution([x["after"] for x in items]),
                  replies=distribution(replies),
                  reply_counts={str(i): replies.count(i) for i in range(4)},
                  opening=opening_metrics(delays, n), seconds=distribution(delays),
                  tokens=distribution([round(d * p3_metrics.R) for d in delays]))
    result["reply_counts"]["4+"] = sum(r >= 4 for r in replies)
    if teacher:
        result["later_answer"] = proportion(sum(x["later_answer"] for x in items), n)
    elif items[0]["correct"] is not None:
        result["accuracy"] = dict(all=accuracy(items), yes=accuracy([x for x in items if x["after"]]),
                                  no=accuracy([x for x in items if not x["after"]]))
        for key in ("within_1s", "1_to_5s", "over_5s", "pre_end", "unopened"):
            result["accuracy"][key] = accuracy([x for x in items if latency_bucket(x["delay"]) == key])
        result["accuracy"]["premature"] = result["accuracy"]["pre_end"]
    return result


def interpretation(bt, teacher, a, yes, no):
    gaps = [bt - a, teacher - a]
    gain = yes - no if None not in (yes, no) else None
    less = min(gaps) >= 20 - 1e-12
    better = gain is not None and gain >= 15 - 1e-12
    return dict(bt_gap_pp=gaps[0], teacher_gap_pp=gaps[1], accuracy_gap_pp=gain,
                share_condition=less, accuracy_condition=better,
                line="A_rqb skips in-reply reasoning" if less and better else "no evidence of skipped in-reply reasoning")


def source_episodes(export, rows):
    """Match original episodes using the export receipts and reply-token digests."""
    from analysis.exp02 import rl_eot_calibration as cal

    streaming = {sid for sid, row in rows.items() if "branch" not in row}
    fixed = {sid.rsplit("#", 1)[0] for sid, row in rows.items()
             if "branch" in row and not row["branch"].get("sleeping_listener")}
    # Fixed recovery branches predate the timing overlay. Some of their original
    # parents were regenerated or dropped. Read shared source episodes only once.
    wanted, *_ = cal.episode_sources(export / "streaming.jsonl", only_ids=streaming)
    shared = set()
    if fixed:
        base = Path(json.loads((export / "manifest.json").read_text())["timing_policy"]["source"])
        original, *_ = cal.episode_sources(base / "streaming.jsonl", only_ids=fixed)
        for path, refs in original.items():
            for key, (sid, digest) in refs.items():
                if key in wanted[path]:
                    if wanted[path][key] != (sid, digest):
                        raise ValueError(f"Conflicting teacher receipts for {sid}")
                    shared.add(sid)
                else:
                    wanted[path][key] = (sid + "#branch", digest)
    for sid, ep, _ in cal.selected_episodes(wanted):
        yield sid, ep
        if sid in shared:
            yield sid + "#branch", ep


def source_key(row):
    sid = row["id"]
    if row.get("branch", {}).get("sleeping_listener"):
        return sid.rsplit("#", 1)[0]
    return sid


def source_clocks(export, rows, reply_id):
    clocks = {}
    for sid, ep in source_episodes(export, rows):
        step = opening_step(ep, reply_id)
        if step is None:
            raise ValueError(f"Missing source opening for {sid}")
        clocks[sid] = ep["input_end"], step
    return clocks


def teacher_delay(row, rows, roles, clocks, reply_id):
    if "clock_at" in row:
        # B30 boundary edits store their own clocks and main arrival schedule.
        end = row.get("input_end")
        if end is None:
            end = max(a[0] for a in row["arrivals"] if a[1] == 0)
        return opening_delay(dict(ids=row["input_ids"], roles=roles, clock_at=row["clock_at"], input_end=end), reply_id)

    sid = source_key(row)
    branch = row.get("branch")
    end, step = clocks[sid]
    # Sleeping-listener branches used the retimed parent before B30 boundary edits.
    timing = rows[sid].get("timing_policy", {})
    if timing.get("treatment") == "retime_later":
        if timing["old"] != step:
            raise ValueError(f"Source opening mismatch for {sid}")
        step = timing["opening"]
    if branch:
        # timing_boundary.branch_tokens counts each masked sleep and its five ticks.
        step += branch["delay_s"] * (1 + 5 * STEPS_PER_TICK)
    return relative_delay(step, end)


def teacher_items(export, parser):
    rows = teacher_rows(export)
    clocks = source_clocks(export, rows, parser.reply) if any("clock_at" not in x for x in rows.values()) else {}
    groups = {"streaming": Counter(), "branches": Counter()}
    thoughts = {"streaming": Counter(), "branches": Counter()}
    items = []
    for row in rows.values():
        kind = "branches" if "branch" in row else "streaming"
        roles = ["model" if b else "env" for b in row["model"]]
        delay = teacher_delay(row, rows, roles, clocks, parser.reply)
        item = parser.parse(row["input_ids"], roles)
        if bool(item["replies"]) != (delay is not None):
            raise ValueError(f"Opening and teacher mask disagree for {row['id']}")
        items.append(dict(item, delay=delay))
        groups[kind][row["task"]] += 1
        thoughts[kind][row["task"]] += item["after"] > 0
    return items, dict(field="task", counts=groups, thought_after=thoughts)


def reply_structure(export, out, tok):
    parser = Segments(tok)
    items, selection = teacher_items(export, parser)
    models = {"teacher": summarize(items, teacher=True)}
    for model in ("S", "W2", "BT", "A_rqb", *OPTIONAL_MODELS):
        if model in OPTIONAL_MODELS and not (out / model / DUMP).is_file():
            continue
        models[model] = summarize(model_items(out / model, parser))
    acc = models["A_rqb"]["accuracy"]
    rule = interpretation(*(models[k]["thought_after"]["pct"] for k in ("BT", "teacher", "A_rqb")),
                          acc["yes"]["pct"], acc["no"]["pct"])
    result = dict(teacher_selection=selection, models=models, interpretation=rule)
    return result, render(result)


def render(data):
    models = data["models"]
    counts = data["teacher_selection"]["counts"]
    thoughts = data["teacher_selection"]["thought_after"]
    selection = " and ".join(f"{sum(c.values()):,} {name} ({c.get('lmath', 0):,} lmath, {c.get('gsm8k', 0):,} gsm8k)"
                             for name, c in counts.items())
    lines = ["# Streaming MATH500 reply structure", "",
             "The teacher sample uses B30 arm S rows whose top-level `task` is `lmath` or `gsm8k`. "
             f"The combined `train.jsonl` contains {selection}. Each counts once. "
             "Only positions with `model=1` count, so branch prefixes are excluded.", "",
             "Each model [r] starts a reply, including empty and cut-off replies. [t] and [/] end reply mode. "
             "Model content outside replies counts as thinking, including implicit thinking. "
             "A thought requires at least one content token. Sleep and timed sleep are waits, with no separate wait ID. "
             "As in R1 judging, sleep, wake, input, now and turn-state markers add no content and leave the mode unchanged. "
             "Environment tokens never count.", ""]

    def table(title, header, cells):
        lines.extend([f"## {title}", "", f"| Source | {header} |", "|---|" + "---:|" * (header.count("|") + 1)])
        for name, row in models.items():
            lines.append(f"| {name} | " + " | ".join(map(str, cells(row))) + " |")
        lines.append("")

    def rate(value):
        return f"{value['count']}/{value['n']} ({value['pct']:.2f}%)" if value["n"] else "—"

    def stats(value):
        return " / ".join(f"{x:.2f}" if x is not None else "—" for x in value.values())

    def ci(row, key):
        scores = row.get("accuracy", {})
        value = pre_end_metric(scores) if key == "pre_end" else scores.get(key)
        if not value:
            return "—"
        if not value["n"]:
            return "0/0 (undefined)"
        lo, hi = value["wilson95_pct"]
        return f"{value['count']}/{value['n']} · {value['pct']:.1f} [{lo:.1f}, {hi:.1f}]"

    table("(a) Thought after opening", "Items with thought", lambda r: [rate(r["thought_after"])])
    details = []
    for kind, group in counts.items():
        rates = [f"{thoughts[kind][task]:,}/{group[task]:,} `{task}`" for task in MATH_TASKS if task in group]
        if rates:
            source = "streaming rows" if kind == "streaming" else "branches"
            details.append(f"Among teacher {source}, " + " and ".join(rates) + " had thought after opening.")
    lines.extend([" ".join(details), "",
                  "Token and segment statistics include zeros. Triples give mean / median / nearest-rank p90.", ""])
    table("(b) Thinking tokens", "Before first [r] | After first [r]",
          lambda r: [stats(r["thinking_before"]), stats(r["thinking_after"])])
    table("(c) Reply segments", "Mean | Median | 0 | 1 | 2 | 3 | 4+",
          lambda r: [f"{r['replies']['mean']:.2f}", r["replies"]["median"], *r["reply_counts"].values()])
    lines.extend(["Segment bins are counts. Without an opening, all thinking counts as before and the item falls "
                  "in the no-thought-after group.", ""])
    table("(d) Opening latency", "Seconds | Clock tokens | Within 1 s | Within 2 s | Within 5 s",
          lambda r: [stats(r["seconds"]), stats(r["tokens"]),
                     *(rate(r["opening"][f"within_{s}s"]) for s in (1, 2, 5))])
    lines.extend([f"R1 uses first model [r] minus input end at {p3_metrics.R:g} clock steps/s, including waits. "
                  "Latency includes negative delays. Windows include both endpoints from zero and use all opened items "
                  "as denominator. Teacher timing uses recorded source clocks, retiming and branch delays, "
                  "or B30 edited clocks and main arrivals.", "",
                  "Judge cells give correct/total · accuracy % [Wilson 95% CI]. Missing answers and parse failures "
                  "count as misses. A dash means no judge data.", ""])
    table("(e) Judge accuracy by thought after opening", "Yes | No", lambda r: [ci(r, k) for k in ("yes", "no")])
    table("(e) Judge accuracy by opening latency", "0–1 s | >1–5 s | >5 s | Pre-end openings | Unopened",
          lambda r: [ci(r, k) for k in ("within_1s", "1_to_5s", "over_5s", "pre_end", "unopened")])
    table("(f) Teacher final answer location", "Later than first reply",
          lambda r: [rate(r["later_answer"]) if "later_answer" in r else "—"])
    rule = data["interpretation"]
    gain = rule["accuracy_gap_pp"]
    gap = "undefined" if gain is None else f"{gain:+.2f} pp"
    lines.extend(["Following R1 judging, we use the final [r] as the answer location if it contains content. "
                  "This is a structural proxy. A branch can end before a complete answer.", "",
                  "## Predefined interpretation", "", rule["line"], "",
                  f"- BT minus A_rqb is {rule['bt_gap_pp']:+.2f} pp and teacher minus A_rqb is "
                  f"{rule['teacher_gap_pp']:+.2f} pp for thought after opening. The rule requires both gaps "
                  f"to reach +20 pp. This condition {'passes' if rule['share_condition'] else 'fails'}.",
                  f"- A_rqb accuracy with thought minus without is {gap}. The ≥15 pp threshold is "
                  f"{'met' if rule['accuracy_condition'] else 'unmet'}.", ""])
    return "\n".join(lines)
