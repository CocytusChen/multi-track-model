"""Audit saved R1 MATH500 episodes. CPU only, no generation or judging.

CUDA_VISIBLE_DEVICES="" python -m analysis.exp02.r1_stops_thinking [--out DIR]
"""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re

from analysis.exp02 import repeated_segments as rep
from analysis.exp02 import retention_r1_candidates as candidates
from analysis.exp02 import retention_r1_judge as judge
from analysis.exp02 import retention_r1_latency as latency
from analysis.exp02 import retention_r1_structure as structure
from analysis.exp02.p3_metrics import R
from analysis.exp02.p3_retention import math500_specs
from analysis.exp02.retention_r1_anchoring import decode

# rtstream/p2_build.py:416-418 floors the horizon, rtstream/machine.py:84-96
# rounds arrivals up. Check the rendered range for this sample before use.
LIMIT = 4499
SETS = ("target", "reverse", "both_wrong", "both_right")
ENDS = ("horizon", "loop", "final_answer_then_idle", "sleep_without_answer", "other")
GOLD = ("thinking_gold", "reply_gold", "last_thinking_gold")
STATES = ("yes", "no", "unresolved")


def cohort(stream, base):
    for verdict in (stream, base):
        if verdict not in ("CORRECT", "INCORRECT", "NO_ANSWER"):
            raise ValueError(f"Unresolved judge verdict {verdict}")
    if stream == "CORRECT":
        return "both_right" if base == "CORRECT" else "reverse"
    return "target" if base == "CORRECT" else "both_wrong"


def occurrences(text):
    """Enumerate R1d2 matches in reading order instead of retaining one winner."""
    # Keep balanced boxes across line breaks. As in extract_candidate(post=True),
    # a suffix can only follow the last explicit match in the sentence.
    boxes = list(candidates.boxes(text))
    start = 0
    for end in [m.start() for m in candidates.SENTENCE.finditer(text)] + [len(text)]:
        sentence = text[start:end]
        matches = [(pos - start, "boxed", value) for pos, value in boxes if start < pos <= end]
        matches.extend((pos, "answer_phrase", value) for pos, value in candidates.phrases(sentence))
        for _, kind, value in sorted(matches):
            yield kind, value
        tail = candidates.suffix(sentence[max((pos for pos, _, _ in matches), default=0):])
        if tail:
            yield "final_number", tail
        start = end


def gold_status(found):
    if any(c["equals_gold"] is True for c in found):
        return "yes"
    if not found or any(c["equals_gold"] is None for c in found):
        return "unresolved"
    return "no"


def gold_evidence(thoughts, replies, gold):
    def collect(spans):
        return [dict(span=i, kind=kind, value=value, equals_gold=candidates.equivalent(value, gold))
                for i, span in enumerate(spans) for kind, value in occurrences(span)]

    thinking, voiced = collect(thoughts), collect(replies)
    # Thought 0 precedes reply 0. Thought i > 0 follows reply i - 1.
    first = next((c["span"] for c in thinking if c["equals_gold"]), None)
    later = [c for c in voiced if first is not None and c["span"] >= first]
    return dict(thinking_candidates=thinking, reply_candidates=voiced,
                later_reply_gold=gold_status(later) if first is not None else None,
                thinking_gold=gold_status(thinking), reply_gold=gold_status(voiced),
                last_thinking_gold=gold_status(thinking[-1:]))


def final_answer(text):
    """R1d2 candidate or a declarative closing sentence with a conclusion cue."""
    if candidates.extract_candidate(text)[1] is not None:
        return True
    last = candidates.SENTENCE.split(text.strip())[-1]
    return last.endswith((".", "!")) and bool(re.search(
        r"\b(?:answer|final \w+)\s*(?:is\b|[:=])\s*\S|(?:^|,\s+)(?:thus|therefore|so)\b"
        r"|\b(?:is|are|that's)\s+[-+]?\d", last, re.I))


def end_class(steps, looping, final, closed, slept, last_kind, limit=LIMIT):
    """Only a marker-only tail (including immediate terminal close) counts as idle."""
    if steps >= limit:
        return "horizon"
    if looping:
        return "loop"
    if final and last_kind == "reply" and (closed or slept):
        return "final_answer_then_idle"
    if not final and slept:
        return "sleep_without_answer"
    return "other"


def episode(row, parser, tok, *, limit=LIMIT, include_gold=True):
    ids, roles, clocks = row["ids"], row["roles"], row["clock_at"]
    if len(clocks) != len(ids):
        raise ValueError("Misaligned dump clocks")
    before, replies, thoughts = parser.split(ids, roles, indices=True)
    content = [i for i, (token, role) in enumerate(zip(ids, roles, strict=True))
               if role == "model" and token not in parser.markers]
    thoughts.insert(0, content[:before])
    last = content[-1] if content else -1
    last_step = clocks[last] if content else None
    last_kind = "none"
    if content:
        last_kind = "reply" if any(s and s[-1] == last for s in replies) else "thinking"
    tail = [ids[i] for i in range(last + 1, len(ids)) if roles[i] == "model"]
    sleeps = {i for t, i in tok.get_added_vocab().items() if t.startswith("<|rt_sleep")}
    slept = any(token in sleeps for token in tail)
    closed = parser.end in tail

    def texts(spans):
        return [decode(tok, [ids[i] for i in span]) for span in spans]

    thought_texts, reply_texts = texts(thoughts), texts(replies)
    thinking = list(filter(None, thought_texts))
    spoken = list(filter(None, reply_texts))
    # Repeated [t] checkpoints don't split the reasoning between two openings.
    thought_loop = bool(thinking) and rep.thinking_loop("\n".join(thinking[:-1]), thinking[-1])
    # Only reply texts affect match counts and indices. The detector's extra
    # labels for thinking *between* matches are separate from our tail test.
    counts, matches = rep.score_item([[rep.Segment(text) for text in spoken]], tok)
    heavy = counts[rep.PRIMARY] >= 3
    reply_loop = heavy and matches[-1]["repeat_index"] == len(spoken)
    looping = (last_kind == "thinking" and thought_loop) or (last_kind == "reply" and reply_loop)
    final = bool(spoken) and final_answer(spoken[-1])
    steps = row["clock"] - row["input_end"]
    after = sum(map(len, thoughts[1:]))
    ending = end_class(steps, looping, final, closed, slept, last_kind, limit)
    info = dict(before=before, after=after, total=before + after, input_end=row["input_end"],
                clock=row["clock"], limit_step=row["input_end"] + limit, steps=steps,
                remaining_steps=limit - steps, last_content_step=last_step, last_kind=last_kind,
                last_content_s=structure.relative_delay(last_step, row["input_end"]),
                closed=closed, slept=slept, final_answer=final,
                heavy_replies=heavy, last_reply_loop=reply_loop, last_thinking_loop=thought_loop,
                terminal_loop=looping, end_class=ending)
    if include_gold:
        info.update(gold_evidence(thought_texts, reply_texts, row["spec"]["gold"]))
    reader = dict(id=row["spec"]["id"], problem=row["spec"]["text"], gold=row["spec"]["gold"],
                  thinking_tail="\n".join(thinking)[-1500:], replies=spoken)
    return info, reader


def sample(readers):
    rows = sorted(readers, key=lambda x: x["id"])
    k = max(1, len(rows) // 10)
    return rows[::k][:10]


def analyze(root, tok):
    specs = math500_specs(root / latency.SPEC)
    manifest = json.loads((root / "specs/specs_manifest.json").read_text())
    if manifest["render"]["math500"]["post_input_steps"] != [LIMIT, LIMIT]:
        raise ValueError("Unexpected R1 MATH500 horizon")
    joined = json.loads((root / "latency_accuracy.json").read_text())
    stream = latency.verdicts(root, specs, "N1d160", "stream")
    base = {r["id"]: r for r in latency.read_cuts(root, specs) if r["cap"] == 16384}
    paired = latency.paired(stream, base)
    if (joined["n"] != len(specs) or joined["steps_per_s"] != R
            or joined["same_items"]["N1d160 stream"]["correct"] != paired["correct"]
            or joined["cuts"]["16384"]["acc"]["count"] != paired["only_base"] + paired["both"]):
        raise ValueError("Stale R1 latency join")
    ids = {spec["id"]: k for k, spec in specs.items()}
    parser = structure.Segments(tok)
    items, readers = [], []
    with gzip.open(root / "N1d160" / structure.DUMP, "rt") as f:
        for row in map(json.loads, f):
            spec = row["spec"]
            key = ids.pop(spec["id"], None)
            if (key is None or spec != specs[key] or not row["done"]
                    or row["input_end"] != row["arrivals"][-1][0]
                    or row["clock"] > row["input_end"] + LIMIT
                    or judge.final_reply(row, tok) != stream[key]["reply"]):
                raise ValueError(f"Mismatched or incomplete episode {spec['id']}")
            b = base[key]
            verdict = stream[key]["judge_verdict"]
            group = cohort(verdict, b["judge_verdict"])
            info, reader = episode(row, parser, tok)
            items.append(dict(id=spec["id"], group=group, stream_verdict=verdict,
                              base_verdict=b["judge_verdict"], base_thinking=b["think_tokens"],
                              delta=info["total"] - b["think_tokens"], base_tokens=b["n_tokens"],
                              base_final_s=latency.base_times([b])[0][1], **info))
            if group == "target":
                readers.append(reader)
    if ids:
        raise ValueError("Missing N1d160 dumps")
    items.sort(key=lambda x: x["id"])
    return dict(steps_per_s=R, limit=LIMIT, precedence=ENDS, paired=paired,
                closure_agreement=joined["agreement_4096"]["closed"]["count"],
                groups=summaries(items), items=items), sample(readers)


TOKENS = ("before", "after", "total", "base_thinking", "delta")
TIMES = ("steps", "last_content_s", "base_final_s")


def summarize(items):
    def stats(key):
        values = [x[key] for x in items if x[key] is not None]
        return dict(structure.distribution(values), n=len(values), max=max(values, default=None))

    def frequencies(key, labels):
        counts = Counter(x[key] for x in items)
        return {k: counts[k] for k in labels}

    def explicit(key):
        return sum(any(c["equals_gold"] and c["kind"] != "final_number" for c in x[key]) for x in items)

    active = [x for x in items if x["last_content_step"] is not None
              and x["clock"] - x["last_content_step"] <= 2]
    return dict(n=len(items), ends=frequencies("end_class", ENDS),
                stats={key: stats(key) for key in (*TOKENS, *TIMES)},
                gold={key: frequencies(key, STATES) for key in (*GOLD, "later_reply_gold")},
                explicit_thinking=explicit("thinking_candidates"), explicit_reply=explicit("reply_candidates"),
                shorter=sum(x["delta"] < 0 for x in items), no_after=sum(x["after"] == 0 for x in items),
                late_base=sum(x["base_final_s"] is not None and x["base_final_s"] > LIMIT / R for x in items),
                active=len(active), active_thinking=sum(x["last_kind"] == "thinking" for x in active),
                active_loop=sum(x["terminal_loop"] for x in active),
                **{k: sum(x[k] for x in items) for k in
                   ("closed", "slept", "heavy_replies", "last_thinking_loop", "terminal_loop")})


def summaries(items):
    groups = {"all": items, **{k: [x for x in items if x["group"] == k] for k in SETS}}
    for flag, key in ((True, "target_horizon"), (False, "target_early")):
        groups[key] = [x for x in groups["target"] if (x["end_class"] == "horizon") == flag]
    return {key: summarize(rows) for key, rows in groups.items()}


def markdown(data):
    groups = data["groups"]
    overall, target = groups["all"], groups["target"]
    hit, early = groups["target_horizon"], groups["target_early"]
    n, m = overall["n"], target["n"]
    stream, base = groups["both_right"]["n"] + groups["reverse"]["n"], groups["both_right"]["n"] + m
    lines = ["# Does N1d160 stop thinking on R1 MATH500?", "",
             f"N1d160 got {stream}/{n} right ({100*stream/n:.1f}%) and base Qwen3-1.7B at 16,384 tokens got "
             f"{base}/{n} ({100*base/n:.1f}%). Of the {m} N1d160 misses that base solved, {hit['n']} reached "
             f"the horizon and {early['n']} ended early. Across all items {overall['ends']['horizon']}/{n} "
             "reached the horizon. These traces cannot determine how many extra steps would yield a correct answer.", "",
             "Target means only base was correct. Reverse means only N1d160 was correct. Wrong includes "
             "INCORRECT and NO_ANSWER. The last two rows subdivide the target.", "",
             "## Episode endings", "",
             "| Set | n | " + " | ".join(ENDS) + " | Tail loop flag | Sleep after content |",
             "|---|" + "---:|" * 8]
    for key, row in groups.items():
        lines.append(f"| {key} | {row['n']} | " + " | ".join(map(str, row["ends"].values()))
                     + f" | {row['terminal_loop']} | {row['slept']} |")
    lines += ["", "Apply the first matching class from left to right. Flags can overlap with the classes.", "",
              f"1. **horizon** means dump clock minus input end reached {LIMIT:,} steps ({LIMIT/R:.2f} s). "
              "The evaluator passes through the episode budget in `rtstream/eval/threshold_eval.py:33-35,54`. "
              "`rtstream/p2_build.py:44,416-418` floors (last input time + 90 s) × 50, while "
              "`rtstream/machine.py:84-96,225-226` rounds arrivals up. R1's rendered MATH500 manifest "
              "confirms the same bound for every item. The machine stops at the limit "
              "(`rtstream/machine.py:280-281,407-408`).",
              "2. **loop** requires the last content to be thinking with a positive `thinking_loop` on its last "
              "nonempty span against earlier thinking, or a repeated last reply with ≥3 repeated replies overall. "
              "Both use `analysis/exp02/repeated_segments.py` (956f645) at 0.90. A single similar complete sentence "
              "or ≥50% repeated eight-word coverage can flag a thought span.",
              "3. **final_answer_then_idle** requires an R1d2 candidate or a closing sentence with an answer, "
              "conclusion or numerical result cue in the last nonempty reply, then no further model content "
              "and a close or sleep. An immediate terminal close counts as zero idle time. "
              "The driver can end there (`rtstream/machine.py:389-403`).",
              "4. **sleep_without_answer** requires a trailing sleep and no such final answer.",
              "5. **other** covers the remaining episodes.", "",
              f"Among the {hit['n']} target horizon hits, {hit['active']} wrote content within the last two "
              f"steps ({hit['active_thinking']} thinking, {hit['active'] - hit['active_thinking']} replying). "
              f"The loop detector flagged {hit['active_loop']} of those {hit['active']}. "
              f"Across all {hit['n']} hits, {hit['slept']} had a trailing sleep and "
              f"{hit['heavy_replies']} had heavy reply repetition. "
              f"Of the {early['n']} early endings, {early['closed']} had a closing marker "
              f"and {early['slept']} had a trailing sleep.", ""]

    def table(title, header, keys):
        lines.extend([f"## {title}", "", "Cells give mean / median / nearest-rank p90 / max.", "",
                      "| Set | " + header + " |", "|---|" + "---:|" * len(keys)])
        for name, row in groups.items():
            cells = []
            for key in keys:
                d = row["stats"][key]
                cells.append(" / ".join(f"{d[k]:,.2f}".rstrip("0").rstrip(".")
                                        for k in ("mean", "median", "p90", "max")) if d["n"] else "—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")

    table("Thinking tokens", "Before opening | After opening | Total | Base | Paired total − base", TOKENS)
    lines += ["R1d2 counts model content only, excluding inputs, markers, waits and turn-state tokens. "
              "Before includes listening through the first reply opening, even when it opens before input end. "
              "Base uses saved thinking tokens. Differences are computed per item before aggregation.", "",
              f"N1d160 used fewer thinking tokens on {target['shorter']}/{m} targets. "
              f"No thinking followed the first opening on {early['no_after']}/{early['n']} early endings "
              f"and {hit['no_after']}/{hit['n']} horizon hits.", ""]
    table("Time from input end", "Episode steps | Last model content (s) | Base final answer (s)", TIMES)
    lines += [f"The budget is {LIMIT:,} post-input steps. At {R:g} steps/s the last content time uses "
              "`clock_at` and can be negative. JSON includes absolute clocks and each absolute limit. "
              "Base final time uses all generated tokens divided by 50 for completed answers only. "
              f"{overall['stats']['base_final_s']['n']}/{n} base answers finished, including "
              f"{groups['reverse']['stats']['base_final_s']['n']} in reverse and "
              f"{groups['both_wrong']['stats']['base_final_s']['n']} in both_wrong. "
              f"Base took longer than {LIMIT/R:.2f} s on {hit['late_base']}/{hit['n']} target horizon hits "
              f"and {early['late_base']}/{early['n']} early endings.", "",
              "## Gold candidates on the target set", "",
              "Cells give yes / no / unresolved counts. The last column conditions on a confirmed thought match.", "",
              "| Set | Any thought | Any reply | Last thought candidate | Reply after thought match |",
              "|---|---:|---:|---:|---:|"]
    for key in ("target", "target_horizon", "target_early"):
        cells = [" / ".join(map(str, counts.values())) for counts in groups[key]["gold"].values()]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "Scan every listening and later thought span and every reply before truncation. "
              "R1d2 balanced boxes, answer phrases and sentence-final math suffixes are checked in order "
              "with R1d2 equivalence. A match wins. No requires at least one candidate and only decidable "
              "mismatches. Missing candidates and remaining undecidable cases are unresolved. JSON span numbers "
              "start at zero, with thought 0 before reply 0 and thought 1 after reply 0, including empty openings.", "",
              f"Givens or intermediate results can match gold. Only {target['explicit_thinking']} targets had "
              f"a matching box or answer phrase in thinking and {target['explicit_reply']} in replies. "
              "Candidate matches do not establish a correct solution or replace judge verdicts. "
              f"Base greedy generation varied across runs, with closure agreement {data['closure_agreement']}/{n} "
              "at 4,096 tokens.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=os.environ.get("RTSTREAM_ROOT"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.storage:
        parser.error("Set RTSTREAM_ROOT or pass --storage")
    from transformers import AutoTokenizer

    runs = args.storage / "runs"
    root = runs / "retention/r1"
    tok = AutoTokenizer.from_pretrained(runs / "rt_base_markers", local_files_only=True)
    data, readers = analyze(root, tok)
    out = args.out or root / "stops_thinking"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stops_thinking.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    (out / "stops_thinking.md").write_text(markdown(data))
    labels = {x["id"]: x["end_class"] for x in data["items"]}
    key = [dict(id=r["id"], end_class=labels[r["id"]]) for r in readers]
    for name, rows in (("reader_sample", readers), ("reader_key", key)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


if __name__ == "__main__":
    main()
