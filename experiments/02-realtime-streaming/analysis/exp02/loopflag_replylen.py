"""CPU audit of stored streams. Run with python -m analysis.exp02.loopflag_replylen."""
from rtstream import paths as rtpaths

from collections import Counter, defaultdict
import gzip
import json
import math
import os
from pathlib import Path
from statistics import median

from analysis.exp02 import repeated_segments as rep, retention_r1_horizon as hz
from analysis.exp02 import retention_r1_structure as structure, r1_stops_thinking as stops


def lines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        yield from map(json.loads, f)


def lengths(row, parser, tok):
    _, replies, _ = parser.split(row["ids"], row["roles"])
    texts = list(filter(None, (hz.decode(tok, span) for span in replies)))
    result = dict(voiced_tokens=sum(map(len, replies)))
    for name, parts in (("final", texts[-1:]), ("all", texts)):
        chars = sum(map(len, parts))
        words = sum(len(t.split()) for t in parts)
        result.update({name + "_chars": chars, name + "_words": words,
                       name + "_seconds": words * .4, name + "_char_seconds": chars / 15})
    return result


def distribution(values):
    return [median(values), sorted(values)[math.ceil(.95 * len(values)) - 1], max(values)]


def measure(runs, out, parser, tok):
    summary = {}
    with (out / "episodes.jsonl").open("w") as f:
        def collect(model, suite, records):
            values = defaultdict(list)
            seeds = Counter()
            seen = set()
            for seed, sid, row in records:
                if (seed, sid) in seen:
                    raise ValueError((model, suite, seed, sid))
                seen.add((seed, sid))
                seeds[seed] += 1
                item = lengths(row, parser, tok)
                for k, v in item.items():
                    values[k].append(v)
                print(json.dumps(dict(model=model, suite=suite, seed=seed, id=sid, **item)), file=f)
            summary.setdefault(model, {})[suite] = dict(n=len(seen), seeds=seeds,
                **{k: distribution(v) for k, v in values.items()})

        for model in rep.READ_ROOTS:
            for suite in ("math500", *rep.READ):
                paths = rep.dumps(runs, model, suite)
                collect(model, suite, ((seed, r["spec"]["id"], r)
                                       for seed, p in paths.items() for r in lines(p)))
        exact = runs / "retention/r1/N1d160/exact_h270"
        collect("N1d160 h270", "math500", ((0, r["spec"]["id"], hz.prefix(r, 90))
                                          for r in lines(exact / structure.DUMP)))
        for suite in rep.READ:
            folder = runs / "timing/b38/N1d160/read_exact_s23/eval" / suite
            collect("N1d160 s23", suite, ((seed, r["spec"]["id"], r) for seed in (2, 3)
                    for p in folder.glob(f"*/dump/tsample_c0_r1.0_seed{seed}.jsonl.gz") for r in lines(p)))
        for export in ("b30/export_bt4", "b36/export_bt4w"):
            groups = defaultdict(list)
            for r in lines(runs / "timing" / export / "arm_S/train.jsonl"):
                if r["task"].startswith("chat_"):
                    continue
                row = dict(ids=r["input_ids"], roles=["model" if b else "env" for b in r["model"]])
                source = r["id"].split("/")[0].removeprefix("timing_")
                task = source if source in ("wait_A", "wait_B") else r["task"]
                groups[task].append((None, r["id"], row))
            if export == "b30/export_bt4":
                groups["math"] = [r for t in structure.MATH_TASKS for r in groups[t]]
            else:
                groups = {k: groups[k] for k in ("wait_A", "wait_B")}
            for task, records in groups.items():
                collect(export, task, records)
    (out / "lengths.json").write_text(json.dumps(summary, indent=2))


def spans(row, parser, tok, a, b):
    """Clip parsed spans, preserving stream state at the left edge."""
    ids, roles = row["ids"], row["roles"]
    before, replies, thoughts = parser.split(ids, roles, indices=True)
    thoughts.insert(0, [i for i, t in enumerate(ids)
                        if roles[i] == "model" and t not in parser.markers][:before])
    start, stop = (row["input_end"] + hz.limit(s) for s in (a, b)) if a is not None else (0, math.inf)

    def parts(group):
        texts = (hz.decode(tok, [ids[i] for i in span if start <= row["clock_at"][i] < stop])
                 for span in group)
        return list(filter(None, texts))
    return parts(thoughts), parts(replies)


def suffix(parts):
    """Retain span boundaries in the last 1500 characters of newline-joined text."""
    remaining = 1500
    kept = []
    for part in reversed(parts):
        if remaining <= 0:
            break
        kept.append(part[-remaining:])
        remaining -= len(part) + 1
    return kept[::-1]


def flags(thoughts, replies, kind, tok):
    t = bool(thoughts) and rep.thinking_loop("\n".join(thoughts[:-1]), thoughts[-1])
    counts, matches = rep.score_item([[rep.Segment(x) for x in replies]], tok)
    r = counts[rep.PRIMARY] >= 3 and matches[-1]["repeat_index"] == len(replies)
    return dict(thinking=t, reply=r, terminal=(t if kind == "thinking" else r if kind == "reply" else False))


def blind(row, parser, tok):
    spec = row["spec"]
    _, replies, _ = parser.split(row["ids"], row["roles"])
    spoken = list(filter(None, (hz.decode(tok, span) for span in replies)))
    item = dict(id=spec["id"], problem=spec["text"], gold=spec["gold"], replies=spoken,
                **hz.windows(row, parser, tok))
    for a, b in ((60, 90), (90, 180)):
        _, replies = spans(row, parser, tok, a, b)
        item[f"reply_{a}_{b}"] = "\n".join(replies)[-1500:]
    return item


def select(pools, excluded, n=20):
    selected, rules = [], []
    used = set(excluded)
    for pool in pools:
        ids = sorted(pool.keys() - used)
        k = max(1, len(ids) // (n - len(selected)))
        chosen = ids[::k][:n-len(selected)]
        rules.append(dict(eligible=len(ids), k=k, taken=len(chosen)))
        selected.extend(pool[i] for i in chosen)
        used.update(chosen)
        if len(selected) == n:
            return selected, rules
    raise ValueError("Too few distinct flagged IDs")


def cross(rows, scope, field):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        counts[row["label"]][int(row[scope][field])] += 1
    loops = counts["loop"][1]
    return dict(negative_positive=counts, precision=[loops, sum(x[1] for x in counts.values())],
                recall=[loops, sum(counts["loop"])])


def audit(runs, out, parser, tok):
    root = runs / "retention/r1"
    original = root / "N1d160"
    exact = original / "exact_h270"
    excluded, records, pools, totals = set(), [], [], {}
    for folder, reader in [(exact, exact), (original, root / "stops_thinking")]:
        long = folder == exact
        raw = json.loads((reader / "reader_raw_20261213.json").read_text())
        labels = {r["id"]: r for r in (raw["labels"] if long else raw)}
        samples = {r["id"]: r for r in lines(reader / "reader_sample.jsonl")}
        assert samples.keys() == labels.keys()
        excluded.update(samples)
        verdicts = {(r["id"], r.get("cutoff_s", 90)): r["judge_verdict"]
                    for r in lines(folder / "judge/stream_math500.jsonl")}
        pool = {}
        pools.append(pool)
        active = Counter()
        for row in lines(folder / structure.DUMP):
            sid = row["spec"]["id"]
            for b in ([90, 180] if long and sid in labels else [90]):
                cut = hz.prefix(row, b) if long else row
                info, sample = stops.episode(cut, parser, tok, limit=hz.limit(b), include_gold=False)
                kind = info["last_kind"]
                live = info["last_content_step"] is not None and info["last_content_step"] >= info["limit_step"] - 2
                full = dict(terminal=info["terminal_loop"], thinking=info["last_thinking_loop"],
                            reply=info["last_reply_loop"])
                if live and b == 90:
                    active[kind + ("+" if full["terminal"] else "-")] += 1
                    if full["terminal"]:
                        scores = {s: verdicts[sid, s] for s in (hz.CUTS if long else [90])}
                        key = dict(id=sid, source=folder.name, flag90=full, last_kind=kind,
                                   verdicts=scores, correct={s: v == "CORRECT" for s, v in scores.items()})
                        pool[sid] = (row, key)
                if sid not in labels:
                    continue
                if long:
                    a = 60 if b == 90 else 90
                    t, r = spans(row, parser, tok, a, b)
                    assert "\n".join(t)[-1500:] == samples[sid][f"window_{a}_{b}"]
                    assert blind(row, parser, tok)["replies"] == samples[sid]["replies"]
                    label = labels[sid][f"w{a}_{b}"]
                    window = f"{a}-{b}"
                    local = flags(t, r, kind if t or r else "none", tok)
                    visible = flags(suffix(t), suffix(r), kind if t or r else "none", tok)
                else:
                    assert sample == samples[sid]
                    label = labels[sid]["thinking_state"]
                    window = "stops"
                    # The reader saw all replies plus only the suffix of thinking.
                    t, r = spans(row, parser, tok, None, None)
                    local = visible = flags(suffix(t), r, kind, tok)
                full["active_terminal"] = live and full["terminal"]
                records.append(dict(id=sid, window=window, active=live, last=kind, raw_label=label,
                                    label="loop" if label == "looping" else label,
                                    full=full, window_only=local, visible=visible))
        assert len([r for r in records if r["window"] == ("60-90" if long else "stops")]) == len(labels)
        totals[folder.name] = active
    chosen, rules = select(pools, excluded)
    for name, items in (("sample", (blind(row, parser, tok) for row, _ in chosen)),
                        ("key", (key for _, key in chosen))):
        (out / f"reader_{name}_flagged.jsonl").write_text(hz.json_lines(items))
    tables = {}
    for w in ("60-90", "90-180", "stops"):
        subset = [r for r in records if r["window"] == w]
        tables[w] = {scope: {field: cross(subset, scope, field) for field in subset[0][scope]}
                     for scope in ("full", "window_only", "visible")}
    (out / "flags.json").write_text(json.dumps(dict(active90=totals, selection=rules, items=records,
                                                     tables=tables), indent=2))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    runs = Path(rtpaths.root()) / "runs"
    out = runs / "timing/loopflag_replylen"
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(runs / "rt_base_markers", local_files_only=True)
    parser = structure.Segments(tok)
    audit(runs, out, parser, tok)
    measure(runs, out, parser, tok)
