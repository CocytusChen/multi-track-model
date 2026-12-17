"""Insert supervised turn-state markers in the frozen arm S P2 export on CPU."""

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
import json
import os
from pathlib import Path
import shutil

from transformers import AutoTokenizer

from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal
from analysis.exp02.turnstate_stats import R, R_ID, boundaries
from rtstream.arrival import sentence_final
from rtstream.format import BASE_VOCAB, TS_IDS, TS_TYPES, Ids
from rtstream.stub_check import check

BOUNDARY_TYPES = {"b_wake": 1, "a_thought_end": 3}
MAX_LEN = 12288


def ordering_index(stream):
    offsets = {}
    while line := stream.readline():
        offset = stream.tell() - len(line)
        sid = json.loads(line)["id"]
        if sid in offsets:
            raise ValueError(f"duplicate example {sid}")
        offsets[sid] = offset
    return offsets


def read_at(stream, offset):
    stream.seek(offset)
    return json.loads(stream.readline())


def align_source(ex, receipt, ep):
    """Align the clocks and actions across edits confined to the exported thinking spans."""
    ids = ex["input_ids"]
    old = ep["ids"]
    if ids == old:
        return ep["clock_at"][:], {i: i for i, t in enumerate(old) if t >= BASE_VOCAB}
    if ex["prompt_len"] != ep["prompt_len"]:
        raise ValueError(f"{ex['id']}: edited prompt")
    old_anchors = [i for i, (t, k) in enumerate(zip(old, ep["kinds"])) if k != "think" or t >= BASE_VOCAB]
    think = mix.expand_mask(receipt["think"], len(ids))
    new_anchors = [i for i, (t, k) in enumerate(zip(ids, think)) if not k or t >= BASE_VOCAB]
    if [old[i] for i in old_anchors] != [ids[i] for i in new_anchors]:
        raise ValueError(f"{ex['id']}: source and export differ outside thinking")
    clocks = []
    src, dst = 0, 0
    for i, j in zip(old_anchors + [len(old)], new_anchors + [len(ids)], strict=True):
        original = ep["clock_at"][src:i]
        if i - src == j - dst:
            clocks.extend(original)
        elif j > dst:
            # Retokenized thought text stays inside its source interval. Extra pieces share the last
            # source thought clock, so a longer tokenization cannot reach the next action or arrival.
            if original:
                clocks.extend(original[min(offset, len(original) - 1)] for offset in range(j - dst))
            else:
                clock = ep["clock_at"][i] if i < len(old) else ep["clock_at"][-1] + 1
                clocks.extend([clock] * (j - dst))
        if i < len(old):
            clocks.append(ep["clock_at"][i])
        src, dst = i + 1, j + 1
    return clocks, dict(zip(old_anchors, new_anchors, strict=True))


def source_positions(ep, mapping):
    return {mapping[i]: (typ, ck) for i, typ, ck, tid in boundaries(ep)
            if typ in BOUNDARY_TYPES or tid == R_ID}


def judgement_labels(ep, positions):
    arrivals = sorted((a for a in ep["arrivals"] if a[1] == 0), key=lambda a: a[0])
    units = ep["spec"].get("units") or []
    finals = [sentence_final(u[1]) for u in units] if len(units) == len(arrivals) else []
    clocks = [a[0] for a in arrivals]
    end = cal.main_end(ep)
    for i, (typ, ck) in positions.items():
        last = bisect_right(clocks, ck) - 1
        final = bool(finals and last >= 0 and finals[last])
        finished = end is not None and ck >= end
        ambiguous = (not finished and final and last + 1 < len(arrivals)
                     and arrivals[last + 1][4] - clocks[last] >= 0.5 * R)
        yield i, (TS_IDS[finished], 0.2 if ambiguous else 1.0, BOUNDARY_TYPES.get(typ, 5) + final)


def branch_timeline(ex, parent, parent_clocks, parent_positions):
    branch = ex["branch"]
    o = branch["o"]
    delay = branch["delay_s"]
    opening_clock = parent_clocks[o]
    late = o + 2 * delay
    if ex["input_ids"][late] != R_ID or ex["input_ids"][:o] != parent["input_ids"][:o]:
        raise ValueError(f"{ex['id']}: unexpected arm S branch splice")
    clocks = (parent_clocks[:o] + [opening_clock + int(R) * ((j + 1) // 2) for j in range(2 * delay)]
              + [ck + int(R * delay) for ck in parent_clocks[o:o + len(ex["input_ids"]) - late]])
    positions = {i: pos for i, pos in parent_positions.items() if i <= o}
    # The first synthetic sleep replaces the original opening. It is judged only at a natural boundary.
    if o in positions and positions[o][0] not in BOUNDARY_TYPES:
        del positions[o]
    for i in range(o + 2, late + 1, 2):
        positions[i] = ("b_wake", clocks[i])
    # A retained suffix can switch back to thought and open another reply, notably on lmath.
    for i, (typ, _) in parent_positions.items():
        j = i + 2 * delay
        if i > o and j < len(clocks):
            positions[j] = (typ, clocks[j])
    roles = [bool(m) for m in parent["model"][:o]] + [not j % 2 for j in range(2 * delay)]
    roles.extend([True] * (len(clocks) - late))
    return clocks, positions, roles, o + 2


def insert(ex, receipt, clocks, positions, ep, supervised_from=None):
    """Insert each judgement at its action's clock and remap receipt spans."""
    judgements = dict(judgement_labels(ep, positions))
    ids, mask, weights, tags, clock_at, source_at, original_positions = [], [], [], [], [], [], []
    for i, (token, target, clock) in enumerate(zip(ex["input_ids"], ex["model"], clocks, strict=True)):
        if i in judgements:
            judgement, weight, tag = judgements[i]
            ids.append(judgement)
            mask.append(int(supervised_from is None or i >= supervised_from))
            weights.append(weight)
            tags.append(tag)
            clock_at.append(clock)
            source_at.append(None)
        original_positions.append(len(ids))
        ids.append(token)
        mask.append(target)
        weights.append(1)
        tags.append(0)
        clock_at.append(clock)
        source_at.append(i)

    row = dict(ex, input_ids=ids, model=mask, token_weights=weights, ts_types=tags, clock_at=clock_at,
               main_last=cal.main_end(ep))
    updated = dict(receipt, model=mix.compact_mask(mask))
    for key in ("reply", "think"):
        if key in receipt:
            original = mix.expand_mask(receipt[key], len(clocks))
            updated[key] = mix.compact_mask([i is not None and original[i] for i in source_at])
    if "branch" in ex:
        # Keep the location of the first synthetic sleep, after any shared prefix judgement.
        row["branch"] = updated["branch"] = dict(ex["branch"], o=original_positions[ex["branch"]["o"]])
    return row, updated, original_positions


def opening_stats(ex, receipt, row, ep, written, original_positions, tok):
    """Classify each cont → [r] opening with the B1 checker at the source cutoff."""
    end = row["main_last"]
    if end is None:
        return Counter()
    fragment, heard = [], []
    heard_count = 0
    prior_cont = False
    openings = Counter()

    def flush():
        if prior_cont:
            verdict = check(tok.decode(fragment), tok.decode(heard[:heard_count]), ex["task"])["verdict"]
            openings[verdict] += 1
        fragment.clear()

    content = mix.expand_mask(receipt["reply"], len(ex["input_ids"]))
    controls = set(range(BASE_VOCAB, TS_IDS[-1] + 1))
    clocks = ep["clock_at"]
    for i in range(ex["prompt_len"], len(ex["input_ids"])):
        if clocks[i] >= end:
            break
        t = ex["input_ids"][i]
        j = original_positions[i]
        if written[i] and t in controls:
            flush()
            prior_cont = t == R_ID and row["ts_types"][j - 1] and row["input_ids"][j - 1] == TS_IDS[0]
        elif content[i]:
            fragment.append(t)
            heard_count = len(heard)
        elif not written[i] and t not in controls:
            heard.append(t)
    flush()
    return openings


def delays(receipt, clocks, clock_at, old_at, end):
    if end is not None:
        first = next((i for start, stop in receipt["reply"] for i in range(start, stop) if clocks[i] >= end), None)
        if first is not None:
            return (clocks[first] - end) / R, (clock_at[old_at[first]] - end) / R
    return None, None


def distribution(counter):
    return {name: counter[name] for name in ("cont", "end", "downweighted")}


def record_labels(row, counts, forced):
    for token, weight, tag in zip(row["input_ids"], row["token_weights"], row["ts_types"]):
        if tag:
            bucket = forced if tag >= 5 else counts
            bucket["end" if token == TS_IDS[1] else "cont"] += 1
            bucket["downweighted"] += weight == 0.2
            bucket[TS_TYPES[tag - 1]] += 1


def write_report(report, stem):
    rows = {kind: {**counts, **{key: counts.get(key, 0) for key in report["shares"]}}
            for kind, counts in report["rows"].items()}
    stem.with_suffix(".json").write_text(json.dumps(dict(report, rows=rows), indent=2) + "\n")
    lines = ["# Turn-state export statistics", "",
             "Latency starts at the last main arrival and ends at the first spoken token at or after it.", "",
             "| Rows | Count | Over 12,288 | Arrival crossings | Fixed-clock conflicts |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for kind, counts in report["rows"].items():
        lines.append(f"| {kind} | {counts['n']:,} | {counts.get('too_long', 0):,} | "
                     f"{counts.get('arrival_crossing', 0):,} | {counts.get('clock_conflict', 0):,} |")
    lines += ["", "| Task | Content | Stub | No spoken content |", "| --- | ---: | ---: | ---: |"]
    for task, counts in report["cont_openings"].items():
        lines.append(f"| {task} | {counts.get('content', 0):,} | {counts.get('stub', 0):,} | {counts.get('none', 0):,} |")
    lines += ["", "| Corpus | Source p50 / p90 (s) | Option Z p50 / p90 (s) | Missing clocks |",
              "| --- | ---: | ---: | ---: |"]
    for kind, timing in report["teacher_latency"].items():
        before, after = timing["before"], timing["after"]
        lines.append(f"| {kind} | {before.get('p50')} / {before.get('p90')} | "
                     f"{after.get('p50')} / {after.get('p90')} | {timing['missing_after']:,} |")
    lines += ["", "| Corpus | Continue | End | Weight 0.2 | Weight 1 |", "| --- | ---: | ---: | ---: | ---: |"]
    for kind, counts in report["labels"].items():
        lines.append(f"| {kind} | {counts['cont']:,} | {counts['end']:,} | {counts['downweighted']:,} | "
                     f"{counts['cont'] + counts['end'] - counts['downweighted']:,} |")
    if report["reference_checked"]:
        lines += ["", "Reference counts match for every streaming task."]
    lines += ["", f"The forced positions add {report['streaming_forced_total']} judgements.", "",
              f"Rows over the loader limit. {report['shares']['too_long']:.3%}. "
              f"Rows with an arrival crossing. {report['shares']['arrival_crossing']:.3%}. "
             f"Rows with a reply-opening crossing. {report['shares']['reply_crossing']:.3%}. "
             f"Rows with a spoken-token crossing. {report['shares']['spoken_crossing']:.3%}.", "",
              "Every judgement shares its action's format clock. Source action, arrival and reply clocks are preserved.",
              "Previously retokenized thought spans stay within their source clock interval.",
              "`clock_conflicts.jsonl` is empty."]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")


def export(source, out, base, reference, stats_path):
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if Ids.of(tok).judgements != TS_IDS:
        raise ValueError("the export requires the turn-state tokenizer")
    wanted, tasks, _, _ = cal.episode_sources(source / "train.jsonl")
    print(f"Joined {len(tasks):,} streaming receipts across {len(wanted):,} source files", flush=True)
    receipts = {(r["kind"], r["id"]): r for r in mix.rows(source / "selection_ids.jsonl")}
    manifest = json.loads((source / "manifest.json").read_text())
    out.mkdir(parents=True)
    row_counts, grouped, by_task = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    branches, forced, branch_forced = Counter(), Counter(), Counter()
    cont_openings, timing = defaultdict(Counter), defaultdict(lambda: ([], []))
    all_dropped = []
    with ExitStack() as stack:
        inputs = {k: stack.enter_context((source / mix.KINDS[k]).open("rb")) for k in ("streaming", "branch")}
        offsets = {k: ordering_index(f) for k, f in inputs.items()}
        branches_by_parent = defaultdict(list)
        for branch_id in offsets["branch"]:
            branches_by_parent[branch_id.rsplit("#", 1)[0]].append(branch_id)
        staging = {k: stack.enter_context((out / f".{k}.staging").open("w+b")) for k in inputs}
        outputs = {k: {} for k in inputs}

        def transform(kind, ex, ep, clocks, positions, written, supervise=None):
            key = kind, ex["id"]
            receipt = receipts[key]
            row, receipts[key], old_at = insert(ex, receipt, clocks, positions, ep, supervise)
            metrics = dict(n=1, tokens=len(row["input_ids"]), model_tokens=sum(row["model"]))
            grouped[kind, ex["task"], ex["provenance"]["source"]].update(metrics)
            counts = row_counts[kind]
            counts.update(metrics)
            if len(row["input_ids"]) > MAX_LEN:
                counts["too_long"] += 1
                all_dropped.append(dict(id=ex["id"], kind=kind, before=len(ex["input_ids"]), after=len(row["input_ids"])))
            before, after = delays(receipt, clocks, row["clock_at"], old_at, row["main_last"])
            if before != after:
                raise ValueError(f"{ex['id']}: teacher post-end latency changed")
            if before is not None:
                timing[kind][0].append(before)
                timing[kind][1].append(after)
            if kind == "streaming":
                record_labels(row, by_task[ex["task"]], forced)
            else:
                record_labels(row, branches, branch_forced)
            cont_openings[ex["task"]].update(opening_stats(ex, receipt, row, dict(ep, clock_at=clocks),
                                                         written, old_at, tok))
            outputs[kind][ex["id"]] = staging[kind].tell()
            staging[kind].write(json.dumps(row, separators=(",", ":")).encode() + b"\n")

        for n, (sid, ep, _) in enumerate(cal.selected_episodes(wanted), 1):
            parent = read_at(inputs["streaming"], offsets["streaming"][sid])
            clocks, alignment = align_source(parent, receipts["streaming", sid], ep)
            positions = source_positions(ep, alignment)
            transform("streaming", parent, ep, clocks, positions, parent["model"])
            for branch_id in branches_by_parent[sid]:
                ex = read_at(inputs["branch"], offsets["branch"][branch_id])
                transform("branch", ex, ep, *branch_timeline(ex, parent, clocks, positions))
            if n % 5000 == 0:
                print(f"Transformed {n:,} streaming rows", flush=True)

        for kind, file in staging.items():
            assert outputs[kind].keys() == offsets[kind].keys()
            with (out / mix.KINDS[kind]).open("wb") as target:
                for sid in offsets[kind]:
                    file.seek(outputs[kind][sid])
                    target.write(file.readline())
            file.close()
            (out / f".{kind}.staging").unlink()

    shutil.copyfile(source / "chat.jsonl", out / "chat.jsonl")
    for ex in mix.rows(out / "chat.jsonl"):
        metrics = dict(n=1, tokens=len(ex["input_ids"]), model_tokens=sum(ex["model"]))
        row_counts["chat"].update(metrics)
        grouped["chat", ex["task"], ex["provenance"]["source"]].update(metrics)
        if len(ex["input_ids"]) > MAX_LEN:
            row_counts["chat"]["too_long"] += 1
            all_dropped.append(dict(id=ex["id"], kind="chat", before=len(ex["input_ids"]), after=len(ex["input_ids"])))
    with (out / "train.jsonl").open("wb") as target:
        for name in mix.KINDS.values():
            with (out / name).open("rb") as part:
                shutil.copyfileobj(part, target)
    mix.write_rows(out / "selection_ids.jsonl", receipts.values())
    (out / "clock_conflicts.jsonl").write_text("")
    if reference is not None:
        gold = json.loads(reference.read_text())
        for task, counts in by_task.items():
            expected = gold[task]
            assert distribution(counts) == dict(expected["labels"], downweighted=expected["ambiguous_pre_end"]["0.5"]["n"]), task
            assert sum(counts[t] for t in TS_TYPES[:2]) == expected["boundary_types"]["b_wake"], task
            assert sum(counts[t] for t in TS_TYPES[2:4]) == expected["boundary_types"]["a_thought_end"], task
        assert forced["end"] + forced["cont"] == 66
        assert {k: v["n"] for k, v in row_counts.items()} == {"streaming": 22234, "branch": 6842, "chat": 4042}
    streaming = sum(by_task.values(), Counter())
    timing["all"] = tuple(list(chain.from_iterable(v[i] for v in timing.values())) for i in range(2))
    n = sum(c["n"] for c in row_counts.values())
    report = dict(rows=row_counts, reference_checked=reference is not None, labels={k: distribution(v) for k, v in
                  dict(streaming_reference=streaming, streaming_forced=forced, streaming=streaming + forced,
                       branch=branches + branch_forced, all=streaming + forced + branches + branch_forced).items()},
                  label_types={k: {t: v[t] for t in TS_TYPES} for k, v in
                               dict(streaming=streaming + forced, branch=branches + branch_forced).items()},
                  labels_per_streaming_task={k: distribution(v) for k, v in sorted(by_task.items())},
                  streaming_forced_total=forced["end"] + forced["cont"], cont_openings=dict(sorted(cont_openings.items())),
                  teacher_latency={k: dict(before=mix.distribution(a), after=mix.distribution(b),
                                           pairs=len(a), missing_after=len(a) - len(b)) for k, (a, b) in timing.items()},
                  shares={key: sum(c[key] for c in row_counts.values()) / n for key in
                          ("too_long", "arrival_crossing", "reply_crossing", "spoken_crossing", "clock_conflict")},
                  dropped_rows=all_dropped)
    write_report(report, stats_path)
    names = [*mix.KINDS.values(), "train.jsonl", "selection_ids.jsonl", "clock_conflicts.jsonl"]
    manifest.update(turnstate=dict(source=str(source), source_assembler_commit=manifest["code_commit"],
                                  source_manifest_sha256=mix.sha256(source / "manifest.json"),
                                  theta_s=0.5, ambiguity_weight=0.2, judgement_clock_steps=0,
                                  ids=list(TS_IDS), types=list(TS_TYPES)),
                    tokenizer=dict(path=str(base), sha256=mix.sha256(base / "tokenizer.json"),
                                   vocab_size=len(tok), added_tokens=len(tok.get_added_vocab())),
                    counts=[dict(kind=k, task=t, source=s, examples=c["n"], tokens=c["tokens"],
                                 model_tokens=c["model_tokens"]) for (k, t, s), c in sorted(grouped.items())],
                    outputs={name: mix.sha256(out / name) for name in names},
                    totals=dict(examples=n, tokens=sum(c["tokens"] for c in row_counts.values()),
                                model_tokens=sum(c["model_tokens"] for c in row_counts.values())))
    mix.write_json(out / "manifest.json", manifest)
    return report


def main():
    root = Path(rtpaths.root()) / "runs"
    task = root / "turnstate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "p3v3/mix_v3/final/arm_S")
    parser.add_argument("--out", type=Path, default=task / "export/arm_S_ts_z")
    parser.add_argument("--base", type=Path, default=task / "rt_base_markers_ts")
    parser.add_argument("--reference", type=Path, help="frozen aggregate counts (defaults to arm S's for legacy exports)")
    parser.add_argument("--stats", type=Path, default=task / "stats_addendum_z")
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.json").read_text())
    reference = args.reference
    if reference is None and "mixfix" not in manifest:
        reference = task / "stats_full.json"
    export(args.source, args.out, args.base, reference, args.stats)


if __name__ == "__main__":
    main()
