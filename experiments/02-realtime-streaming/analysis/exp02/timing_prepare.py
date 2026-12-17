"""Build the relabel list, training plan, resume jobs and CPU diagnostics."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random

from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal, timing_null, timing_policy as policy
from analysis.exp02.prior_audit import src_of
from rtstream.p4_sem import _setup


def label_cache(storage, updates=(), *, threshold=None):
    if updates:
        threshold = .5 if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        labels = {}
        for path in updates:
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict) or any(type(v) not in (int, float) or not math.isfinite(v)
                                                 or not 0 <= v <= 1 for v in data.values()):
                raise ValueError(f"{path}: expected a prefix-to-score mapping in [0, 1]")
            if labels.keys() & data.keys():
                raise ValueError(f"{path}: overlapping strict labels")
            labels.update(data)
        return labels, 0
    if threshold is not None:
        raise ValueError("A threshold requires --labels")
    labels, files = {}, sorted((storage / "runs").rglob("sem_labels.json"))
    for path in files:
        data = json.loads(path.read_bytes())
        if isinstance(data, dict):
            for text, value in data.items():
                if isinstance(value, bool):
                    labels.setdefault(text, value)
    return labels, len(files)


def eval_paths(storage):
    rt = storage / "runs/rt_p3"
    return {
        "v2": storage / "runs/dolly_v2/specs/specs.jsonl",
        "null_heldout": rt / "null_remarks_checked/specs_null_heldout.jsonl",
        "p1": rt / "ood_probes/p1_release/specs_null_p1.jsonl",
        "wait_a": rt / "final_tests/specs_wait.jsonl",
        "wait_b": rt / "final_tests/specs_wait_b.jsonl",
        "content": rt / "eval_specs/specs.jsonl",
    }


def render(spec, setup):
    from rtstream.p2_build import episode

    e = episode(spec, *setup)
    m = e.m
    # input_end events have an observable schedule independent of model actions.
    # Reply-anchored events are supplied by the actual trace during scoring.
    m._fire("input_end", m.arrivals[-1].step)
    return e.spec, [(a.step, a.utt, a.idx, len(a.ids), a.onset) for a in m.arrivals], m.t_max


def dump_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def missing(stream, labels, coverage, spec, dataset):
    for index, text in enumerate(policy.prefixes(spec["units"])):
        found = text in labels
        coverage[dataset]["labelled" if found else "missing"] += 1
        if not found:
            coverage[dataset]["missing_intermediate"] += index < len(spec["units"]) - 1
            dump_line(stream, dict(dataset=dataset, id=spec["id"], prefix_index=index, prefix=text))


def fixed_input_follows(spec, arrivals, step):
    return any(a[0] > step and (a[1] == 0 or (
        a[1] <= len(spec.get("events", ())) and spec["events"][a[1] - 1]["anchor"] == "input_end"
    )) for a in arrivals)


def treatment_row(sid, ep, labels, seed, *, threshold=None, after=0):
    spec, arrivals = ep["spec"], ep["arrivals"]
    actual = next((step for step in policy.opening_clocks(ep) if step >= after), None)
    target = next((a for a in policy.timeline(spec, arrivals, labels, seed=seed, threshold=threshold)
                   if a.kind == "open" and a.step >= after), None)
    if target is None:
        final = list(policy.prefixes(spec["units"]))[-1]
        reason = "unlabelled" if final not in labels else "N_final"
        return dict(id=sid, treatment="no_policy_opening", reason=reason, old=actual)
    cut = target.step
    delay = policy.sleep_timers(cut - actual)[1] if actual is not None and actual < cut else None
    continued = fixed_input_follows(spec, arrivals, cut)
    category = policy.treatment(cut, actual, arrivals, later_step=actual + delay if delay else None,
                                continued=continued)
    return dict(id=sid, treatment=category, cut=cut, old=actual, delay_steps=delay,
                prefix_index=target.prefix, blind=policy.blind_window(arrivals, cut))


def null_observations(stats, dataset, spec, arrivals, end, opens):
    windows = list(policy.null_windows(spec, arrivals, end, post_reply_only=False))
    inline = spec.get("inline_remark_window") or timing_null.inline_window(spec, arrivals)
    if inline and inline[0] <= end:
        windows.append((0, inline[0], min(inline[1] or end + 1, end + 1)))
    if spec.get("null_remark") and (main := policy.main_arrivals(arrivals)):
        windows.append((0, main[-1][0], end + 1))
    found = False
    for _, start, stop in windows:
        duration = min(stop, end) - start
        row = stats[dataset]
        row["silences"][duration] += 1
        found |= duration >= 8 * policy.RATE and stop > start + 8 * policy.RATE and not any(
            start <= opened <= start + 8 * policy.RATE for opened in opens)
    stats[dataset]["episodes"] += 1
    stats[dataset]["episodes_with_remark"] += bool(windows)
    stats[dataset]["episodes_with_8s_no_reply"] += found


def null_report(stats):
    result = {}
    for name, row in stats.items():
        durations = sorted(step for step, count in row["silences"].items() for _ in range(count))
        n = len(durations)
        result[name] = {k: v for k, v in row.items() if k != "silences"} | dict(
            windows=n, quantiles_s={str(p): durations[round(p * (n - 1))] / policy.RATE if n else None
                                   for p in (0, .25, .5, .75, .9, .99, 1)},
            histogram_steps=dict(sorted(row["silences"].items())))
    return result


def spot_check(out, samples):
    def cell(text):
        return text.replace("|", r"\|").replace("\n", " ")

    with out.open("w") as stream:
        stream.write("# Intermediate respondable prefixes\n\n| Task | Episode | Prefix | Next unit |\n"
                     "| --- | --- | --- | --- |\n")
        for task, rows in sorted(samples.items()):
            for sid, text, next_unit in rows:
                stream.write(f"| {task} | {cell(sid)} | {cell(text)} | {cell(next_unit)} |\n")


def collect_strict(spec, arrivals, dataset, labels, texts, coverage):
    for _, text in policy.eligible_prefixes(spec, arrivals):
        texts[dataset].add(text)
        coverage[dataset]["labelled" if text in labels else "missing"] += 1


def run(storage, source, out, *, updates=(), threshold=None, seed=policy.SEED):
    out.mkdir(parents=True, exist_ok=True)
    threshold = .5 if updates and threshold is None else threshold
    labels, nfiles = label_cache(storage, updates, threshold=threshold)
    strict = threshold is not None
    print(f"Loaded {len(labels):,} prefixes from {nfiles} label caches", flush=True)
    wanted, tasks, branches, chat = cal.episode_sources(source / "train.jsonl")
    receipts = {r["id"]: r for r in mix.rows(source / "selection_ids.jsonl") if r["kind"] == "streaming"}
    paths = {sid: str(path) for path, refs in wanted.items() for sid, _ in refs.values()}
    coverage, counts, diagnostic = (defaultdict(Counter) for _ in range(3))
    strict_texts = defaultdict(set)
    trimmed_silences, old_trimmed_silences = Counter(), Counter()
    nulls = defaultdict(lambda: dict(silences=Counter(), episodes=0, episodes_with_remark=0, episodes_with_8s_no_reply=0))
    total, samples, sample_n = Counter(), defaultdict(list), Counter()
    rng = random.Random(seed)
    setup = _setup()
    with ExitStack() as stack:
        def output(name):
            return stack.enter_context((out / name).open("w"))
        relabel = output("relabel_strict.jsonl" if strict else "relabel_prefixes.jsonl")
        plan, jobs = output("train_plan.jsonl"), output("JOBS.jsonl")
        no_open = output("no_policy_opening.jsonl")
        for sid, ep, _ in cal.selected_episodes(wanted):
            spec = ep["spec"]
            task = tasks[sid]
            group = task if task != "dolly" else f"dolly_k{'0' if not spec.get('constraints') else '1plus'}"
            arrivals = ep["arrivals"]
            if strict:
                collect_strict(spec, arrivals, "train", labels, strict_texts, coverage)
            else:
                missing(relabel, labels, coverage, spec, "train")
            row = treatment_row(sid, ep, labels, seed, threshold=threshold)
            kind = row["treatment"]
            counts[task, src_of(spec), spec["kind"]][kind] += 1
            total[kind] += 1
            row.update(task=task, source=src_of(spec), form=spec["kind"], input=paths[sid],
                       round=spec.get("round", 0), cand=spec.get("cand", 0))
            trim = timing_null.trim_target(ep, seed=seed) if strict else None
            if trim:
                row["null_trim"] = trim
                old_trimmed_silences[trim["old_end"] - trim["remark"]] += 1
                trimmed_silences[trim["end"] - trim["remark"]] += 1
            dump_line(plan, row)
            if kind == "no_policy_opening":
                dump_line(no_open, row)
                total[row["reason"]] += 1
            else:
                total["policy_openings"] += 1
                total["blind_openings"] += row["blind"]
            if kind in ("absorb", "retime_earlier"):
                receipt = receipts[sid]
                raw = raw_candidate(Path(paths[sid]), receipt)
                dump_line(jobs, dict(raw=str(raw), fallback_raw=paths[sid], id=spec["id"], export_id=sid,
                                     round=row["round"], cand=row["cand"], cut=row["cut"], overrides=["open_at_cut"],
                                     timing_policy=kind, source_open=row["old"]))
            diag = diagnostic[group]
            diag["episodes"] += 1
            last = len(spec["units"]) - 1
            diag["policy_intermediate_open"] += row.get("prefix_index", last) < last
            intermediate = False
            prefixes = (policy.eligible_prefixes(spec, arrivals) if strict
                        else enumerate(policy.prefixes(spec["units"])))
            for i, text in prefixes:
                label = labels.get(text)
                if i == last or not (label is True if not strict else label is not None and label >= threshold):
                    continue
                intermediate = True
                sample_n[group] += 1
                sample = (sid, text, spec["units"][i + 1][1])
                n = len(samples[group])
                if n < 20:
                    samples[group].append(sample)
                elif (pos := rng.randrange(sample_n[group])) < n:
                    samples[group][pos] = sample
            diag["has_intermediate_R"] += intermediate
            if task == "null":
                null_observations(nulls, "train", spec, ep["arrivals"], ep["clock"], policy.opening_clocks(ep))
                if strict:
                    end = trim["end"] if trim else ep["clock"]
                    null_observations(nulls, "train_after_trim", spec, arrivals, end, policy.opening_clocks(ep))
        eval_context = output("eval_context.jsonl")
        reference_dir = storage / "runs/p3v3/a5/evals/p3v3S"
        null_dumps = {
            "null_heldout": reference_dir / "c0_r1.0/specs_null_heldout/dump/tsample_c0_r1.0_seed0.jsonl.gz",
            "p1": reference_dir / "ood_probes/eval/specs_null_p1/dump/tsample_c0_r1.0_seed0.jsonl.gz",
        }
        for dataset, path in eval_paths(storage).items():
            observed = ({r["spec"]["id"]: dict(arrivals=r["arrivals"], clock=r["clock"],
                                               openings=policy.opening_clocks(r))
                         for r in cal.rows(null_dumps[dataset])} if dataset in null_dumps else {})
            for spec in mix.rows(path):
                if dataset == "content" and (not spec.get("sweep") or spec["task"] not in ("gsm8k", "corr")):
                    continue
                rendered, arrivals, end = render(spec, setup)
                if not strict:
                    missing(relabel, labels, coverage, rendered, dataset)
                elif dataset != "content":
                    collect_strict(rendered, arrivals, dataset, labels, strict_texts, coverage)
                dump_line(eval_context, dict(dataset=dataset, spec=rendered, arrivals=arrivals, clock=end))
                if dataset in ("null_heldout", "p1"):
                    trace = observed.pop(spec["id"])
                    null_observations(nulls, dataset, rendered, trace["arrivals"], trace["clock"], trace["openings"])
            if observed:
                raise ValueError(f"{dataset}: {len(observed)} extra null diagnostic traces")
        if strict:
            strict_unique = set().union(*strict_texts.values())
            for text in sorted(strict_unique):
                dump_line(relabel, dict(prefix=text))
    spot_check(out / "intermediate_R_samples.md", samples)
    for key in ("no_policy_opening", "unlabelled", "N_final"):
        total.setdefault(key, 0)
    report = dict(source=str(source.resolve()), source_sha256=mix.sha256(source / "train.jsonl"), seed=seed,
                  labels=len(labels), label_files=nfiles, updates=[str(p.resolve()) for p in updates],
                  coverage=coverage, totals=total, existing_chat=chat, existing_branches=len(branches),
                  by_task_source_form=[dict(task=t, source=s, form=f, counts=c) for (t, s, f), c in sorted(counts.items())],
                  intermediate={t: dict(c, share=c["policy_intermediate_open"] / c["episodes"],
                                        dominated=c["policy_intermediate_open"] > c["episodes"] / 2)
                                for t, c in sorted(diagnostic.items())},
                  null_silence=null_report(nulls), null_eval_observations={k: str(v) for k, v in null_dumps.items()},
                  blind_window_share=total["blind_openings"] / max(1, total["policy_openings"]))
    if strict:
        by_task = defaultdict(Counter)
        for (task, _, _), treatments in counts.items():
            by_task[task].update(treatments)
        report.update(threshold=threshold, relabel=dict(unique=len(strict_unique),
                      unique_by_dataset={name: len(texts) for name, texts in sorted(strict_texts.items())},
                      b17_estimated_prefixes=189_219 + 70_000, share_b17=len(strict_unique) / (189_219 + 70_000)),
                      null_trim=dict(count=sum(trimmed_silences.values()),
                                     original_steps=dict(sorted(old_trimmed_silences.items())),
                                     trimmed_steps=dict(sorted(trimmed_silences.items()))),
                      absorb_by_task={t: dict(count=c["absorb"], total=c.total(), share=c["absorb"] / c.total())
                                      for t, c in sorted(by_task.items())})
    mix.write_json(out / "train_report.json", report)
    print(dict(total), flush=True)


def raw_candidate(path, receipt):
    from rtstream.jsonl_io import exists_jsonl

    cell = receipt["provenance"]["cell"]
    for directory in (path.parent, Path(receipt["input"]).parent, Path(receipt.get("frozen_input", path)).parent):
        candidates = (directory.parent / cell / "episodes.jsonl",
                      directory.with_name(directory.name.split("_clean")[0]) / "episodes.jsonl")
        for candidate in candidates:
            if candidate != path and exists_jsonl(str(candidate)):
                return candidate
    return path


def resume_job(row, receipt, treatment):
    p = receipt["provenance"]
    path = Path(row["input"])
    return dict(raw=str(raw_candidate(path, receipt)), fallback_raw=str(path), id=p["spec_id"], export_id=row["id"],
                round=p["round"], cand=p["cand"], cut=row["cut"], overrides=["open_at_cut"],
                timing_policy=treatment, source_open=row["old"])


def stratified_later(plan, count, seed):
    """Sample proportionally by task, assigning leftover slots by largest remainder."""
    groups = defaultdict(list)
    for row in plan:
        if row["treatment"] == "retime_later":
            groups[row["task"]].append(row)
    total = sum(map(len, groups.values()))
    if not 0 < count <= total:
        raise ValueError(f"Requested {count} jobs from {total} re-time-later rows")
    tasks = sorted(groups)
    sizes = {task: divmod(count * len(groups[task]), total) for task in tasks}
    extra = count - sum(size for size, _ in sizes.values())
    bonuses = set(sorted(tasks, key=lambda task: -sizes[task][1])[:extra])
    chosen = []
    for task in tasks:
        rng = random.Random(f"timing/think-until-open/{seed}/{task}")
        ordered = sorted(groups[task], key=lambda row: row["id"])
        chosen.extend(rng.sample(ordered, sizes[task][0] + (task in bonuses)))
    random.Random(f"timing/think-until-open/{seed}/order").shuffle(chosen)
    return chosen


def build_think_jobs(source, prep, out, *, count=3000, seed=policy.SEED):
    report = json.loads((prep / "train_report.json").read_bytes())
    if report["source_sha256"] != mix.sha256(source / "train.jsonl"):
        raise ValueError("Timing plan was built for a different source export")
    rows = stratified_later(mix.rows(prep / "train_plan.jsonl"), count, seed)
    wanted = {row["id"] for row in rows}
    receipts = {r["id"]: r for r in mix.rows(source / "selection_ids.jsonl")
                if r["kind"] == "streaming" and r["id"] in wanted}
    out.mkdir(parents=True, exist_ok=True)
    mix.write_rows(out / "JOBS.jsonl", (resume_job(row, receipts[row["id"]], "think_until_open") for row in rows))
    result = dict(seed=seed, jobs=len(rows), by_task=Counter(row["task"] for row in rows),
                  pilot_by_task=Counter(row["task"] for row in rows[::10]))
    mix.write_json(out / "think_jobs_report.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--labels", type=Path, action="append", default=[])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=policy.SEED)
    parser.add_argument("--think-from", type=Path, help="sample think-until-open jobs from this timing preparation")
    parser.add_argument("--think-count", type=int, default=3000)
    args = parser.parse_args()
    storage = Path(rtpaths.root())
    source = args.source or storage / "runs/mixfix/fixed2/arm_S"
    if args.think_from:
        build_think_jobs(source, args.think_from, args.out, count=args.think_count, seed=args.seed)
    else:
        run(storage, source, args.out, updates=args.labels, threshold=args.threshold, seed=args.seed)


if __name__ == "__main__":
    main()
