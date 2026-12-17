"""Allocate P3v3 ASR noise and prepare source-cell teacher jobs from the frozen P2v2 export."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import re
import shlex

from analysis.exp02.mix_export import rows, write_json, write_rows
from analysis.exp02.stub_counts import EXPORT, source_episodes
from rtstream.conc_specs import confirmed
from rtstream.fullrun_specs import used_items
from rtstream.p2_build import spec_rng


LEVEL_SHARE = dict(clean=60, light=20, medium=13, heavy=5)
SHORT_MATH = {"gsm8k", "null", "corr"}
SEED = 20261130
RUNTIME_FIELDS = {"input_s", "units", "afterthought_extra_s", "round", "cand", "ref_think", "ref_closed"}
BASE_ENV = dict(RT_ARM="A", RT_V3=1, RT_V4=1, RT_V46=1, RT_SENT="punkt", RT_THINK_AFTER=0, RT_SYS4="short",
                RT_REPLY_CUE=1, RT_META4=0, RT_BUDGET=1, RT_LIVE_LABEL=1, RT_FMT=0)
LMATH_ENV = dict(RT_LMATH_V2=1, RT_LMATH_SPOKEN=1, RT_LMATH_V2_SHIFT=1, RT_SAY_BRACKETS=1, RT_BCHUNK_REQ=1,
                 RT_SAY_RESAMPLE=1, RT_SAY_NOSKIP=1)
MATH = SHORT_MATH | {"lmath"}


def _apportion(n, weights):
    quotas = {level: n * weight / 100 for level, weight in weights.items()}
    counts = {level: int(q) for level, q in quotas.items()}
    order = sorted(weights, key=lambda level: quotas[level] - counts[level], reverse=True)
    for level in order[:n - sum(counts.values())]:
        counts[level] += 1
    return counts


def _allocation_row(row, level, seed):
    rng = spec_rng(row["id"] + "|" + level, seed)
    return dict(row, level=level, policy="garble1" if level == "cant_tell" else ("protected" if level != "clean" else None),
                seed=rng.randrange(1 << 30), delay=level != "clean")


def allocate(examples, fresh, *, seed=SEED, cant_tell_n=600):
    """Assign once per ID. Failed clean-source clarification candidates can return to the clean cell after generation."""
    rng = random.Random(seed)
    examples = sorted(examples, key=lambda row: row["id"])
    fresh = sorted(fresh, key=lambda row: row["id"])
    rng.shuffle(fresh)
    fresh = fresh[:cant_tell_n]
    strata = defaultdict(list)
    for row in examples:
        if row["kind"] == "speech":
            strata[row["task"], row["cell"]].append(row)
    n = sum(map(len, strata.values()))
    need = cant_tell_n - len(fresh)
    # The published shares reserve two points for clarification. Spread any residual evenly across the four
    # protected levels after reserving the actual number of in-export clarification candidates.
    fallback_points = 100 * need / max(n, 1)
    adjustment = (100 - sum(LEVEL_SHARE.values()) - fallback_points) / len(LEVEL_SHARE)
    weights = {level: share + adjustment for level, share in LEVEL_SHARE.items()}
    weights["clean"] += fallback_points
    if min(weights.values()) < 0:
        raise ValueError("Clarification target is too large for the available speech examples")
    assigned = {row["id"]: "clean" for row in examples}
    for _, stratum in sorted(strata.items()):
        rng.shuffle(stratum)
        start = 0
        for level, count in _apportion(len(stratum), weights).items():
            assigned.update((row["id"], level) for row in stratum[start:start + count])
            start += count
    candidates = [row for row in examples if row["kind"] == "speech" and row["task"] in SHORT_MATH
                  and row.get("has_quantity") and assigned[row["id"]] == "clean"]
    rng.shuffle(candidates)
    fallback, used = set(), set()
    for row in candidates:
        if len(fallback) >= need:
            break
        if row["base"] not in used:
            fallback.add(row["id"])
            used.add(row["base"])
    for row in examples:
        level = "cant_tell" if row["id"] in fallback else assigned[row["id"]]
        fields = {k: row[k] for k in ("id", "task", "cell", "kind")}
        if level == "cant_tell":
            fields["garble_source"] = "clean_kept"
        yield _allocation_row(fields, level, seed)
    for row in fresh:
        yield _allocation_row(dict(id=row["id"], task="gsm8k", cell="fr_gsm8k", kind="speech",
                                   garble_source="unused_confirmed"), "cant_tell", seed)


def has_quantity(text):
    from analysis.exp02.ood_asr import NUMBER_WORDS

    return bool(re.search(r"\d", text)) or not NUMBER_WORDS.isdisjoint(re.findall(r"[a-z]+", text.lower()))


def confirmed_bases(storage, export):
    all_confirmed = [dict(row, pool=row.get("pool")) for row in confirmed(storage / "runs/p2v2_vote8", "orig")]
    all_confirmed += [dict(row, pool="aqua_rat") for row in confirmed(storage / "runs/p2v2_vote8_aqua")]
    used = used_items()
    used.update(sid for r in rows(export / "selection_ids.jsonl") for sid in r.get("source_ids", []))
    for directory in ("fr_B_K5.1", "fr_B_K5.1f"):
        for path in (storage / "runs/fullrun_specs" / directory).glob("fr_*.jsonl"):
            used.update(s["src"] for s in rows(path) if s.get("src"))
    fresh = []
    for it in all_confirmed:
        base = it.get("base_id") or it["key"]
        if base not in used and has_quantity(it["question"]):
            fresh.append(dict(it, id="gsm8k/p3v3_cant_tell_" + base.replace("/", "_"), base=base))
    return fresh, len(all_confirmed)


def alloc(export, storage, output, seed, target):
    fresh, total_confirmed = confirmed_bases(storage, export)
    examples = []
    for ex, d in source_episodes(export):
        sp = d["spec"]
        base = sp.get("src_item") or sp.get("alloc_src") or sp.get("src") or sp["id"]
        examples.append(dict(id=ex["id"], task=ex["task"], cell=ex["provenance"]["cell"], kind=sp["kind"],
                             has_quantity=ex["task"] in SHORT_MATH and has_quantity(sp["text"]), base=base))
    assignments = list(allocate(examples, fresh, seed=seed, cant_tell_n=2 * target))
    garble_sources = Counter(row["garble_source"] for row in assignments if row["policy"] == "garble1")
    speech = Counter(r["level"] for r in assignments if r["kind"] == "speech" and r.get("garble_source") != "unused_confirmed")
    groups = defaultdict(Counter)
    for row in assignments:
        groups[row["task"], row["cell"], row["kind"]][row["level"]] += 1
    report = dict(seed=seed, export=str(export), streaming=len(examples), speech=dict(speech),
                  speech_percent={k: round(100 * v / max(1, sum(speech.values())), 3) for k, v in speech.items()},
                  input_forms={kind: dict(Counter(r["level"] for r in assignments if r["kind"] == kind))
                               for kind in ("speech", "typing", "paste")},
                  clarifications=dict(kept_target=target, requested=2 * target, candidates=sum(garble_sources.values()),
                                      by_source=dict(garble_sources), confirmed_pool=total_confirmed,
                                      unused_confirmed_eligible=len(fresh)),
                  by_task_cell_form=[dict(task=t, cell=c, kind=k, levels=dict(v)) for (t, c, k), v in sorted(groups.items())])
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "alloc.jsonl", assignments)
    write_json(output / "alloc_counts.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "by_task_cell_form"}), flush=True)


def noisy_spec(row):
    return dict(level="light" if row["policy"] == "garble1" else row["level"], policy=row["policy"], seed=row["seed"],
                delay_s=round(random.Random(row["seed"]).uniform(.08, 1), 6) if row["delay"] else 0)


def regeneration_spec(spec, arm, allocation=None):
    sp = {k: v for k, v in spec.items() if k not in RUNTIME_FIELDS}
    if arm == "arm_d":
        sp["early_override"] = False
    if allocation is not None:
        sp["asr_noise"] = noisy_spec(allocation)
    return sp


@lru_cache(maxsize=None)
def source_run(storage, cell):
    if cell == "repair_dolly_s00_07_early":
        cell = "8b_s00_dolly"
    if cell.startswith("8b_"):
        return storage / "runs/rt_p2/full" / cell
    return storage / "runs/p2v2_pilot" / cell


def cell_settings(storage, cell, task, arm):
    src = source_run(storage, cell)
    info = json.loads((src / "run_info.json").read_text())
    old = src.parent.name == "full"
    env = dict(BASE_ENV, RT_CLEAN5=1, RT_RELAYOUT2=1, RT_STRIP_BOX_THINK=1, RT_CANT_TELL=1,
               RT_EARLY_STUB=int(arm == "stub"))
    if task == "dolly":
        env.update(RT_EARLYCUE=1, RT_FINALREPLY=1)
    if task in MATH:
        env.update(RT_STRIP_BOX=1)
        if old:
            env.update(RT_STRIP_BOX_ALL=1)
    if task == "corr":
        env.update(RT_CORRVAL=1, RT_HALFSENT=1, RT_HALFSENT_JOINS="all", RT_FILLSPAN=1)
    if not old and task in SHORT_MATH:
        env.update(RT_SHORTMATH_SPOKEN=1, RT_ANSWER_REF="offline2")
        if task == "corr":
            env.update(RT_CORR_DIRECT=3)
    if task == "lmath":
        env.update(LMATH_ENV)
    if cell in ("frf_formats", "frf_wildchat"):
        env.update(RT_QUANT="fp8")
    teacher = info.get("base")
    request_info = src
    if cell == "frf_formats":
        teacher = json.loads((source_run(storage, "frf_wildchat") / "run_info.json").read_text())["base"]
        request_info = storage / "runs/p2v2_pilot/p32g_formats"
    if request_info != src:
        proxy = json.loads((request_info / "run_info.json").read_text())
    else:
        proxy = info
    env["RT_REGEN_RESAMPLE_TASKS"] = info.get("resample_tasks", "corr,gsm8k,null,dolly,lmath")
    # frf_formats intentionally stopped after round zero.
    return env, teacher, info.get("resample_corr", 0), info.get("resample_stage4", 0), 0.5 if old else 0.95, (
        proxy["requests"] / proxy["specs"]), request_info


def gpu_hours(cell, task, arm, n):
    """Submitted-spec proxies from full_run_budget.md's kept rates and measured pilot yields."""
    if cell == "frf_formats":
        rates, keep = (14.64 / 2.4, 14.64), .71
    elif cell == "frf_wildchat":
        rates, keep = (7.34 / 2.4, 7.34), .895
    elif task == "dolly":
        rates, keep = (1.07, 2.35), .9
    elif task == "lmath":
        rates, keep = (15.1, 24.7), .6
    elif cell.startswith("8b_"):
        rates, keep = (2.5, 2.5 * 1.7), .7
    else:
        rates, keep = (4.51, 7.38), .72
    upper_multiplier = 1 / .6 if arm == "heavy" else 1
    return [round(n / 1000 * keep * rates[0], 5), round(n / 1000 * keep * rates[1] * upper_multiplier, 5)]


def _fresh_spec(it, seed):
    from rtstream import p2_build

    if not (p2_build.V3 and p2_build.V4 and p2_build.V46 and p2_build.ARM == "A"):
        raise ValueError("Fresh specs require RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1, as in fullrun_specs")

    sid = it["id"]
    rng = spec_rng(sid, seed)
    gold = it.get("ref") if it.get("ref") is not None else it["gold"]
    sp = p2_build.make_spec("gsm8k", (None, it["question"], gold), rng, sid.split("/", 1)[1],
                            avoid=[(kind, None, "ontime") for kind in ("typing", "paste")])
    sp.update(src=it["base"], base_pool=it["pool"], gold_source="dataset+vote8", solvable_check="vote8_orig")
    return sp


def specs(export, storage, allocations, stub_dir, output):
    alloc_by_id = {r["id"]: r for r in rows(allocations) if r["level"] in ("heavy", "cant_tell")}
    stub = {r["id"] for r in rows(stub_dir / "train_content_ids.jsonl")}
    arm_d = {r["id"] for r in rows(stub_dir / "constraint_free_early_ids.jsonl")}
    wanted = set(alloc_by_id) | stub | arm_d
    seen = set()
    bins = defaultdict(list)
    for ex, d in source_episodes(export):
        sid = ex["id"]
        if sid not in wanted:
            continue
        seen.add(sid)
        sp = d["spec"]
        cell = ex["provenance"]["cell"]
        if row := alloc_by_id.get(sid):
            bins[row["level"], cell, ex["task"]].append((sp, row))
        if sid in stub:
            bins["stub", cell, ex["task"]].append((sp, None))
        if sid in arm_d:
            bins["arm_d", cell, ex["task"]].append((sp, None))
    if wanted - seen:
        fresh, _ = confirmed_bases(storage, export)
        for it in fresh:
            if it["id"] in wanted - seen:
                row = alloc_by_id[it["id"]]
                bins["cant_tell", row["cell"], row["task"]].append((_fresh_spec(it, row["seed"]), row))
                seen.add(it["id"])
    if wanted - seen:
        raise ValueError(f"Missing source specs: {sorted(wanted - seen)[:10]}")
    output.mkdir(parents=True)
    jobs = []
    for (arm, cell, task), batch in sorted(bins.items()):
        name = f"{arm}/{cell}__{task}"
        path = output / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        batch.sort(key=lambda item: item[0]["id"])
        write_rows(path, (regeneration_spec(sp, arm, row) for sp, row in batch))
        cache = {sp["id"]: dict(tokens=sp["ref_think"], closed=sp["ref_closed"])
                 for sp, _ in batch if arm != "cant_tell" and "ref_think" in sp and "ref_closed" in sp}
        cache_path = output / f"{name}.ref.json"
        if cache:
            write_json(cache_path, cache)
        env, teacher, rounds, stage4, mem, request_rate, request_source = cell_settings(storage, cell, task, arm)
        cmd = " ".join([*(f"{k}={shlex.quote(str(v))}" for k, v in env.items()),
                        "bash scripts/p3v3_regen_cell.sh", shlex.quote(str(path)),
                        shlex.quote(str(output / "gpu" / name)), '"${GPU:?Set GPU to the assigned device}"',
                        shlex.quote(teacher), str(rounds), str(stage4), str(mem), shlex.quote(str(cache_path) if cache else "")])
        n = len(batch)
        jobs.append(dict(arm=arm, cell=cell, task=task, specs=n, spec_file=str(path), command=cmd, env=env,
                         teacher=teacher, streaming_requests=round(request_rate * n), request_source=str(request_source),
                         gpu_hours=gpu_hours(cell, task, arm, n)))
    totals = {}
    for arm in ("heavy", "cant_tell", "stub", "arm_d"):
        group = [j for j in jobs if j["arm"] == arm]
        totals[arm] = dict(files=len(group), specs=sum(j["specs"] for j in group),
                           streaming_requests=sum(j["streaming_requests"] for j in group),
                           gpu_hours=[round(sum(j["gpu_hours"][i] for j in group), 3) for i in range(2)])
    notes = [
        "GPU-h are planning estimates from the pilot measurements, using pilot yields to convert kept rates to "
        "submitted specs and allowing 0.6x yield for heavy. Small-cell launch and warm-up costs are excluded.",
        "Streaming request estimates use the original run's measured requests per submitted spec (32B formats uses "
        "its budget pilot proxy). Prefix-label and uncached reference requests are additional.",
        "Each file regenerates the full source spec. Historical Dolly earlycue and D2 ack5 repaired prefixes cannot be "
        "replayed on changed arrivals or early behavior. The regenerated candidates require the mix gates before use.",
        "Clean-source clarification candidates replace their clean example only when kept. Restore the clean rows for "
        "rejected or surplus candidates. The later mix must choose among alternate generations of overlapping IDs.",
        "The heavy and can't-tell commands depend on B4's asr_noise integration. Noise normalization uses B4 defaults.",
    ]
    heavy = {sid for sid, r in alloc_by_id.items() if r["level"] == "heavy"}
    report = dict(export=str(export), allocations=str(allocations), stub_dir=str(stub_dir), totals=totals,
                  overlaps=dict(heavy_stub=len(stub & heavy), noise_arm_d=len(arm_d & set(alloc_by_id)),
                                stub_arm_d=len(stub & arm_d)),
                  notes=notes, jobs=jobs)
    write_json(output / "manifest.json", report)
    with (output / "gpu_commands.sh").open("x") as f:
        f.write("#!/usr/bin/env bash\nset -euo pipefail\n# Run from the repository root. Run each line on its assigned GPU.\n")
        for job in jobs:
            low, high = job["gpu_hours"]
            f.write(f"# {job['specs']} specs, ~{job['streaming_requests']} streaming requests, {low:.3f}-{high:.3f} GPU-h\n")
            f.write(job["command"] + "\n")
    print(json.dumps(totals), flush=True)


def main():
    storage = Path(rtpaths.root())
    root = storage / "runs/p3v3"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("alloc", "specs"))
    parser.add_argument("--export", type=Path, default=storage / EXPORT)
    parser.add_argument("--noise-dir", type=Path, default=root / "noise")
    parser.add_argument("--stub-dir", type=Path, default=root / "stub")
    parser.add_argument("--spec-dir", type=Path, default=root / "regen/specs")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cant-tell-kept", type=int, default=300)
    args = parser.parse_args()
    if args.cant_tell_kept < 0:
        parser.error("--cant-tell-kept must be nonnegative")
    if args.mode == "alloc":
        if (args.noise_dir / "alloc.jsonl").exists() or (args.noise_dir / "alloc_counts.json").exists():
            parser.error("allocation outputs already exist")
        alloc(args.export, storage, args.noise_dir, args.seed, args.cant_tell_kept)
    else:
        specs(args.export, storage, args.noise_dir / "alloc.jsonl", args.stub_dir, args.spec_dir)


if __name__ == "__main__":
    main()
