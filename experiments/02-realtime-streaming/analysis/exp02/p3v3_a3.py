"""Reconcile P3v3 speech assignments and prepare the regeneration plan on CPU."""

from rtstream import paths as rtpaths

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random

from analysis.exp02 import noise_reuse
from analysis.exp02.mix_export import rows, write_json, write_rows
from analysis.exp02.p3v3_regen_specs import LEVEL_SHARE, MATH, _allocation_row, _apportion, noisy_spec
from analysis.exp02.stub_counts import source_episodes


SEED = 20261201
REAL = "real_asr"
SIM = "simulated"
BANDS = ("light", "medium", "heavy")


def index(items):
    result = {}
    for row in items:
        sid = row["id"]
        if sid in result:
            raise ValueError(f"Duplicate episode ID: {sid}")
        result[sid] = row
    return result


def rescore_path(root):
    fix5 = root / "b6fix5/rescore_train"
    if fix5.is_dir():
        return "B6-fix5", fix5
    paths = sorted((root / "asr").glob("a2r_*/rescore_b6fix4"))
    if not paths:
        raise FileNotFoundError("No B6-fix5 or B6-fix4 rescore found")
    return "B6-fix4", paths[-1]


def key_classes(row):
    return {span["key_class"] for span in row["asr_noise"]["key_spans"]}


def real_partition(row):
    noise = row.get("asr_noise")
    if noise is None:
        return "unscored"
    if noise["key_changed"]:
        return "key_changed"
    if not noise["key_garbled"]:
        return "answer"
    if row["task"] not in MATH:
        return "garbled_instruction"
    if key_classes(row) & {"value", "unit_word"}:
        return "cant_tell"
    return "constraint_only"


def ordered_ids(ids, seed):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return ids


def fill_cant_tell(real, simulated, kept_target, sim_keep_rate):
    """Prioritize all scoped real examples up to the kept quota, then hedge simulated yield."""
    real = list(real)[:kept_target]
    need = kept_target - len(real)
    count = math.ceil(need / sim_keep_rate)
    simulated = list(simulated)[:count]
    return real, simulated, min(need, len(simulated) * sim_keep_rate)


def usable_sim_clarifications(storage, specs, candidates):
    from rtstream.asr_noise import GarbleSpanUnavailable
    from rtstream.format import Ids
    from rtstream.p2_build import episode
    from rtstream.stable_tok import StableTokenizer
    from rtstream.stub_check import load_tokenizer

    tok = load_tokenizer(storage)
    ids, stable = Ids.of(tok), StableTokenizer(tok)
    usable, rejected = [], []
    for sid in candidates:
        _, _, spec = specs["cant_tell", sid]
        try:
            episode(spec, tok, ids, stable)
        except GarbleSpanUnavailable:
            rejected.append(sid)
        else:
            usable.append(sid)
    return usable, rejected


def targets(n, cant_tell_kept):
    total = n - cant_tell_kept
    protected = _apportion(total, {label: 100 * weight / sum(LEVEL_SHARE.values())
                                   for label, weight in LEVEL_SHARE.items()})
    return dict(protected, cant_tell=cant_tell_kept)


def assignment(row, source, level, treatment, reason, **detail):
    return dict({k: row[k] for k in ("id", "task", "cell")}, source=source, level=level,
                treatment=treatment, reason=reason, original_level=row["level"], **detail)


def route_real(level, hits, medium_fallback):
    if level == "heavy":
        return "regenerate", "heavy"
    if hits:
        return "regenerate", "content_restatement"
    if level == "medium" and medium_fallback:
        return "regenerate", "medium_read_fallback"
    return "reuse", "content_guard_pass"


def restated_content(noise, heard, thinking, reply, remarks=()):
    heard_words = set(noise_reuse.content_words(heard))
    for remark in remarks:
        heard_words.update(noise_reuse.content_words(remark))
    changed = {w for span in noise["non_key_spans"] if span["key_class"] == "content_noise"
               for w in noise_reuse.content_words(span["before"])}
    teacher_words = set(noise_reuse.content_words(thinking)) | set(noise_reuse.content_words(reply))
    return sorted(changed & teacher_words - heard_words)


def fixed_noise(row, cant_tell=False):
    noise = dict(row["asr_noise"], source=REAL, heard_text=row["hypothesis"]["text"])
    if cant_tell:
        span = next(s for s in noise["key_spans"] if s["key_class"] in {"value", "unit_word"})
        noise.update(policy="garble1", garbled_span=dict(start=span["start"], end=span["stop"],
                     original=row["text"][span["start"]:span["stop"]], garbled=span["after"]))
    return noise


def guard_real(export, storage, asr, ids):
    from rtstream.p2_filter import stream_text
    from rtstream.stub_check import load_tokenizer

    tok = load_tokenizer(storage)
    # Match the B4 cleaner's segment-aware decoding for the frozen target text.
    os.environ["RT_CLEAN5"] = "1"
    result = {}
    for ex, episode in source_episodes(export, set(ids)):
        sid = ex["id"]
        row = asr[sid]
        spec = episode["spec"]
        if row["text"] != spec["text"] or row["task"] != spec["task"]:
            raise ValueError(f"{sid}: A2 input differs from the frozen source")
        heard = row["hypothesis"]["text"]
        thinking, reply = (stream_text(episode, tok, k) for k in ("think", "reply"))
        remarks = [spec["events"][i]["text"] for i, *_ in episode["fired"]]
        result[sid] = dict(id=sid, task=ex["task"], cell=ex["provenance"]["cell"], source_text=row["text"],
                           heard_text=heard, thinking=thinking, reply=reply, heard_remarks=remarks,
                           hits=restated_content(row["asr_noise"], heard, thinking, reply, remarks))
    return result


def simulation_levels(pool, alloc, demand, light_passed, seed):
    """Keep original levels where quotas permit, then fill deficits from the remaining speech."""
    priority = ordered_ids(pool, seed)
    result = {}
    for level in (*BANDS, "clean"):
        eligible = [sid for sid in priority if alloc[sid]["level"] == level
                    and (level != "light" or sid in light_passed)]
        result.update((sid, level) for sid in eligible[:demand[level]])
    for level in (*BANDS, "clean"):
        missing = demand[level] - sum(value == level for value in result.values())
        eligible = [sid for sid in priority if sid not in result and (level != "light" or sid in light_passed)]
        if len(eligible) < missing:
            raise ValueError(f"Insufficient eligible simulated {level}: {len(eligible)} for {missing} slots")
        result.update((sid, level) for sid in eligible[:missing])
    if result.keys() != pool:
        raise ValueError("Speech allocation did not reconcile to one assignment per eligible episode")
    return result


def reconcile(alloc, asr, parts, cant_real, cant_sim, expected_sim_kept, light_passed, light_failures, seed):
    plan = {}
    for sid, reason in parts.items():
        if reason in {"key_changed", "garbled_instruction", "constraint_only"}:
            level = asr[sid]["level"] if reason == "key_changed" else "cant_tell"
            plan[sid] = assignment(alloc[sid], REAL, level, "excluded", reason)
        elif reason == "cant_tell" and sid not in cant_real:
            plan[sid] = assignment(alloc[sid], REAL, "cant_tell", "excluded", "clarification_quota")
    for sid in cant_real:
        plan[sid] = assignment(alloc[sid], REAL, "cant_tell", "regenerate", "garbled_value_or_unit")
    for sid in cant_sim:
        plan[sid] = assignment(alloc[sid], SIM, "cant_tell", "regenerate", "clarification_fill")
    for sid, reason in light_failures.items():
        plan[sid] = assignment(alloc[sid], SIM, "light", "excluded", reason)

    kept = round(len(cant_real) + expected_sim_kept)
    n = len(alloc) - sum(r["treatment"] == "excluded" for r in plan.values()) - len(cant_sim) + round(expected_sim_kept)
    goal = targets(n, kept)
    for level in BANDS:
        quota = goal[level] // 2 if level == "medium" else goal[level]
        real_ids = ordered_ids((sid for sid, part in parts.items()
                                if part == "answer" and asr[sid]["level"] == level), seed)
        for sid in real_ids[:quota]:
            plan[sid] = assignment(alloc[sid], REAL, level, "regenerate" if level == "heavy" else "reuse",
                                   "heavy" if level == "heavy" else "pending_content_guard")

    demand = {level: goal[level] - sum(r["level"] == level and r["treatment"] != "excluded"
                                      for r in plan.values()) for level in LEVEL_SHARE}
    sim = simulation_levels(alloc.keys() - plan.keys(), alloc, demand, light_passed, seed)
    reasons = dict(clean="clean", light="simulated_content_guard_pass", medium="medium_simulated", heavy="heavy")
    for sid, level in sim.items():
        source, treatment = (None, "clean") if level == "clean" else (SIM, "reuse" if level == "light" else "regenerate")
        plan[sid] = assignment(alloc[sid], source, level, treatment, reasons[level])
    return plan, goal


def replay(export, assignments, out, *, workers, guard):
    if not assignments:
        return {}, {}, {}
    out.mkdir()
    report = noise_reuse.run(export, assignments, out, workers=workers, guard_content=guard)
    failed = {r["id"]: r["reason"] for r in rows(out / "ids_failed.jsonl")}
    passed = assignments.keys() - failed.keys()
    return passed, failed, report["all"]


def summarize(alloc, asr, parts, plan, goal, real, sim, sim_keep, sim_rate, guard_report):
    counts = Counter((r["level"], r["source"] or "none", r["treatment"]) for r in plan.values())
    baseline = Counter(alloc[sid]["level"] for sid in parts if parts[sid] != "unscored")
    overlap = asr.keys() & alloc.keys()
    n = sum(goal.values())
    return dict(
        counts=[dict(level=l, source=s, treatment=t, count=count) for (l, s, t), count in sorted(counts.items())],
        reasons=dict(Counter(r["reason"] for r in plan.values())), projected_kept_counts=goal,
        projected_speech_percent={level: round(100 * count / n, 3) for level, count in goal.items()},
        design_speech_percent=dict(LEVEL_SHARE, cant_tell=2), speech_episodes=len(plan),
        overlap=dict(a2_rows=len(asr), a2_overlapping=len(overlap), a2_nonoverlapping=len(asr) - len(overlap),
                     allocation_without_a2=len(alloc) - len(overlap), scored_overlap=sum(baseline.values()),
                     allocation_without_scored_a2=len(alloc) - sum(baseline.values()),
                     scored_by_original_level=dict(baseline)),
        rescore_partitions=dict(Counter(parts.values())), guard=guard_report,
        cant_tell=dict(real_submitted=len(real), real_planned_kept=len(real), simulated_submitted=len(sim),
                       simulated_projected_kept=sim_keep, simulated_keep_rate=sim_rate,
                       projected_kept=len(real) + sim_keep, real_constraint_only_excluded=sum(
                           reason == "constraint_only" for reason in parts.values())))


def garbled_report(out, asr, parts, alloc, seed):
    garbled = {sid for sid, reason in parts.items() if reason == "garbled_instruction"}
    by_class = Counter(k for sid in garbled for k in key_classes(asr[sid]))
    by_span = Counter(span["key_class"] for sid in garbled for span in asr[sid]["asr_noise"]["key_spans"])
    by_task = Counter(asr[sid]["task"] for sid in garbled)
    by_cell = Counter(alloc[sid]["cell"] for sid in garbled)
    summary = dict(count=len(garbled), rows_by_class=dict(by_class), spans_by_class=dict(by_span),
                   by_task=dict(by_task), by_cell=dict(by_cell), examples=min(20, len(garbled)),
                   next_phase="garbled instruction handling")
    examples = (dict(kind="example", id=sid, task=asr[sid]["task"], cell=alloc[sid]["cell"],
                     source_text=asr[sid]["text"], heard_text=asr[sid]["hypothesis"]["text"],
                     classes=sorted(key_classes(asr[sid])), key_spans=asr[sid]["asr_noise"]["key_spans"])
                for sid in ordered_ids(garbled, seed)[:20])
    write_rows(out / "garbled_instructions.jsonl", [dict(kind="summary", **summary), *examples])
    return summary


def run(storage, out, seed, workers, fallback):
    from analysis.exp02.p3v3_a3_jobs import build_jobs, read_b5

    root = storage / "runs/p3v3"
    version, rescore = rescore_path(root)
    with (root / "noise/alloc_counts.json").open() as f:
        baseline = json.load(f)
    export = Path(baseline["export"])
    alloc = index(r for r in rows(root / "noise/alloc.jsonl") if r["kind"] == "speech")
    all_asr = index(rows(rescore / "transcripts.jsonl"))
    asr = {sid: row for sid, row in all_asr.items() if sid in alloc}
    parts = {sid: real_partition(row) for sid, row in asr.items()}
    for sid, row in asr.items():
        if row["task"] != alloc[sid]["task"]:
            raise ValueError(f"{sid}: A2 task differs from the allocation")

    ct = baseline["clarifications"]
    rate = ct["kept_target"] / ct["requested"]
    b5 = read_b5(root / "regen/specs_b1_accepted")
    candidates = ordered_ids((sid for sid, row in alloc.items() if row["level"] == "cant_tell"
                              and parts.get(sid, "unscored") == "unscored"), seed)
    usable, unrenderable = usable_sim_clarifications(storage, b5[1], candidates)
    ct_real, ct_sim, sim_kept = fill_cant_tell(
        ordered_ids((sid for sid, part in parts.items() if part == "cant_tell"), seed),
        usable, ct["kept_target"], rate)

    sim_pool = {sid: row for sid, row in alloc.items() if parts.get(sid, "unscored") == "unscored"
                and sid not in ct_sim}
    light = {sid: noisy_spec(row) for sid, row in sim_pool.items() if row["level"] == "light"}
    print(f"{version}: {len(asr)} matched A2 rows. Replaying {len(light)} simulated light candidates.", flush=True)
    light_passed, light_failed, sim_stats = replay(export, light, out / "simulated_light_reuse", workers=workers, guard=True)
    plan, goal = reconcile(alloc, asr, parts, ct_real, ct_sim, sim_kept, light_passed, light_failed, seed)

    reuse = {sid for sid, row in plan.items() if row["source"] == REAL and row["treatment"] == "reuse"}
    guard = guard_real(export, storage, asr, reuse)
    flagged = Counter()
    seen = Counter()
    assignments = {}
    for sid in sorted(reuse):
        row = plan[sid]
        hits = guard[sid]["hits"]
        level = row["level"]
        seen[level] += 1
        flagged[level] += bool(hits)
        row["treatment"], row["reason"] = route_real(level, hits, fallback)
        row["restated_content_words"] = hits
        # Fallback still computes the normal reuse cohort for the judge packet.
        if not hits:
            assignments[sid] = fixed_noise(asr[sid])
    print(f"Guard flagged {dict(flagged)}. Replaying {len(assignments)} fixed transcripts.", flush=True)
    real_passed, real_failed, _ = replay(export, assignments, out / "real_asr_reuse", workers=workers, guard=False)
    for sid, why in real_failed.items():
        row = plan[sid]
        if row["treatment"] == "reuse":
            row.update(treatment="regenerate", reason="real_asr_replay_rejected", replay_reason=why)
    real_stats = {level: dict(attempted=seen[level], flagged=flagged[level],
                              flagged_share=flagged[level] / seen[level] if seen[level] else None,
                              replay_rejected=sum(plan[sid]["level"] == level for sid in real_failed),
                              reused=sum(plan[sid]["level"] == level and plan[sid]["treatment"] == "reuse"
                                         for sid in real_passed)) for level in ("light", "medium")}

    sample = out / "medium_read_sample"
    sample.mkdir()
    medium = ordered_ids((sid for sid in real_passed if plan[sid]["level"] == "medium"), seed)
    write_rows(sample / "rows.jsonl", (guard[sid] for sid in medium[:30]))
    write_json(sample / "readme.json", dict(seed=seed, count=min(30, len(medium)), eligible=len(medium),
                judges=2, fallback_if_restatements_exceed=2, fallback_flag="--regenerate-real-medium",
                baseline_reuse_sample=True))
    garbled = garbled_report(out, asr, parts, alloc, seed)

    # Export only the selected replay rows. Candidate diagnostics remain in the replay subdirectories.
    write_rows(out / "reused_streaming.jsonl", (
        row for name in ("simulated_light_reuse", "real_asr_reuse") if (out / name).is_dir()
        for row in rows(out / name / "streaming.jsonl") if plan[row["id"]]["treatment"] == "reuse"))
    write_rows(out / "assignments.jsonl", (plan[sid] for sid in sorted(plan)))
    jobs = build_jobs(storage, out, export, b5, alloc, asr, plan, seed)
    summary = summarize(alloc, all_asr, parts, plan, goal, ct_real, ct_sim, sim_kept, rate,
                        dict(real_asr=real_stats, simulated_light=sim_stats.get("content_guard", {})))
    summary["cant_tell"].update(simulated_eligible=len(usable), simulated_unrenderable_ids=unrenderable)
    summary.update(rescore=version, rescore_path=str(rescore), seed=seed, medium_fallback=fallback,
                   garbled_instructions=garbled, jobs=jobs, frozen_export=str(export), medium=dict(
                       planned_real_half=goal["medium"] // 2, available_real=seen["medium"],
                       real_shortfall=goal["medium"] // 2 - seen["medium"],
                       simulated_regenerate=goal["medium"] - seen["medium"]),
                   projection_notes=[
                       "The clarification projection assumes all scoped real candidates pass and applies the B5 "
                       "planning keep rate (50%) only to simulated clarification candidates.",
                       "The speech denominator removes excluded rows and projected unkept clarification candidates. "
                       "Other regeneration rows are counted before teacher filtering.",
                       "A2 rows without a score use the frozen episode's simulated or clean allocation.",
                   ])
    write_json(out / "assembly_report.json", summary)
    print(f"Projected speech % {summary['projected_speech_percent']}. GPU-h {jobs['gpu_hours']}.", flush=True)


def main():
    storage = Path(rtpaths.root())
    root = storage / "runs/p3v3/a3"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="A3 root or a fresh subdirectory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--regenerate-real-medium", action="store_true")
    args = parser.parse_args()
    default_out = root / "medium_fallback" if args.regenerate_real_medium else root
    out = (args.out or default_out).resolve()
    if not out.is_relative_to(root.resolve()) or args.workers < 1:
        parser.error("--out must be inside the A3 run directory and --workers must be positive")
    out.mkdir(parents=True, exist_ok=True)
    run(storage, out, args.seed, args.workers, args.regenerate_real_medium)


if __name__ == "__main__":
    main()
