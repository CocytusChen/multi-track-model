"""Pack A3 specs into one teacher load per model, environment and arm."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import shlex

from analysis.exp02.mix_export import rows, write_json, write_rows
from analysis.exp02.p3v3_a3 import REAL, fixed_noise
from analysis.exp02.p3v3_regen_specs import _allocation_row, cell_settings, gpu_hours, regeneration_spec
from analysis.exp02.stub_counts import source_episodes


def read_b5(directory):
    with (directory / "manifest.json").open() as f:
        manifest = json.load(f)
    specs = {}
    settings = {}
    refs = {}
    for job in manifest["jobs"]:
        arm, cell, task = (job[key] for key in ("arm", "cell", "task"))
        path = Path(job["spec_file"])
        command = shlex.split(job["command"])
        rounds, stage4, memory = command[-4:-1]
        settings[arm, cell, task] = (job["env"], job["teacher"], int(rounds), int(stage4), float(memory))
        if command[-1] and arm in {"arm_d", "stub"}:
            with Path(command[-1]).open() as f:
                refs.update({(arm, sid): v for sid, v in json.load(f).items()})
        batch = list(rows(path))
        if len(batch) != job["specs"]:
            raise ValueError(f"{path}: B5 spec count differs from the manifest")
        for spec in batch:
            key = arm, spec["id"]
            if key in specs:
                raise ValueError(f"Duplicate B5 spec {key}")
            specs[key] = (cell, task, spec)
    return manifest, specs, settings, refs


def grouped(cells, get_settings):
    launch_groups = defaultdict(list)
    for (arm, cell, task), batch in sorted(cells.items()):
        env, teacher, rounds, stage4, memory = get_settings(arm, cell, task)
        key = (arm, teacher, tuple(sorted(env.items())))
        launch_groups[key].append(dict(cell=cell, task=task, batch=batch, resample=[rounds, stage4],
                                       memory=memory, gpu_hours=gpu_hours(cell, task, arm, len(batch))))
    return launch_groups


def sum_hours(ranges):
    ranges = list(ranges)
    return [round(sum(value[i] for value in ranges), 5) for i in range(2)]


def schedule(launches, shared_gpu, exclusive_gpu):
    """Pin 32B and balance the remaining launches by estimated upper duration."""
    total = dict.fromkeys((shared_gpu, exclusive_gpu), 0.0)
    for launch in sorted(launches, key=lambda x: (not x["gpu3_only"], -x["gpu_hours"][1], x["id"])):
        gpu = exclusive_gpu if launch["gpu3_only"] else min(total, key=total.get)
        launch["gpu"] = gpu
        launch["gpu_mem"] = launch["standalone_gpu_mem"] if gpu == exclusive_gpu else 0.5
        total[gpu] += launch["gpu_hours"][1]


def write_script(path, launches, total, gpus):
    runner = Path(__file__).resolve().parents[2] / "scripts/p3v3_regen_cell.sh"
    with path.open("x") as f:
        f.write("#!/usr/bin/env bash\nset -euo pipefail\n"
                f"# Total {total[0]:.3f}-{total[1]:.3f} GPU-h including one load per launch.\n"
                f"# The queue on GPU {gpus[0]} reserves memory for the screening job.\n")
        for gpu in gpus:
            queue = sorted((job for job in launches if job["gpu"] == gpu), key=lambda x: -x["gpu_hours"][1])
            low, high = sum_hours(job["gpu_hours"] for job in queue)
            f.write(f"\nrun_gpu_{gpu}() {{  # {low:.3f}-{high:.3f} GPU-h\n")
            f.write("    :\n")
            for job in queue:
                args = ["env", *(f"{k}={v}" for k, v in job["env"].items()), "bash", str(runner),
                        job["spec_file"], job["output"], str(gpu), job["teacher"],
                        *map(str, job["resample"]), str(job["gpu_mem"]), job["ref_cache"], job["resample_limits"]]
                tag = " exclusive device" if job["gpu3_only"] else ""
                low, high = job["gpu_hours"]
                f.write(f"    {shlex.join(args)}  # {job['id']} {low:.3f}-{high:.3f} GPU-h{tag}\n")
            f.write("}\n")
        jobs = "".join(f"run_gpu_{gpu} &\npids+=(\"$!\")\n" for gpu in gpus)
        f.write(f'\npids=()\n{jobs}status=0\n'
                'for pid in "${pids[@]}"; do wait "$pid" || status=1; done\nexit "$status"\n')


def emit_jobs(out, cells, get_settings, refs, warmup):
    gpus = (int(os.environ.get("RTSTREAM_SHARED_GPU", "2")),
            int(os.environ.get("RTSTREAM_EXCLUSIVE_GPU", "3")))
    if min(gpus) < 0 or len(set(gpus)) != 2:
        raise ValueError("Set distinct nonnegative RTSTREAM_SHARED_GPU and RTSTREAM_EXCLUSIVE_GPU indices")
    batches = out / "regen_batches"
    batches.mkdir()
    launches = []
    by_cell = []
    assigned = set()
    for i, ((arm, teacher, env), group) in enumerate(sorted(grouped(cells, get_settings).items()), 1):
        name = f"{i:02d}_{arm}"
        spec_path = batches / f"{name}.jsonl"
        batch = []
        cache = {}
        limits = {}
        for cell in group:
            specs = sorted(cell["batch"], key=lambda x: x["id"])
            cell["specs"] = len(specs)
            cell["spec_ids"] = [s["id"] for s in specs]
            for spec in specs:
                key = arm, spec["id"]
                if key in assigned:
                    raise ValueError(f"Regeneration spec assigned more than once: {key}")
                assigned.add(key)
                batch.append(spec)
                limits[spec["id"]] = cell["resample"]
                if key in refs:
                    cache[spec["id"]] = refs[key]
        write_rows(spec_path, batch)
        ref_path = batches / f"{name}.ref.json"
        if cache:
            write_json(ref_path, cache)
        limits_path = batches / f"{name}.limits.json"
        varying = len({tuple(pair) for pair in limits.values()}) > 1
        if varying:
            write_json(limits_path, limits)
        generation = sum_hours(c["gpu_hours"] for c in group)
        for cell in group:
            load = [value * cell["specs"] / len(batch) for value in warmup]
            by_cell.append(dict(launch=name, arm=arm, cell=cell["cell"], task=cell["task"], specs=cell["specs"],
                                generation_gpu_hours=cell["gpu_hours"], gpu_hours_with_load=sum_hours(
                                    [cell["gpu_hours"], load])))
        models = Path(teacher).parts
        shareable = any(part == "models--Qwen--Qwen3-8B" for part in models)
        launches.append(dict(id=name, arm=arm, teacher=teacher, env=dict(env), spec_file=str(spec_path),
                             output=str(out / "gpu" / name), specs=len(batch), gpu3_only=not shareable,
                             standalone_gpu_mem=max(c["memory"] for c in group),
                             resample=[max(pair[j] for pair in limits.values()) for j in range(2)],
                             ref_cache=str(ref_path) if cache else "", resample_limits=str(limits_path) if varying else "",
                             generation_gpu_hours=generation, load_gpu_hours=warmup, gpu_hours=sum_hours([generation, warmup]),
                             cells=[{k: v for k, v in cell.items() if k != "batch"} for cell in group]))
    schedule(launches, *gpus)
    total = sum_hours(launch["gpu_hours"] for launch in launches)
    write_script(out / "gpu_jobs.sh", launches, total, gpus)
    spec_counts = Counter()
    for arm, _ in assigned:
        spec_counts[arm] += 1
    summary = dict(launches=len(launches), specs=len(assigned), specs_by_arm=dict(spec_counts), gpu_hours=total,
                   generation_gpu_hours=sum_hours(job["generation_gpu_hours"] for job in launches),
                   load_gpu_hours=sum_hours(warmup for _ in launches), by_cell=by_cell,
                   cell_load_allocation="Each launch's warm-up is prorated across its cells by spec count.",
                   queues={str(gpu): dict(launches=sum(l["gpu"] == gpu for l in launches),
                                          gpu_hours=sum_hours(l["gpu_hours"] for l in launches if l["gpu"] == gpu))
                           for gpu in gpus})
    write_json(out / "job_manifest.json", dict(summary=summary, launches=launches))
    return summary


def build_jobs(storage, out, export, b5, alloc, asr, plan, seed):
    manifest, old_specs, old_settings, refs = b5
    cells = defaultdict(list)
    for (arm, _), (cell, task, spec) in old_specs.items():
        if arm in {"stub", "arm_d"}:
            cells[arm, cell, task].append(spec)

    new = {}
    for sid, row in plan.items():
        if row["treatment"] != "regenerate":
            continue
        arm = row["level"]
        cell, task = row["cell"], row["task"]
        key = (arm, sid)
        if row["source"] != REAL and key in old_specs:
            old_cell, old_task, spec = old_specs[key]
            if (old_cell, old_task) != (cell, task):
                raise ValueError(f"{sid}: B5 and A3 provenance differ")
            cells[arm, cell, task].append(spec)
        else:
            new[sid] = row
    if new:
        for ex, episode in source_episodes(export, new.keys()):
            sid = ex["id"]
            row = new[sid]
            sp = episode["spec"]
            level = row["level"]
            if row["source"] == REAL:
                if sp["text"] != asr[sid]["text"]:
                    raise ValueError(f"{sid}: A2 text differs from source spec")
                spec = dict(regeneration_spec(sp, level), asr_noise=fixed_noise(asr[sid], level == "cant_tell"))
            else:
                allocation = _allocation_row(alloc[sid], level, seed)
                spec = regeneration_spec(sp, level, allocation)
            cells[level, row["cell"], row["task"]].append(spec)

    @lru_cache(maxsize=None)
    def get_settings(arm, cell, task):
        if (arm, cell, task) in old_settings:
            return old_settings[arm, cell, task]
        return cell_settings(storage, cell, task, arm)[:5]

    # B5's per-spec estimates omit warm-up. Divide the 4–10 GPU-h estimate by the original launch count.
    warmup = [round(total / len(manifest["jobs"]), 5) for total in (4, 10)]
    return emit_jobs(out, cells, get_settings, refs, warmup)
