"""CPU checks and comparisons for the locked monitor_0 after-reply replay."""
from rtstream import paths as rtpaths

from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
import json
import os
import re
import shlex

from analysis.exp02 import timing_policy
from . import rl_native as rl, rl_native_paired as paired

REQUESTS = range(15, 21)

# N1d160 smoke acceptance, 12 Dec, before monitor_0.
WEIGHTS_SHA256 = "849194c7e5db637be78dd69e874edaa271a063ddf7232448aef2c8ea8cc44074"


@dataclass
class Batch:
    serial: int
    request: dict
    targets: dict
    archived_s: float

    def info(self):
        return dict(archive_request=self.serial, seed=self.request["seed"], content_seed=self.request["content_seed"],
                    ids=[s["id"] for s in self.request["specs"]], target_slots=list(self.targets),
                    archived_s=self.archived_s)


def prepare(root, args, tok, panel, selected, baseline, requests=REQUESTS):
    """Build requests with the production sampler, using only archived responses."""
    if args.seed != 160 or args.eval_batch != 128:
        raise ValueError("Unexpected monitor_0 schedule")
    serials = sorted(set(requests))
    if not serials or not set(serials).issubset(REQUESTS):
        raise ValueError("Expected monitor_0 requests from 15 through 20")
    non_b = [s for s in panel if "B" not in s["streams"]]
    wanted = {paired.spec_key(s) for s in selected}
    base = paired.indexed(baseline)
    worker = root / "worker_0"
    batches = []

    class Replay:
        def draw(self, request):
            saved = json.loads((worker / f"req_{serial}.json").read_bytes())
            # Engine.draw adds retain_request. Check the entire chunk including non-targets.
            if dict(request, retain_request=True) != saved:
                raise ValueError(f"monitor_0 request mismatch at worker_0/req_{serial}")
            response = json.loads((worker / f"res_{serial}.json").read_bytes())
            rows = response["results"]
            targets = {}
            for slot, s in enumerate(request["specs"]):
                key = paired.spec_key(s)
                if key in wanted:
                    row = rows[slot]
                    if not rl.monitor.outcomes(row).items() <= base[key].items():
                        raise ValueError(f"monitor_0 outcome mismatch at {key}")
                    targets[slot] = row
            batches.append(Batch(serial, request, targets, response["t_rollout"] + response["t_score"]))
            return rows

    all_targets, expected = [], []
    sampler = rl.Sampler(args, Replay(), tok, args.init)
    for start in range(0, len(non_b), args.eval_batch):
        chunk = non_b[start:start + args.eval_batch]
        # Parity, three judge and seven greedy requests precede the non-B holdout.
        serial = 11 + start // args.eval_batch
        keys = [paired.spec_key(s) for s in chunk if paired.spec_key(s) in wanted]
        all_targets.extend(keys)
        if serial in serials and keys:
            expected.extend(keys)
            sampler.draw(chunk, "holdout", args.seed + 100000 + start)
    found = [paired.spec_key(row["spec"]) for b in batches for row in b.targets.values()]
    if len(all_targets) != 86 or all_targets != [paired.spec_key(s) for s in selected]:
        raise ValueError("Incomplete or reordered monitor_0 panel")
    if [b.serial for b in batches] != serials or found != expected:
        raise ValueError("Incomplete or reordered monitor_0 replay")
    return batches


def windows(row):
    return [[idx, start, min(stop, start + 400)] for idx, start, stop in
            timing_policy.null_windows(row["spec"], row["arrivals"], row["episode_end"])]


def position(clock, spans):
    if not spans:
        return "undelivered"
    if clock < spans[0][1]:
        return "before"
    if any(start <= clock < stop for _, start, stop in spans):
        return "during"
    return "after"


def compare_episode(archived, reproduced):
    """The IPC timeline interleaves all model and environment tokens, including the prompt."""
    old, new = map(rl.monitor.outcomes, (archived, reproduced))
    if old["id"] != new["id"] or not all(r["task"] == "null" and r["null_eligible"] for r in (old, new)):
        raise ValueError("Mismatched null episodes")
    a, b = windows(archived), windows(reproduced)
    streams = {}
    timelines = []
    for row in (archived, reproduced):
        if len(row["ids"]) != len(row["clock_at"]):
            raise ValueError("Incomplete token clocks")
        timelines.append(list(zip(row["roles"], row["ids"], strict=True)))
    left, right = timelines
    for role in sorted(set(archived["roles"]) | set(reproduced["roles"])):
        streams[role] = [t for r, t in left if r == role] == [t for r, t in right if r == role]
    first = None
    for i, (x, y) in enumerate(zip_longest(left, right)):
        if x != y:
            # At a strict prefix, use the surviving token's clock for the missing side.
            ca = archived["clock_at"][i] if x else None
            cb = reproduced["clock_at"][i] if y else None
            clock = ca if x else cb
            first = dict(index=i, clock=clock, seconds=clock / timing_policy.RATE, position=position(clock, a),
                         archived_token=x, reproduced_token=y, archived_clock=ca, reproduced_clock=cb,
                         reproduced_position=position(cb if y else ca, b))
            break
    return dict(id=old["id"], archived_violation=old["null_violation"], reproduced_violation=new["null_violation"],
                archived_windows=a, reproduced_windows=b, identical=first is None, streams_identical=streams,
                clocks_identical=archived["clock_at"] == reproduced["clock_at"], first_divergence=first)


def compare_batch(batch, rows):
    specs = batch.request["specs"]
    if len(rows) != len(specs) or any(
            row["gid"] != i or paired.spec_key(row["spec"]) != paired.spec_key(specs[i])
            or not row["exact_r"] or row["content_draw"] != "full" for i, row in enumerate(rows)):
        raise ValueError("Unexpected replay response")
    for slot, archived in batch.targets.items():
        yield dict(compare_episode(archived, rows[slot]), archive_request=batch.serial, slot=slot,
                   split_key=f"{batch.request['seed']}/{slot}", content_key=f"{batch.request['content_seed']}/{slot}")


def summarize(items):
    first = [x["first_divergence"] for x in items if not x["identical"]]
    return dict(n=len(items), identical=len(items) - len(first),
                first_divergence_indices=dict(sorted(Counter(d["index"] for d in first).items())),
                first_divergence_positions=dict(Counter(d["position"] for d in first)),
                archived_violations=sum(x["archived_violation"] for x in items),
                reproduced_violations=sum(x["reproduced_violation"] for x in items),
                discordant_pairs=[{k: x[k] for k in ("id", "archived_violation", "reproduced_violation")}
                                  for x in items if x["archived_violation"] != x["reproduced_violation"]])


def project(batches, completed, elapsed, sampling_s):
    # Scale the remaining matched requests by observed throughput. The chunks
    # differ greatly in duration, including a seven-episode tail.
    reference = sum(b.archived_s for b in batches[:completed])
    remaining = sum(b.archived_s for b in batches[completed:])
    total = elapsed + remaining * sampling_s / reference
    return dict(completed_chunks=completed, elapsed_s=elapsed, sampling_s=sampling_s,
                archived_completed_s=reference, archived_remaining_s=remaining,
                projected_s=total, projected_gpu_h=total / 3600)


def engine_settings(directory):
    """Select the first rollout worker by PID. The main log also contains later engines."""
    pid = (directory / "worker_0/READY").read_text().strip()
    log = "\n".join(line for line in (directory / "worker.log").read_text().splitlines() if f"pid={pid})" in line)

    def field(pattern, convert=str):
        match = re.search(pattern, log)
        return convert(match[1]) if match else None

    def flag(name):
        return field(rf"{name}=(True|False)", lambda value: value == "True")

    return dict(vllm_version=field(r"LLM engine \(v([^)]+)\)"), dtype=field(r"dtype=([^,]+),"),
                weights=field(r"config: model='([^']+)'"), max_model_len=field(r"max_seq_len=(\d+)", int),
                enforce_eager=flag("enforce_eager"), engine_seed=field(r", seed=(\d+)", int),
                prefix_caching=flag("enable_prefix_caching"),
                compile_mode=field(r"CompilationMode\.(\w+)"), cudagraph_mode=field(r"CUDAGraphMode\.(\w+)"),
                compilation_config=field(r"compilation_config=(.*?), kernel_config="),
                sampler_backend=field(r"Using (\S+) for top-p"), attention_backend=field(r"Using (\S+) attention backend"),
                non_default_args=field(r"non-default args: (.*)"))


def differences(a, b):
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def environment(snapshot, storage):
    # The pinned launcher has only literal exports plus PWD and RTSTREAM_ROOT.
    expected = {}
    for line in (snapshot / "scripts/rl_n1d160.sh").read_text().splitlines():
        if line.strip().startswith("export "):
            for entry in shlex.split(line)[1:]:
                key, value = entry.split("=", 1)
                expected[key] = (str(storage) if key == "RTSTREAM_ROOT" else
                                 value.replace("$PWD", str(snapshot)).replace("$RTSTREAM_ROOT", str(storage)))
        elif line.strip().startswith("unset "):
            expected.update(dict.fromkeys(line.split()[1:]))
    actual = {k: os.environ.get(k) for k in expected}
    return dict(archived_launcher=expected, reproduced=actual, differences=differences(expected, actual))


def setup(storage, root, args, batches):
    receipt = args.init.parent / "read/smoke_acceptance.json"
    expected = json.loads(receipt.read_bytes())["model_sha256"]
    sha = paired.data.digest(args.init / "model.safetensors")
    if sha != expected or sha != WEIGHTS_SHA256:
        raise ValueError("N1d160 weights disagree with the pre-run receipt")
    req = batches[0].request
    return dict(archived=engine_settings(root), worker_python=args.worker_python,
                weights=dict(path=args.init, sha256=sha, pre_run_sha256=expected, receipt=receipt,
                             monitor_0_runtime_sha256=None),
                sampler=dict(rule="tsample", exact_r=True, content_draw="full", split_from="raw",
                             top_k_filter=False, top_p_filter=False, ignore_eos=True, horizon_s=args.horizon_s,
                             **{k: req[k] for k in ("T_c", "T_r", "n", "tag", "reward", "observe_c3", "max_model_tokens")}),
                environment=environment(rtpaths.snapshot_path(storage), storage),
                worker_overrides=dict(RT_MODEL=str(args.init), RT_CONTENT_T=str(req["T_c"]),
                                      **{k: os.environ[k] for k in ("VLLM_USE_V2_MODEL_RUNNER",
                                                                    "VLLM_ENABLE_V1_MULTIPROCESSING", "RT_STEP_TOPK")}),
                requests_equal=True, batches=[b.info() for b in batches])
