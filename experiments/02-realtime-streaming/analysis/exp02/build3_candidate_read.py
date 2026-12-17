"""Build 3 candidate read: the Python parts of scripts/build3_candidate_read.sh (one candidate checkpoint).

gate-panel MODEL OUT [--stub]
    `collision_read gate --baseline n1d160` with MODEL in place of N1d160 and OUT in place of gate_n1d160: the same
    configure(), v2-prefix and gate_half specs checks, specs.jsonl and read.json, then threshold_eval per seed exactly
    as collision_read.decode (seeds 0-3, tsample, tau 1.0, gpu_mem 0.5, rule_misses check, decode_projection.json
    after seed 0 with its 2 h stop). Resumable per seed: a seed is complete when summary_<s>.json, its dump and
    summary_<s>.json.DONE ("<model> exact_r_full") exist; an incomplete seed's files are moved to
    <name>.partial_<n> (never deleted) and decoded again.
retention MODEL OUT [--stub]
    `collision_read retention` with MODEL in place of topup/final: configure(), RL_SPLIT_FROM=raw,
    OUT/retention.json = collision_read.retention(MODEL, OUT).

CPU stand-ins, only for `build3_candidate_read.sh --stub` (never a read): stub-decode (threshold_eval's arguments),
stub-score (timing_eval's arguments), stub-gate (timing_rl_gate.py's arguments), stub-holdout CKPT OUT.
B3_READ_STUB_CRASH=<substring>: a stand-in whose output path contains it writes a partial output and exits 3.
B3_READ_STUB_LOG=<file>: each stub-decode appends its --out path.
"""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SEEDS = [0, 1, 2, 3]
STAMP = "exact_r_full"
STUB_EXIT = 3


def aside(path):
    """Move an incomplete output to <path>.partial_<n> (first free n)."""
    path = Path(path)
    n = 1
    while Path(f"{path}.partial_{n}").exists() or Path(f"{path}.partial_{n}").is_symlink():
        n += 1
    target = Path(f"{path}.partial_{n}")
    path.rename(target)
    print(f"moved aside {path} -> {target}", flush=True)
    return target


def complete(done, stamp, *files):
    paths = [Path(done), *map(Path, files)]
    return (all(p.is_file() and p.stat().st_size for p in paths)
            and Path(done).read_text().rstrip("\n") == stamp)


def decoder(stub):
    if stub:
        return [sys.executable, "-m", "analysis.exp02.build3_candidate_read", "stub-decode"], dict(
            os.environ, CUDA_VISIBLE_DEVICES="")
    return [sys.executable, "-m", "rtstream.eval.threshold_eval"], None


def gate_panel(model, out, stub=False):
    from analysis.exp02 import collision_fix as fix
    from analysis.exp02.collision_fix import ROOT, STORAGE, TIMING, read, write
    from analysis.exp02.collision_metrics import lines
    from analysis.exp02.collision_phase2 import V2_SHA, configure, verified
    from analysis.exp02.collision_read import gate_tokenizer
    from analysis.exp02.dolly_panel_read import sha
    from rtstream import decode_mode
    model, out = Path(model), Path(out)
    # collision_read.main, action gate with --baseline n1d160.
    ref = configure(STORAGE)
    tok = gate_tokenizer()
    data = fix.load_specs(True)
    base = verified(TIMING/"collision/phase2/v2", tok, V2_SHA)
    if data[:len(base)] != base or ref["decode"] != STAMP:
        raise ValueError("Changed v2 prefix or decoder")
    expected_sha = read(ROOT/"gate_half/read.json")["specs_sha256"]
    # collision_read.decode(model, out, data, [0, 1, 2, 3], expected_sha), resumable per seed.
    decode_mode.check_read(out, create=True)
    file = out/"specs.jsonl"
    if (file.exists() or file.is_symlink()) and (file.is_symlink() or sha(file) != expected_sha):
        aside(file)
    if not file.exists():
        lines(file, data)
    if sha(file) != expected_sha:
        raise ValueError("Gate specs SHA differs from gate_half")
    receipt = json.loads(json.dumps(dict(
        model=str(model), model_sha256=sha(model/"model.safetensors"), seeds=SEEDS, specs_sha256=sha(file),
        forms=fix.specs.heldout(), decode=STAMP)))
    info = out/"read.json"
    if info.exists() or info.is_symlink():
        try:
            found = read(info)
        except ValueError:
            found = None  # an interrupted write
        if found is not None and found != receipt:
            raise ValueError(f"{info} belongs to another read; use a fresh OUT")
        if found is None:
            aside(info)
    if not info.exists():
        write(info, receipt)
    stamp = f"{model} {STAMP}"
    start = time.monotonic()
    for seed in SEEDS:
        summary = out/f"summary_{seed}.json"
        dump = out/"dump"/f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
        done = Path(f"{summary}.DONE")
        if complete(done, stamp, summary, dump):
            print(f"skip gate_panel seed {seed} (complete)", flush=True)
            continue
        for path in (summary, dump, done) + ((out/"decode_projection.json",) if seed == SEEDS[0] else ()):
            if path.exists() or path.is_symlink():
                aside(path)
        command, env = decoder(stub)
        subprocess.run([*command, "--model", model, "--specs", file, "--rule", "tsample", "--rule_seed", str(seed),
                        "--seed", str(seed), "--taus", "1.0", "--gpu_mem", "0.5",
                        "--out", summary, "--dump", out/"dump"], check=True, env=env)
        for path in (summary, dump):
            if not (path.is_file() and path.stat().st_size):
                raise FileNotFoundError(f"Missing output {path}")
        if read(summary)["runs"][f"tsample_c0_r1.0_seed{seed}"]["rule_misses"]:
            raise ValueError("Missing split logits")
        if seed == SEEDS[0]:
            projected = (time.monotonic()-start)*len(SEEDS)
            write(out/"decode_projection.json", dict(projected_s=projected))
            if projected > 7200:
                raise TimeoutError("Projected decode exceeds 2 h")
        with done.open("x") as f:
            f.write(stamp + "\n")


def retention(model, out, stub=False):
    from analysis.exp02 import collision_read as cr
    from analysis.exp02.collision_fix import STORAGE, write
    from analysis.exp02.collision_phase2 import configure
    model, out = Path(model), Path(out)
    configure(STORAGE)
    os.environ["RL_SPLIT_FROM"] = "raw"
    if stub:
        cr.retention_inputs(out)  # the same reference pins, on CPU
        write(out/"draws.json", dict(stub=True))
        if crash(out):
            sys.exit(STUB_EXIT)
        cr.lines(out/"greedy.jsonl", [dict(stub=True)])
        result = dict(stub=True, model=str(model), greedy=dict(failed=False), rates={})
    else:
        result = cr.retention(model, out)
    write(out/"retention.json", result)


# ---------------------------------------------------------------- stand-ins (--stub only)

def crash(path):
    token = os.environ.get("B3_READ_STUB_CRASH", "")
    return bool(token) and token in str(path)


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def stub_decode(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("stub-decode runs with CUDA_VISIBLE_DEVICES= only")
    if os.environ.get("B3_READ_STUB_LOG"):
        with open(os.environ["B3_READ_STUB_LOG"], "a") as f:
            f.write(f"{a.out}\n")
    specs = read_rows(a.specs)
    run = f"tsample_c0_r1.0_seed{a.seed}"
    log = dict(exact_r=os.environ.get("RT_EXACT_R") == "1", misses=0, steps=1, stub=True,
               content_draw=os.environ.get("RT_CONTENT_DRAW", "topk_redraw"))
    Path(a.dump).mkdir(parents=True, exist_ok=True)
    crashing = crash(a.out)
    with gzip.open(Path(a.dump)/f"{run}.jsonl.gz", "wt") as f:
        for s in specs[:len(specs)//2] if crashing else specs:
            f.write(json.dumps(dict(spec=s, done=True, clock_at=[0, 1], rule_log=log)) + "\n")
    if crashing:
        sys.exit(STUB_EXIT)
    tasks = {t: dict(n=n, stub=True) for t, n in Counter(s.get("task", "none") for s in specs).items()}
    with Path(a.out).open("x") as f:
        json.dump(dict(model=str(a.model), seed=a.seed, stub=True, per_task={},
                       runs={run: dict(tasks, rule_steps=len(specs), rule_misses=0)}), f, indent=1)


def stub_score(a):
    """timing_eval stand-in: candidate rows for every dumped rollout, so read_misses can check them."""
    if crash(a.out):
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out/"candidate.jsonl").write_text("partial\n")
        sys.exit(STUB_EXIT)
    rows = []
    for path in sorted(a.candidate.glob("*/*/dump/tsample_c0_r1.0_seed*.jsonl.gz")):
        seed = int(path.name.split("_seed")[1].split(".")[0])
        with gzip.open(path, "rt") as f:
            rows += [dict(suite=path.parents[2].name, seed=seed, id=json.loads(line)["spec"]["id"], stub=True)
                     for line in f]
    a.out.mkdir(parents=True, exist_ok=True)
    names = ["candidate.jsonl"] + ([] if a.candidate_only else ["S.jsonl"])
    for name in names:
        with (a.out/name).open("x") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    with (a.out/"report.json").open("x") as f:
        json.dump(dict(stub=True, rows=len(rows)), f)


def stub_holdout(checkpoint, out):
    out.mkdir()
    if crash(out):
        (out/"summary.json").write_text("{\"partial\": true}\n")
        sys.exit(STUB_EXIT)
    (out/"monitor_10").mkdir()
    for name in ("monitor_10/greedy.jsonl", "monitor_10/episodes.jsonl"):
        (out/name).write_text(json.dumps(dict(stub=True)) + "\n")
    (out/"summary.json").write_text(json.dumps(dict(event="stub", checkpoint=str(checkpoint), stops=[])) + "\n")
    (out/"DONE").write_text(json.dumps(dict(checkpoint=str(checkpoint), stops=[], stub=True)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("gate-panel", "retention"):
        p = commands.add_parser(name)
        p.add_argument("model", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--stub", action="store_true")
    p = commands.add_parser("stub-decode")
    p.add_argument("--model", required=True)
    p.add_argument("--specs", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dump", type=Path, required=True)
    for name in ("--rule", "--rule_seed", "--taus", "--gpu_mem", "--tasks"):
        p.add_argument(name)
    p.add_argument("--sweep", action="store_true")
    p = commands.add_parser("stub-score")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidate-only", action="store_true")
    p = commands.add_parser("stub-gate")
    p.add_argument("read", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--detector")
    p = commands.add_parser("stub-holdout")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    a, extra = parser.parse_known_args()
    if extra and a.action != "stub-score":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if a.action == "gate-panel":
        gate_panel(a.model, a.out, a.stub)
    elif a.action == "retention":
        retention(a.model, a.out, a.stub)
    elif a.action == "stub-decode":
        stub_decode(a)
    elif a.action == "stub-score":
        stub_score(a)
    elif a.action == "stub-gate":
        print(f"STUB GATE ({a.detector}; not a gate result) {a.read}")
    else:
        stub_holdout(a.checkpoint, a.out)


if __name__ == "__main__":
    main()
