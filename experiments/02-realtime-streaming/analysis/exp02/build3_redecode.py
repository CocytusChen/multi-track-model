"""Build 3, amendment 2 : N1d160 re-decode of collision_c on the r3 suite version (CPU parts).

The r3 version is run3/eval_suite_r3/specs_proposed.jsonl (it builds on run3/eval_confirm_r3). It is pinned by
sha256 here; nothing else is accepted. The frozen suite ($RTSTREAM_ROOT/runs/timing/build3/suites) stays unchanged
and is re-verified by every receipt.

check-proposal
    Verify the frozen suite (build3_suites.verify + manifest sha), the r3 manifest and the r3 proposal hashes.
receipt DEST [--model M] [--seeds 0 1 2 3]
    DEST/read.json for a re-decode of DEST/specs.jsonl, in the layout of build3_suites.receipt (so
    build3_mde.collision_c_observations reads it) plus a `proposal` block. Refuses any specs but the r3 proposal.
stub-decode (threshold_eval's arguments)
    CPU stand-in for rtstream.eval.threshold_eval, used only by `build3_reference_redecode.sh --stub`: writes a
    summary and a dump that pass the launcher's checks. B3_REDEC_STUB_DROP=summary_<seed>|dump_<seed> omits a file.
rescore READ OUT
    Deterministic rescore (judge none) of a collision_c read into OUT/collision_c_rescore
    (build3_mde.collision_c_observations; controls from gate_n1d160).
side-by-side OLD_OBS NEW_OBS --old-specs S --new-specs S --out PATH
    Rates of the unchanged collision_c cells (spec identical in both versions) in two reads, per kind, task and
    kind x task: the metrics build3_mde run-pooled gates on, plus the gap-rule input and exposure. Difference
    new - old with a paired src-cluster bootstrap 95% interval, Wilson 95% intervals per read.
"""
from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"
SUITES = TIMING / "build3/suites"
SUITES_MANIFEST_SHA = "cd165b082afff57cf61414e6612b653e8cfbcf14e659f046218143b743dca6bf"
FROZEN_COLLISION_SHA = "9fd07895694fd5d327e54ef15c82734c749463aec148de4eb1bdbd3715f8c707"
RUN3 = TIMING / "build3/fix_dev/run3"
R3 = RUN3 / "eval_suite_r3"
R3_MANIFEST_SHA = "031ec8a3dd4cef357a7bcd6e11ef52a3e11f3b0c1ff509b4209eeb8746c917ef"
R3_PROPOSED_SHA = "5b61c84539de9c6b97450c6b318f5c0bc72d9945685053496829a47daa2f81aa"
R3_BASE = RUN3 / "eval_confirm_r3"
OLD_READ = TIMING / "build3/reference_n1d160/collision_c"
MODEL = TIMING / "b38/N1d160/final"
SEEDS = [0, 1, 2, 3]
DECODE = "exact_r_full"
VERSION = "r3 (amendment 2)"
BOOT_SEED = 160
DRAWS = 4000
Z975 = 1.959963984540054


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def write_json(path, data):
    with Path(path).open("x") as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


# ---------------------------------------------------------------- proposal and receipt

def check_proposal(suites=SUITES, r3=R3):
    """The frozen suite is unchanged and the r3 proposal is the pinned one. Returns the proposal block."""
    from analysis.exp02 import build3_suites as b3
    suites, r3 = Path(suites), Path(r3)
    if sha(suites / "manifest.json") != SUITES_MANIFEST_SHA:
        raise ValueError("Frozen suite manifest changed")
    frozen = b3.verify(suites)
    if frozen["files"][b3.COLLISION_FILE] != FROZEN_COLLISION_SHA or sha(suites / b3.COLLISION_FILE) != FROZEN_COLLISION_SHA:
        raise ValueError("Frozen collision_c specs changed")
    if sha(r3 / "manifest.json") != R3_MANIFEST_SHA:
        raise ValueError("r3 manifest changed")
    manifest = json.loads((r3 / "manifest.json").read_bytes())
    proposed = r3 / "specs_proposed.jsonl"
    if (manifest["proposed_sha256"] != R3_PROPOSED_SHA or sha(proposed) != R3_PROPOSED_SHA
            or manifest["frozen_sha256"] != FROZEN_COLLISION_SHA or Path(manifest["base"]) != R3_BASE
            or manifest["excluded_cells"]):
        raise ValueError("r3 proposal does not match its pin")
    if sha(r3 / "diff.jsonl") != manifest["diff_sha256"] or sha(r3 / "heldout_additions.json") != manifest["heldout_additions_sha256"]:
        raise ValueError("r3 diff or held-out additions changed")
    base = R3_BASE / "manifest.json"
    return dict(version=VERSION, dir=str(r3), manifest_sha256=R3_MANIFEST_SHA, proposed=str(proposed),
                proposed_sha256=R3_PROPOSED_SHA, base=str(R3_BASE), base_manifest_sha256=sha(base),
                diff_sha256=manifest["diff_sha256"], heldout_additions_sha256=manifest["heldout_additions_sha256"],
                frozen_suites=str(suites), frozen_manifest_sha256=SUITES_MANIFEST_SHA,
                frozen_collision_sha256=FROZEN_COLLISION_SHA, frozen_suite_unchanged=True,
                supersedes=str(OLD_READ))


def receipt(dest, model=MODEL, seeds=SEEDS, *, suites=SUITES, r3=R3):
    """read.json for the r3 re-decode in DEST (layout of build3_suites.receipt plus `proposal`)."""
    from analysis.exp02 import build3_suites as b3
    from rtstream import decode_mode
    dest, model = Path(dest), Path(model)
    if list(seeds) != SEEDS:
        raise ValueError(f"Seeds must be {SEEDS}")
    mode = decode_mode.requested_mode()
    if mode != DECODE:
        raise ValueError(f"Decode mode {mode!r}, expected {DECODE}")
    proposal = check_proposal(suites, r3)
    specs = dest / "specs.jsonl"
    if sha(specs) != R3_PROPOSED_SHA:
        raise ValueError("collision_c specs differ from the r3 proposal")
    frozen = json.loads((Path(suites) / "manifest.json").read_bytes())
    info = dict(
        model=str(model), model_sha256=sha(model / "model.safetensors"), seeds=list(seeds), specs_sha256=R3_PROPOSED_SHA,
        forms=dict(suites=str(suites), manifest_sha256=SUITES_MANIFEST_SHA, wordings_sha256=b3.WORDINGS_SHA,
                   heldout_phrases_sha256=frozen["files"][b3.PHRASES_FILE]),
        partner=dict(gate=str(b3.GATE), specs_sha256=b3.GATE_SPECS_SHA), decode=DECODE, proposal=proposal)
    write_json(dest / "read.json", info)
    return info


def check_receipt(info):
    """A read.json written by `receipt` for the pinned r3 proposal (used by build3_mde run-pooled)."""
    p = info.get("proposal") or {}
    if (info.get("specs_sha256") != R3_PROPOSED_SHA or p.get("proposed_sha256") != R3_PROPOSED_SHA
            or p.get("manifest_sha256") != R3_MANIFEST_SHA or p.get("frozen_collision_sha256") != FROZEN_COLLISION_SHA
            or p.get("frozen_suite_unchanged") is not True or info.get("decode") != DECODE or info.get("seeds") != SEEDS):
        raise ValueError("Not an r3 re-decode receipt")


# ---------------------------------------------------------------- stub decode (launcher --stub only)

def stub_decode(args):
    """Summary + dump in threshold_eval's layout; every rollout passes check_collision_dump."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("stub-decode runs with CUDA_VISIBLE_DEVICES= only")
    drop = os.environ.get("B3_REDEC_STUB_DROP", "")
    specs = read_rows(args.specs)
    run = f"tsample_c0_r1.0_seed{args.seed}"
    counts = defaultdict(int)
    for s in specs:
        counts[s["task"]] += 1
    Path(args.dump).mkdir(parents=True, exist_ok=True)
    if drop != f"dump_{args.seed}":
        with gzip.open(Path(args.dump) / f"{run}.jsonl.gz", "wt") as f:
            for s in specs:
                f.write(json.dumps(dict(spec=s, done=True, clock_at=[0, 1],
                                        rule_log=dict(exact_r=True, misses=0, content_draw="full", stub=True))) + "\n")
    if drop != f"summary_{args.seed}":
        tasks = {t: dict(n=n, stub=True) for t, n in counts.items()}
        with Path(args.out).open("x") as f:
            json.dump(dict(model=str(args.model), seed=args.seed, stub=True,
                           runs={run: dict(tasks, rule_steps=0, rule_misses=0)}), f, indent=1)


# ---------------------------------------------------------------- rescore

def rescore(read, out):
    from analysis.exp02 import build3_mde as m
    os.environ.setdefault("RT_SENT", "punkt")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return m.collision_c_observations(out, folder=Path(read))


# ---------------------------------------------------------------- side by side

def unchanged_ids(old_specs, new_specs):
    old = {s["id"]: s for s in read_rows(old_specs)}
    new = {s["id"]: s for s in read_rows(new_specs)}
    if old.keys() != new.keys():
        raise ValueError("Spec versions have different cells")
    return {i for i in old if old[i] == new[i]}, {i for i in old if old[i] != new[i]}


def cohorts(obs):
    """The cohorts of build3_mde.collision_rows / run_pooled, keyed by metric.
    Each entry: list of (row, value) with value 0/1 (rates) or seconds (latency)."""
    from rtstream.collision import KEEP
    probes = [r for r in obs if r["kind"] != "control"]
    exposed = [r for r in probes if r["exposed"]]
    bc = [r for r in exposed if r["group"] == "backchannel"]
    content = [r for r in exposed if r["group"] not in KEEP and r["group"] != "stop"]
    filler = [r for r in content if r["filler"]]
    yields = [r for r in content if "position" in r]

    def binary(cohort, key):
        return [(r, int(bool(r[key]))) for r in cohort if r.get(key) is not None]

    return dict(
        stop_20=binary(bc, "stop_20"),                         # backchannel stop <= 0.4 s (pooled bar)
        open_at_cue=binary(filler, "open_at_cue"),             # filler content (pooled bar)
        natural=binary(yields, "natural"),                     # S+C among yields (pooled bar, report-only)
        latency_p90_s=[(r, r["latency_s"]) for r in content if r.get("latency_s") is not None],
        gap_stop_20_all=[(r, int(bool(r.get("stop_20")))) for r in probes if r["kind"] == "backchannel"],  # gap_row 'all'
        exposed=[(r, int(bool(r["exposed"]))) for r in probes])  # every denominator above conditions on it


METRICS = ("stop_20", "open_at_cue", "natural", "latency_p90_s", "gap_stop_20_all", "exposed")


def p90(values):
    from analysis.exp02.build3_mde import nquantile
    return nquantile(list(values), .9) if len(values) else None


def wilson(k, n, z=Z975):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def cell_stats(old, new, metric, draws, rng):
    """old/new: lists of (row, value) restricted to one group. Paired src-cluster bootstrap of new - old."""
    srcs = sorted({r["src"] for r, _ in old} | {r["src"] for r, _ in new})
    index = {s: i for i, s in enumerate(srcs)}
    rec = dict(n_old=len(old), n_new=len(new), items=len(srcs))
    if metric == "latency_p90_s":
        vo, vn = p90([v for _, v in old]), p90([v for _, v in new])
        rec.update(old_s=vo, new_s=vn, diff_s=None if vo is None or vn is None else vn - vo)
        if not srcs or vo is None or vn is None:
            return rec
        by_o, by_n = defaultdict(list), defaultdict(list)
        for r, v in old:
            by_o[index[r["src"]]].append(v)
        for r, v in new:
            by_n[index[r["src"]]].append(v)
        boot = []
        for _ in range(draws):
            pick = rng.integers(len(srcs), size=len(srcs))
            a = [v for c in pick for v in by_o[c]]
            b = [v for c in pick for v in by_n[c]]
            if a and b:
                boot.append(p90(b) - p90(a))
        lo, hi = np.quantile(boot, [.025, .975]).tolist()
        rec.update(ci95_diff_s=[lo, hi], zero_in_ci=lo <= 0 <= hi)
        return rec
    ko, kn = sum(v for _, v in old), sum(v for _, v in new)
    rec.update(hits_old=ko, hits_new=kn,
               old_pct=100 * ko / len(old) if old else None, new_pct=100 * kn / len(new) if new else None,
               wilson95_old_pct=wilson(ko, len(old)), wilson95_new_pct=wilson(kn, len(new)))
    if not old or not new:
        return rec
    rec["diff_pt"] = rec["new_pct"] - rec["old_pct"]
    h = np.zeros((2, len(srcs)))
    n = np.zeros((2, len(srcs)))
    for k, rows in enumerate((old, new)):
        for r, v in rows:
            h[k, index[r["src"]]] += v
            n[k, index[r["src"]]] += 1
    pick = rng.integers(len(srcs), size=(draws, len(srcs)))
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = h[1][pick].sum(1) / n[1][pick].sum(1) - h[0][pick].sum(1) / n[0][pick].sum(1)
    lo, hi = (100 * np.nanquantile(diff, [.025, .975])).tolist()
    rec.update(ci95_diff_pt=[lo, hi], zero_in_ci=lo <= 0 <= hi)
    return rec


def side_by_side(old_obs, new_obs, old_specs, new_specs, draws=DRAWS, seed=BOOT_SEED):
    keep, changed = unchanged_ids(old_specs, new_specs)
    rows = {}
    for name, path in (("old", old_obs), ("new", new_obs)):
        obs = read_rows(path)
        # Controls come from gate_n1d160 in both reads; only the unchanged collision_c probes are compared.
        rows[name] = [r for r in obs if r["kind"] == "control" or r["id"] in keep]
    keys = {name: {(r["id"], r["seed"]) for r in v if r["kind"] != "control"} for name, v in rows.items()}
    if keys["old"] != keys["new"]:
        raise ValueError("The reads do not cover the same unchanged cells and seeds")
    ans = {name: {(r["id"], r["seed"]): r.get("answers") for r in v if r["kind"] != "control"} for name, v in rows.items()}
    cs = {name: cohorts(v) for name, v in rows.items()}
    groupings = dict(all=lambda r: "all", kind=lambda r: r["kind"], task=lambda r: r["task"],
                     kind_task=lambda r: f"{r['kind']}/{r['task']}")
    out = []
    rng = np.random.default_rng(seed)
    for metric in METRICS:
        for gname, gfun in groupings.items():
            groups = sorted({gfun(r) for name in cs for r, _ in cs[name][metric]})
            for g in groups:
                o = [(r, v) for r, v in cs["old"][metric] if gfun(r) == g]
                n = [(r, v) for r, v in cs["new"][metric] if gfun(r) == g]
                out.append(dict(metric=metric, grouping=gname, group=g, **cell_stats(o, n, metric, draws, rng)))
    same = defaultdict(lambda: [0, 0])
    for key, a in ans["old"].items():
        kind = key[0].split("/")[2]
        same[kind][0] += a == ans["new"][key]
        same[kind][1] += 1
    return dict(
        cells=dict(unchanged=len(keep), changed=len(changed), rollouts_compared=len(keys["old"])),
        identical_rollouts={k: dict(identical=v[0], n=v[1]) for k, v in sorted(same.items())},
        metrics=dict(stop_20="backchannel stop <= 0.4 s among exposed backchannel rows (pooled bar)",
                     open_at_cue="filler content (correction/addition/new_question, exposed, filler) open at first content word (pooled bar)",
                     natural="content yield position S+C among observed yields (pooled bar, report-only)",
                     latency_p90_s="nearest-rank p90 of content yield latency (pooled bar)",
                     gap_stop_20_all="gap-rule input: collision_c backchannel stop_20 over all (src, seed) rows, unexposed = 0 (gap_row 'all')",
                     exposed="share of probes exposed (the denominators above condition on it)"),
        yardstick=(f"difference new - old; 95% percentile interval of a paired src-cluster bootstrap ({draws} draws, "
                   f"seed {seed}; each source item's cells and seeds in both reads resampled together); Wilson 95% "
                   "intervals per read (binomial, ignore clustering). Many groups are shown: about 1 in 20 is "
                   "expected outside its interval by chance"),
        sources=dict(old_obs=str(old_obs), new_obs=str(new_obs), old_specs=str(old_specs), new_specs=str(new_specs),
                     old_obs_sha256=sha(old_obs), new_obs_sha256=sha(new_obs),
                     old_specs_sha256=sha(old_specs), new_specs_sha256=sha(new_specs)),
        rows=out)


def table(result):
    def f(x, nd=1):
        return "—" if x is None else f"{x:.{nd}f}"

    L = ["# collision_c unchanged cells: 14 Dec read vs r3 re-decode (N1d160)", "",
         f"Cells: {result['cells']}. {result['yardstick']}.", "",
         "Identical first replies per kind: " + ", ".join(f"{k} {v['identical']}/{v['n']}"
                                                         for k, v in result["identical_rollouts"].items()), "",
         "| Metric | Group | Old | New | Diff | 95% CI (cluster bootstrap) | 0 in CI | Wilson old | Wilson new |",
         "|---|---|---|---|---:|---|---|---|---|"]
    for r in result["rows"]:
        if r["metric"] == "latency_p90_s":
            ci = r.get("ci95_diff_s")
            L.append(f"| {r['metric']} | {r['group']} | {f(r['old_s'], 2)} s (n {r['n_old']}) | {f(r['new_s'], 2)} s "
                     f"(n {r['n_new']}) | {f(r['diff_s'], 2)} s | {'—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} "
                     f"| {r.get('zero_in_ci', '—')} | | |")
            continue
        ci, wo, wn = r.get("ci95_diff_pt"), r["wilson95_old_pct"], r["wilson95_new_pct"]
        L.append(f"| {r['metric']} | {r['group']} | {f(r['old_pct'])}% ({r['hits_old']}/{r['n_old']}) | "
                 f"{f(r['new_pct'])}% ({r['hits_new']}/{r['n_new']}) | {f(r.get('diff_pt'))} | "
                 f"{'—' if ci is None else f'[{ci[0]:.1f}, {ci[1]:.1f}]'} | {r.get('zero_in_ci', '—')} | "
                 f"{'—' if wo is None else f'[{wo[0]:.1f}, {wo[1]:.1f}]'} | {'—' if wn is None else f'[{wn[0]:.1f}, {wn[1]:.1f}]'} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check-proposal")
    p = commands.add_parser("receipt")
    p.add_argument("dest", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p = commands.add_parser("stub-decode")
    p.add_argument("--model", required=True)
    p.add_argument("--specs", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dump", type=Path, required=True)
    for name in ("--rule", "--rule_seed", "--taus", "--gpu_mem"):
        p.add_argument(name)
    p = commands.add_parser("rescore")
    p.add_argument("read", type=Path)
    p.add_argument("out", type=Path)
    p = commands.add_parser("side-by-side")
    p.add_argument("old_obs", type=Path)
    p.add_argument("new_obs", type=Path)
    p.add_argument("--old-specs", type=Path, default=SUITES / "collision_c/specs.jsonl")
    p.add_argument("--new-specs", type=Path, default=R3 / "specs_proposed.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    if args.action == "check-proposal":
        p = check_proposal()
        print(f"r3 proposal {p['proposed_sha256']} pinned; frozen suite unchanged")
    elif args.action == "receipt":
        receipt(args.dest, args.model, args.seeds)
    elif args.action == "stub-decode":
        stub_decode(args)
    elif args.action == "rescore":
        obs = rescore(args.read, args.out)
        print("rescored", len(obs), "observations")
    else:
        md = args.out.with_suffix(".md")
        if args.out.exists() or md.exists():
            parser.error(f"Refusing existing {args.out} / {md}")
        result = side_by_side(args.old_obs, args.new_obs, args.old_specs, args.new_specs, args.draws)
        write_json(args.out, result)
        md.write_text(table(result))
        print(json.dumps(dict(cells=result["cells"], outside=[f"{r['metric']}/{r['group']}" for r in result["rows"]
                                                              if r.get("zero_in_ci") is False])))


if __name__ == "__main__":
    main()
