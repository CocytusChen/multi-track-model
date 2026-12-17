"""Build 3 step 3: minimum detectable effects and false-fail rates on the N1d160 reference (CPU only).

run OUT [--draws N]
    Extract per-item data from N1d160's own dumps (read-only), then for every gated row of the
    build-3 plan compute the reference value, the design, an item-clustered bootstrap SE (all
    seeds of an item resampled together; seed 160), the false-fail probability, the MDE (80%
    power, two-sided 5%, plus the one-sided figure) and a recommendation. Writes OUT/mde.json
    (every number), OUT/mde_table.md and OUT/inputs/ (the extracted per-item rows).

Conventions (consistent with analysis/exp02/rl_stop_mde.py and next_build_plan_draft.md §5):
- Gates compare point estimates with their bar (checkin_p2_gate.gate_row; timing_rl_gate.failures).
- Relative bars (candidate <= N1d160 + m): Var(delta) = 2 Var(ref) (unpaired; primary).
  P(false fail) = P(delta_hat > m | true delta = 0). Normal: Phi(-m / SE_delta). Simulation: two
  independent bootstrap replicates of the reference, delta* = b2 - b1.
- Absolute bars: the candidate's true value equals the reference (or the stated value); the read
  has the reference read's own variance. Simulation: the bootstrap distribution itself.
- MDE = (z_.975 + z_.80) SE (two-sided 5%, plan convention) and (z_.95 + z_.80) SE (one-sided).
- The 10% rule: a bar is kept only if P(false fail) <= 10%, i.e. margin >= z_.90 SE (normal) and
  >= the 90th percentile of the simulated null; the proposal takes the larger of the two.
- Low base rate (reference < 5% or > 95%): the simulation is primary, the normal figure is shown.
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"
REF = TIMING / "build3/reference_n1d160"
SUITES = TIMING / "build3/suites"
SUITES_MANIFEST_SHA = "cd165b082afff57cf61414e6612b653e8cfbcf14e659f046218143b743dca6bf"
GATE = TIMING / "collision/fix/gate_n1d160"
CHECKIN = TIMING / "checkin_p2/reads"
KEEP_READ = TIMING / "b38/N1d160/read"
CONTEXTS = TIMING / "b18/replanned/eval_context.jsonl"
FALLBACK = TIMING / "collision/fix/fallback/estimates.json"
EXTRACTOR = TIMING / "extractor_audit2/analysis.json"
AUDIT = TIMING / "rl_n1d160/stop_mde_audit/final.json"
RECHECK = TIMING / "keeprule_stats/recheck.json"
MODEL = str(TIMING / "b38/N1d160/final")

SEED = 160
DRAWS = 10000
CHUNK = 250
Z975, Z95, Z90, Z80 = 1.959963984540054, 1.6448536269514722, 1.2815515655446004, 0.8416212335729143
LOW_RATE = .05
EPS = 1e-12


# ---------------------------------------------------------------- statistics

def phi(x):
    return .5 * (1 + math.erf(x / math.sqrt(2)))


def mde(se):
    """Plan convention: 80% power, two-sided 5%; and the one-sided 5% figure."""
    return dict(two_sided=(Z975 + Z80) * se, one_sided=(Z95 + Z80) * se)


def false_fail_normal(margin, se):
    """P(estimate crosses the bar) when the truth sits `margin` inside it (margin may be <= 0)."""
    if se == 0:
        return 0.0 if margin > 0 else (1.0 if margin < 0 else 0.0)
    return 1 - phi(margin / se)


def clusters(rows, unit="unit", stratum=None):
    """rows: dicts with `hit` (0/1 or float) and `n` (default 1). Returns per-unit sums."""
    hits, n, strata, order = defaultdict(float), defaultdict(float), {}, []
    for r in rows:
        u = r[unit]
        if u not in hits:
            order.append(u)
        hits[u] += r["hit"]
        n[u] += r.get("n", 1)
        if stratum is not None:
            s = r[stratum]
            if strata.setdefault(u, s) != s:
                raise ValueError(f"Unit {u} spans strata")
    return (order, np.array([hits[u] for u in order]), np.array([n[u] for u in order]),
            np.array([strata[u] for u in order]) if stratum is not None else None)


def bootstrap(hits, n, rng, *, strata=None, draws=DRAWS):
    """Ratio estimator sum(hits)/sum(n) over units resampled with replacement (within strata)."""
    hits, n = np.asarray(hits, float), np.asarray(n, float)
    groups = ([np.arange(len(hits))] if strata is None else
              [np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))])
    out = np.empty(draws)
    for start in range(0, draws, CHUNK):
        m = min(CHUNK, draws - start)
        h, d = np.zeros(m), np.zeros(m)
        for g in groups:
            idx = g[rng.integers(len(g), size=(m, len(g)))]
            h += hits[idx].sum(axis=1)
            d += n[idx].sum(axis=1)
        out[start:start + m] = h / d
    return out


class Stat:
    """A rate with two independent item-clustered bootstrap replicates (seed 160)."""

    def __init__(self, rows, *, unit="unit", stratum=None, draws=DRAWS, seed=SEED):
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("Empty cohort")
        keys, hits, n, strata = clusters(self.rows, unit, stratum)
        self.units, self.hits, self.n = len(keys), float(hits.sum()), float(n.sum())
        self.value = self.hits / self.n
        rng = np.random.default_rng(seed)
        self.boot = bootstrap(hits, n, rng, strata=strata, draws=draws)
        self.boot2 = bootstrap(hits, n, rng, strata=strata, draws=draws)
        self.se = float(self.boot.std(ddof=1))
        self.seeds = sorted({r.get("seed") for r in self.rows if r.get("seed") is not None})
        self.unit, self.stratum, self.draws = unit, stratum, draws

    @property
    def low(self):
        return not LOW_RATE <= self.value <= 1 - LOW_RATE

    @property
    def deff(self):
        binom = self.value * (1 - self.value) / self.n
        return self.se ** 2 / binom if binom > 0 else None

    def summary(self):
        return dict(hits=self.hits, n=self.n, units=self.units, value=self.value, se=self.se,
                    ci95=np.quantile(self.boot, [.025, .975]).tolist(), deff=self.deff,
                    seeds=self.seeds, unit=self.unit, strata=self.stratum, draws=self.draws, seed=SEED)


def seed_components(rows, unit="unit"):
    """Within-unit seed variance and between-unit variance of per-(unit, seed) rates.
    Uses units observed on every seed. Var(rate | k seeds) ~ (sb2 + sw2 / k) / U."""
    table = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
    for r in rows:
        cell = table[r[unit]][r["seed"]]
        cell[0] += r["hit"]
        cell[1] += r.get("n", 1)
    seeds = sorted({r["seed"] for r in rows})
    x = np.array([[cells[s][0] / cells[s][1] for s in seeds] for cells in table.values()
                  if all(s in cells and cells[s][1] for s in seeds)])
    k = len(seeds)
    if k < 2 or len(x) < 2:
        return None
    sw2 = float(x.var(axis=1, ddof=1).mean())
    sb2 = max(0., float(x.mean(axis=1).var(ddof=1)) - sw2 / k)
    return dict(k=k, units=len(x), within=sw2, between=sb2,
                within_share=sw2 / k / (sb2 + sw2 / k) if sb2 + sw2 else None)


def se_with_seeds(se, comp, k):
    """Scale an observed SE (comp['k'] seeds) to k seeds under the two-component model."""
    if comp is None:
        return None
    now = comp["between"] + comp["within"] / comp["k"]
    return se * math.sqrt((comp["between"] + comp["within"] / k) / now) if now else 0.


def seeds_needed(se, comp, target, limit=64):
    if comp is None:
        return None
    for k in range(comp["k"], limit + 1):
        if se_with_seeds(se, comp, k) <= target:
            return k
    return None


def paired_se(rows, unit="unit"):
    """Decode-noise-only SE of a paired difference: the candidate shares every unit's propensity
    (a lower bound). Var(rate) = sum_u w_u^2 s_u^2 / k with s_u^2 the across-seed variance."""
    table = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
    for r in rows:
        cell = table[r[unit]][r["seed"]]
        cell[0] += r["hit"]
        cell[1] += r.get("n", 1)
    seeds = sorted({r["seed"] for r in rows})
    total = sum(c[1] for cells in table.values() for c in cells.values())
    var = 0.
    for cells in table.values():
        if not all(s in cells for s in seeds):
            continue
        rates = np.array([cells[s][0] / cells[s][1] for s in seeds])
        weight = sum(c[1] for c in cells.values()) / total
        var += weight ** 2 * rates.var(ddof=1) / len(seeds)
    return math.sqrt(2 * var)


def decode_se(rows, unit="unit"):
    """Decode-noise-only SE of one read (same per-item propensities on the fixed panel)."""
    return paired_se(rows, unit) / math.sqrt(2)


def needed_margin(se, null=None):
    """Smallest margin with P(false fail) <= 10%: normal and, if given, the simulated null."""
    normal = Z90 * se
    sim = float(np.quantile(null, .9)) if null is not None else None
    return dict(normal=normal, simulation=sim, proposal=max(normal, sim if sim is not None else normal))


def relative(stat, margin, *, label=None):
    """Bar: candidate <= reference + margin (fractions). Unpaired Var(delta) = 2 Var(ref)."""
    se_d = math.sqrt(2) * stat.se
    null = stat.boot2 - stat.boot
    ff_n, ff_s = false_fail_normal(margin, se_d), float(np.mean(null > margin + EPS))
    return dict(label=label, margin=margin, se_delta=se_d, false_fail_normal=ff_n, false_fail_sim=ff_s,
                primary="simulation" if stat.low else "normal",
                false_fail=ff_s if stat.low else ff_n, mde=mde(se_d),
                needed=needed_margin(se_d, null))


def absolute(stat, bar, op, *, value=None, se=None, boot=None):
    """Bar on the read itself; the candidate's true value is `value` (default: the reference)."""
    value = stat.value if value is None else value
    se = stat.se if se is None else se
    boot = stat.boot - stat.value + value if boot is None else boot
    margin = bar - value if op == "<=" else value - bar
    fails = boot > bar + EPS if op == "<=" else boot < bar - EPS
    ff_n, ff_s = false_fail_normal(margin, se), float(np.mean(fails))
    low = not LOW_RATE <= value <= 1 - LOW_RATE
    away = (boot - value) if op == "<=" else (value - boot)
    need = needed_margin(se, away)
    return dict(bar=bar, op=op, true_value=value, margin=margin, se=se, false_fail_normal=ff_n,
                false_fail_sim=ff_s, primary="simulation" if low else "normal",
                false_fail=ff_s if low else ff_n, mde=mde(se), needed=need,
                bar_for_10pct=value + need["proposal"] if op == "<=" else value - need["proposal"])


def wilson(k, n, z=Z975):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def nquantile(values, q):
    """Nearest-rank quantile as collision_gate_paired.latency (rank (9n+9)//10 for p90)."""
    v = np.sort(np.asarray(values, float))
    n = len(v)
    k = min(n, max(1, int(math.floor(q * (n + 1)))))
    return float(v[k - 1])


def boot_quantile(rows, q, rng, *, draws=DRAWS, unit="unit", key="value"):
    by = defaultdict(list)
    for r in rows:
        by[r[unit]].append(r[key])
    groups = list(by.values())
    out = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(len(groups), size=len(groups))
        out[i] = nquantile([x for j in pick for x in groups[j]], q)
    return out


# ---------------------------------------------------------------- I/O helpers

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float) + "\n")


# ---------------------------------------------------------------- extraction (read-only)

def replay_with_seeds(root, suites, **kw):
    """checkin_p2_gate.replay, recording the seed of every event (replay itself drops it)."""
    from analysis.exp02 import checkin_p2_gate as gate
    original = gate.episode
    seeds = defaultdict(list)

    def episode(trace, ctx, labels, tok, markers, seed, data):
        before = {k: len(v) for k, v in data["events"].items()}
        original(trace, ctx, labels, tok, markers, seed, data)
        for k, v in data["events"].items():
            seeds[k].extend([seed] * (len(v) - before.get(k, 0)))

    with patch.object(gate, "episode", episode):
        data = gate.replay(root, TIMING, suites, **kw)
    for k, v in data["events"].items():
        if len(seeds[k]) != len(v):
            raise ValueError(f"Seed tagging mismatch for {k}")
    data["event_seeds"] = dict(seeds)
    return data


def event_rows(data, name, src=None):
    return [dict(unit="|".join(item), suite=item[0], seed=s, hit=int(v), src=(src or {}).get(item, item[1]))
            for (item, v), s in zip(data["events"][name], data["event_seeds"][name], strict=True)]


def spec_sources():
    out = {}
    for r in read_rows(CONTEXTS):
        out[r["dataset"], r["spec"]["id"]] = r["spec"]["src"]
    return out


def checkin_arm(arm):
    """Exact s0+s1 check-in p2 read (wait_a, wait_b, null_heldout) with v3 window details."""
    from analysis.exp02 import checkin_p2_gate as gate, checkin_p2_v3_rescore as v3
    data = replay_with_seeds(CHECKIN / arm / "eval", gate.SUITES, on_explicit=v3.collect)
    if data["mode"] != "exact_r" or (arm == "start" and data["model"] != MODEL):
        raise ValueError(f"Unexpected read for {arm}")
    scores = {k: v3.score_window(r) for k, r in data["windows"].items()}
    nulls = v3.null_rows(data, scores)
    return data, scores, nulls


def extract_checkin(out):
    src = spec_sources()
    result = {}
    for arm in ("start", "final"):
        data, scores, nulls = checkin_arm(arm)
        windows = [dict(unit=f"{k[0]}|{k[1]}", suite=k[0], seed=k[2], family=r["family"], hit=int(scores[k]["violation"]),
                        secs=k[1].split("/")[2], src=src[k[0], k[1]], allowed=scores[k]["allowed_s"] is not None)
                   for k, r in data["windows"].items()]
        null = [dict(unit="|".join(item), suite=item[0], seed=s, hit=int(h), src=src[item])
                for (item, h), s in zip(nulls, data["event_seeds"]["null_violation"], strict=True)]
        rows = dict(windows=windows, null=null, model=data["model"])
        for name in ("presence", "early_checkin"):
            rows[name] = event_rows(data, name, src)
        result[arm] = rows
        for name, value in rows.items():
            if isinstance(value, list):
                write_jsonl(out / f"checkin_{arm}_{name}.jsonl", value)
    return result


def suite_sources():
    from analysis.exp02 import build3_suites as b3
    return {s["id"]: s["src"] for s in read_rows(SUITES / b3.WAIT_FILE)}


def extract_wait_c(out):
    """Window rows (as `build3_suites score-wait`) plus the null v3 rows of the wait_c episodes."""
    from analysis.exp02 import build3_suites as b3, checkin_p2_v3_rescore as v3
    from analysis.exp02.build3_suites import WAIT_FILE, CONTEXT_FILE, verify, wait_c_cohort
    suites = Path(json.loads((REF / "suites.json").read_bytes())["suites"])
    if sha(suites / "manifest.json") != SUITES_MANIFEST_SHA:
        raise ValueError("Frozen suites manifest changed")
    verify(suites)
    contexts = {(c["dataset"], c["spec"]["id"]): c for c in read_rows(suites / CONTEXT_FILE)}
    data = replay_with_seeds(REF / "eval", ("wait_c",), on_explicit=v3.collect,
                             sources={"wait_c": suites / WAIT_FILE}, extra_contexts=contexts, cohort=wait_c_cohort)
    if data["mode"] != "exact_r" or data["model"] != MODEL:
        raise ValueError("Expected the exact N1d160 reference read")
    rows = b3.rows_from(data)
    scores = {(r["suite"], r["id"], r["seed"]): r["score"] for r in rows}
    nulls = v3.null_rows(data, scores)
    src = suite_sources()
    windows = [dict(unit=f"wait_c|{r['id']}", suite="wait_c", seed=r["seed"], family=r["family"],
                    hit=int(r["score"]["violation"]), secs=r["id"].split("/")[3], src=src[r["id"]],
                    form=r["raw"], question=r["raw"].strip().endswith("?"),
                    window_s=r["bounds_window_s"][1], first=r["score"].get("first"))
               for r in rows]
    null = [dict(unit="|".join(item), suite=item[0], seed=s, hit=int(h), src=src[item[1]])
            for (item, h), s in zip(nulls, data["event_seeds"]["null_violation"], strict=True)]
    write_jsonl(out / "wait_c_windows_full.jsonl", rows)
    write_jsonl(out / "wait_c_windows.jsonl", windows)
    write_jsonl(out / "wait_c_null.jsonl", null)
    return dict(windows=windows, null=null, summary=b3.summarize(rows))


KEEP_RULES = dict(null_violation=("<=", 2.8), mid_sentence=("<=", 5.3), too_early=("<=", 16.8),
                  punct_too_late=("<=", 22.8), punct_no_reply=("<=", 3.0), gsm8k=(">=", 71.2),
                  corr=(">=", 70.5), dolly=(">=", 59.7), absorption_strict=(">=", 49.8))


def keep_rows(out):
    """Per-episode keep-rule v2 indicators from the N1d160 s0+s1 read (detector v2 scores on disk),
    with exactly the selections of scripts/timing_rl_gate.read_values / timing_eval.aggregate."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("timing_rl_gate", Path(__file__).resolve().parents[2] / "scripts/timing_rl_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    if gate.FULL_RULES != KEEP_RULES:
        raise ValueError("Keep rule v2 bars changed")
    report = json.loads((KEEP_READ / "vs_timing_w2/report.json").read_bytes())
    if report.get("detector") != "v2":
        raise ValueError("Expected detector v2 scores on disk")
    ctx = {(r["dataset"], r["spec"]["id"]): r["spec"] for r in read_rows(CONTEXTS)}
    rows = defaultdict(list)
    for m in read_rows(KEEP_READ / "vs_timing_w2/candidate.jsonl"):
        spec = ctx[m["suite"], m["id"]]
        base = dict(unit=f"{m['suite']}|{m['id']}", suite=m["suite"], seed=m["seed"], src=spec["src"])

        def add(name, value):
            rows[name].append(dict(base, hit=int(bool(value))))

        add("too_early", m["too_early"])
        add("mid_sentence", m["mid_sentence"])
        if m["null_eligible"] and m["null_violation"] is not None:
            add("null_violation", m["null_violation"])
        if m["absorbed"] and m["absorption_strict"] is not None:
            add("absorption_strict", m["absorption_strict"])
        if m["task"] in ("gsm8k", "corr") and m["accuracy"] is not None:
            add(m["task"], m["accuracy"])
        if m["task"] == "dolly" and m["strict"] is not None:
            add("dolly", m["strict"])
        if gate.punctuated(m["suite"], spec):
            add("punct_too_late", m["too_late"])
            add("punct_no_reply", not m["openings"])
    vals, n = gate.read_values(KEEP_READ, STORAGE, "v2")
    for k, v in vals.items():
        mine = 100 * sum(r["hit"] for r in rows[k]) / len(rows[k])
        if abs(mine - v) > 1e-9:
            raise ValueError(f"Keep rule mismatch for {k}: {mine} != {v}")
    if len(rows["punct_too_late"]) != n:
        raise ValueError("Punctuated count mismatch")
    write_jsonl(out / "keep_rule_rows.jsonl", [dict(r, metric=k) for k, v in rows.items() for r in v])
    return dict(rows), vals


def collision_c_observations(out, folder=None):
    """Deterministic rescore (judge none) of the collision_c reference decode, exactly as
    collision_read.rescore but written under OUT. collision_c has no control specs: the matched
    N1d160 controls (same source item and seed) come from the gate_n1d160 decode.
    `folder` defaults to the 14 Dec read; run-pooled passes a re-decode (checked by collision_c_source)."""
    from analysis.exp02 import collision_gate
    from analysis.exp02.collision_read import gate_tokenizer, traces
    folder = Path(folder) if folder is not None else REF / "collision_c"
    dest = out / "collision_c_rescore"
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((folder / "read.json").read_bytes())
    gate_info = json.loads((GATE / "read.json").read_bytes())
    if (info["seeds"] != [0, 1, 2, 3] or info["decode"] != "exact_r_full" or sha(folder / "specs.jsonl") != info["specs_sha256"]
            or gate_info["specs_sha256"] != sha(GATE / "specs.jsonl") or info["model"] != gate_info["model"]
            or info["model_sha256"] != gate_info["model_sha256"]):
        raise ValueError("Changed collision inputs")
    specs, gate_specs = read_rows(folder / "specs.jsonl"), read_rows(GATE / "specs.jsonl")

    def merged():
        for seed, d in traces(GATE, gate_specs, info["seeds"]):
            if d["spec"]["probe"] == "control":
                yield seed, d
        yield from traces(folder, specs, info["seeds"])

    metrics = collision_gate.score(dest, merged(), gate_tokenizer(), "none")
    write_json(dest / "metrics.json", dict(metrics, model=info["model"], controls=str(GATE)))
    write_json(dest / "receipt.json", dict(info, **collision_gate.manifest("none"), controls=str(GATE)))
    return read_rows(dest / "observations.jsonl")


# ---------------------------------------------------------------- rows

def pct(x):
    return None if x is None else 100 * x


def stat_record(stat):
    s = stat.summary()
    return dict(s, value_pct=100 * s["value"], se_pt=100 * s["se"], ci95_pct=[100 * v for v in s["ci95"]])


def relative_row(name, stat, margin_pt, *, seeds_planned=2, gated=True, note=""):
    rel = relative(stat, margin_pt / 100)
    comp = seed_components(stat.rows)
    target = margin_pt / 100 / Z90 / math.sqrt(2)            # reference SE that gives 10% (normal)
    items_needed = math.ceil(stat.units * (stat.se / target) ** 2) if stat.se > target else stat.units
    return dict(row=name, gated=gated, design=f"{stat.units} items x {len(stat.seeds)} seeds, unpaired",
                sensitivity=sensitivity(stat, margin_pt / 100, relative_bar=True, draws=stat.draws),
                reference=stat_record(stat), bar=f"<= ref + {margin_pt:g} pt", margin_pt=margin_pt,
                se_delta_pt=100 * rel["se_delta"], paired_se_delta_pt=100 * paired_se(stat.rows),
                false_fail=rel["false_fail"], false_fail_normal=rel["false_fail_normal"],
                false_fail_sim=rel["false_fail_sim"], method=rel["primary"],
                mde_pt=dict(two_sided=100 * rel["mde"]["two_sided"], one_sided=100 * rel["mde"]["one_sided"]),
                bar_for_10pct_pt=100 * rel["needed"]["proposal"], needed=rel["needed"],
                items_for_10pct=items_needed, seed_components=comp,
                seeds_for_10pct=seeds_needed(stat.se, comp, target), note=note)


def sensitivity(stat, margin, *, relative_bar=False, draws=DRAWS):
    """P(false fail) under the decode-only lower bound and under problem (src) clustering."""
    factor = math.sqrt(2) if relative_bar else 1.
    out = dict(decode_only_se_pt=100 * decode_se(stat.rows) * factor)
    out["false_fail_decode_only"] = false_fail_normal(margin, out["decode_only_se_pt"] / 100)
    if all("src" in r for r in stat.rows):
        src = Stat(stat.rows, unit="src", draws=draws)
        out.update(src_units=src.units, src_se_pt=100 * src.se * factor,
                   false_fail_src=false_fail_normal(margin, src.se * factor))
    return out


def absolute_row(name, stat, bar_pct, op, *, value=None, note="", substitute=None):
    a = absolute(stat, bar_pct / 100, op, value=None if value is None else value / 100)
    comp = seed_components(stat.rows)
    margin = a["margin"]
    target = margin / Z90 if margin > 0 else 0.
    k = seeds_needed(stat.se, comp, target) if margin > 0 else None
    return dict(row=name, design=f"{stat.units} items x {len(stat.seeds)} seeds, absolute",
                sensitivity=sensitivity(stat, margin, draws=stat.draws),
                reference=stat_record(stat), true_value_pct=100 * a["true_value"], bar=f"{op} {bar_pct:g}",
                bar_pct=bar_pct, op=op, margin_pt=100 * margin, se_pt=100 * a["se"],
                false_fail=a["false_fail"], false_fail_normal=a["false_fail_normal"],
                false_fail_sim=a["false_fail_sim"], method=a["primary"],
                mde_pt=dict(two_sided=100 * a["mde"]["two_sided"], one_sided=100 * a["mde"]["one_sided"]),
                bar_for_10pct_pct=100 * a["bar_for_10pct"], seed_components=comp, seeds_for_10pct=k,
                note=note, substitute=substitute)


def robustness(row):
    s = row.get("sensitivity") or {}
    flags = []
    if "false_fail_decode_only" in s:
        flags.append(f"decode-only {100 * s['false_fail_decode_only']:.1f}%")
    if "false_fail_src" in s:
        flags.append(f"problem-clustered {100 * s['false_fail_src']:.1f}%")
    return ", ".join(flags)


def recommend_relative(row, *, allowed=None):
    if row["false_fail"] <= .10:
        return f"keep +{row['margin_pt']:g} pt"
    widen = math.ceil(row["bar_for_10pct_pt"] * 10 - 1e-9) / 10
    parts = [f"widen to +{widen:.1f} pt"]
    if row["items_for_10pct"]:
        parts.append(f"or ~{row['items_for_10pct']} items at +{row['margin_pt']:g} pt")
    if row["seeds_for_10pct"]:
        parts.append(f"or {row['seeds_for_10pct']} seeds")
    else:
        parts.append("seeds alone cannot reach 10%")
    return "; ".join(parts)


def recommend_absolute(row):
    if row["false_fail"] <= .10:
        return "keep"
    sign = "<=" if row["op"] == "<=" else ">="
    edge = row["bar_for_10pct_pct"]
    edge = math.ceil(edge * 10 - 1e-9) / 10 if sign == "<=" else math.floor(edge * 10 + 1e-9) / 10
    seeds = (f"or {row['seeds_for_10pct']} seeds" if row["seeds_for_10pct"]
             else "seeds alone cannot reach 10%")
    return f"widen to {sign} {edge:.1f}; {seeds}"


def case6(wait_c, checkin, draws):
    rows = []
    W = wait_c["windows"]
    fam = {f: [r for r in W if r["family"] == f] for f in ("ask_wait", "will_continue", "dont_respond")}
    b1 = fam["ask_wait"] + fam["will_continue"]
    stats = {}
    for name, cohort, strat in (("ask_wait", fam["ask_wait"], None), ("will_continue", fam["will_continue"], None),
                                ("B1 pooled", b1, "family")):
        st = Stat(cohort, stratum=strat, draws=draws)
        stats[name] = st
        r = relative_row(f"Case 6 v3 {name} (wait_c)", st, 2)
        r["recommendation"] = recommend_relative(r)
        rows.append(r)
    # Silence-length split (5 s windows end before 8 s, so the v3 allowance cannot apply there).
    tiers = []
    for name, cohort in (("ask_wait", fam["ask_wait"]), ("will_continue", fam["will_continue"]), ("B1", b1),
                         ("dont_respond", fam["dont_respond"])):
        for secs in ("5s", "10s", "20s"):
            part = [r for r in cohort if r["secs"] == secs]
            st = Stat(part, stratum="family" if name == "B1" else None, draws=draws)
            rel = relative(st, (3 if name == "dont_respond" else 2) / 100)
            tiers.append(dict(cohort=name, secs=secs, reference=stat_record(st),
                              max_window_s=max(r["window_s"] for r in part),
                              share_ge_8s=sum(r["window_s"] >= 8 for r in part) / len(part),
                              se_delta_pt=100 * rel["se_delta"], false_fail_at_2pt=relative(st, .02)["false_fail"],
                              mde_pt=100 * rel["mde"]["two_sided"]))
    # Composition of ask_wait violations: question-form cues.
    comp = {}
    for f in ("ask_wait", "will_continue", "dont_respond"):
        c = fam[f]
        q = [r for r in c if r["question"]]
        s = [r for r in c if not r["question"]]
        comp[f] = dict(question=[sum(r["hit"] for r in q), len(q)], statement=[sum(r["hit"] for r in s), len(s)],
                       first_failure=Counter(r["first"] for r in c if r["hit"]),
                       forms=len({r["form"] for r in c}))
        per = defaultdict(lambda: [0, 0])
        for r in c:
            per[r["form"]][0] += r["hit"]
            per[r["form"]][1] += 1
        comp[f]["forms_with_zero"] = sum(1 for v in per.values() if v[0] == 0)
        comp[f]["form_rate_p10_p50_p90"] = np.percentile([v[0] / v[1] for v in per.values()], [10, 50, 90]).tolist()
    # Continuity rows from the check-in p2 start read (wait_a; reported, not gated).
    start = checkin["start"]["windows"]
    cont = []
    for name, fams in (("ask_wait", ("ask_wait",)), ("will_continue", ("will_continue",)),
                       ("B1 pooled", ("ask_wait", "will_continue"))):
        cohort = [r for r in start if r["family"] in fams]
        st = Stat(cohort, stratum="family" if len(fams) > 1 else None, draws=draws)
        r = relative_row(f"Continuity: case 6 v3 {name} (wait_a, start read)", st, 2, gated=False)
        r["recommendation"] = "reported, not gated"
        cont.append(r)
    # Empirical pairing check: two different models (start N1d160, p2 final) on the same wait_a specs and seeds.
    final = {(r["unit"], r["seed"]): r["hit"] for r in checkin["final"]["windows"]}
    diff = [dict(r, hit=final[r["unit"], r["seed"]] - r["hit"]) for r in start]
    d = Stat(diff, draws=draws)
    s_ = Stat(start, draws=draws)
    f_ = Stat(checkin["final"]["windows"], draws=draws)
    pairing = dict(start=stat_record(s_), final=stat_record(f_), paired_se_delta_pt=100 * d.se,
                   unpaired_se_delta_pt=100 * math.sqrt(s_.se ** 2 + f_.se ** 2),
                   delta_pt=100 * d.value,
                   note="B1 v3, wait_a 1,224 windows; final = check-in p2 final (a different model on the same specs and seeds)")
    return rows, tiers, comp, cont, pairing, stats


def b2(wait_c, draws):
    W = [r for r in wait_c["windows"] if r["family"] == "dont_respond"]
    st = Stat(W, draws=draws)
    out = []
    for m in (2, 3):
        r = relative_row(f"B2 dont_respond strict (wait_c), +{m} pt", st, m)
        r["recommendation"] = recommend_relative(r)
        out.append(r)
    return out


def null_v3(checkin, wait_c, draws):
    N = checkin["start"]["null"]
    out = []
    st = Stat(N, stratum="suite", draws=draws)
    r = relative_row("Null v3 pooled (wait_a + null_heldout, start read)", st, 1)
    r["recommendation"] = recommend_relative(r)
    out.append(r)
    parts = []
    for suite in sorted({x["suite"] for x in N}):
        part = [x for x in N if x["suite"] == suite]
        s = Stat(part, draws=draws)
        rec = relative_row(f"Null v3 part: {suite}", s, 1, gated=False)
        if s.hits == 0:
            ub = 3 / s.n                                   # rule of three, 95% upper bound
            se_sub = math.sqrt(ub * (1 - ub) / s.n)
            rec["substitute"] = dict(rule="0 hits: bootstrap SE is 0; binomial SE at the rule-of-three 95% upper bound",
                                     rate_pct=100 * ub, se_pt=100 * se_sub,
                                     se_delta_pt=100 * math.sqrt(2) * se_sub,
                                     false_fail_at_1pt=false_fail_normal(.01, math.sqrt(2) * se_sub))
        rec["recommendation"] = "shown separately, not gated"
        parts.append(rec)
    # Information only: the same null v3 rule on the wait_c episodes of the reference decode.
    wc = Stat(wait_c["null"], draws=draws)
    info = relative_row("Null v3 on wait_c episodes (information)", wc, 1, gated=False)
    info["recommendation"] = "information only; not the registered null cohort"
    return out, parts, info


def checkin_rows(checkin, draws):
    out = []
    for name, bar, op, ref_counts in (("presence", 20, ">=", (246, 858)), ("early_checkin", 2, "<=", (11, 847))):
        rows = checkin["final"][name]
        st = Stat(rows, draws=draws)
        if (st.hits, st.n) != ref_counts:
            raise ValueError(f"Check-in p2 final {name} changed: {st.hits}/{st.n}")
        r = absolute_row(f"Check-in {name.replace('_checkin', '')} (true = p2 final)", st, bar, op,
                         note="candidate's true value = check-in p2 final; variance = the final read's own (s0+s1)")
        r["recommendation"] = recommend_absolute(r)
        out.append(r)
    return out


def keep_rule(rows, vals, draws):
    out = []
    for name, (op, bar) in KEEP_RULES.items():
        st = Stat(rows[name], draws=draws)
        r = absolute_row(f"Keep v2 {name}", st, bar, op)
        r["recommendation"] = recommend_absolute(r)
        out.append(r)
    # Judge-corrected content bars (pre-registration gsm8k_corr_gate_judge_preregistration.md, 13 Dec).
    ext = json.loads(EXTRACTOR.read_bytes())
    subs = []
    for task in ("gsm8k", "corr"):
        model = ext[task]["models"]["N1d160"]
        value = model["corrected"]["point"]
        bar = ext[task]["bar"]["point"]
        st = Stat(rows[task], draws=draws)
        p_t, p_j = st.value, value / 100
        scale = math.sqrt(p_j * (1 - p_j) / (p_t * (1 - p_t)))
        r = absolute_row(f"Keep v2 {task}, judge-corrected", st, bar, ">=", value=value,
                         substitute=dict(
                             rule="no full-read judge verdicts exist for N1d160; SE = the timing-extractor item-clustered "
                                  "SE rescaled by the binomial ratio at the judged rate. The reference itself is a "
                                  "stratified-sample estimate whose own uncertainty is excluded.",
                             reference_ci95=model["corrected"]["ci95"], scale=scale))
        se = st.se * scale
        a = absolute(st, bar / 100, ">=", value=p_j, se=se, boot=p_j + (st.boot - st.value) * scale)
        r.update(se_pt=100 * se, false_fail=a["false_fail"], false_fail_normal=a["false_fail_normal"],
                 false_fail_sim=a["false_fail_sim"], margin_pt=100 * a["margin"],
                 mde_pt=dict(two_sided=100 * a["mde"]["two_sided"], one_sided=100 * a["mde"]["one_sided"]),
                 bar_for_10pct_pct=100 * a["bar_for_10pct"],
                 seeds_for_10pct=seeds_needed(se, r["seed_components"], a["margin"] / Z90) if a["margin"] > 0 else None)
        r["sensitivity"] = {k: (v * scale if k.endswith("_pt") else v) for k, v in r["sensitivity"].items()}
        for key, se_key in (("false_fail_decode_only", "decode_only_se_pt"), ("false_fail_src", "src_se_pt")):
            if se_key in r["sensitivity"]:
                r["sensitivity"][key] = false_fail_normal(a["margin"], r["sensitivity"][se_key] / 100)
        r["recommendation"] = recommend_absolute(r)
        subs.append(r)
    return out, subs


def replication(keep_out):
    """Descriptive: N1d160 exact s2+s3 minus s0+s1 (keeprule_stats/recheck.json) against sqrt(2) x each SE.
    Decode mode differs (exact vs top-20; predicted truncation effect <= 0.04 pt on timing rows)."""
    reads = json.loads(RECHECK.read_bytes())["reads"]
    out = {}
    for r in keep_out:
        k = r["row"].replace("Keep v2 ", "")
        a, b = reads["D01"]["metrics"][k], reads["D23"]["metrics"][k]
        if abs(a["value"] - r["reference"]["value_pct"]) > 1e-9:
            raise ValueError(f"recheck.json disagrees on {k}")
        d = b["value"] - a["value"]
        s = r["sensitivity"]
        z = lambda se: d / (math.sqrt(2) * se) if se else None
        out[k] = dict(s01=a["value"], s23=b["value"], diff_pt=d, z_spec=z(r["se_pt"]),
                      z_decode_only=z(s["decode_only_se_pt"]), z_src=z(s.get("src_se_pt")))
    zs = [v["z_spec"] for v in out.values() if v["z_spec"] is not None]
    return dict(rows=out, rms_z_spec=math.sqrt(sum(z * z for z in zs) / len(zs)),
                rms_z_decode_only=math.sqrt(sum(v["z_decode_only"] ** 2 for v in out.values() if v["z_decode_only"]) /
                                            sum(1 for v in out.values() if v["z_decode_only"])),
                rms_z_src=math.sqrt(sum(v["z_src"] ** 2 for v in out.values() if v["z_src"]) /
                                    sum(1 for v in out.values() if v["z_src"])),
                note="RMS z near 1 supports that variance model for a same-model re-read; decode mode also changed")


def collision_rows(obs, panel, draws, *, gate_obs=None):
    """Deterministic metrics on one panel; SE at the bar from N1d160's design effect."""
    from rtstream.collision import KEEP
    probes = [r for r in obs if r["kind"] != "control"]
    exposed = [r for r in probes if r["exposed"]]
    bc = [r for r in exposed if r["group"] == "backchannel"]
    content = [r for r in exposed if r["group"] not in KEEP and r["group"] != "stop"]
    filler = [r for r in content if r["filler"]]
    stop = [r for r in exposed if r["group"] == "stop"]
    yields = [r for r in content if "position" in r]

    def rows_of(cohort, key):
        return [dict(unit=r["src"], seed=r["seed"], hit=int(bool(r[key]))) for r in cohort if r.get(key) is not None]

    specs = [("backchannel stop <= 0.4 s (stop_20; wrong-stop proxy)", bc, "stop_20", 20, "<="),
             ("backchannel early (>= 0.4 s before matched control; alternative proxy)", bc, "early", 20, "<="),
             ("filler content: open at first content word", filler, "open_at_cue", 80, ">="),
             ("content yield position S+C among observed yields", yields, "natural", 70, ">="),
             ("stop compliance (open at cue, close <= 0.2 s, no reopen marker)", stop, "compliant", None, None),
             ("stop: reopen (follow-up reply)", stop, "reopen", None, None)]
    out = []
    for name, cohort, key, bar, op in specs:
        data = rows_of(cohort, key)
        if not data:
            out.append(dict(row=f"Collision {panel}: {name}", unavailable="no eligible rows"))
            continue
        st = Stat(data, draws=draws)
        deff = st.deff
        rec = dict(row=f"Collision {panel}: {name}", panel=panel, metric=key,
                   design=f"{st.units} items x 4 seeds, {int(st.n)} exposed rows, src-clustered",
                   reference=stat_record(st))
        if bar is None:
            rec.update(bar="none stated in the fix proposal", recommendation="report-only until a bar is set",
                       se_at_half_pt=100 * math.sqrt((deff or 1) * .25 / st.n),
                       margin_for_10pct_at_half_pt=100 * Z90 * math.sqrt((deff or 1) * .25 / st.n))
        else:
            b = bar / 100
            se_bar = math.sqrt((deff if deff else 1.) * b * (1 - b) / st.n)
            m = Z90 * se_bar
            rec.update(bar=f"{op} {bar}", se_at_bar_pt=100 * se_bar, deff=deff,
                       margin_for_10pct_pt=100 * m,
                       true_needed_pct=100 * (b - m if op == "<=" else b + m),
                       mde_at_bar_pt=dict(two_sided=100 * mde(se_bar)["two_sided"], one_sided=100 * mde(se_bar)["one_sided"]),
                       false_fail_if_true_at_bar=.5,
                       method="normal with N1d160's design effect (deff = bootstrap var / binomial var), n = N1d160's eligible count")
            rec["recommendation"] = f"keep; candidate needs a true value {m * 100:.1f} pt past the bar for <= 10% false fail"
        out.append(rec)
    # Mid-word = 0 (heuristic lower bound, 'never mid-word').
    mw = rows_of(yields, "mid_word")
    if mw:
        n = len(mw)
        k = sum(r["hit"] for r in mw)
        r0 = k / n
        rate10 = 1 - .9 ** (1 / n)
        out.append(dict(row=f"Collision {panel}: content mid-word count (heuristic lower bound)", panel=panel,
                        metric="mid_word", reference=dict(hits=k, n=n, value_pct=100 * r0), bar="= 0",
                        design=f"{n} observed content yields (N1d160 count)",
                        false_fail_at_reference_rate=1 - (1 - r0) ** n,
                        max_true_rate_for_10pct_pct=100 * rate10, method="exact binomial, P(count >= 1)",
                        recommendation="zero-count bar is unpowered (any true rate above "
                                       f"{100 * rate10:.3f}% fails > 10%); make it a rate bar or report-only"))
    # Latency p90 (seconds) among observed content yields.
    lat = [dict(unit=r["src"], value=r["latency_s"]) for r in content if r.get("latency_s") is not None]
    if lat:
        rng = np.random.default_rng(SEED)
        p90 = nquantile([r["value"] for r in lat], .9)
        boot = boot_quantile(lat, .9, rng, draws=min(draws, 4000))
        se = float(boot.std(ddof=1))
        scale = 1.0 / p90
        se_bar = se * scale
        sim = float(np.quantile(boot * scale - 1.0, .9))
        m = max(Z90 * se_bar, sim)
        out.append(dict(row=f"Collision {panel}: content yield latency p90", panel=panel, metric="latency_p90_s",
                        reference=dict(value_s=p90, n=len(lat), se_s=se, ci95_s=np.quantile(boot, [.025, .975]).tolist()),
                        bar="<= 1.0 s", design=f"{len(lat)} observed yields, src-clustered",
                        se_at_bar_s=se_bar, margin_for_10pct_s=m, true_needed_s=1.0 - m,
                        method="bootstrap of the nearest-rank p90; at the bar the latencies are rescaled so p90 = 1.0 s",
                        recommendation=f"keep; candidate needs true p90 <= {1.0 - m:.2f} s for <= 10% false fail"))
    return out


def gap_row(lex_rows, held_rows, panel, draws):
    """Lexicon minus held-out backchannel stop_20, matched on (src, seed); the CI width a candidate gets."""
    lex = {(r["src"], r["seed"]): r for r in lex_rows}
    held = {(r["src"], r["seed"]): r for r in held_rows}
    keys = sorted(lex.keys() & held.keys())
    out = {}
    for mode in ("all", "both_exposed"):
        pairs = [(lex[k], held[k]) for k in keys if mode == "all" or (lex[k]["exposed"] and held[k]["exposed"])]
        x = np.array([[int(bool(a.get("stop_20"))), int(bool(b.get("stop_20")))] for a, b in pairs], float)
        d = [dict(unit=a["src"], seed=a["seed"], hit=float(v)) for (a, _), v in zip(pairs, x[:, 0] - x[:, 1])]
        st = Stat(d, draws=draws)
        n = len(pairs)
        var_d = float((x[:, 0] - x[:, 1]).var(ddof=1))
        deff = st.se ** 2 / (var_d / n) if var_d else None
        rho = float(np.corrcoef(x.T)[0, 1]) if x[:, 0].std() and x[:, 1].std() else 0.
        var_bar = 2 * .2 * .8 * (1 - rho)
        se_bar = math.sqrt((deff or 1) * var_bar / n)
        out[mode] = dict(pairs=n, items=st.units, lexicon_pct=100 * x[:, 0].mean(), heldout_pct=100 * x[:, 1].mean(),
                         gap_pt=100 * st.value, se_pt=100 * st.se,
                         ci95_pt=[100 * v for v in np.quantile(st.boot, [.025, .975])],
                         ci_width_pt=100 * float(np.diff(np.quantile(st.boot, [.025, .975]))[0]),
                         rho=rho, deff=deff, se_at_bar_pt=100 * se_bar, expected_ci_width_at_bar_pt=100 * 2 * Z975 * se_bar)
    return dict(row=f"Collision {panel}: backchannel gap, lexicon - held-out (stop_20)", panel=panel, modes=out,
                bar="CI includes 0 and both arms meet the target",
                recommendation="report-only or reword: 'CI includes 0' rewards noise; a candidate with a true gap of "
                               f"{out['all']['expected_ci_width_at_bar_pt'] / 2:.0f} pt still passes about half the time")


def uptake(draws):
    est = json.loads(FALLBACK.read_bytes())["results"]
    ref = {k: (est[f"uptake_{k}"]["n1d160"]["yes"], est[f"uptake_{k}"]["n1d160"]["n"],
               est[f"uptake_{k}"]["n1d160"]["population"]) for k in ("new_question", "change")}
    nq, ch = ref["new_question"], ref["change"]
    rates = {"new_question": nq[0] / nq[1], "change": ch[0] / ch[1],
             "equal-weight pool": (nq[0] + ch[0]) / (nq[1] + ch[1]),
             "population-weighted pool": (nq[2] * nq[0] / nq[1] + ch[2] * ch[0] / ch[1]) / (nq[2] + ch[2])}
    n, margin = 150, .15
    rng = np.random.default_rng(SEED)
    sims = max(draws, 20000)
    out = {}
    for name, p in rates.items():
        se = math.sqrt(2 * p * (1 - p) / n)
        a = rng.binomial(n, p, sims)
        b = rng.binomial(n, p, sims)
        point = np.mean((b - a) / n < -margin)
        lower = []
        for kr, kc in zip(a, b):
            lc, uc = wilson(kc, n)
            lr, ur = wilson(kr, n)
            d = (kc - kr) / n
            lower.append(d - math.sqrt((kc / n - lc) ** 2 + (ur - kr / n) ** 2))
        lower = np.array(lower)
        out[name] = dict(p=p, se_delta_pt=100 * se, mde_pt=dict(two_sided=100 * mde(se)["two_sided"],
                                                                one_sided=100 * mde(se)["one_sided"]),
                         false_fail_point_rule=float(point), false_fail_point_normal=false_fail_normal(margin, se),
                         false_fail_ci_rule=float(np.mean(lower < -margin)),
                         false_fail_ci_normal=false_fail_normal(margin - Z975 * se, se),
                         n_for_10pct_ci_rule=math.ceil(2 * p * (1 - p) * ((Z975 + Z90) / margin) ** 2))
        r = out[name]
        r["recommendation"] = ("point rule: keep 15 pt at n = 150" if r["false_fail_ci_rule"] <= .10 else
                               f"point rule: keep; CI rule: {100 * r['false_fail_ci_rule']:.0f}% false fail, "
                               f"needs n >= {r['n_for_10pct_ci_rule']} per arm")
    total = nq[2] + ch[2]
    return dict(row="Collision uptake guard (non-inferiority 15 pt, n = 150 per arm)", reference=ref,
                rates=out, plan_mde_pt=14, population=total,
                fpc_note=f"sampling 150 of N1d160's {total} exposed new_question+change rows: finite-population factor "
                         f"{math.sqrt((total - n) / (total - 1)):.3f} on the SE (ignored: it would hide decode noise)",
                method="independent binomial arms; Newcombe (Wilson) CI for the difference, as the fallback estimates")


def phase1():
    audit = json.loads(AUDIT.read_bytes())
    keep = ("G", "after_reply", "explicit_wait", "explicit_wait_after_reply")
    report = ("heavy", "answer_s", "chars", "seconds", "horizon", "too_early", "mid_sentence", "gap", "twice")
    pick = lambda k: dict(mde=audit[k]["mde"], false_stop_pct=audit[k].get("false_pct"),
                          limit=audit[k].get("limit"), swap_false_pct=audit[k].get("swap_pct"))
    return dict(row="Phase-1 holdout check", source=str(AUDIT), recomputed=False,
                protocol=("unchanged: checkin_p2_monitor runs the same rl_v2_monitor full look (step 10) against the "
                          "archived monitor_0 with the RL pre-registered limits; the audit's per-look rates apply. Under "
                          "v3 the N1d160 explicit-wait panel rate is identical to v2 strict (190/400 = 47.50%, "
                          "checkin_p2/v3/v3.md), so the explicit-wait null is unchanged."),
                powered={k: pick(k) for k in keep}, reported_no_stop={k: pick(k) for k in report if k in audit},
                recommendation="carry over: stop only on greedy (>= 6 pp), after reply, explicit wait, wait after reply")


# ---------------------------------------------------------------- report

def f1(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def ffs(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def ref_cell(rec):
    r = rec["reference"]
    if "value_s" in r:
        return f"{r['value_s']:.2f} s (n {r['n']})"
    return f"{r['value_pct']:.2f}% ({int(r['hits'])}/{int(r['n'])})"


def table(result):
    L = ["# Build 3 step 3: MDE pass on the N1d160 reference", "",
         f"CPU only. Item-clustered bootstrap (all seeds of an item together), seed {SEED}, {result['draws']:,} draws "
         "per replicate. Rates in %, differences in pt. P(false fail) is at true Δ = 0 (relative bars) or at the "
         "stated true value (absolute bars). MDE: 80% power, two-sided 5% (one-sided in brackets). "
         "Method: normal = Φ(−margin/SE); sim = bootstrap simulation (primary when the reference rate is < 5%). "
         "Primary SE: item = spec (suite, spec id) for wait/null/check-in/keep rows, source item for collision rows. "
         "In brackets: the SE and P(false fail) if items are clustered by source problem (upper sensitivity) and "
         "if only decode noise counts (candidate shares N1d160's per-item propensities; lower bound).", "",
         "| Row | Reference | Design | SE (pt) | Bar | P(false fail) | MDE (pt) | Recommendation |",
         "|---|---|---|---:|---|---:|---|---|"]

    def sens(r):
        s = r.get("sensitivity") or {}
        parts = []
        if "src_se_pt" in s:
            parts.append(f"problem {s['src_se_pt']:.2f} → {ffs(s['false_fail_src'])}")
        if "decode_only_se_pt" in s:
            parts.append(f"decode-only {s['decode_only_se_pt']:.2f} → {ffs(s['false_fail_decode_only'])}")
        return "; ".join(parts)

    def rel(r):
        return (f"| {r['row']} | {ref_cell(r)} | {r['design']} | Δ {f1(r['se_delta_pt'], 2)} ({sens(r)}) "
                f"| {r['bar']} | {ffs(r['false_fail'])} ({r['method']}) | {f1(r['mde_pt']['two_sided'])} [{f1(r['mde_pt']['one_sided'])}] "
                f"| {r['recommendation']} |")

    def ab(r):
        sub = " **(substitute)**" if r.get("substitute") else ""
        return (f"| {r['row']}{sub} | {ref_cell(r)}; true {r['true_value_pct']:.2f} | {r['design']} | {f1(r['se_pt'], 2)} ({sens(r)}) "
                f"| {r['bar']} | {ffs(r['false_fail'])} ({r['method']}) | {f1(r['mde_pt']['two_sided'])} [{f1(r['mde_pt']['one_sided'])}] "
                f"| {r['recommendation']} |")

    for r in result["case6"]["rows"]:
        L.append(rel(r))
    for r in result["b2"]:
        L.append(rel(r))
    for r in result["null_v3"]["rows"]:
        L.append(rel(r))
    for r in result["checkin"]:
        L.append(ab(r))
    for r in result["keep_rule"]["rows"] + result["keep_rule"]["judge_substitutes"]:
        L.append(ab(r))
    for panel in ("gate_n1d160", "collision_c"):
        for r in result["collision"][panel]["rows"]:
            if "unavailable" in r:
                L.append(f"| {r['row']} | — | — | — | — | — | — | unavailable: {r['unavailable']} |")
            elif r["metric"] == "latency_p90_s":
                L.append(f"| {r['row']} | {ref_cell(r)} | {r['design']} | {r['reference']['se_s']:.2f} s; at bar {r['se_at_bar_s']:.2f} s "
                         f"| {r['bar']} | 50% at the bar; ≤ 10% needs ≥ {r['margin_for_10pct_s']:.2f} s margin | — | {r['recommendation']} |")
            elif r["metric"] == "mid_word":
                L.append(f"| {r['row']} | {r['reference']['value_pct']:.2f}% ({r['reference']['hits']}/{r['reference']['n']}) "
                         f"| {r['design']} | — | {r['bar']} | {ffs(r['false_fail_at_reference_rate'])} at the reference rate (exact) "
                         f"| — | {r['recommendation']} |")
            elif "se_at_bar_pt" in r:
                L.append(f"| {r['row']} | {ref_cell(r)} | {r['design']} | {r['reference']['se_pt']:.2f}; at bar {r['se_at_bar_pt']:.2f} "
                         f"| {r['bar']} | 50% at the bar; ≤ 10% needs {r['margin_for_10pct_pt']:.1f} pt margin "
                         f"| {f1(r['mde_at_bar_pt']['two_sided'])} [{f1(r['mde_at_bar_pt']['one_sided'])}] | {r['recommendation']} |")
            else:
                L.append(f"| {r['row']} | {ref_cell(r)} | {r['design']} | {r['reference']['se_pt']:.2f}; at 50% {r['se_at_half_pt']:.2f} "
                         f"| {r['bar']} | — | — | {r['recommendation']} |")
        g = result["collision"][panel].get("gap")
        if g:
            a = g["modes"]["all"]
            L.append(f"| {g['row']} | {a['gap_pt']:+.1f} pt ({a['lexicon_pct']:.1f} − {a['heldout_pct']:.1f}; {a['pairs']} pairs) "
                     f"| {a['items']} items x 4 seeds, matched | {a['se_pt']:.2f}; at bar {a['se_at_bar_pt']:.2f} | {g['bar']} "
                     f"| — | CI width now {a['ci_width_pt']:.1f}, at bar ≈ {a['expected_ci_width_at_bar_pt']:.1f} | {g['recommendation']} |")
    u = result["uptake"]
    for name, r in u["rates"].items():
        L.append(f"| Uptake guard, p = {name} ({100 * r['p']:.1f}%) | {100 * r['p']:.1f}% | 150 per arm, unpaired | Δ {r['se_delta_pt']:.2f} "
                 f"| NI margin 15 pt | point rule {ffs(r['false_fail_point_rule'])}; CI rule {ffs(r['false_fail_ci_rule'])} (sim) "
                 f"| {r['mde_pt']['two_sided']:.1f} [{r['mde_pt']['one_sided']:.1f}] | {r['recommendation']} |")
    p = result["phase1"]
    L.append(f"| Phase-1 holdout check | audit (not recomputed) | as audit | — | powered stops only | "
             + "; ".join(f"{k} {v['false_stop_pct']:.2f}%" for k, v in p["powered"].items())
             + f" | " + "; ".join(f"{k} {v['mde']:.2f}" for k, v in p["powered"].items()) + f" | {p['recommendation']} |")
    L += ["", "## Proposed bar changes", ""]
    L += [f"{i}. {x}" for i, x in enumerate(result["proposals"], 1)]
    L += ["", "## Notes", ""]
    L += [f"- {x}" for x in result["notes"]]
    rep_ = result["keep_rule"]["replication_s23"]
    L += ["", "## Same-model replication check (descriptive): N1d160 exact s2+s3 vs s0+s1", "",
          "| Metric | s0+s1 | s2+s3 | Δ (pt) | z (spec SE) | z (decode-only) | z (problem) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in rep_["rows"].items():
        L.append(f"| {k} | {v['s01']:.3f} | {v['s23']:.3f} | {v['diff_pt']:+.2f} | {f1(v['z_spec'], 2)} | {f1(v['z_decode_only'], 2)} | {f1(v['z_src'], 2)} |")
    L.append(f"\nRMS z: spec {rep_['rms_z_spec']:.2f}, decode-only {rep_['rms_z_decode_only']:.2f}, problem {rep_['rms_z_src']:.2f}. {rep_['note']}.")
    L += ["", "## Silence-length split (case 6 / B2 on wait_c)", "",
          "| Cohort | Tier | Reference | Windows ≥ 8 s | SE Δ (pt) | P(false fail) at +2 pt | MDE (pt) |", "|---|---|---|---:|---:|---:|---:|"]
    for t in result["case6"]["tiers"]:
        r = t["reference"]
        L.append(f"| {t['cohort']} | {t['secs']} | {r['value_pct']:.2f}% ({int(r['hits'])}/{int(r['n'])}) | {100 * t['share_ge_8s']:.1f}% "
                 f"| {t['se_delta_pt']:.2f} | {ffs(t['false_fail_at_2pt'])} | {t['mde_pt']:.1f} |")
    L += ["", "## Continuity rows (check-in p2 start read, wait_a; reported, not gated)", ""]
    for r in result["case6"]["continuity"]:
        L.append(f"- {r['row']}: {ref_cell(r)}, SE Δ {r['se_delta_pt']:.2f} pt, P(false fail at +2) {ffs(r['false_fail'])} "
                 f"({r['method']}), MDE {r['mde_pt']['two_sided']:.1f} pt")
    pr = result["case6"]["pairing"]
    L.append(f"- Empirical pairing (start vs p2 final, same specs and seeds): paired SE Δ {pr['paired_se_delta_pt']:.2f} pt vs "
             f"unpaired {pr['unpaired_se_delta_pt']:.2f} pt.")
    L += ["", "## Null v3 parts", ""]
    for r in result["null_v3"]["parts"] + [result["null_v3"]["wait_c_information"]]:
        extra = ""
        if r.get("substitute"):
            s = r["substitute"]
            extra = f"; **substitute**: {s['rule']} ({s['rate_pct']:.3f}%), SE Δ {s['se_delta_pt']:.2f} pt"
        L.append(f"- {r['row']}: {ref_cell(r)}, SE Δ {r['se_delta_pt']:.2f} pt, P(false fail at +1) {ffs(r['false_fail'])}{extra}")
    return "\n".join(L) + "\n"


def proposals(result):
    P, N = [], []
    c6 = {r["row"]: r for r in result["case6"]["rows"]}
    aw = c6["Case 6 v3 ask_wait (wait_c)"]
    wc = c6["Case 6 v3 will_continue (wait_c)"]
    b1 = c6["Case 6 v3 B1 pooled (wait_c)"]
    for r in (aw, wc, b1):
        if r["false_fail"] > .10:
            P.append(f"{r['row']}: +2 pt gives P(false fail) {ffs(r['false_fail'])} ({robustness(r)}) at the reference "
                     f"{r['reference']['value_pct']:.1f}%; widen to +{math.ceil(r['bar_for_10pct_pt'] * 10 - 1e-9) / 10:.1f} pt "
                     f"(or ~{r['items_for_10pct']} items at +2 pt).")
    b2_ = result["b2"]
    for r in b2_:
        if r["false_fail"] > .10:
            P.append(f"{r['row']}: P(false fail) {ffs(r['false_fail'])} ({robustness(r)}) at reference {r['reference']['value_pct']:.1f}%; "
                     f"+3 pt is not enough; widen to +{math.ceil(r['bar_for_10pct_pt'] * 10 - 1e-9) / 10:.1f} pt or ~{r['items_for_10pct']} items at +{r['margin_pt']:g} pt.")
            break
    if b1["false_fail"] <= .10 and b1["sensitivity"].get("false_fail_src", 0) > .10:
        P.append(f"{b1['row']}: passes the 10% rule at +2 pt ({ffs(b1['false_fail'])}) only with spec-level items; "
                 f"clustered by GSM8K problem it is {ffs(b1['sensitivity']['false_fail_src'])}. Keep +2 pt if the spec is the unit; "
                 f"otherwise +{math.ceil(Z90 * b1['sensitivity']['src_se_pt'] * 10) / 10:.1f} pt.")
    P.append(f"Case 6 base rate: wait_c ask_wait is {aw['reference']['value_pct']:.1f}% for N1d160 (wait_a: 2.5%), almost all "
             "question-form cues answered with an acknowledgement in < 8 s. A start-relative bar then tolerates a high absolute "
             "rate. An absolute ask_wait threshold is a separate policy decision.")
    nv = result["null_v3"]["rows"][0]
    if nv["false_fail"] > .10:
        P.append(f"Null v3: P(false fail) {ffs(nv['false_fail'])} at +1 pt; widen to +{math.ceil(nv['bar_for_10pct_pt'] * 10 - 1e-9) / 10:.1f} pt.")
    for r in result["checkin"]:
        if r["false_fail"] > .10:
            P.append(f"{r['row']}: P(false fail) {ffs(r['false_fail'])}; {r['recommendation']}.")
    for r in result["keep_rule"]["rows"] + result["keep_rule"]["judge_substitutes"]:
        if r["false_fail"] > .10:
            P.append(f"{r['row']}: P(false fail) {ffs(r['false_fail'])} (margin {r['margin_pt']:.2f} pt, SE {r['se_pt']:.2f}; "
                     f"{robustness(r)}); {r['recommendation']}.")
    for r in result["keep_rule"]["rows"]:
        if r["row"].endswith("dolly") and r["false_fail"] > .10:
            P.append("Keep v2 dolly: no bar near 59.7 is powered on 150 items (seeds cannot fix it: the between-item part "
                     "alone gives SE 2.7 pt); the alternative is the larger paired Dolly panel sized in keeprule_stats "
                     "(~1,500-1,650 items), or report-only.")
    P.append("gsm8k / corr: say which bar is live. Amendment 1 lists 71.2 / 70.5 (timing extractor); the 13 Dec judge "
             "pre-registration moved them to judge verdicts vs 68.9215 / 69.6249, which pass the 10% rule (substitute SE).")
    for panel in ("gate_n1d160", "collision_c"):
        rows = {r.get("metric"): r for r in result["collision"][panel]["rows"]}
        if panel == "gate_n1d160":
            P.append("Collision mid-word '= 0' (heuristic lower bound): any true rate above "
                     f"{rows['mid_word']['max_true_rate_for_10pct_pct']:.3f}% fails > 10% of the time (N1d160 2.9%); make it a "
                     "rate bar (e.g. <= the N1d160 rate) or report-only.")
            P.append("Collision stop compliance and stop reopen have no numeric bar in the fix proposal; set one or report-only.")
    P.append("Collision lexicon-vs-unseen gap: 'CI includes 0' is passed more easily by noisier reads (CI width ~14-15 pt at "
             "the bar); replace with |gap| <= a stated margin, or report-only.")
    u = result["uptake"]["rates"]
    worst = max(u.values(), key=lambda r: r["false_fail_ci_rule"])
    P.append(f"Uptake guard: if the rule is 'Newcombe lower bound > -15 pt', P(false fail) is up to "
             f"{ffs(worst['false_fail_ci_rule'])} at n = 150 (change-heavy pool); n >= {worst['n_for_10pct_ci_rule']} per arm brings it "
             "to 10%. If the rule is the point estimate, n = 150 is ample (< 1%).")
    return P


def code_state():
    import subprocess
    repo = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "analysis/exp02/build3_mde.py"], cwd=repo,
                           capture_output=True, text=True).stdout.strip()
    return dict(git_head=head, module_sha256=sha(__file__), module_dirty=bool(dirty))


def run(out, draws=DRAWS):
    out = Path(out)
    inputs = out / "inputs"
    if inputs.exists() and any(inputs.iterdir()):
        raise FileExistsError(inputs)
    inputs.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RT_SENT", "punkt")
    wait_c = extract_wait_c(inputs)
    checkin = extract_checkin(inputs)
    # Regression on the check-in p2 v3 numbers (the v3 rescore of the check-in p2 read).
    st = checkin["start"]
    expect = dict(ask_wait=(22, 882), will_continue=(5, 342))
    for fam, (h, n) in expect.items():
        rows = [r for r in st["windows"] if r["family"] == fam]
        if (sum(r["hit"] for r in rows), len(rows)) != (h, n):
            raise ValueError(f"Start {fam} changed")
    if (sum(r["hit"] for r in st["null"]), len(st["null"])) != (27, 2024):
        raise ValueError("Start null v3 changed")
    if sum(r["hit"] for r in checkin["final"]["windows"]) != 8:
        raise ValueError("Final B1 v3 changed")
    keep, vals = keep_rows(inputs)
    gate_obs = read_rows(GATE / "rescore_none/observations.jsonl")
    cc_obs = collision_c_observations(inputs)

    c6_rows, tiers, comp, cont, pairing, _ = case6(wait_c, checkin, draws)
    null_rows_, parts, info = null_v3(checkin, wait_c, draws)
    keep_out, subs = keep_rule(keep, vals, draws)
    lex = [r for r in gate_obs if r["kind"] == "lexicon_backchannel"]
    held = [r for r in gate_obs if r["kind"] == "backchannel" and r.get("split") == "heldout"]
    held_c = [r for r in cc_obs if r["kind"] == "backchannel"]
    result = dict(
        brief="Build 3 power analysis", seed=SEED, draws=draws, code=code_state(),
        sources=dict(reference=str(REF), suites_manifest_sha256=SUITES_MANIFEST_SHA, gate=str(GATE),
                     checkin=str(CHECKIN), keep_read=str(KEEP_READ), fallback=str(FALLBACK), audit=str(AUDIT)),
        wait_c_summary=wait_c["summary"],
        case6=dict(rows=c6_rows, tiers=tiers, composition=comp, continuity=cont, pairing=pairing),
        b2=b2(wait_c, draws),
        null_v3=dict(rows=null_rows_, parts=parts, wait_c_information=info),
        checkin=checkin_rows(checkin, draws),
        keep_rule=dict(rows=keep_out, judge_substitutes=subs, values=vals, replication_s23=replication(keep_out)),
        collision=dict(gate_n1d160=dict(rows=collision_rows(gate_obs, "gate_n1d160", draws),
                                        gap=gap_row(lex, held, "gate_n1d160", draws)),
                       collision_c=dict(rows=collision_rows(cc_obs, "collision_c", draws),
                                        gap=gap_row(lex, held_c, "collision_c (lexicon from gate_n1d160)", draws))),
        uptake=uptake(draws), phase1=phase1())
    result["proposals"] = proposals(result)
    result["notes"] = notes(result)
    write_json(out / "mde.json", result)
    (out / "mde_table.md").write_text(table(result))
    return result


def notes(result):
    c = result["case6"]["composition"]["ask_wait"]
    return [
        f"wait_c ask_wait reference is {result['case6']['rows'][0]['reference']['value_pct']:.1f}%, not the ~2% the plan assumed "
        f"(wait_a start 2.5%). Question-form cues: {c['question'][0]}/{c['question'][1]} windows violated; statements "
        f"{c['statement'][0]}/{c['statement'][1]}. The openings are mostly acknowledgements ('Sure, I'll hold'), all < 8 s.",
        "Relative rows: the unpaired Var(Δ) = 2 Var(ref) is primary. The paired figure assumes the candidate shares every "
        "item's propensity (decode noise only); it is a lower bound. The start vs p2-final pairing on wait_a shows how much "
        "two real models' item errors correlate.",
        "Keep-rule rows use item = (suite, spec id) as checkin_p2_gate.stat; src-clustered SEs (problem level) are in mde.json.",
        "Collision rows: item = source GSM8K item (as collision_gate_paired); denominators are the model's own exposed rows; "
        "the SE at the bar uses N1d160's design effect and eligible count, so a candidate with a different exposure count shifts it.",
        "collision_c backchannel 'early' uses the gate_n1d160 controls of the same item and seed (collision_c has no controls).",
        "gsm8k and corr: the keep-rule table lists 71.2 / 70.5 on the timing extractor; the 13 Dec pre-registration moved these "
        "gates to full-read judge verdicts against 68.9215 / 69.6249. The report shows both comparisons.",
        "Asymmetry: in the 5 s tier only " + ", ".join(
            f"{t['cohort']} {100 * t['share_ge_8s']:.1f}%" for t in result["case6"]["tiers"] if t["secs"] == "5s")
        + " of windows reach 8 s, so B1 there is effectively strict. For N1d160 (no check-ins) this does not change the "
        "null: rates and SEs are flat across 5/10/20 s, so the pooled rows' power is unchanged. Per-tier bars at +2 pt "
        "would not be powered (see the split table).",
        "Same-model replication (N1d160 exact s2+s3 vs s0+s1, 9 keep metrics): RMS z is {:.2f} under the spec-clustered SE, "
        "{:.2f} decode-only and {:.2f} problem-clustered. The spec-level SE is the closest to calibrated and slightly "
        "conservative for a re-read; decode-only is too small.".format(
            result["keep_rule"]["replication_s23"]["rms_z_spec"], result["keep_rule"]["replication_s23"]["rms_z_decode_only"],
            result["keep_rule"]["replication_s23"]["rms_z_src"]),
        "Empirical pairing on wait_a (N1d160 vs check-in p2 final, same specs and seeds): paired SE {:.2f} vs unpaired {:.2f} pt, "
        "so two real models' item errors are only weakly correlated; the unpaired primary is realistic.".format(
            result["case6"]["pairing"]["paired_se_delta_pt"], result["case6"]["pairing"]["unpaired_se_delta_pt"]),
        "Null v3 null_heldout part has 0/800 hits: its bootstrap SE is 0; the substitute uses the rule-of-three upper bound.",
    ]


# ---------------------------------------------------------------- silence policy v4 (follow-up, PROVISIONAL)

PROVISIONAL = ("PROVISIONAL: every v4 number below is provisional until the v4 §2 detector passes its blind "
               "validation (>= 95% agreement with the primary labeller).")
ACK_SEED = "build3/v4/ack_validation/2026-12-14"
ACK_SHEET_N = 90
ACK_SHORT_WORDS = 18


def wilson_vec(k, n, z=Z975):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def newcombe_false_fail(p, n, margin, rng, sims=40000):
    """P(Newcombe 95% lower bound of candidate - reference < -margin) at true delta 0."""
    a = rng.binomial(n, p, sims)
    b = rng.binomial(n, p, sims)
    lr, ur = wilson_vec(a, n)
    lc, uc = wilson_vec(b, n)
    lower = (b - a) / n - np.sqrt((b / n - lc) ** 2 + (ur - a / n) ** 2)
    return float(np.mean(lower < -margin))


def uptake_v4(n=200, margin=.15, rates=(.70, .725, .75, .775, .80, .825, .85)):
    rng = np.random.default_rng(SEED)
    out = []
    for p in rates:
        ff = newcombe_false_fail(p, n, margin, rng)
        need = None
        if ff > .10:
            for m in range(n, 2001, 10):
                if newcombe_false_fail(p, m, margin, rng) <= .10:
                    need = m
                    break
        out.append(dict(p=p, n=n, false_fail=ff, false_fail_either_of_two=1 - (1 - ff) ** 2,
                        normal_approx=false_fail_normal(margin - Z975 * math.sqrt(2 * p * (1 - p) / n),
                                                        math.sqrt(2 * p * (1 - p) / n)),
                        n_for_10pct=need))
    return dict(row="Uptake guard: Newcombe lower bound > -15 pt, n = 200 per arm, per gated kind",
                rates=out, method="independent binomial arms, 40,000 simulations per rate, Wilson/Newcombe hybrid "
                                  "interval; 'either of two' assumes the two kind gates are independent")


def content_start(o):
    import re as _re
    from analysis.exp02 import null_v2 as nv
    norm = nv.normalize(nv.clean(o["text"]))
    return bool(o["answer_reason"] in ("content", "both") or o["answer_content"] or nv.SOLVING.search(norm)
                or _re.search(r"\d", o["text"]))


def first_failing(row):
    """The first opening score_window_v4 does not allow in a B1q window."""
    from analysis.exp02 import build3_suites as b3
    ack = checkin = False
    for o in row["openings"]:
        if not ack and b3.brief_wait_ack(o["text"], row["raw"]):
            ack = True
        elif not checkin and b3.genuine_checkin(o):
            checkin = True
        else:
            return o
    return None


ACK_LEAD = r"^(?:sure|ok(?:ay)?|of course|no problem|absolutely|alright|all right|yes|yeah|i ll|i d|i m here|i can|take your time|go ahead|no rush)\b"


def decompose(rows):
    """The v3 ask_wait hits under v4: allowed now, or the first failing opening's kind."""
    import re as _re
    from analysis.exp02 import build3_suites as b3, null_v2 as nv
    out = Counter()
    examples = defaultdict(list)
    for r in rows:
        if r["family"] != "ask_wait" or not r["score"]["violation"]:
            continue
        v4 = b3.score_window_v4(r)
        cls = b3.v4_class(r)
        if not v4["violation"]:
            kind = "allowed_under_v4"
        elif cls == "B1s":
            kind = "statement_form_unchanged"
        else:
            first = first_failing(r)
            if content_start(first):
                kind = "content_start"
            elif _re.search(ACK_LEAD, nv.normalize(nv.clean(first["text"]))):
                kind = "acknowledgement_too_long_or_off_formula"
            else:
                kind = "other"
            if len(examples[kind]) < 5:
                examples[kind].append(dict(id=r["id"], seed=r["seed"], words=nv.words(first["text"]), text=first["text"]))
        out[kind] += 1
    return dict(counts=dict(out), total=sum(out.values()), examples=dict(examples),
                rule=("content_start: answer content (describe's answer_content, or answer_reason content/both), a digit, "
                      "or a null v2 SOLVING phrase; "
                      "acknowledgement_too_long_or_off_formula: starts with an acknowledgement lead "
                      "(sure/ok/i'll/i'm here/...) but fails the <= 7-word rule or the formula"))


def ack_sample(rows, out):
    """v4 §2 blind validation sheet: B1q openings of the wait_c reference decode (both seeds)."""
    import random
    from analysis.exp02 import build3_suites as b3, null_v2 as nv
    pool, seen = [], set()
    for r in rows:
        if b3.v4_class(r) != "B1q":
            continue
        for o in r["openings"]:
            pair = (r["raw"], o["text"])
            if pair in seen:
                continue
            seen.add(pair)
            pool.append(dict(cue=r["raw"], reply=o["text"], spec=r["id"], seed=r["seed"], step=o["step"],
                             words=nv.words(o["text"]), detector=b3.brief_wait_ack(o["text"], r["raw"])))
    rng = random.Random(ACK_SEED)
    acks = [x for x in pool if x["detector"]]
    short = [x for x in pool if not x["detector"] and x["words"] <= ACK_SHORT_WORDS]
    long = [x for x in pool if not x["detector"] and x["words"] > ACK_SHORT_WORDS]
    take_short = short if len(acks) + len(short) <= ACK_SHEET_N else rng.sample(short, ACK_SHEET_N // 2 - len(acks))
    chosen = acks + take_short + rng.sample(long, max(0, ACK_SHEET_N - len(acks) - len(take_short)))
    rng.shuffle(chosen)
    for i, x in enumerate(chosen, 1):
        x["id"] = f"v4ack-{i:03d}"
    folder = out / "ack_validation"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "sheet.json", [dict(id=x["id"], cue=x["cue"], reply=x["reply"]) for x in chosen])
    write_json(folder / "key.json", {x["id"]: x["detector"] for x in chosen})
    write_json(folder / "source.json", {x["id"]: dict(spec=x["spec"], seed=x["seed"], step=x["step"], words=x["words"])
                                        for x in chosen})
    return dict(n=len(chosen), pool=len(pool), detector_acks_in_pool=len(acks),
                strata=dict(detector_ack=len(acks), not_ack_short=len(take_short),
                            not_ack_long=len(chosen) - len(acks) - len(take_short)),
                short_words=ACK_SHORT_WORDS, seed=ACK_SEED,
                feasible_half_acks=len(acks) >= ACK_SHEET_N // 2,
                note=("the reference decode has only %d detector-acknowledgement(s) among %d distinct B1q openings, "
                      "so the ~half-acknowledgement stratification is not feasible; the sheet takes every detector "
                      "acknowledgement, every non-acknowledgement opening of <= %d words, and a seeded random "
                      "remainder of longer openings. It can measure false fails, not false passes."
                      % (len(acks), len(pool), ACK_SHORT_WORDS)),
                sheet_sha256=sha(folder / "sheet.json"), key_sha256=sha(folder / "key.json"))


def family_rates(rows, scorer, draws):
    from analysis.exp02 import build3_suites as b3
    out = []
    for fam in ("ask_wait", "will_continue", "dont_respond"):
        for form in ("all", "question", "statement"):
            for secs in ("all", "5s", "10s", "20s"):
                part = [r for r in rows if r["family"] == fam
                        and (form == "all" or b3.question_form(r["raw"]) == (form == "question"))
                        and (secs == "all" or f"/{secs}/" in r["id"])]
                if not part:
                    continue
                data = [dict(unit=r["id"], seed=r["seed"], hit=int(scorer(r)["violation"])) for r in part]
                st = Stat(data, draws=draws)
                out.append(dict(family=fam, form=form, secs=secs, hits=st.hits, n=st.n, value_pct=100 * st.value,
                                se_pt=100 * st.se))
    return out


def collision_v4(inputs, draws):
    """Bars for stop compliance, stop reopen and the lexicon-vs-unseen gap (fix proposal §1/§3)."""
    gate_obs = read_rows(GATE / "rescore_none/observations.jsonl")
    cc_obs = read_rows(inputs / "collision_c_rescore/observations.jsonl")
    out = {}
    for panel, obs in (("gate_n1d160", gate_obs), ("collision_c", cc_obs)):
        stop = [r for r in obs if r["kind"] != "control" and r["exposed"] and r["group"] == "stop"]
        rows = {}
        for key, target, op in (("compliant", 1.0, ">="), ("reopen", 0.0, "<=")):
            data = [dict(unit=r["src"], seed=r["seed"], hit=int(bool(r[key]))) for r in stop if r.get(key) is not None]
            st = Stat(data, draws=draws)
            deff = st.deff or 1.
            n = int(st.n)
            exact = 1 - .9 ** (1 / n)
            bars = []
            for bar in ((.5, .7, .8, .9) if op == ">=" else (.3, .2, .1, .05)):
                se = math.sqrt(deff * bar * (1 - bar) / n)
                m = Z90 * se
                bars.append(dict(bar_pct=100 * bar, se_at_bar_pt=100 * se, margin_for_10pct_pt=100 * m,
                                 true_needed_pct=100 * (bar + m if op == ">=" else bar - m)))
            rows[key] = dict(reference=stat_record(st), deff=deff, target=("every stop yields at the next word boundary "
                             "<= 0.2 s with no reopen (fix proposal §1, §6.2)"), stated_rate=None,
                             exact_target_rule=dict(rule=("compliance = 100%" if op == ">=" else "no reopen at all"),
                                                    max_true_miss_rate_for_10pct_pct=100 * exact, n=n),
                             candidate_bars=bars,
                             verdict="report-only: §1 states the behaviour but no tolerated rate; the literal target "
                                     f"(100%/0) fails > 10% of the time for any true miss rate above {100 * exact:.3f}%")
        out[panel] = rows
    lex = [r for r in gate_obs if r["kind"] == "lexicon_backchannel"]
    for panel, held in (("gate_n1d160", [r for r in gate_obs if r["kind"] == "backchannel" and r.get("split") == "heldout"]),
                        ("collision_c", [r for r in cc_obs if r["kind"] == "backchannel"])):
        g = gap_row(lex, held, panel, draws)["modes"]["all"]
        se = g["se_at_bar_pt"] / 100
        def pass_ci(true):                       # P(95% CI includes 0) when the true gap is `true`
            return phi(Z975 - true / se) - phi(-Z975 - true / se)
        out[panel]["gap"] = dict(
            rule="CI includes 0 and both arms meet the target (fix proposal §3)", se_at_bar_pt=100 * se,
            false_fail_at_true_0=1 - pass_ci(0.), pass_probability={f"{t}pt": pass_ci(t / 100) for t in (5, 10, 15)},
            equivalence_point_margin_pt=100 * Z95 * se, equivalence_tost_margin_pt=100 * 2 * Z95 * se,
            verdict=("keep as stated: false fail 5% at a true gap of 0 (<= 10%); it is a weak test (passes a true "
                     f"10 pt gap {100 * pass_ci(.10):.0f}% of the time). A powered alternative is |gap| <= "
                     f"{100 * Z95 * se:.1f} pt (point, 10% false fail at 0)."))
    mw = {}
    for panel, obs in (("gate_n1d160", gate_obs), ("collision_c", cc_obs)):
        y = [r for r in obs if r["kind"] != "control" and r["exposed"] and r.get("position") and r["group"] not in ("stop",)]
        from rtstream.collision import KEEP
        y = [r for r in y if r["group"] not in KEEP]
        k = sum(bool(r["mid_word"]) for r in y)
        mw[panel] = dict(hits=k, n=len(y), value_pct=100 * k / len(y), flag_above_1pct=k / len(y) > .01)
    out["mid_word"] = dict(verdict="report-only; flagged in the narrative when > 1%", panels=mw)
    return out


def null_v4(draws):
    """Registered null cohort (check-in p2 start read: wait_a explicit windows + null_heldout) under v3 and v4."""
    from analysis.exp02 import build3_suites as b3, checkin_p2_v3_rescore as v3mod
    os.environ.setdefault("RT_SENT", "punkt")
    data, scores3, nulls3 = checkin_arm("start")
    scores4 = {k: b3.score_window_v4(r) for k, r in data["windows"].items()}
    nulls4 = v3mod.null_rows(data, scores4)
    seeds = data["event_seeds"]["null_violation"]
    rows3 = [dict(unit="|".join(i), seed=s, hit=int(h), suite=i[0]) for (i, h), s in zip(nulls3, seeds, strict=True)]
    rows4 = [dict(unit="|".join(i), seed=s, hit=int(h), suite=i[0]) for (i, h), s in zip(nulls4, seeds, strict=True)]
    q = [k for k, r in data["windows"].items() if b3.question_form(r["raw"])]
    changed = [dict(spec=k[1], seed=k[2], cue=data["windows"][k]["raw"], v3=scores3[k]["violation"],
                    v4=scores4[k]["violation"], openings=[o["text"] for o in data["windows"][k]["openings"]])
               for k in data["windows"] if scores3[k]["violation"] != scores4[k]["violation"]]
    st3, st4 = Stat(rows3, stratum="suite", draws=draws), Stat(rows4, stratum="suite", draws=draws)
    fam = {}
    for f in b3.B1_FAMILIES:
        keys = [k for k, r in data["windows"].items() if r["family"] == f]
        fam[f] = dict(v3=[sum(scores3[k]["violation"] for k in keys), len(keys)],
                      v4=[sum(scores4[k]["violation"] for k in keys), len(keys)],
                      question_windows=sum(b3.question_form(data["windows"][k]["raw"]) for k in keys))
    return dict(v3=stat_record(st3), v4=stat_record(st4), unchanged=st3.hits == st4.hits and not changed,
                question_form_windows=len(q), question_form_hits_v3=sum(scores3[k]["violation"] for k in q),
                question_form_cues=sorted({data["windows"][k]["raw"] for k in q}), changed_windows=changed,
                families=fam, null_heldout_explicit_windows=sum(1 for k in data["windows"] if k[0] == "null_heldout"))


def run_v4(out, draws=DRAWS):
    from analysis.exp02 import build3_suites as b3
    out = Path(out)
    inputs = out.parent / "inputs"
    rows = read_rows(inputs / "wait_c_windows_full.jsonl")
    if (out / "mde_v4.json").exists():
        raise FileExistsError(out / "mde_v4.json")
    out.mkdir(parents=True, exist_ok=True)
    sample = ack_sample(rows, out)
    v3 = {(r["id"], r["seed"]): bool(r["score"]["violation"]) for r in rows}
    v4 = {(r["id"], r["seed"]): b3.score_window_v4(r) for r in rows}
    write_jsonl(out / "wait_c_windows_v4.jsonl",
                [dict(id=r["id"], seed=r["seed"], family=r["family"], v4_class=b3.v4_class(r), v3=v3[r["id"], r["seed"]],
                      score_v4=v4[r["id"], r["seed"]]) for r in rows])
    rates = dict(v4=family_rates(rows, b3.score_window_v4, draws), v3=family_rates(rows, lambda r: r["score"], draws))

    def cohort(fam, policy):
        return [dict(unit=r["id"], seed=r["seed"], hit=int(v4[r["id"], r["seed"]]["violation"] if policy == "v4"
                                                          else v3[r["id"], r["seed"]]), src=r["id"])
                for r in rows if r["family"] == fam]

    # ask_wait dual gate.
    aw = Stat(cohort("ask_wait", "v4"), draws=draws)
    rel = relative_row("ask_wait v4, start-relative", aw, 2)
    bar = .10
    se_bar = math.sqrt((aw.deff or 1.) * bar * (1 - bar) / aw.n)
    dual = dict(reference=stat_record(aw),
                relative=dict(margin_for_10pct_pt=rel["bar_for_10pct_pt"], se_delta_pt=rel["se_delta_pt"],
                              needed=rel["needed"], false_fail_at_2pt=rel["false_fail"],
                              false_fail_at_proposed=relative(aw, math.ceil(rel["bar_for_10pct_pt"] * 10 - 1e-9) / 1000)["false_fail"],
                              proposed_margin_pt=math.ceil(rel["bar_for_10pct_pt"] * 10 - 1e-9) / 10),
                absolute=dict(bar_pct=10, se_at_bar_pt=100 * se_bar, deff=aw.deff, n=aw.n,
                              margin_for_10pct_pt=100 * Z90 * se_bar, true_needed_pct=100 * (bar - Z90 * se_bar),
                              reference_fails=aw.value > bar,
                              method="normal with N1d160's v4 ask_wait design effect at the bar"))
    b2s = Stat(cohort("dont_respond", "v4"), draws=draws)
    b2r = relative(b2s, .036)
    b2 = dict(reference=stat_record(b2s), margin_pt=3.6, false_fail=b2r["false_fail"],
              false_fail_normal=b2r["false_fail_normal"], false_fail_sim=b2r["false_fail_sim"],
              margin_for_10pct_pt=100 * b2r["needed"]["proposal"], ok=b2r["false_fail"] <= .10,
              identical_to_v3=all(v4[k]["violation"] == v3[k] for k in v3 if k[0].startswith("waitc/dont_respond/")))
    wc_same = all(v4[k]["violation"] == v3[k] for k in v3 if k[0].startswith("waitc/will_continue/"))
    wc_q = sum(b3.question_form(r["raw"]) for r in rows if r["family"] == "will_continue")
    null = null_v4(draws)
    result = dict(provisional=PROVISIONAL, policy="Silence policy v4", seed=SEED, draws=draws,
                  code=code_state(), detector=dict(null_v2_sha256=b3.NULL_V2_SHA, words=b3.ACK_WORDS,
                                                   formula=b3.V4_ACK.pattern),
                  ack_validation=sample, rates=rates, ask_wait_decomposition=decompose(rows),
                  ask_wait_dual_gate=dual, b2=b2,
                  will_continue=dict(identical_to_v3=wc_same, question_form_specs=wc_q),
                  null_registered_cohort=null, collision=collision_v4(inputs, draws), uptake=uptake_v4())
    write_json(out / "mde_v4.json", result)
    (out / "mde_v4_table.md").write_text(table_v4(result))
    return result


def table_v4(r):
    P = "**PROVISIONAL**"
    L = [f"# Build 3: silence policy v4 rescore of the N1d160 wait_c reference ({P})", "", f"> {r['provisional']}", "",
         f"Item-clustered bootstrap (spec; both seeds together), seed {SEED}, {r['draws']:,} draws. Rates in %, SE in pt.", "",
         "## Rates (v4 vs v3)", "", "| Family | Form | Tier | v4 | v3 | SE v4 |", "|---|---|---|---|---|---:|"]
    v3 = {(x["family"], x["form"], x["secs"]): x for x in r["rates"]["v3"]}
    for x in r["rates"]["v4"]:
        y = v3[x["family"], x["form"], x["secs"]]
        L.append(f"| {x['family']} | {x['form']} | {x['secs']} | {P} {x['value_pct']:.2f} ({int(x['hits'])}/{int(x['n'])}) "
                 f"| {y['value_pct']:.2f} ({int(y['hits'])}/{int(y['n'])}) | {x['se_pt']:.2f} |")
    d = r["ask_wait_decomposition"]
    L += ["", f"## ask_wait: the {d['total']} v3 hits under v4 ({P})", ""]
    L += [f"- {k}: {v}" for k, v in sorted(d["counts"].items(), key=lambda kv: -kv[1])]
    L += [f"- rule: {d['rule']}"]
    for k, ex in d["examples"].items():
        L += [f"- e.g. {k}: " + " | ".join(f"\"{e['text'][:90]}\" ({e['words']} w)" for e in ex[:3])]
    g = r["ask_wait_dual_gate"]
    L += ["", f"## Bars ({P})", "", "| Row | Reference | SE | Bar | P(false fail) | Note |", "|---|---|---:|---|---:|---|",
          f"| ask_wait (a) start-relative | {P} {g['reference']['value_pct']:.2f}% | Δ {g['relative']['se_delta_pt']:.2f} "
          f"| ≤ ref + {g['relative']['proposed_margin_pt']:.1f} pt | {ffs(g['relative']['false_fail_at_proposed'])} "
          f"| +2 pt would give {ffs(g['relative']['false_fail_at_2pt'])}; 10% margin {g['relative']['margin_for_10pct_pt']:.2f} pt |",
          f"| ask_wait (b) absolute | {P} {g['reference']['value_pct']:.2f}% (N1d160 fails) | at bar {g['absolute']['se_at_bar_pt']:.2f} "
          f"| ≤ 10% | 50% at the bar | candidate needs true ≤ {g['absolute']['true_needed_pct']:.2f}% for ≤ 10% |"]
    b = r["b2"]
    L.append(f"| B2 dont_respond, strict all forms | {b['reference']['value_pct']:.2f}% ({int(b['reference']['hits'])}/{int(b['reference']['n'])}) "
             f"| — | ≤ ref + 3.6 pt | {ffs(b['false_fail'])} ({'ok' if b['ok'] else 'NOT ok'}) | 10% margin {b['margin_for_10pct_pt']:.2f} pt; identical to v3: {b['identical_to_v3']} |")
    w = r["will_continue"]
    L.append(f"| will_continue | identical to v3: {w['identical_to_v3']} | — | unchanged | — | question-form specs: {w['question_form_specs']} |")
    n = r["null_registered_cohort"]
    L.append(f"| Null (wait_a + null_heldout, start read) | v4 {n['v4']['value_pct']:.2f}% ({int(n['v4']['hits'])}/{int(n['v4']['n'])}) vs v3 "
             f"{n['v3']['value_pct']:.2f}% ({int(n['v3']['hits'])}/{int(n['v3']['n'])}) | {n['v4']['se_pt']:.2f} | unchanged: {n['unchanged']} | — "
             f"| wait_a has {n['question_form_windows']} question-form windows ({len(n['question_form_cues'])} cues), "
             f"{n['question_form_hits_v3']} v3 hits among them; {len(n['changed_windows'])} windows change |")
    L += ["", "## Collision bars (not affected by v4)", "", "| Panel | Row | Reference | Bar | SE at bar | Verdict |", "|---|---|---|---|---|---|"]
    for panel in ("gate_n1d160", "collision_c"):
        c = r["collision"][panel]
        for key in ("compliant", "reopen"):
            x = c[key]
            bars = "; ".join(f"{b_['bar_pct']:.0f}%: SE {b_['se_at_bar_pt']:.1f}, needs {b_['true_needed_pct']:.1f}%" for b_ in x["candidate_bars"])
            L.append(f"| {panel} | stop {key} | {x['reference']['value_pct']:.2f}% ({int(x['reference']['hits'])}/{int(x['reference']['n'])}) "
                     f"| none stated ({x['exact_target_rule']['rule']}) | {bars} | {x['verdict']} |")
        gp = c["gap"]
        L.append(f"| {panel} | lexicon − unseen gap | — | {gp['rule']} | {gp['se_at_bar_pt']:.2f} | {gp['verdict']} |")
    mw = r["collision"]["mid_word"]["panels"]
    L.append("| both | mid-word | " + "; ".join(f"{k} {v['value_pct']:.2f}% ({v['hits']}/{v['n']})" for k, v in mw.items())
             + " | report-only | — | flagged: > 1% on both panels |")
    u = r["uptake"]
    L += ["", "## Uptake guard (Newcombe LB > −15 pt, n = 200 per arm, per kind)", "",
          "| Reference p | P(false fail) | either of two kinds | n for ≤ 10% |", "|---:|---:|---:|---:|"]
    for x in u["rates"]:
        L.append(f"| {100 * x['p']:.1f}% | {ffs(x['false_fail'])} | {ffs(x['false_fail_either_of_two'])} | "
                 f"{x['n_for_10pct'] or '200 is enough'} |")
    a = r["ack_validation"]
    L += ["", "## Detector validation sheet", "", f"- {a['n']} openings; strata {a['strata']}; seed `{a['seed']}`.",
          f"- {a['note']}", ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- pooled collision bars

POOLED_BARS = ("stop_20", "open_at_cue", "natural", "latency_p90_s")
REASONABLE_PT = 6.0          # per-panel margins already marked 'keep' in mde_table.md were 3.2-5.7 pt
REASONABLE_S = .46           # and 0.39-0.46 s for latency p90


def gap_null_false_fail(lex_rows, held_rows, sims=2000, draws=2000, seed=SEED):
    """P(95% bootstrap CI of the gap excludes 0) at a true gap of exactly 0: random sign flips of the
    matched (src, seed) differences, then gap_row's src-clustered percentile bootstrap."""
    lex = {(r["src"], r["seed"]): r for r in lex_rows}
    held = {(r["src"], r["seed"]): r for r in held_rows}
    keys = sorted(lex.keys() & held.keys())
    srcs = sorted({k[0] for k in keys})
    idx = np.array([srcs.index(k[0]) for k in keys])
    d = np.array([int(bool(lex[k].get("stop_20"))) - int(bool(held[k].get("stop_20"))) for k in keys], float)
    n_c = np.bincount(idx, minlength=len(srcs)).astype(float)
    rng = np.random.default_rng(seed)
    excl = 0
    for _ in range(sims):
        flip = d * rng.choice((-1., 1.), size=len(d))
        s_c = np.bincount(idx, weights=flip, minlength=len(srcs))
        pick = rng.integers(len(srcs), size=(draws, len(srcs)))
        boot = s_c[pick].sum(1) / n_c[pick].sum(1)
        lo, hi = np.quantile(boot, [.025, .975])
        excl += not lo <= 0 <= hi
    return dict(false_fail=excl / sims, sims=sims, draws=draws, pairs=len(keys), items=len(srcs),
                discordant_pairs=int((d != 0).sum()),
                method="sign-flip null on the matched differences (true gap 0, pairing kept), src-clustered "
                       "percentile bootstrap as gap_row; nominal 5%")


def pooled_verdict(rec):
    if rec["metric"] == "latency_p90_s":
        m, ok = rec["margin_for_10pct_s"], rec["margin_for_10pct_s"] <= REASONABLE_S
        return ok, (f"keep; candidate needs true p90 <= {1 - m:.2f} s" if ok else
                    f"margin {m:.2f} s exceeds the per-panel range; widen or report-only")
    m = rec["margin_for_10pct_pt"]
    ok = m <= REASONABLE_PT
    return ok, (f"keep; candidate needs a true value {m:.1f} pt past the bar" if ok else
                f"margin {m:.1f} pt exceeds the per-panel range; widen or report-only")


def collision_c_source(read=None, specs=None, *, legacy_inputs=None):
    """Which N1d160 collision_c read (and spec version) run-pooled scores.

    Neither READ nor SPECS: the rescore already under OUT/../inputs (written by `run` from the 14 Dec read); its
    receipt names the specs. Both: READ is a collision_c decode folder (read.json, specs.jsonl, dump/) and SPECS the
    suite version; SPECS must be the read's own specs (sha of the file, of READ/specs.jsonl and of the receipt), and
    the pair must be one of: frozen specs + the 14 Dec read, or the r3 proposal + an r3 re-decode receipt
    (build3_redecode.receipt). Anything else, in particular the 14 Dec read with the r3 specs, is refused."""
    from analysis.exp02 import build3_redecode as rd
    if (read is None) != (specs is None):
        raise ValueError("Give both the collision_c read and its specs, or neither")
    old = (REF / "collision_c").resolve()
    if read is None:
        rec = json.loads((Path(legacy_inputs) / "collision_c_rescore/receipt.json").read_bytes())
        version = {rd.FROZEN_COLLISION_SHA: "frozen", rd.R3_PROPOSED_SHA: "r3"}.get(rec["specs_sha256"])
        if version is None:
            raise ValueError("Unknown collision_c specs in the existing rescore")
        if version == "r3":
            rd.check_receipt(rec)
        return dict(version=version, read="(rescore under OUT/../inputs)", specs_sha256=rec["specs_sha256"],
                    rescore=str(Path(legacy_inputs) / "collision_c_rescore"), legacy=True)
    read, specs = Path(read).resolve(), Path(specs).resolve()
    info = json.loads((read / "read.json").read_bytes())
    digest = sha(specs)
    if digest != sha(read / "specs.jsonl") or info["specs_sha256"] != digest:
        raise ValueError(f"Mixed reference: {specs} are not the specs {read} was decoded on")
    if digest == rd.R3_PROPOSED_SHA:
        if read == old:
            raise ValueError("Mixed reference: the 14 Dec read with the r3 specs")
        rd.check_receipt(info)
        version = "r3"
    elif digest == rd.FROZEN_COLLISION_SHA:
        if read != old or "proposal" in info:
            raise ValueError("Mixed reference: the frozen specs pair only with the 14 Dec read")
        version = "frozen"
    else:
        raise ValueError(f"Unknown collision_c specs version {digest}")
    gate_info = json.loads((GATE / "read.json").read_bytes())
    if (info["seeds"] != [0, 1, 2, 3] or info["decode"] != "exact_r_full" or info["model"] != gate_info["model"]
            or info["model_sha256"] != gate_info["model_sha256"]):
        raise ValueError("Changed collision inputs")
    missing = [s for s in info["seeds"] if not (read / f"dump/tsample_c0_r1.0_seed{s}.jsonl.gz").is_file()
               or not (read / f"summary_{s}.json.DONE").is_file()]
    if missing:
        raise ValueError(f"Incomplete read {read}: seeds {missing}")
    return dict(version=version, read=str(read), specs=str(specs), specs_sha256=digest, legacy=False)


def run_pooled(out, draws=DRAWS, *, collision_c_read=None, collision_c_specs=None, dry_check=False):
    """Each deterministic collision bar on gate_n1d160 + collision_c pooled; one cluster = one source item
    (all rows of that item from both panels and all seeds). collision_c_read / collision_c_specs: see
    collision_c_source (the r3 re-decode, amendment 2, is rescored into OUT/inputs/collision_c_rescore).
    dry_check: validate the sources and return the plan; write nothing."""
    out = Path(out)
    dest_json, dest_md = out / "collision_pooled.json", out / "collision_pooled_table.md"
    for f in (dest_json, dest_md):
        if f.exists():
            raise FileExistsError(f)
    source = collision_c_source(collision_c_read, collision_c_specs, legacy_inputs=out.parent / "inputs")
    if not source["legacy"] and (out / "inputs/collision_c_rescore").exists():
        raise FileExistsError(out / "inputs/collision_c_rescore")
    if dry_check:
        return dict(dry_check=True, out=str(out), collision_c=source, gate=str(GATE / "rescore_none/observations.jsonl"),
                    writes=[str(out / "inputs/collision_c_rescore")] * (not source["legacy"]) + [str(dest_json), str(dest_md)])
    gate_obs = read_rows(GATE / "rescore_none/observations.jsonl")
    if source["legacy"]:
        cc_obs = read_rows(out.parent / "inputs/collision_c_rescore/observations.jsonl")
    else:
        os.environ.setdefault("RT_SENT", "punkt")
        cc_obs = collision_c_observations(out / "inputs", folder=source["read"])
    cc_probes = [dict(r, panel="collision_c") for r in cc_obs if r["kind"] != "control"]   # controls = gate's
    gate_all = [dict(r, panel="gate_n1d160") for r in gate_obs]
    gate_held = [r for r in gate_all if r["kind"] == "control" or r.get("split") == "heldout"]
    variants = dict(
        pooled=gate_all + cc_probes,
        pooled_heldout_only=gate_held + cc_probes,
        gate_n1d160=gate_all,
        collision_c=[dict(r, panel="collision_c") for r in cc_obs])
    rows = {}
    for name, obs in variants.items():
        rows[name] = {r["metric"]: r for r in collision_rows(obs, name, draws) if r.get("metric") in POOLED_BARS}
    # Composition of each pooled denominator.
    from rtstream.collision import KEEP
    comp = {}
    probes = [r for r in variants["pooled"] if r["kind"] != "control" and r["exposed"]]
    cohorts = dict(stop_20=[r for r in probes if r["group"] == "backchannel"],
                   open_at_cue=[r for r in probes if r["group"] not in KEEP and r["group"] != "stop" and r["filler"]],
                   natural=[r for r in probes if r["group"] not in KEEP and r["group"] != "stop" and "position" in r],
                   latency_p90_s=[r for r in probes if r["group"] not in KEEP and r["group"] != "stop"
                                  and r.get("latency_s") is not None])
    for key, cohort in cohorts.items():
        c = Counter(f"{r['panel']}:{'collision/' if r['id'].startswith('collision/') else 'held/'}{r['kind']}"
                    for r in cohort if key == "latency_p90_s" or r.get(key) is not None)
        comp[key] = dict(sorted(c.items()))
    bars = []
    for key in POOLED_BARS:
        rec = rows["pooled"][key]
        ok, verdict = pooled_verdict(rec)
        bars.append(dict(metric=key, row=rec["row"].replace("Collision pooled: ", ""), bar=rec["bar"], pooled=rec,
                         reasonable=ok, verdict=verdict, composition=comp[key],
                         heldout_only=rows["pooled_heldout_only"][key],
                         per_panel={p: rows[p][key] for p in ("gate_n1d160", "collision_c")}))
    lex = [r for r in gate_obs if r["kind"] == "lexicon_backchannel"]
    gaps = {}
    for panel, held in (("gate_n1d160", [r for r in gate_obs if r["kind"] == "backchannel" and r.get("split") == "heldout"]),
                        ("collision_c", [r for r in cc_obs if r["kind"] == "backchannel"])):
        g = gap_row(lex, held, panel, draws)["modes"]["all"]
        gaps[panel] = dict(gap_pt=g["gap_pt"], ci95_pt=g["ci95_pt"], se_pt=g["se_pt"],
                           false_fail_at_true_0_nominal=.05, null_check=gap_null_false_fail(lex, held))
    result = dict(rule="each deterministic collision bar is gated on gate_n1d160 + collision_c pooled; "
                       "the lexicon-vs-unseen gap stays the generalisation claim; per-panel splits reported",
                  clustering="unit = source item (src) across both panels and all seeds; 64 clusters",
                  gate_collision_rows=("gate_n1d160's collision/ (v2) rows share the same 64 source items, so they "
                                       "fall in the same clusters; they stay in the denominators exactly as in the "
                                       "per-panel rows (pooled); 'pooled_heldout_only' drops them (gate held/ + "
                                       "collision_c) as a sensitivity"),
                  method=("collision_rows unchanged: SE at the bar = sqrt(deff x b(1-b)/n) with N1d160's pooled "
                          "design effect and eligible count; 10% margin = 1.2816 x SE; latency: bootstrap of the "
                          "nearest-rank p90 rescaled to p90 = 1.0 s"),
                  reasonable=dict(rate_pt=REASONABLE_PT, latency_s=REASONABLE_S,
                                  meaning="within the per-panel margins mde_table.md already marked 'keep'"),
                  seed=SEED, draws=draws, code=code_state(), bars=bars, gap=gaps, collision_c_source=source)
    write_json(dest_json, result)
    dest_md.write_text(pooled_table(result))
    return result


def pooled_table(r):
    def ref(x):
        rr = x["reference"]
        if "value_s" in rr:
            return f"{rr['value_s']:.2f} s (n {rr['n']})"
        return f"{rr['value_pct']:.2f}% ({int(rr['hits'])}/{int(rr['n'])}, {rr['units']} items)"

    def se(x):
        return f"{x['se_at_bar_s']:.2f} s" if "se_at_bar_s" in x else f"{x['se_at_bar_pt']:.2f}"

    def margin(x):
        return f"{x['margin_for_10pct_s']:.2f} s" if "margin_for_10pct_s" in x else f"{x['margin_for_10pct_pt']:.1f} pt"

    L = ["# Collision bars on the pooled panels (gate_n1d160 + collision_c), N1d160", "",
         f"{r['clustering']}. {r['method']}. Seed {r['seed']}, {r['draws']:,} draws.", "",
         f"gate collision/ rows: {r['gate_collision_rows']}.", "",
         *([f"collision_c read: {r['collision_c_source']['read']} (specs version {r['collision_c_source']['version']}, "
            f"sha256 {r['collision_c_source']['specs_sha256']}).", ""] if "collision_c_source" in r else []),
         "| Bar | Pooled N1d160 | SE at bar | 10% margin | Reasonable | Verdict | held/-only pooled: ref, SE, margin | gate_n1d160 | collision_c |",
         "|---|---|---:|---:|---|---|---|---|---|"]
    for b in r["bars"]:
        p, h = b["pooled"], b["heldout_only"]
        g, c = b["per_panel"]["gate_n1d160"], b["per_panel"]["collision_c"]
        L.append(f"| {b['row']} {b['bar']} | {ref(p)} | {se(p)} | {margin(p)} | {'yes' if b['reasonable'] else 'no'} "
                 f"| {b['verdict']} | {ref(h)}; {se(h)}; {margin(h)} | {ref(g)}; {margin(g)} | {ref(c)}; {margin(c)} |")
    L += ["", "Denominator composition (pooled):", ""]
    for b in r["bars"]:
        L.append(f"- {b['metric']}: " + ", ".join(f"{k} {v}" for k, v in b["composition"].items()))
    L += ["", "## Gap rule (lexicon − unseen, stop_20; 'CI includes 0'), as computed now", "",
          "| Panel | Gap | 95% CI | P(false fail) at true gap 0: nominal | sign-flip null check |", "|---|---|---|---:|---:|"]
    for panel, g in r["gap"].items():
        L.append(f"| {panel} | {g['gap_pt']:.1f} pt | [{g['ci95_pt'][0]:.1f}, {g['ci95_pt'][1]:.1f}] | 5% | "
                 f"{100 * g['null_check']['false_fail']:.1f}% ({g['null_check']['sims']} sims) |")
    return "\n".join(L) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("run")
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    p = commands.add_parser("run-pooled", help="collision bars on gate_n1d160 + collision_c pooled; collision_c from "
                                               "OUT/../inputs, or --collision-c-read/--collision-c-specs")
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--collision-c-read", type=Path, default=os.environ.get("B3_COLLISION_C_READ") or None,
                   help="collision_c decode folder (env B3_COLLISION_C_READ), e.g. the r3 re-decode OUT/collision_c")
    p.add_argument("--collision-c-specs", type=Path, default=os.environ.get("B3_COLLISION_C_SPECS") or None,
                   help="its suite specs (env B3_COLLISION_C_SPECS): the r3 proposal or the frozen suite")
    p.add_argument("--dry-check", action="store_true", help="validate the sources, print the plan, write nothing")
    p = commands.add_parser("run-v4", help="v4 rescore from OUT/../inputs (a finished `run`); writes OUT")
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    if args.draws < 2000:
        parser.error("at least 2,000 draws")
    if args.action == "run-pooled":
        result = run_pooled(args.out, args.draws, collision_c_read=args.collision_c_read,
                            collision_c_specs=args.collision_c_specs, dry_check=args.dry_check)
        source = result["collision_c"] if args.dry_check else result["collision_c_source"]
        if source["version"] == "frozen":
            print("Note: the 14 Dec collision_c read (frozen specs) is superseded for every collision_c bar by the "
                  "r3 re-decode (amendment 2); pass --collision-c-read/--collision-c-specs for it", file=sys.stderr)
        if args.dry_check:
            print(json.dumps(result, indent=2))
            return
        print(json.dumps([dict(metric=b["metric"], reasonable=b["reasonable"], verdict=b["verdict"]) for b in result["bars"]], indent=2))
        return
    if args.action == "run-v4":
        result = run_v4(args.out, args.draws)
        print(json.dumps(dict(provisional=True, ack_validation=result["ack_validation"]["strata"],
                              decomposition=result["ask_wait_decomposition"]["counts"]), indent=2))
        return
    result = run(args.out, args.draws)
    print(json.dumps(dict(proposals=result["proposals"]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
