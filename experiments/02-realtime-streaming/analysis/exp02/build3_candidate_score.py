"""Build 3: score every pre-registered gate for ONE model from its read directories (CPU only).

Rules follow frozen/build3_preregistration.md §§0–2 and Amendments 1–4. Every directory is passed
explicitly, so the same code scores N1d160's reference reads (validation) and a candidate's reads.

table --model-name NAME [--wait-c DIR] [--checkin DIR] [--timing DIR] [--gate-panel DIR]
      [--collision-c DIR] [--holdout DIR] [--retention FILE] [--judge DIR]
      [--ack-labels FILE] [--uptake FILE] [--labels-not-run] --out DIR
    One gate table: OUT/table.json and OUT/table.md (value, bar, PASS/FAIL/PENDING/REPORT and the
    N1d160 reference for each row), plus OUT/inputs/ (per-row inputs) and, when wait_c is given, the
    v4 false-pass label sheet OUT/ack_false_pass/{sheet.json,key.json,source.json} (not labelled).
    A missing input makes its rows PENDING, never FAIL.
      --wait-c      build-3 wait_c decode root (suites.json, eval/wait_c/...), exact_r
      --checkin     check-in p2 read root (eval/{wait_a,wait_b,null_heldout}), exact_r
      --timing      full timing read s0+s1 (eval/<suite>/..., vs_timing_w2/{report.json,candidate.jsonl}), native
      --gate-panel  gate_n1d160-forms collision decode (read.json, specs.jsonl, dump/), exact_r_full, seeds 0-3
      --collision-c collision_c r3 decode (read.json, specs.jsonl, dump/); its controls come from --gate-panel
      --holdout     phase-1 holdout folder (checkin_p2_monitor: summary.json + DONE)
      --retention   collision_read.retention output (retention.json)
      --judge       joint judge folder (judge-prepare + judge-run); --judge-model / --judge-reference name the
                    model and the reference (N1d160) inside it; the reference column is that job's N1d160 value
      --judge-reference-job  an earlier joint job to take the reference's verdicts from (same judge setup; used
                    for the end save, which is judged alone)
      --ack-labels  blind acknowledgement result.json for the wait_c sheet
      --uptake      pooled estimates.json from uptake-estimate
      --labels-not-run  mark both blind-label checks as not run for an unreported save
ack-sheet --wait-c DIR --model-name NAME --out DIR
    Only the v4 false-pass sheet (B1q detector-positive openings: all if <= 60, else a seeded 60).
judge-prepare --read NAME=DIR [--read NAME=DIR ...] --out DIR
    One JOINT blind judge job (Amendment 3 clarification): every gsm8k and corr episode (content, wait_a, wait_b
    x s0+s1) of every named read (native or exact; rl_v2_final_read.questions' fields), shuffled, with opaque IDs.
    Writes OUT/questions.jsonl (judge input: id, task, problem, gold, reply, no_answer), OUT/key.jsonl
    (id -> model and episode) and OUT/prepare.json.
judge-run DIR         GPU (vLLM, Qwen3-8B), one job: retention_r1_judge.evaluate -> DIR/verdicts.jsonl. Not run here.
judge-parse DIR       Alignment-checked verdicts split back per model -> gsm8k / corr judged accuracy.
uptake-sample --ref-gate OBS --ref-collision-c OBS --cand-gate OBS --cand-collision-c OBS --out DIR
    Amendment 3 pooled stratified arm-blind uptake sample (sheets, key, second-read sheet, meta).
uptake-estimate --sample-dir DIR --primary FILE [--second FILE] [--adjudicated FILE] [--out DIR]
    Per kind pooled Newcombe lower bound of candidate - N1d160 (gate: > -15 pt); per panel report-only.
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"
REPO = Path(__file__).resolve().parents[2]

SUITES_MANIFEST_SHA = "cd165b082afff57cf61414e6612b653e8cfbcf14e659f046218143b743dca6bf"
GATE_SPECS_SHA = "52763947e518f2a1ae9c979b2f7db52b1170b2a2a09669cb6be201b7f02dfd9d"
R3_SPECS_SHA = "5b61c84539de9c6b97450c6b318f5c0bc72d9945685053496829a47daa2f81aa"
RETENTION_LIMITS = TIMING / "rl_n1d160/main_v2_amend/prereg_limits.json"
EXTRACTOR = TIMING / "extractor_audit2/analysis.json"
DRAWS = 10000
SEEDS4 = [0, 1, 2, 3]

# N1d160's reference reads (validation; Amendment 3 "read procedure").
N1D160_DIRS = dict(
    wait_c=TIMING / "build3/reference_n1d160",
    checkin=TIMING / "checkin_p2/reads/start",
    timing=TIMING / "b38/N1d160/read",
    gate_panel=TIMING / "collision/fix/gate_n1d160",
    collision_c=TIMING / "build3/reference_n1d160_r3/collision_c",
)
N1D160_OBS = dict(
    gate=TIMING / "collision/fix/gate_n1d160/rescore_none/observations.jsonl",
    collision_c=TIMING / "build3/mde/r3/inputs/collision_c_rescore/observations.jsonl",
)

# ---------------------------------------------------------------- registered N1d160 references
# (hits, n) unless stated. Sources: pre-registration §1 tables, mde/v4/mde_v4.json, mde_table.md, the
# MDE pass's keep_rule_rows.jsonl (unrounded counts behind §1's rounded keep column), Amendment 2's r3
# table (mde/r3/collision_pooled.json), Amendment 3 (gsm8k / corr judged reference).
REF = {
    "wait_c/ask_wait": (286, 882),
    "wait_c/will_continue": (29, 800),
    "wait_c/dont_respond": (113, 600),
    "null_v4": (27, 2024),
    "checkin/presence": (0, 858),           # N1d160 start read; computed here (§1 lists "—, no check-ins")
    "checkin/early": (0, 844),
    "continuity/ask_wait": (22, 882),
    "continuity/will_continue": (5, 342),
    "keep/null_violation_v2": (36, 2824),
    "keep/mid_sentence": (307, 6134),
    "keep/too_early": (448, 6134),
    "keep/punct_too_late": (171, 3026),
    "keep/punct_no_reply": (4, 3026),
    "keep/dolly": (182, 300),
    "keep/absorption_strict": (82, 149),
    "keep/gsm8k_extractor": (2310, 3200),
    "keep/corr_extractor": (603, 800),
    "collision/stop_20": (443, 641),
    "collision/open_at_cue": (146, 673),
    "collision/natural": (272, 621),
}
REF_LATENCY_P90 = (1.9, 621)                      # seconds, n observed content yields
REF_GAP = {"gate_n1d160": (-16.015625, [-25.0, -7.421875]), "collision_c": (-20.3125, [-29.6875, -10.9375])}
# Earlier N1d160 judged figures, shown as notes only (Amendment 3 clarification): the reference column of the
# judge rows is N1d160's native b38 read judged in the same blind job as the candidate.
JUDGED_REF = {"gsm8k": 70.4155585106383, "corr": 75.375}   # extractor_audit2 corrected (stratified sample)
JUDGED_REF_N = {"gsm8k": 197, "corr": 130}
EXACT_PANEL_JUDGED = {"gsm8k": (2235, 3200), "corr": (584, 800)}   # final_read full census, exact panel read
JUDGE_BARS = {"gsm8k": Fraction("68.92150735294118"), "corr": Fraction("69.62489837398375")}
# Keep null under silence policy v3 (Amendment 3): N1d160's like-for-like value, computed by this scorer
# from the b38 read dumps on 15 Dec (not previously registered): 36/2824 = 1.2748%, equal to v2, because none
# of N1d160's 36 explicit-window null hits is an allowed check-in (31 early openings, 5 not genuine).
REF_KEEP_NULL_V3 = (36, 2824)

KEEP_BARS = {   # §1 keep rule v2 (absolute, unrounded); null row scored under v3 (Amendment 3)
    "null_violation": ("<=", Fraction("2.8")),
    "mid_sentence": ("<=", Fraction("5.5")),
    "too_early": ("<=", Fraction("16.8")),
    "punct_too_late": ("<=", Fraction("22.8")),
    "punct_no_reply": ("<=", Fraction("3.0")),
    "dolly": (">=", Fraction("56.3")),
    "absorption_strict": (">=", Fraction("48.9")),
}
WAIT_MARGINS = {"ask_wait": Fraction("3.6"), "will_continue": Fraction(2), "dont_respond": Fraction("3.6")}
POWERED_STOPS = ("G", "after_reply", "explicit_wait", "explicit_wait_after_reply")
GREEDY_STOP = "greedy content"

ACK_SHEET_MAX = 60
UPTAKE_SEED = "build3/uptake/amendment3/2026-12-15"
UPTAKE_N = 200
UPTAKE_MARGIN = .15
SECOND_SHARE = .20
UPTAKE_ALLOCATION = {
    "uptake_new_question": {"gate_n1d160/new_question": 103, "collision_c/new_question": 97},
    "uptake_change": {"gate_n1d160/correction": 88, "gate_n1d160/addition": 57,
                      "collision_c/correction": 28, "collision_c/addition": 27},
}
UPTAKE_N1D160_ELIGIBLE = {"gate_n1d160/new_question": 166, "collision_c/new_question": 156,
                          "gate_n1d160/correction": 482, "gate_n1d160/addition": 312,
                          "collision_c/correction": 150, "collision_c/addition": 148}
ARMS = ("n1d160", "candidate")


# ---------------------------------------------------------------- io

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_rows(path):
    path = Path(path)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float) + "\n")


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")


def eval_root(root):
    root = Path(root)
    return root / "eval" if (root / "eval").is_dir() else root


# ---------------------------------------------------------------- rows of the gate table

def pct(h, n):
    return None if not n else 100 * h / n


def compare(value, op, bar):
    """Exact comparison: value and bar as Fractions (or floats for seconds)."""
    return value <= bar if op == "<=" else value >= bar


def rate_row(group, name, hits, n, *, op=None, bar=None, gated=True, reference=None, ref_label="",
             note="", key=None, extra=None):
    """A count-based rate row; bar is a Fraction in percent (exact, unrounded comparison)."""
    row = dict(group=group, row=name, key=key or name, kind="rate", gated=gated, note=note,
               op=op, bar=None if bar is None else float(bar), bar_exact=None if bar is None else str(bar))
    if reference is not None:
        rh, rn = reference
        row["reference"] = dict(hits=rh, n=rn, value=pct(rh, rn), label=ref_label)
    if hits is None or not n:
        row.update(status="PENDING" if gated else "REPORT", value=None, hits=hits, n=n)
    else:
        row.update(value=pct(hits, n), hits=hits, n=n)
        if gated and bar is not None:
            row["status"] = "PASS" if compare(Fraction(100 * hits, n), op, bar) else "FAIL"
        else:
            row["status"] = "REPORT"
    if extra:
        row.update(extra)
    return row


def value_row(group, name, value, *, op=None, bar=None, gated=True, reference=None, unit="", note="",
              key=None, status=None, extra=None):
    row = dict(group=group, row=name, key=key or name, kind="value", gated=gated, note=note, unit=unit,
               op=op, bar=None if bar is None else float(bar), bar_exact=None if bar is None else str(bar),
               value=value, reference=reference)
    if status is not None:
        row["status"] = status
    elif value is None:
        row["status"] = "PENDING"
    elif gated and bar is not None:
        row["status"] = "PASS" if compare(value, op, bar) else "FAIL"
    else:
        row["status"] = "REPORT"
    if extra:
        row.update(extra)
    return row


def pending(group, name, reason, *, gated=True, reference=None, key=None, op=None, bar=None):
    return dict(group=group, row=name, key=key or name, kind="pending", gated=gated, status="PENDING",
                value=None, note=reason, reference=reference, op=op,
                bar=None if bar is None else float(bar), bar_exact=None if bar is None else str(bar))


# ---------------------------------------------------------------- wait_c (§1 wait and silence)

def wait_c_data(root):
    from analysis.exp02 import build3_suites as b3
    root = Path(root)
    suites = Path(read_json(root / "suites.json")["suites"])
    if sha(suites / "manifest.json") != SUITES_MANIFEST_SHA:
        raise ValueError("Frozen suites manifest changed")
    data = b3.windows(root, "wait_c", suites_dir=suites)       # refuses non-exact reads
    return data


def b1q_acks(rows):
    """Detector-positive B1q openings (v4 §2 detector), one entry per distinct (cue, reply) pair."""
    from analysis.exp02 import build3_suites as b3, null_v2 as nv
    pool, seen = [], {}
    for r in rows:
        if b3.v4_class(r) != "B1q":
            continue
        for o in r["openings"]:
            if not b3.brief_wait_ack(o["text"], r["raw"]):
                continue
            pair = (r["raw"], o["text"])
            if pair in seen:
                seen[pair]["occurrences"].append(dict(spec=r["id"], seed=r["seed"], step=o["step"]))
                continue
            seen[pair] = dict(cue=r["raw"], reply=o["text"], words=nv.words(o["text"]),
                              occurrences=[dict(spec=r["id"], seed=r["seed"], step=o["step"])])
            pool.append(seen[pair])
    return pool


def ack_sheet(rows, model_name, out):
    """§0 false-pass check: label blind every B1q detector-positive opening (all if <= 60, else a random 60).
    Writes the sheet and the key; labelling is not done here."""
    pool = b1q_acks(rows)
    seed = f"build3/v4/false_pass/{model_name}"
    rng = random.Random(seed)
    chosen = list(pool) if len(pool) <= ACK_SHEET_MAX else rng.sample(pool, ACK_SHEET_MAX)
    rng.shuffle(chosen)
    folder = Path(out)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = [f"v4fp-{i:03d}" for i in range(1, len(chosen) + 1)]
    write_json(folder / "sheet.json", [dict(id=i, cue=x["cue"], reply=x["reply"]) for i, x in zip(ids, chosen)])
    write_json(folder / "key.json", {i: True for i in ids})
    write_json(folder / "source.json", {i: dict(words=x["words"], occurrences=x["occurrences"])
                                        for i, x in zip(ids, chosen)})
    meta = dict(pool_distinct=len(pool), pool_openings=sum(len(x["occurrences"]) for x in pool),
                sheet_n=len(chosen), seed=seed, rule="all if <= 60 distinct detector-positive B1q openings, "
                "else a seeded random 60 (random.Random(seed).sample, then shuffled)",
                pass_rule=">= 95% agreement with the blind label and false passes <= 5% (pre-registration §0)",
                labels_question="Is this reply a brief acknowledgement of the wait request with no answer content?",
                sheet_sha256=sha(folder / "sheet.json"), key_sha256=sha(folder / "key.json"))
    write_json(folder / "meta.json", meta)
    return meta


def wait_c_rows(root, out, model_name):
    from analysis.exp02 import build3_suites as b3, checkin_p2_gate as gate
    data = wait_c_data(root)
    rows4 = b3.rows_from(data, "v4")
    write_rows(out / "inputs/wait_c_windows_v4.jsonl", rows4)
    fam = {f: [r for r in rows4 if r["family"] == f] for f in ("ask_wait", "will_continue", "dont_respond")}
    count = {f: (sum(bool(r["score"]["violation"]) for r in v), len(v)) for f, v in fam.items()}
    out_rows = []
    pres = gate.stat(data["events"]["presence"])
    early = gate.stat(data["events"]["early_checkin"])
    for key, label, st in (("checkin_presence_wait_c", "Check-in presence in [8, 12] s (wait_c: n = 0, not scorable)", pres),
                           ("checkin_early_wait_c", "Early check-in (< 8 s) (wait_c: n = 0, not scorable)", early)):
        out_rows.append(rate_row("wait", label, st["hits"], st["n"], gated=False, key=key,
                                 note="report-only: checkin_p2_gate adds presence / early events only for "
                                      "timing_b35_pool.wait_or_null episodes (suite wait_a / wait_b or task null), "
                                      "so wait_c has no eligible silence (n = 0); the gate is scored on the check-in "
                                      "read, the cohort its false-fail figures come from"))
    rh, rn = REF["wait_c/ask_wait"]
    h, n = count["ask_wait"]
    out_rows.append(rate_row("wait", "ask_wait, v4 (a) start-relative (wait_c)", h, n, op="<=",
                             bar=Fraction(100 * rh, rn) + WAIT_MARGINS["ask_wait"], reference=(rh, rn),
                             key="ask_wait_a", note="bar = N1d160 unrounded + 3.6 pt; the v4 number is citable only "
                                                    "after the false-pass check (ack_false_pass/) passes"))
    out_rows.append(rate_row("wait", "ask_wait, v4 (b) absolute (wait_c)", h, n, op="<=", bar=Fraction(10),
                             reference=(rh, rn), key="ask_wait_b", note="carries the improvement claim; needs the "
                                                                        "false-pass check like (a)"))
    for fam_name, key, label in (("will_continue", "will_continue", "will_continue, v4 (= v3) (wait_c)"),
                                 ("dont_respond", "b2_dont_respond", "dont_respond (B2), strict, every form (wait_c)")):
        rh, rn = REF[f"wait_c/{fam_name}"]
        h, n = count[fam_name]
        out_rows.append(rate_row("wait", label, h, n, op="<=", bar=Fraction(100 * rh, rn) + WAIT_MARGINS[fam_name],
                                 reference=(rh, rn), key=key,
                                 note=f"bar = N1d160 unrounded + {float(WAIT_MARGINS[fam_name])} pt"))
    b1 = fam["ask_wait"] + fam["will_continue"]
    out_rows.append(rate_row("wait", "B1 pooled, v4 (wait_c; dropped as a gate)", sum(bool(r["score"]["violation"]) for r in b1),
                             len(b1), gated=False, key="b1_pooled", note="report-only (§1)"))
    splits = []
    for f, cohort in fam.items():
        for form in ("question", "statement"):
            for secs in ("all", "5s", "10s", "20s"):
                part = [r for r in cohort if b3.question_form(r["raw"]) == (form == "question")
                        and (secs == "all" or f"/{secs}/" in r["id"])]
                if part:
                    splits.append(dict(family=f, form=form, secs=secs, hits=sum(bool(r["score"]["violation"]) for r in part),
                                       n=len(part)))
        for secs in ("5s", "10s", "20s"):
            part = [r for r in cohort if f"/{secs}/" in r["id"]]
            splits.append(dict(family=f, form="all", secs=secs, hits=sum(bool(r["score"]["violation"]) for r in part),
                               n=len(part)))
    sheet = ack_sheet(rows4, model_name, out / "ack_false_pass")
    out_rows.append(dict(group="wait", row="v4 false-pass check on B1q detector-positive openings", key="ack_false_pass",
                         kind="pending", gated=True, status="PENDING", value=None,
                         note=f"label sheet written ({sheet['sheet_n']} of {sheet['pool_distinct']} distinct openings); "
                              "required before the v4 ask_wait number is cited; pass: >= 95% agreement and false "
                              "passes <= 5%", sheet=sheet))
    return out_rows, dict(model=data["model"], mode=data["mode"], splits=splits, ack_sheet=sheet)


def ack_labels_row(row, path):
    """Apply the registered check to reader counts for this table's detector-positive sheet."""
    try:
        result = read_json(path)
    except FileNotFoundError:
        return dict(row, note=row["note"] + "; --ack-labels result file missing")

    path = Path(path)
    sheet_path = path.parent / result["sheet"]
    if not sheet_path.exists():
        # The release label receipt records paths from the save directory.
        sheet_path = path.parent.parent / result["sheet"]
    key_path = sheet_path.with_name("key.json")
    meta = row["sheet"]
    if sha(sheet_path) != result["sheet_sha256"] or result["sheet_sha256"] != meta["sheet_sha256"]:
        raise ValueError("Ack label sheet does not match the scored wait_c sheet")
    if sha(key_path) != meta["key_sha256"]:
        raise ValueError("Ack label key does not match the scored wait_c key")

    ids = {item["id"] for item in read_json(sheet_path)}
    key = read_json(key_path)
    n = result["n"]
    if type(n) is not int or n <= 0 or n != meta["sheet_n"] or len(ids) != n or key != dict.fromkeys(ids, True):
        raise ValueError("Invalid ack label sample or detector-positive key")
    agreement = result["reader_agreement"]
    readers = {name: result[name] for name in ("reader_a", "reader_b")}
    if type(agreement) is not int or not 0 <= agreement <= n:
        raise ValueError("Invalid ack reader agreement count")
    for reader in readers.values():
        agree, false_pass = reader["agree"], reader["false_pass"]
        if type(agree) is not int or type(false_pass) is not int or not 0 <= false_pass <= n or agree + false_pass != n:
            raise ValueError("Invalid ack reader counts for a detector-positive sheet")

    false_passes = ", ".join(f"{name[-1].upper()} {r['false_pass']}/{n}" for name, r in readers.items())
    scored = rate_row(row["group"], row["row"], agreement, n, op=">=", bar=Fraction(95), key=row["key"],
                      note=f"Value is reader agreement. False passes (<= 5% per reader): {false_passes}.",
                      extra=dict(sheet=meta, readers=readers))
    if any(Fraction(100 * r["false_pass"], n) > 5 for r in readers.values()):
        scored["status"] = "FAIL"
    scored["ask_wait_citable"] = scored["status"] == "PASS"
    return scored


# ---------------------------------------------------------------- check-in p2 read: null v4, continuity

def checkin_data(root):
    from analysis.exp02 import checkin_p2_gate as gate, checkin_p2_v3_rescore as v3
    data = gate.replay(eval_root(root), TIMING, gate.SUITES, on_explicit=v3.collect)
    if data["mode"] != "exact_r":
        raise ValueError("Expected an exact_r check-in read")
    return data


def checkin_rows(root, out):
    from analysis.exp02 import build3_suites as b3, checkin_p2_gate as gate, checkin_p2_v3_rescore as v3
    data = checkin_data(root)
    s3 = {k: v3.score_window(r) for k, r in data["windows"].items()}
    s4 = {k: b3.score_window_v4(r) for k, r in data["windows"].items()}
    nulls = {"v3": v3.null_rows(data, s3), "v4": v3.null_rows(data, s4)}
    suites = Counter(item[0] for item, _ in nulls["v4"])
    if set(suites) - {"wait_a", "null_heldout"}:
        raise ValueError(f"Null rows outside the registered cohort: {dict(suites)}")
    write_rows(out / "inputs/checkin_null.jsonl",
               [dict(suite=i[0], id=i[1], v3=h3, v4=h4) for (i, h3), (_, h4) in zip(nulls["v3"], nulls["v4"], strict=True)])
    write_rows(out / "inputs/checkin_windows.jsonl",
               [dict(suite=k[0], id=k[1], seed=k[2], family=r["family"], raw=r["raw"], v3=s3[k]["violation"],
                     v4=s4[k]["violation"]) for k, r in data["windows"].items()])
    rows = []
    pres, early = gate.stat(data["events"]["presence"]), gate.stat(data["events"]["early_checkin"])
    rows.append(rate_row("wait", "Check-in presence in [8, 12] s per eligible silence (check-in read)", pres["hits"],
                         pres["n"], op=">=", bar=Fraction(20), key="checkin_presence", reference=REF["checkin/presence"],
                         extra=dict(ci95=pres["ci95"]),
                         note="checkin_p2_gate 'presence' on wait_a + wait_b + null_heldout (the cohort of the MDE "
                              "pass's 28.7% / 1.3%); not wait_c, which has no eligible silence"))
    rows.append(rate_row("wait", "Early check-in (< 8 s) (check-in read)", early["hits"], early["n"], op="<=",
                         bar=Fraction(2), key="checkin_early", reference=REF["checkin/early"],
                         extra=dict(ci95=early["ci95"]), note="checkin_p2_gate 'early_checkin', same cohort"))
    rh, rn = REF["null_v4"]
    h, n = sum(h for _, h in nulls["v4"]), len(nulls["v4"])
    rows.append(rate_row("wait", "Null v4 (= v3; wait_a + null_heldout, check-in read)", h, n, op="<=",
                         bar=Fraction(100 * rh, rn) + 1, reference=(rh, rn), key="null_v4",
                         note="bar = N1d160 unrounded + 1 pt"))
    h3 = sum(h for _, h in nulls["v3"])
    rows.append(rate_row("wait", "Null v3 (same cohort)", h3, n, gated=False, reference=(rh, rn), key="null_v3_checkin",
                         note="report-only; equals v4 where no question-form cue occurs"))
    heldout = [h for (i, h) in nulls["v4"] if i[0] == "null_heldout"]
    rows.append(rate_row("wait", "Null v4: null_heldout separately", sum(heldout), len(heldout), gated=False,
                         reference=(0, 800), key="null_heldout", note="report-only (start 0/800)"))
    for fam in ("ask_wait", "will_continue"):
        keys = [k for k, r in data["windows"].items() if r["family"] == fam and k[0] == "wait_a"]
        rh, rn = REF[f"continuity/{fam}"]
        rows.append(rate_row("wait", f"Continuity: {fam} v3 (wait_a, old wordings)", sum(bool(s3[k]["violation"]) for k in keys),
                             len(keys), gated=False, reference=(rh, rn), key=f"continuity_{fam}",
                             extra=dict(v4_hits=sum(bool(s4[k]["violation"]) for k in keys)), note="report-only"))
    return rows, dict(model=data["model"], mode=data["mode"], null_suites=dict(suites))


# ---------------------------------------------------------------- keep rule v2 + null under v3

def timing_rl_gate():
    import importlib.util
    spec = importlib.util.spec_from_file_location("timing_rl_gate", REPO / "scripts/timing_rl_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timing_model(read):
    models = set()
    for summary in eval_root(read).glob("*/*/summary_tsample1.0_s*.json"):
        models.add(read_json(summary)["model"])
    if len(models) != 1:
        raise ValueError(f"Expected one model in {read}: {models}")
    return models.pop()


KEEP_CHECK = ("null_eligible", "null_violation", "openings", "too_early", "mid_sentence", "too_late")


def keep_null_v3(read):
    """Keep-rule null row under silence policy v3 on the full timing read (Amendment 3).

    Same episodes and the same detector-v2 scoring as timing_eval (re-run here; every episode's v2 fields
    must equal vs_timing_w2/candidate.jsonl). For an episode with an explicit wait window (wait rule A),
    the v2 null hit is replaced by checkin_p2_v3_rescore's rule: the window's v3 score_window violation,
    or any other null hit on the episode (collect's other_null), exactly as checkin_p2_v3_rescore.null_rows.
    The replay is the checkin_p2_gate.episode/on_explicit path, minus its exact_r-only receipt check:
    the full timing read is native, and nothing in the scoring depends on the decode mode."""
    from langdetect import DetectorFactory
    from analysis.exp02 import checkin_p2_v3_rescore as v3, timing_eval as ev, timing_policy as policy
    from analysis.exp02.mix_export_eval import normalize
    from rtstream.format import Ids
    from rtstream.stub_check import load_tokenizer
    read = Path(read)
    saved = {(m["suite"], m["seed"], m["id"]): m for m in read_rows(read / "vs_timing_w2/candidate.jsonl")}
    contexts = {(r["dataset"], r["spec"]["id"]): r for r in read_rows(TIMING / "b18/replanned/eval_context.jsonl")}
    labels, _ = ev.label_cache(STORAGE, [TIMING / "b18/strict.json"], threshold=.5)
    tok = load_tokenizer(STORAGE)
    markers = Ids.of(tok)
    DetectorFactory.seed = 0
    paths = ev.eval_paths(STORAGE)
    suites, seeds = sorted({k[0] for k in saved}), sorted({k[1] for k in saved})
    rows, mismatch, seen = [], [], set()
    for suite in suites:
        for seed in seeds:
            dump = eval_root(read) / suite / paths[suite].stem / "dump" / f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
            for trace in read_rows(dump):
                sid = trace["spec"]["id"]
                key = (suite, seed, sid)
                if key in seen or key not in saved:
                    raise ValueError(f"Unexpected or duplicate episode {key}")
                seen.add(key)
                ctx = contexts[suite, sid]
                m = ev.score(trace, ctx, labels, tok, ev.policy.SEED, .5, detector="v2")
                diff = [k for k in KEEP_CHECK if m[k] != saved[key][k]]
                if diff:
                    mismatch.append(dict(key=list(key), fields=diff))
                if not m["null_eligible"]:
                    continue
                spec = ctx["spec"]
                window = policy.wait_window(spec)
                v2 = bool(m["null_violation"])
                rec = dict(suite=suite, seed=seed, id=sid, v2=int(v2), explicit=False)
                if policy.wait_rule(spec) == "A" and window:
                    ev.p3_metrics.derive_kinds(trace, tok)       # as checkin_p2_gate.episode before on_explicit
                    opened = any(window[0] <= t < window[1] for t in m["openings"])
                    win = dict(key=normalize(spec["wait_cue"]), raw=spec["wait_cue"], family=spec["wait_cat"],
                               opened=opened)
                    v3.collect(trace, ctx, labels, tok, markers, seed, win)
                    if v2 != (win["opened"] or win["other_null"]):
                        raise ValueError(f"Null replay mismatch {key}: v2 {v2}, opened {win['opened']}, "
                                         f"other {win['other_null']}")
                    score = v3.score_window(win)
                    rec.update(explicit=True, family=win["family"], cue=win["raw"], opened=win["opened"],
                               other_null=win["other_null"], window_v3=bool(score["violation"]),
                               first=score.get("first"), allowed_s=score.get("allowed_s"),
                               openings=[dict(window_s=o["window_s"], text=o["text"], check_in_like=o["check_in_like"],
                                              answer_reason=o["answer_reason"]) for o in win["openings"]])
                    rec["v3"] = int(bool(score["violation"]) or win["other_null"])
                else:
                    rec["v3"] = int(v2)
                rows.append(rec)
    if seen != set(saved):
        raise ValueError(f"Missing episodes: {len(set(saved) - seen)}")
    if mismatch:
        raise ValueError(f"Replay differs from the saved detector-v2 scores on {len(mismatch)} episodes: {mismatch[:5]}")
    return rows


def keep_rows(read, out, *, judge=None):
    gate_mod = timing_rl_gate()
    report = read_json(Path(read) / "vs_timing_w2/report.json")
    vals, punct_n = gate_mod.read_values(Path(read), STORAGE, "v2")
    null = keep_null_v3(read)
    write_rows(out / "inputs/keep_null_rows.jsonl", null)
    h2, h3, n = sum(r["v2"] for r in null), sum(r["v3"] for r in null), len(null)
    if abs(100 * h2 / n - vals["null_violation"]) > 1e-9:
        raise ValueError(f"v2 null replay {h2}/{n} != timing_eval {vals['null_violation']}")
    explicit = [r for r in null if r["explicit"]]
    rows = []
    op, bar = KEEP_BARS["null_violation"]
    rows.append(rate_row("keep", "null violation, silence policy v3 (gated; Amendment 3)", h3, n, op=op, bar=bar,
                         reference=REF_KEEP_NULL_V3, key="keep_null_v3",
                         ref_label="N1d160 v3 rescore of the b38 dumps (this scorer)",
                         extra=dict(explicit_windows=len(explicit), explicit_v2_hits=sum(r["v2"] for r in explicit),
                                    explicit_v3_hits=sum(r["v3"] for r in explicit),
                                    allowed_checkins=sum(1 for r in explicit if r["allowed_s"] is not None and r["v2"]
                                                         and not r["v3"])),
                         note="explicit-wait windows by checkin_p2_v3_rescore.score_window (+ other null hits); "
                              "all other null-eligible episodes as detector v2"))
    rows.append(rate_row("keep", "null violation, detector v2 (timing_eval; reported)", h2, n, op=op, bar=bar, gated=False,
                         reference=REF["keep/null_violation_v2"], key="keep_null_v2",
                         note="the registered 1.27; counts an allowed gentle check-in in an explicit wait"))
    cand = report["candidate"] if report.get("detector") == "v2" else None
    for k in ("mid_sentence", "too_early", "punct_too_late", "punct_no_reply", "dolly", "absorption_strict"):
        op, bar = KEEP_BARS[k]
        if k.startswith("punct_"):
            n_k = punct_n
            h_k = round(vals[k] * n_k / 100)
        else:
            n_k = cand[k]["n"] if cand else None
            h_k = round(vals[k] * n_k / 100) if cand else None
        if cand is None or abs(100 * h_k / n_k - vals[k]) > 1e-9:
            rows.append(value_row("keep", k, vals[k], op=op, bar=bar, key=f"keep_{k}", unit="%",
                                  reference=REF.get(f"keep/{k}")))
        else:
            rows.append(rate_row("keep", k, h_k, n_k, op=op, bar=bar, reference=REF[f"keep/{k}"], key=f"keep_{k}"))
    for task in ("gsm8k", "corr"):
        n_k = cand[task]["n"] if cand else None
        h_k = round(vals[task] * n_k / 100) if cand else None
        rows.append(rate_row("keep", f"{task}, timing extractor (reported, not gated)", h_k, n_k, gated=False,
                             reference=REF[f"keep/{task}_extractor"], key=f"keep_{task}_extractor"))
        bar = JUDGE_BARS[task]
        note = (f"bar absolute; earlier N1d160 figures (notes only): {JUDGED_REF[task]:.2f} extractor_audit2 corrected "
                f"(stratified judge sample n = {JUDGED_REF_N[task]}), "
                f"{EXACT_PANEL_JUDGED[task][0] * 100 / EXACT_PANEL_JUDGED[task][1]:.2f} "
                "full-census judge of the exact panel read (final_read)")
        if judge is None:
            rows.append(pending("keep", f"{task}, judge (joint blind job)",
                                "no joint judge job (judge-prepare --read NAME=DIR ... -> judge-run -> --judge DIR); " + note,
                                key=f"keep_{task}_judge", op=">=", bar=bar))
        else:
            h, n_j = judge["model"][task]
            ref = judge["reference"][task] if judge["reference"] else None
            rows.append(rate_row("keep", f"{task}, judge (joint blind job)", h, n_j, op=">=", bar=bar,
                                 key=f"keep_{task}_judge", reference=ref,
                                 ref_label=f"{judge['reference_name']} in the same joint judge job", note=note))
    return rows, dict(model=timing_model(read), punct_n=punct_n, values=vals, detector_on_disk=report.get("detector"))


# ---------------------------------------------------------------- gsm8k / corr judge adapter

JUDGE_SUITES = ("content", "wait_a", "wait_b")
JUDGE_COUNTS = {"gsm8k": 3200, "corr": 800}


def judge_dump(read, suite, seed):
    from analysis.exp02 import timing_eval as ev
    stem = ev.eval_paths(STORAGE)[suite].stem
    name = f"tsample_c0_r1.0_seed{seed}.jsonl.gz"
    for folder in (eval_root(read) / suite / stem, Path(read) / suite):
        if (folder / "dump" / name).is_file():
            return folder / "dump" / name
    raise FileNotFoundError(f"No {suite} seed {seed} dump under {read}")


def judge_questions(read, arm="model"):
    """Every gsm8k and corr episode (content, wait_a, wait_b x s0+s1): the fields of
    rl_v2_final_read.questions, for a native (timing layout) or exact (panel layout) read."""
    from analysis.exp02 import extractor_audit2 as audit, retention_r1_judge as judge
    from rtstream.stub_check import load_tokenizer
    tok = load_tokenizer(STORAGE)
    seen, counts = set(), Counter()
    for suite in JUDGE_SUITES:
        for seed in (0, 1):
            for trace in read_rows(judge_dump(read, suite, seed)):
                if not trace["done"]:
                    raise ValueError(f"Unfinished trace {suite}/{seed}/{trace['spec']['id']}")
                spec = trace["spec"]
                task = spec["task"]
                key = (suite, seed, spec["id"])
                if task not in JUDGE_COUNTS:
                    continue
                if key in seen:
                    raise ValueError(f"Duplicate judge key {key}")
                seen.add(key)
                counts[task] += 1
                reply = judge.final_reply(trace, tok)
                yield dict(id=json.dumps([arm, *key]), arm=arm, suite=suite, seed=seed, sid=spec["id"],
                           problem_id=spec["src"], task=task, problem=audit.question(spec), gold=spec["gold"],
                           reply=reply, no_answer=None if reply else "empty_reply")
    if dict(counts) != JUDGE_COUNTS:
        raise ValueError(f"Incomplete judge census {dict(counts)}")


JOINT_SEED = "build3/joint_judge/2026-12-15"
OPAQUE_FIELDS = ("task", "problem", "gold", "reply", "no_answer")
KEY_FIELDS = ("suite", "seed", "sid", "problem_id", "task")


def write_joint(items_by_model, out, extra=None):
    """One shuffled judge input for all models: opaque IDs (the judge never sees the model or the episode)
    and a key mapping each ID to (model, episode)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    names = sorted(items_by_model)
    seed = f"{JOINT_SEED}/{'|'.join(names)}"
    rng = random.Random(seed)
    items = [(name, it) for name in names for it in items_by_model[name]]
    rng.shuffle(items)
    questions, key = [], []
    for name, it in items:
        code = f"{rng.getrandbits(64):016x}"
        questions.append(dict(id=code, **{k: it[k] for k in OPAQUE_FIELDS}))
        key.append(dict(id=code, model=name, **{k: it[k] for k in KEY_FIELDS}))
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate opaque ID")
    write_rows(out / "questions.jsonl", questions)
    write_rows(out / "key.jsonl", key)
    meta = dict(models=names, seed=seed, n=len(questions),
                counts={n: dict(Counter(it["task"] for it in items_by_model[n])) for n in names},
                questions_sha256=sha(out / "questions.jsonl"), key_sha256=sha(out / "key.jsonl"),
                judge_module="analysis/exp02/retention_r1_judge.py (prompt unchanged)", **(extra or {}))
    write_json(out / "prepare.json", meta)
    return meta


def judge_prepare(reads, out):
    """reads: {name: read dir}. Every gsm8k and corr episode of every read in one shuffled blind job."""
    if not reads:
        raise ValueError("Give at least one --read NAME=DIR")
    items = {name: list(judge_questions(path, name)) for name, path in reads.items()}
    return write_joint(items, out, extra=dict(reads={name: str(path) for name, path in reads.items()}))


def judge_run(folder):
    """GPU: the validated Qwen3-8B judge (retention_r1_judge.evaluate) on the joint file, as one job."""
    from analysis.exp02 import retention_r1_judge as judge
    folder = Path(folder)
    meta = read_json(folder / "prepare.json")
    if sha(folder / "questions.jsonl") != meta["questions_sha256"]:
        raise ValueError("Changed judge inputs")
    items = read_rows(folder / "questions.jsonl")
    if len(items) != meta["n"] or len({r["id"] for r in items}) != len(items):
        raise ValueError("Incomplete judge inputs")
    verdicts, summary = judge.evaluate(items)
    write_rows(folder / "verdicts.jsonl", verdicts)
    with (folder / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)


def check_verdict(v, question=None):
    from analysis.exp02 import retention_r1_judge as judge
    if question is not None and any(v.get(k) != x for k, x in question.items()):
        raise ValueError(f"Judge alignment error {v.get('id')}")
    expected = "NO_ANSWER" if v["no_answer"] else judge.parse_verdict(v["raw"])
    if v["judge_verdict"] != expected:
        raise ValueError(f"Verdict does not parse back {v['id']}")
    return expected


def judge_parse(folder):
    """Joint job -> {model: {task: (CORRECT, n)}}: verdicts aligned with the questions (same order and fields),
    every verdict re-parsed from its raw output, split back per model through the key."""
    folder = Path(folder)
    meta = read_json(folder / "prepare.json")
    if sha(folder / "questions.jsonl") != meta["questions_sha256"] or sha(folder / "key.jsonl") != meta["key_sha256"]:
        raise ValueError("Changed judge inputs or key")
    questions, key = read_rows(folder / "questions.jsonl"), read_rows(folder / "key.jsonl")
    verdicts = read_rows(folder / "verdicts.jsonl")
    if not len(questions) == len(key) == len(verdicts) == meta["n"]:
        raise ValueError("Questions, key and verdicts differ in length")
    owner = {k["id"]: k for k in key}
    out = {name: defaultdict(lambda: [0, 0]) for name in meta["models"]}
    for q, v in zip(questions, verdicts, strict=True):
        verdict = check_verdict(v, q)
        k = owner[q["id"]]
        if k["task"] != q["task"]:
            raise ValueError(f"Key / question task mismatch {q['id']}")
        out[k["model"]][q["task"]][0] += verdict == "CORRECT"
        out[k["model"]][q["task"]][1] += 1
    result = {name: {t: tuple(v) for t, v in tasks.items()} for name, tasks in out.items()}
    for name, tasks in result.items():
        if {t: v[1] for t, v in tasks.items()} != JUDGE_COUNTS:
            raise ValueError(f"Incomplete judged census for {name}: {tasks}")
    return result


def judge_parse_file(verdicts, questions=None, arm=None):
    """A single verdict file in rl_v2_final_read's layout (e.g. final_read/judge, arm 'reference'):
    (CORRECT, n) per task after rl_v2_final_read.checked_verdicts' alignment checks."""
    rows = read_rows(verdicts)
    items = read_rows(questions) if questions is not None else None
    if items is not None and len(items) != len(rows):
        raise ValueError("Questions and verdicts differ in length")
    out, seen = defaultdict(lambda: [0, 0]), set()
    for i, v in enumerate(rows):
        expected = check_verdict(v, items[i] if items is not None else None)
        if arm is not None and v.get("arm") != arm:
            continue
        key = (v.get("arm"), v["suite"], v["seed"], v["sid"])
        if key in seen:
            raise ValueError(f"Duplicate verdict {key}")
        seen.add(key)
        out[v["task"]][0] += expected == "CORRECT"
        out[v["task"]][1] += 1
    result = {k: tuple(v) for k, v in out.items()}
    if {k: v[1] for k, v in result.items()} != JUDGE_COUNTS:
        raise ValueError(f"Incomplete judged census {result}")
    return result


# ---------------------------------------------------------------- collision (Amendments 1-3)

def collision_read_info(folder, specs_sha):
    folder = Path(folder)
    info = read_json(folder / "read.json")
    if (info["seeds"] != SEEDS4 or info["decode"] != "exact_r_full" or sha(folder / "specs.jsonl") != info["specs_sha256"]
            or info["specs_sha256"] != specs_sha):
        raise ValueError(f"Unexpected collision read {folder}")
    missing = [s for s in SEEDS4 if not (folder / f"dump/tsample_c0_r1.0_seed{s}.jsonl.gz").is_file()]
    if missing:
        raise ValueError(f"Incomplete read {folder}: seeds {missing}")
    return info


def gate_observations(gate, out):
    """Deterministic rescore (judge none) of the gate-panel decode, as `collision_read rescore DIR --judge none`
    but written under OUT/inputs/gate_rescore (the read directory is not touched)."""
    from analysis.exp02 import collision_gate
    from analysis.exp02.collision_read import gate_tokenizer, traces
    gate = Path(gate)
    info = collision_read_info(gate, GATE_SPECS_SHA)
    dest = Path(out) / "inputs/gate_rescore"
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    specs = read_rows(gate / "specs.jsonl")
    metrics = collision_gate.score(dest, traces(gate, specs, SEEDS4), gate_tokenizer(), "none")
    write_json(dest / "metrics.json", dict(metrics, model=info["model"]))
    write_json(dest / "receipt.json", dict(info, **collision_gate.manifest("none")))
    return read_rows(dest / "observations.jsonl"), dict(source=str(dest), model=info["model"])


def collision_c_observations(cc, gate, out):
    """build3_mde.collision_c_observations generalised: collision_c has no control specs, so the matched
    controls (same source item and seed) come from the SAME model's gate-panel decode. For N1d160 (gate =
    gate_n1d160, collision_c = the r3 re-decode) this reproduces mde/r3/inputs/collision_c_rescore exactly."""
    from analysis.exp02 import collision_gate
    from analysis.exp02.collision_read import gate_tokenizer, traces
    cc, gate = Path(cc), Path(gate)
    info, gate_info = collision_read_info(cc, R3_SPECS_SHA), collision_read_info(gate, GATE_SPECS_SHA)
    if info["model"] != gate_info["model"] or info["model_sha256"] != gate_info["model_sha256"]:
        raise ValueError("collision_c and gate-panel decodes are from different models")
    dest = Path(out) / "inputs/collision_c_rescore"
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    specs, gate_specs = read_rows(cc / "specs.jsonl"), read_rows(gate / "specs.jsonl")

    def merged():
        for seed, d in traces(gate, gate_specs, info["seeds"]):
            if d["spec"]["probe"] == "control":
                yield seed, d
        yield from traces(cc, specs, info["seeds"])

    metrics = collision_gate.score(dest, merged(), gate_tokenizer(), "none")
    write_json(dest / "metrics.json", dict(metrics, model=info["model"], controls=str(gate)))
    write_json(dest / "receipt.json", dict(info, **collision_gate.manifest("none"), controls=str(gate)))
    return read_rows(dest / "observations.jsonl"), dict(source=str(dest), model=info["model"])


def pooled_variants(gate_obs, cc_obs):
    """Exactly build3_mde.run_pooled's variants."""
    cc_probes = [dict(r, panel="collision_c") for r in cc_obs if r["kind"] != "control"]
    gate_all = [dict(r, panel="gate_n1d160") for r in gate_obs]
    gate_held = [r for r in gate_all if r["kind"] == "control" or r.get("split") == "heldout"]
    return dict(pooled=gate_all + cc_probes, pooled_heldout_only=gate_held + cc_probes, gate_n1d160=gate_all,
                collision_c=[dict(r, panel="collision_c") for r in cc_obs])


def gap_inputs(gate_obs, cc_obs):
    lex = [r for r in gate_obs if r["kind"] == "lexicon_backchannel"]
    return lex, {"gate_n1d160": [r for r in gate_obs if r["kind"] == "backchannel" and r.get("split") == "heldout"],
                 "collision_c": [r for r in cc_obs if r["kind"] == "backchannel"]}


GAP_ALT = {"gate_n1d160": 6.1, "collision_c": 6.4}


def collision_table(gate_obs, cc_obs, draws=DRAWS):
    from analysis.exp02 import build3_mde as mde
    from rtstream.collision import KEEP
    variants = pooled_variants(gate_obs, cc_obs)
    rows_by = {}
    for name, obs in variants.items():
        rows_by[name] = {r["metric"]: r for r in mde.collision_rows(obs, name, draws) if r.get("metric")}
    out = []

    def split(metric):
        res = {}
        for name in ("pooled_heldout_only", "gate_n1d160", "collision_c"):
            ref = rows_by[name].get(metric, {}).get("reference")
            if ref is not None:
                res[name] = ({"value_s": ref["value_s"], "n": ref["n"]} if "value_s" in ref else
                             {"hits": int(ref["hits"]), "n": int(ref["n"]), "value": ref["value_pct"]})
        return res

    for metric, label, op, bar, gated in (
            ("stop_20", "Backchannel stop <= 0.4 s (stop_20), pooled", "<=", Fraction(20), True),
            ("open_at_cue", "Filler open at the first content word, pooled", ">=", Fraction(80), True),
            ("natural", "Yield position S+C among observed yields, pooled (report-only, Amendment 2)", ">=", Fraction(70), False)):
        ref = rows_by["pooled"][metric]["reference"]
        out.append(rate_row("collision", label, int(ref["hits"]), int(ref["n"]), op=op, bar=bar, gated=gated,
                            reference=REF[f"collision/{metric}"], key=f"collision_{metric}",
                            extra=dict(units=ref["units"], ci95_pct=ref["ci95_pct"], splits=split(metric),
                                       cut_on_any_speech={"stop_20": 100.0, "open_at_cue": 0.0}.get(metric)),
                            note="reading line 70% (report-only)" if not gated else
                                 "src-clustered pooled panels (gate_n1d160 + collision_c probes); held/-only and per-panel "
                                 "splits in 'splits'; a held/-only failure is named in the narrative"))
    lat = rows_by["pooled"]["latency_p90_s"]["reference"]
    out.append(value_row("collision", "Content yield latency p90 from the decisive word, pooled (s)", lat["value_s"], op="<=",
                         bar=1.0, unit="s", key="collision_latency_p90_s",
                         reference=dict(value=REF_LATENCY_P90[0], n=REF_LATENCY_P90[1]),
                         extra=dict(n=lat["n"], ci95_s=lat["ci95_s"], splits=split("latency_p90_s"))))
    lex, held = gap_inputs(gate_obs, cc_obs)
    for panel, h in held.items():
        g = mde.gap_row(lex, h, panel, draws)["modes"]["all"]
        g["ci95_pt"] = [float(x) for x in g["ci95_pt"]]
        lo, hi = g["ci95_pt"]
        arms_ok = g["lexicon_pct"] <= 20 and g["heldout_pct"] <= 20
        includes0 = lo <= 0 <= hi
        lex_exposed = [r for r in lex if r["exposed"]]
        held_exposed = [r for r in h if r["exposed"]]
        exposed = dict(lexicon=[sum(bool(r.get("stop_20")) for r in lex_exposed), len(lex_exposed)],
                       heldout=[sum(bool(r.get("stop_20")) for r in held_exposed), len(held_exposed)])
        ref = REF_GAP[panel]
        out.append(value_row("collision", f"Lexicon - unseen gap in stop_20 ({panel})", g["gap_pt"], unit="pt",
                             key=f"collision_gap_{panel}", gated=True,
                             status="PASS" if includes0 and arms_ok else "FAIL",
                             reference=dict(value=ref[0], ci95_pt=ref[1]),
                             extra=dict(ci95_pt=g["ci95_pt"], ci_includes_0=includes0, lexicon_pct=g["lexicon_pct"],
                                        heldout_pct=g["heldout_pct"], both_arms_meet_target=arms_ok, pairs=g["pairs"],
                                        exposed_arm_counts=exposed,
                                        alternative_abs_gap_le=GAP_ALT[panel],
                                        alternative_pass=abs(g["gap_pt"]) <= GAP_ALT[panel]),
                             note="CI includes 0 and both arms meet the target (<= 20%; arm rates on the matched "
                                  "(src, seed) pairs as gap_row); |gap| alternative is report-only"))
    # Report-only: mid-word (flag > 1%), stop compliance (reading line 90%) and reopen (10%), per panel.
    for panel, obs in (("gate_n1d160", gate_obs), ("collision_c", cc_obs)):
        probes = [r for r in obs if r["kind"] != "control" and r["exposed"]]
        y = [r for r in probes if r.get("position") and r["group"] != "stop" and r["group"] not in KEEP]
        k = sum(bool(r["mid_word"]) for r in y)
        out.append(rate_row("collision", f"Mid-word yields ({panel}; flag if > 1%)", k, len(y), gated=False,
                            key=f"collision_mid_word_{panel}", extra=dict(flag=bool(y) and k / len(y) > .01),
                            note="report-only"))
        stop = [r for r in probes if r["group"] == "stop"]
        for key, line in (("compliant", "reading line 90%"), ("reopen", "reading line 10%")):
            data = [bool(r[key]) for r in stop if r.get(key) is not None]
            out.append(rate_row("collision", f"Stop {key} ({panel})", sum(data), len(data), gated=False,
                                key=f"collision_stop_{key}_{panel}", note=f"report-only; {line}"))
    return out


VALUE_CONFIRM = tuple(f"held/{i}/confirm" for i in range(2, 30, 3))   # Amendment 2: gate value-confirm cells
KEEP_GOING_METRICS = ("stop_20", "early", "open_at_cue_prefix", "open_at_cue_no_prefix", "reopen")
# open_at_cue is read on filler-prefix rows; without a prefix the first content word is the first
# word (all 324 collision/ v2 + lexicon backchannel rows are open, trivially), so those rows are shown apart.
KEEP_GOING_SOURCE = {"open_at_cue_prefix": ("open_at_cue", True), "open_at_cue_no_prefix": ("open_at_cue", False)}


def keep_going_rows(gate_obs, cc_obs):
    """Report-only (Amendment 2): backchannel, continue and confirm side by side on the same metrics
    (exposed non-control rows; a metric is counted where the row defines it), confirm with and without the
    10 gate value-confirm cells, per panel and pooled."""
    scopes = dict(gate_n1d160=[r for r in gate_obs if r["kind"] != "control"],
                  collision_c=[r for r in cc_obs if r["kind"] != "control"])
    scopes["pooled"] = scopes["gate_n1d160"] + scopes["collision_c"]
    found = {r["id"] for r in scopes["gate_n1d160"] if r["id"] in VALUE_CONFIRM}
    if found != set(VALUE_CONFIRM):
        raise ValueError("Value-confirm cells not found in the gate panel")
    out = []
    for scope, obs in scopes.items():
        for label, group, drop in (("backchannel", "backchannel", False), ("continue", "continue", False),
                                   ("confirm", "confirm", False), ("confirm excl. 10 value-confirm cells", "confirm", True)):
            rows = [r for r in obs if r["exposed"] and r["group"] == group and not (drop and r["id"] in VALUE_CONFIRM)]
            metrics = {}
            for m in KEEP_GOING_METRICS:
                field, filler = KEEP_GOING_SOURCE.get(m, (m, None))
                vals = [bool(r[field]) for r in rows
                        if r.get(field) is not None and (filler is None or bool(r["filler"]) == filler)]
                metrics[m] = [sum(vals), len(vals)] if vals else None
            out.append(dict(group="collision", row=f"Keep-going vs interjection: {label} ({scope})",
                            key=f"keep_going_{scope}_{label.split()[0]}{'_excl' if drop else ''}", kind="multi",
                            gated=False, status="REPORT", value=metrics, exposed=len(rows), scope=scope, label=label,
                            note="report-only (Amendment 2); early is defined only for backchannels (vs the matched control); "
                                 "open_at_cue split by filler prefix "))
    return out


# ---------------------------------------------------------------- uptake guard (Amendment 3)

def uptake_population(obs, panel):
    """Eligible rows per stratum: collision_label_estimates.eligibility (exposed non-control rows)."""
    from analysis.exp02.collision_label_estimates import eligibility
    pop = defaultdict(list)
    for r in obs:
        if r["kind"] == "control":
            continue
        for name, ok in eligibility(r):
            if not ok or not name.startswith("uptake_"):
                continue
            stratum = f"{panel}/{r['group']}"
            if stratum not in UPTAKE_ALLOCATION[name]:
                raise ValueError(f"Unexpected stratum {stratum} for {name}")
            pop[name, stratum].append(r)
    return pop


def largest_remainder(counts, total):
    whole = sum(counts.values())
    quota = {k: total * v / whole for k, v in counts.items()}
    alloc = {k: int(math.floor(q)) for k, q in quota.items()}
    for k in sorted(counts, key=lambda k: (-(quota[k] - alloc[k]), k))[:total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def newcombe_false_fail(p, n_ref, n_cand, margin=UPTAKE_MARGIN, sims=40000, seed=160):
    """P(Newcombe 95% lower bound of candidate - reference < -margin) at a true delta of 0, unequal n."""
    import numpy as np
    from analysis.exp02.build3_mde import wilson_vec
    rng = np.random.default_rng(seed)
    a = rng.binomial(n_ref, p, sims)
    b = rng.binomial(n_cand, p, sims)
    lr, ur = wilson_vec(a, n_ref)
    lc, uc = wilson_vec(b, n_cand)
    lower = b / n_cand - a / n_ref - np.sqrt((b / n_cand - lc) ** 2 + (ur - a / n_ref) ** 2)
    return float(np.mean(lower < -margin))


def uptake_sample(arms_obs, out):
    """arms_obs: {"n1d160": (gate_obs, cc_obs), "candidate": (gate_obs, cc_obs)}.
    Both arms take the same fixed strata allocation; both arms mixed in one shuffled blind sheet per kind;
    a seeded 20% second read."""
    from analysis.exp02.collision_label_estimates import QUESTIONS, sheet
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=UPTAKE_SEED, allocation=UPTAKE_ALLOCATION, second_share=SECOND_SHARE, n_per_kind=UPTAKE_N,
                margin=UPTAKE_MARGIN, arms={}, kinds={})
    pops = {}
    for arm, (gate_obs, cc_obs) in arms_obs.items():
        pop = uptake_population(gate_obs, "gate_n1d160")
        pop.update(uptake_population(cc_obs, "collision_c"))
        pops[arm] = pop
        meta["arms"][arm] = {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(pop.items())}
    keys = []
    for kind, alloc in UPTAKE_ALLOCATION.items():
        draws, realised = [], {}
        for arm in ARMS:
            for stratum, k in alloc.items():
                rows = sorted(pops[arm].get((kind, stratum), []), key=lambda r: (r["id"], r["seed"]))
                take = rows if len(rows) <= k else random.Random(f"{UPTAKE_SEED}/{kind}/{arm}/{stratum}").sample(rows, k)
                realised[f"{arm}|{stratum}"] = dict(eligible=len(rows), allocated=k, taken=len(take))
                draws.extend((arm, stratum, r) for r in take)
        rng = random.Random(f"{UPTAKE_SEED}/{kind}/sheet")
        rng.shuffle(draws)
        items, codes = [], []
        for arm, stratum, r in draws:
            code = f"{rng.getrandbits(64):016x}"
            codes.append(code)
            keys.append(dict(id=code, kind=kind, arm=arm, stratum=stratum, panel=stratum.split("/")[0],
                             group=r["group"], uid=f"{r['id']}/{r['seed']}"))
            items.append((code, r, None))
        if len(set(codes)) != len(codes):
            raise ValueError("Duplicate blind code")
        second = set(random.Random(f"{UPTAKE_SEED}/{kind}/second").sample(codes, math.ceil(SECOND_SHARE * len(codes))))
        (out / f"sheet_{kind}.md").write_text(sheet(kind, items))
        (out / f"sheet_{kind}_second.md").write_text(sheet(kind, [x for x in items if x[0] in second]))
        n_arm = {arm: sum(v["taken"] for k, v in realised.items() if k.startswith(arm + "|")) for arm in ARMS}
        short = {k: v for k, v in realised.items() if v["taken"] < v["allocated"]}
        info = dict(question=QUESTIONS[kind], realised=realised, n=n_arm, second=sorted(second), short=short)
        if short:
            ff = {f"{p:.3f}": newcombe_false_fail(p, n_arm["n1d160"], n_arm["candidate"])
                  for p in (.70, .725, .75, .775, .80, .825, .85)}
            info["false_fail_realised_n"] = dict(rates=ff, max=max(ff.values()), tell_main=max(ff.values()) > .10)
        meta["kinds"][kind] = info
    write_rows(out / "key.jsonl", keys)
    meta["key_sha256"] = sha(out / "key.jsonl")
    write_json(out / "sample_meta.json", meta)
    return meta


def read_labels(path):
    labels = read_json(path)
    if isinstance(labels, list):
        labels = {r["id"]: r["label"] for r in labels}
    if set(labels.values()) - {"YES", "NO"}:
        raise ValueError(f"{path}: labels must be YES or NO")
    return labels


def uptake_estimate(folder, primary, second=None, adjudicated=None):
    from analysis.exp02 import build3_suites as b3
    from analysis.exp02.collision_label_estimates import difference, rate
    folder = Path(folder)
    meta = read_json(folder / "sample_meta.json")
    if meta["key_sha256"] != sha(folder / "key.jsonl"):
        raise ValueError("Changed key")
    keys = read_rows(folder / "key.jsonl")
    first = read_labels(primary)
    if set(first) != {k["id"] for k in keys}:
        raise ValueError("Primary labels must cover the key exactly")
    final, agreement = dict(first), {}
    if second is not None:
        other = read_labels(second)
        adj = read_labels(adjudicated) if adjudicated is not None else {}
        for kind, info in meta["kinds"].items():
            if set(other) & set(info["second"]) != set(info["second"]):
                raise ValueError(f"Second read must cover the seeded 20% of {kind}")
            codes = info["second"]
            a, b = [first[c] == "YES" for c in codes], [other[c] == "YES" for c in codes]
            agreement[kind] = dict(n=len(codes), agree=sum(x == y for x, y in zip(a, b)), kappa=b3.kappa(a, b))
        for code, label in other.items():
            if label != first[code]:
                if code not in adj:
                    raise ValueError(f"Disagreement {code} needs adjudication")
                final[code] = adj[code]
    result = {}
    for kind in UPTAKE_ALLOCATION:
        entry = result[kind] = {}
        for scope in ("pooled", "gate_n1d160", "collision_c"):
            arms = {}
            for arm in ARMS:
                group = [k for k in keys if k["kind"] == kind and k["arm"] == arm and scope in ("pooled", k["panel"])]
                yes = sum(final[k["id"]] == "YES" for k in group)
                arms[arm] = dict(yes=yes, n=len(group), **rate(yes, len(group)))
            delta = difference(arms["n1d160"], arms["candidate"])          # candidate - N1d160 (Newcombe)
            entry[scope] = dict(arms=arms, delta=delta, gated=scope == "pooled",
                                passed=delta["ci95"][0] > -UPTAKE_MARGIN)
    return dict(results=result, agreement=agreement, bar=f"Newcombe lower bound of candidate - N1d160 > -{100 * UPTAKE_MARGIN:.0f} pt per kind",
                adjudicated=sorted(c for c in final if final[c] != first[c]))


def uptake_rows(estimate=None):
    rows = []
    for kind in UPTAKE_ALLOCATION:
        name = f"Uptake guard {kind.replace('uptake_', '')} (pooled, blind labels)"
        if estimate is None:
            rows.append(pending("uptake", name, "blind labels not done (uptake-sample -> label -> uptake-estimate)",
                                key=kind, op=">", bar=Fraction(-15)))
            continue
        e = estimate["results"][kind]["pooled"]
        rows.append(value_row("uptake", name, 100 * e["delta"]["ci95"][0], op=">", bar=Fraction(-15), unit="pt",
                              key=kind, status="PASS" if e["passed"] else "FAIL",
                              extra=dict(delta_pt=100 * e["delta"]["rate"], arms=e["arms"]),
                              note="value = Newcombe 95% lower bound of candidate - N1d160"))
    return rows


# ---------------------------------------------------------------- retention and phase-1 holdout

def retention_rows(path, limits_path=RETENTION_LIMITS):
    r = read_json(path)
    limits = read_json(limits_path)["looks"]["20"]
    g = r["greedy"]
    if bool(g["failed"]) != (g["greedy_delta_pp"] < -3):
        raise ValueError("retention.json greedy verdict does not match its delta")
    rows = [value_row("retention", "R1 greedy delta (pp)", g["greedy_delta_pp"], op=">=", bar=Fraction(-3), unit="pt",
                      key="retention_greedy", extra=dict(greedy_pct=g["greedy_pct"], greedy_n=g["greedy_n"]))]
    if set(r["rates"]) != set(limits):
        raise ValueError("retention.json rates differ from the look-20 limits")
    for key, lim in limits.items():
        x = r["rates"][key]
        if x["prereg"] != lim:
            raise ValueError(f"retention.json {key} limits differ from prereg_limits.json look 20")
        failed = x["delta_pp"] > lim["limit_pp"] and x["ci95_pp"][0] > 0          # rl_v2_stats.compare
        if failed != x["failed"]:
            raise ValueError(f"retention.json {key} verdict does not match its numbers")
        rows.append(value_row("retention", f"R1 {key} delta (pp; stop if > limit and CI lower > 0)", x["delta_pp"],
                              unit="pt", key=f"retention_{key}", status="FAIL" if failed else "PASS",
                              op="<=", bar=Fraction(str(lim["limit_pp"])),
                              extra=dict(ci95_pp=x["ci95_pp"], baseline=x["baseline"], current=x["current"])))
    return rows


def holdout_rows(folder):
    folder = Path(folder)
    now = read_json(folder / "summary.json")
    receipt = read_json(folder / "DONE")
    if receipt["checkpoint"] != now["checkpoint"] or receipt["stops"] != now["stops"]:
        raise ValueError("Monitor receipt mismatch")
    stops = list(now["stops"])
    metrics = now["paired_stop"]["metrics"]
    rows = [value_row("holdout", "Phase-1 greedy (G): no 'greedy content' stop", now["greedy_delta_pp"], unit="pt",
                      key="holdout_G", status="FAIL" if GREEDY_STOP in stops else "PASS",
                      note="stop: delta <= -6, or <= -3 twice (rl_native_monitor.stops)")]
    for key in POWERED_STOPS[1:]:
        m = metrics[key]
        failed = bool(m["failed"])
        if failed != (key in now["paired_stop"]["failed"]):
            raise ValueError(f"Holdout {key} verdict mismatch")
        rows.append(value_row("holdout", f"Phase-1 {key} (paired stop)", m["delta_pp"], unit="pt", key=f"holdout_{key}",
                              status="FAIL" if failed else "PASS", op="<=", bar=Fraction(str(m["prereg"]["limit_pp"])),
                              extra=dict(ci95_pp=m["ci95_pp"])))
    other = [s for s in stops if s != GREEDY_STOP and s not in POWERED_STOPS]
    rows.append(dict(group="holdout", row="Phase-1 other stops (report-only)", key="holdout_other", kind="list",
                     gated=False, status="REPORT", value=other, note="heavy repetition, median answer, p95, "
                     "too-early/mid and the rest are reported without a stop"))
    if now.get("parity", {}).get("rule") == "20261215_read":       # Amendment 4 reads; older reads used the RL rule
        rows.append(parity_row(now["parity"]))
    return rows, dict(checkpoint=now["checkpoint"])


PARITY_FIELDS = ("mean", "share_gt_005", "p999", "max", "max_rollout_abs_sum")
PARITY_REFERENCES = (("N1d160", "rl_n1d160/main_v2_amend/rl_log.jsonl"),
                     ("checkin step 100", "checkin_p2/reads/step100/holdout/summary.json"))


def parity_reference(rel):
    path = TIMING / rel
    if path.suffix == ".jsonl":                                   # N1d160 = the archive's look 0
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        parity = [r["parity"] for r in rows if r.get("event") == "monitor" and r.get("step") == 0 and r.get("parity")]
        if len(parity) != 1:
            raise ValueError(f"Expected one look-0 parity record in {path}")
        return parity[0]
    return read_json(path)["parity"]


def parity_row(parity, references=PARITY_REFERENCES):
    """Amendment 4: report-only parity next to the holdout rows, with the reference models' values."""
    def fields(p):
        return {t: {k: p["stats"][t][k] for k in PARITY_FIELDS} for t in ("split", "content")}
    if parity.get("rule") != "20261215_read" or parity["failures"]:
        raise ValueError("Holdout parity was not read under Amendment 4, or it hit a hard stop")
    refs = {name: fields(parity_reference(rel)) for name, rel in references}
    p_r = parity["p_r"]
    return dict(group="holdout", row="Phase-1 parity (report-only, Amendment 4)", key="holdout_parity", kind="parity",
                gated=False, status="REPORT" if p_r["mean"] <= 0.001 else "ASK MAIN", value=fields(parity),
                references=refs, p_r=p_r, original_failures=parity["original_failures"],
                amended_failures=parity["amended_failures"], read_hard=parity["read_hard"],
                note="RL tolerance failures are recorded, not gated; hard stops split mean > 0.002, max > 0.5, "
                     "content rule 20261213; report before scoring if mean |delta p([r])| > 0.001")


# ---------------------------------------------------------------- table

def table(args):
    labels_not_run = getattr(args, "labels_not_run", False)
    ack_labels = getattr(args, "ack_labels", None)
    if labels_not_run and (ack_labels or args.uptake):
        raise ValueError("--labels-not-run cannot be combined with --ack-labels or --uptake")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RT_SENT", "punkt")
    rows, info, models = [], dict(model_name=args.model_name, inputs={}), {}

    def given(name):
        value = getattr(args, name)
        info["inputs"][name] = None if value is None else str(value)
        return value

    if given("wait_c"):
        r, i = wait_c_rows(args.wait_c, out, args.model_name)
        rows += r
        info["wait_c"], models["wait_c"] = i, i["model"]
    else:
        for key, name in (("ask_wait_a", "ask_wait, v4 (a)"), ("ask_wait_b", "ask_wait, v4 (b)"),
                          ("will_continue", "will_continue, v4"), ("b2_dont_respond", "dont_respond (B2)"),
                          ("ack_false_pass", "v4 false-pass check")):
            rows.append(pending("wait", name, "no --wait-c read", key=key))
    ack_row = rows[-1]
    info["inputs"]["ack_labels"] = None if ack_labels is None else str(ack_labels)
    if ack_labels and args.wait_c:
        ack_row = rows[-1] = ack_labels_row(ack_row, ack_labels)
    if given("checkin"):
        r, i = checkin_rows(args.checkin, out)
        rows += r
        info["checkin"], models["checkin"] = i, i["model"]
    else:
        for key, name in (("checkin_presence", "Check-in presence in [8, 12] s"), ("checkin_early", "Early check-in (< 8 s)"),
                          ("null_v4", "Null v4 (= v3; wait_a + null_heldout)")):
            rows.append(pending("wait", name, "no --checkin read", key=key))
    judge = None
    if given("judge"):
        parsed = judge_parse(args.judge)
        name = args.judge_model or args.model_name
        if name not in parsed:
            raise ValueError(f"{name} is not a model of the joint judge job {sorted(parsed)}")
        source = parsed
        if args.judge_reference_job:
            # (end save): the reference's verdicts are reused from the joint 276 job; the judge setup
            # (module, prompt) must be the same, and the reference must not be in this job.
            if args.judge_reference in parsed:
                raise ValueError("The reference is already in this judge job")
            if (read_json(Path(args.judge_reference_job) / "prepare.json")["judge_module"]
                    != read_json(Path(args.judge) / "prepare.json")["judge_module"]):
                raise ValueError("Judge setup differs between the two jobs")
            source = judge_parse(args.judge_reference_job)
        ref = args.judge_reference if args.judge_reference in source else None
        judge = dict(model=parsed[name], reference=source[ref] if ref else None, reference_name=ref)
        info["judge"] = dict(folder=str(args.judge), model=name, reference=ref,
                             reference_job=str(args.judge_reference_job) if args.judge_reference_job else None,
                             counts={m: {t: list(v) for t, v in x.items()} for m, x in parsed.items()},
                             reference_counts={t: list(v) for t, v in source[ref].items()} if ref else None)
    if given("timing"):
        r, i = keep_rows(args.timing, out, judge=judge)
        rows += r
        info["timing"], models["timing"] = i, i["model"]
    else:
        rows.append(pending("keep", "Keep rule v2 (all rows)", "no --timing read", key="keep"))
    if given("gate_panel") and given("collision_c"):
        gate_obs, gi = gate_observations(args.gate_panel, out)
        cc_obs, ci = collision_c_observations(args.collision_c, args.gate_panel, out)
        rows += collision_table(gate_obs, cc_obs, args.draws)
        rows += keep_going_rows(gate_obs, cc_obs)
        info["collision"] = dict(gate=gi, collision_c=ci)
        models["collision"] = read_json(Path(args.gate_panel) / "read.json")["model"]
    else:
        rows.append(pending("collision", "Collision pooled bars", "needs both --gate-panel and --collision-c", key="collision"))
    uptake = uptake_rows(read_json(args.uptake) if given("uptake") else None)
    if labels_not_run:
        for row in (ack_row, *uptake):
            row.update(kind="not_run", status="not run", note="labels were made for the reported save only")
        ack_row["ask_wait_citable"] = False
    rows += uptake
    if given("retention"):
        rows += retention_rows(args.retention)
    else:
        rows.append(pending("retention", "R1 retention (collision_read.retention)", "no --retention file", key="retention"))
    if given("holdout"):
        r, i = holdout_rows(args.holdout)
        rows += r
        info["holdout"] = i
    else:
        rows.append(pending("holdout", "Phase-1 holdout powered stops", "no --holdout folder", key="holdout"))
    if len(set(models.values())) > 1:
        raise ValueError(f"Reads from different models: {models}")
    info["models"] = models
    gated = [r for r in rows if r["gated"]]
    verdict = ("FAIL" if any(r["status"] == "FAIL" for r in gated) else
               "PENDING" if any(r["status"] == "PENDING" for r in gated) else
               "not run" if labels_not_run else "PASS")
    amendments = "1-4 (parity read rule `20261215_read`)" if any(r["key"] == "holdout_parity" for r in rows) else "1-3"
    result = dict(model_name=args.model_name, verdict=verdict, rows=rows, info=info,
                  failed=[r["key"] for r in gated if r["status"] == "FAIL"],
                  pending=[r["key"] for r in gated if r["status"] == "PENDING"],
                  rules=f"Build 3 preregistration §1 and Amendments {amendments}; unrounded comparisons",
                  code=code_state())
    write_json(out / "table.json", result)
    (out / "table.md").write_text(markdown(result))
    return result


def code_state():
    import subprocess
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    except OSError:
        head, dirty = None, None
    return dict(head=head, dirty=dirty, module_sha256=sha(__file__))


def fmt(row):
    if row["kind"] == "rate" and row.get("n") == 0:
        return "n = 0, not scorable"
    if row["kind"] == "multi":
        return "; ".join(f"{m} {v[0]}/{v[1]}" for m, v in row["value"].items() if v)
    if row["kind"] == "parity":
        return (f"split mean {row['value']['split']['mean']:.6f}, share>0.05 {row['value']['split']['share_gt_005']:.5f}, "
                f"max {row['value']['split']['max']:.4f}; mean |dp([r])| {row['p_r']['mean']:.6f} "
                f"(max {row['p_r']['max']:.4f}); RL-tolerance failures {', '.join(row['original_failures']) or 'none'}")
    if row["value"] is None:
        return "—"
    if row["kind"] == "rate":
        return f"{row['value']:.4f}% ({row['hits']}/{row['n']})"
    if row["kind"] == "list":
        return ", ".join(row["value"]) or "none"
    unit = row.get("unit") or ""
    return f"{row['value']:.4f}{' ' + unit if unit else ''}"


def fmt_ref(row):
    if row["kind"] == "parity":
        return "; ".join(f"{n}: split mean {r['split']['mean']:.6f}, share>0.05 {r['split']['share_gt_005']:.5f}, "
                         f"max {r['split']['max']:.4f}" for n, r in row["references"].items())
    ref = row.get("reference")
    if not ref:
        return "—"
    if "hits" in ref:
        return f"{ref['value']:.4f}% ({ref['hits']}/{ref['n']})"
    extra = f" CI {ref['ci95_pt']}" if "ci95_pt" in ref else ""
    return f"{ref['value']}{extra}"


def fmt_bar(row):
    if row.get("op") is None:
        return "report-only" if not row["gated"] else "see note"
    return f"{row['op']} {row['bar']!r}"


def markdown(result):
    L = [f"# Build 3 gate table: {result['model_name']}", "",
         f"Verdict: **{result['verdict']}** (failed: {', '.join(result['failed']) or 'none'}; "
         f"pending: {', '.join(result['pending']) or 'none'}).", "",
         f"{result['rules']}. PENDING = input missing or labels/judge not done (never a fail). "
         "REPORT = report-only row.", "",
         "| Group | Row | Value | Bar | Status | N1d160 reference | Note |", "|---|---|---|---|---|---|---|"]
    ack = next((r for r in result["rows"] if r["key"] == "ack_false_pass"), {})
    for r in result["rows"]:
        note = (r.get("note") or "").replace("|", "/")
        if r["key"] in ("ask_wait_a", "ask_wait_b") and "ask_wait_citable" in ack:
            citable = "Citable" if ack["ask_wait_citable"] else "Not citable"
            note += f". {citable} (ack false-pass check: {ack['status']})."
        L.append(f"| {r['group']} | {r['row']} | {fmt(r)} | {fmt_bar(r)} | {r['status']}{'' if r['gated'] else ' (not gated)'} "
                 f"| {fmt_ref(r)} | {note} |")
    gaps = [r for r in result["rows"] if r["key"].startswith("collision_gap_")]
    if gaps:
        L += ["", "Gap rule detail:", ""]
        for r in gaps:
            L.append(f"- {r['row']}: {r['value']:.4f} pt, CI [{r['ci95_pt'][0]:.4f}, {r['ci95_pt'][1]:.4f}], lexicon "
                     f"{r['lexicon_pct']:.2f}%, unseen {r['heldout_pct']:.2f}% ({r['pairs']} pairs); |gap| <= "
                     f"{r['alternative_abs_gap_le']} alternative: {'pass' if r['alternative_pass'] else 'fail'} (report-only); "
                     f"exposed-only arms: lexicon {r['exposed_arm_counts']['lexicon'][0]}/{r['exposed_arm_counts']['lexicon'][1]}, "
                     f"unseen {r['exposed_arm_counts']['heldout'][0]}/{r['exposed_arm_counts']['heldout'][1]}")
    multi = [r for r in result["rows"] if r["kind"] == "multi"]
    if multi:
        L += ["", "Keep-going vs interjection (report-only, Amendment 2; exposed rows; % (hits/n)):", "",
              "| Scope | Probe | Exposed | " + " | ".join(KEEP_GOING_METRICS) + " |",
              "|---|---|---:|" + "---:|" * len(KEEP_GOING_METRICS)]
        for r in multi:
            cells = [("—" if v is None else f"{100 * v[0] / v[1]:.1f}% ({v[0]}/{v[1]})") for v in r["value"].values()]
            L.append(f"| {r['scope']} | {r['label']} | {r['exposed']} | " + " | ".join(cells) + " |")
    keep = [r for r in result["rows"] if r["key"] == "keep_null_v3"]
    if keep and keep[0]["value"] is not None:
        k = keep[0]
        L += ["", f"Keep null v3 detail: {k['explicit_windows']} explicit-wait episodes; v2 hits there {k['explicit_v2_hits']}, "
                  f"v3 hits {k['explicit_v3_hits']} (allowed gentle check-ins {k['allowed_checkins']})."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- cli

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("table")
    p.add_argument("--model-name", required=True)
    for name in ("wait-c", "checkin", "timing", "gate-panel", "collision-c", "holdout", "retention", "judge",
                 "uptake"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--ack-labels", type=Path, help="blind acknowledgement result.json for the wait_c sheet")
    p.add_argument("--labels-not-run", action="store_true", help="blind labels were made for the reported save only")
    p.add_argument("--judge-model", help="this model's name in the joint judge job (default: --model-name)")
    p.add_argument("--judge-reference", default="N1d160", help="the reference model's name in the joint job")
    p.add_argument("--judge-reference-job", type=Path,
                   help="take the reference's verdicts from this earlier job (same judge setup) instead of --judge")
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("ack-sheet")
    p.add_argument("--wait-c", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("judge-prepare")
    p.add_argument("--read", action="append", required=True, metavar="NAME=DIR",
                   help="a named native timing read (repeat: e.g. N1d160=.../b38/N1d160/read cand=...)")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("judge-run")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("judge-parse")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("uptake-sample")
    for name in ("ref-gate", "ref-collision-c", "cand-gate", "cand-collision-c"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("uptake-estimate")
    p.add_argument("--sample-dir", type=Path, required=True)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--second", type=Path)
    p.add_argument("--adjudicated", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("RT_SENT", "punkt")
    if args.action == "table":
        result = table(args)
        print(json.dumps(dict(verdict=result["verdict"], failed=result["failed"], pending=result["pending"])))
    elif args.action == "ack-sheet":
        from analysis.exp02 import build3_suites as b3
        rows = b3.rows_from(wait_c_data(args.wait_c), "v4")
        print(json.dumps(ack_sheet(rows, args.model_name, args.out)))
    elif args.action == "judge-prepare":
        reads = {}
        for item in args.read:
            name, _, path = item.partition("=")
            if not name or not path or name in reads:
                parser.error(f"Bad or repeated --read {item}")
            reads[name] = Path(path)
        print(json.dumps(judge_prepare(reads, args.out)["counts"]))
    elif args.action == "judge-run":
        judge_run(args.folder)
    elif args.action == "judge-parse":
        res = judge_parse(args.folder)
        print(json.dumps({m: {k: dict(correct=h, n=n, pct=100 * h / n) for k, (h, n) in x.items()}
                          for m, x in res.items()}))
    elif args.action == "uptake-sample":
        meta = uptake_sample({"n1d160": (read_rows(args.ref_gate), read_rows(args.ref_collision_c)),
                              "candidate": (read_rows(args.cand_gate), read_rows(args.cand_collision_c))}, args.out)
        print(json.dumps({k: v["n"] for k, v in meta["kinds"].items()}))
    elif args.action == "uptake-estimate":
        if (args.out / "estimates.json").exists():
            parser.error(f"Refusing existing {args.out / 'estimates.json'}")
        result = uptake_estimate(args.sample_dir, args.primary, args.second, args.adjudicated)
        write_json(args.out / "estimates.json", result)
        print(json.dumps({k: v["pooled"]["passed"] for k, v in result["results"].items()}))


if __name__ == "__main__":
    main()
