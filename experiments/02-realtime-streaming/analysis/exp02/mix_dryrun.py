"""Mix-assembly dry run (CPU; writes ids and a report, no training files). Every source except the P2v2
formats / WildChat cells (still generating):
  old (P2, 8B set)  kept spec ids agg_v9_8b/kept_{task}.txt minus agg_v9_8b/vote8_remove.txt; the episode per id from
                    the consolidated rebuild (*_clean$OLD_SUFFIX: corr {set}_sNN_corr, gsm8k / null agg_v8_relayout_8b
                    {set}_sNN_math, dolly {set}_sNN_dolly with the early repair for shards 0-7), the first candidate
                    p2_filter.accept passes (as rtstream.p3_data)
  new (P2v2 full run)  frf_general (dolly), fr_gsm8k / fr_null (kept as built, decision 27 Nov), frf_corr (when DONE),
                    frf_lmath_s0..s3 (and frf_lmath_retry when DONE): the first accepted candidate per spec (rounds 0-1)
  exclusions        the AQuA option / figure detector (aqua_optiondep_v6/mix_exclude.jsonl; new gsm8k / null / corr),
                    the extended LaTeX gate (p2_filter.latex_ext_hits on the final reply, every set), and the RM
                    placeholder rule when PRED is given (scorer_1p7b_p: dolly episodes with a placeholder constraint
                    are rejected when placeholder_ok < 0.4; the program rule is already in accept)
  branches          late-opening recovery branches (rtstream.p3_data.branch_of, delay 1 or 2 s) for FRAC (0.3) of
                    the streaming episodes, among the eligible
  chat              the plain-chat examples (chat_examples_b3.jsonl) at CHAT_SHARE (0.12) of the final mix
Report per task and source: counts after each step, branches, and the early / revise / detail shares (spec flags) of
the kept episodes; examples of each exclusion.
Usage (vLLM venv, CPU): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_ARM=A RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1
    PYTHONPATH=. python analysis/exp02/mix_dryrun.py OUT_DIR [PRED.jsonl ...]
Env: OLD_SUFFIX (default _rb1127), NEW_SUFFIX (a new cell's re-clean where it exists), FRAC, CHAT_SHARE, RM_FLOOR (0.15:
rm_target below it is rejected where a scorer prediction exists), MIX_RULES (1: the adopted reject rules
a3 / b / c1 / d1 of rtstream.reject_rules, first firing), MIX_EXCLUDE_MANUAL (post-selection JSONL).
"""
from rtstream import paths as rtpaths

import collections
import glob
import json
import os
import random
import sys

from analysis.exp02.mix_manual import apply_manual, chat_sample

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
P = f"{S}/runs/p2v2_pilot"
SD = f"{S}/runs/fullrun_specs/fr_B_K5.1f"
OLD_SUFFIX = os.environ.get("OLD_SUFFIX", "_rb1127")
NEW_SUFFIX = os.environ.get("NEW_SUFFIX", "")      # a new cell's re-clean (e.g. _mf1127) where it exists, else _clean
FLOOR = float(os.environ.get("RM_FLOOR", "0.15"))  # rm_target < 0.15 rejected where a prediction exists
RULES = os.environ.get("MIX_RULES", "1") == "1"    # the adopted reject rules (rtstream.reject_rules.adopted)
# (d2): D2_HITS = jobs file of every d2 hit (id, src, state2: 4 = the answer unfinished at the remark, 5 =
# finished); D2_REPAIRED = comma-separated cleaned repaired episodes (first accepted per spec). A ⑤ hit with a repaired
# episode is replaced by it (it then goes through every exclusion like any other); other d2 hits are cut
D2_HITS = os.environ.get("D2_HITS", "")
D2_REPAIRED = [x for x in os.environ.get("D2_REPAIRED", "").split(",") if x]
FRAC = float(os.environ.get("FRAC", "0.3"))
CHAT_SHARE = float(os.environ.get("CHAT_SHARE", "0.12"))
OLD_TASKS = ("corr", "gsm8k", "null", "dolly")


def ids_of(path):
    return {x.strip() for x in open(path) if x.strip()} if os.path.exists(path) else set()


def first_accepted(eps, tok, pf, key):
    for d in sorted(eps, key=key):
        if pf.accept(d, tok):
            return d
    return None


def _exists(path):
    """episodes.jsonl or its gzipped form (the old clean dirs hold episodes.jsonl.gz; open_jsonl reads either)."""
    return os.path.exists(path) or os.path.exists(path + ".gz")


def old_episodes(task, want, tok, pf, open_jsonl, c):
    out, rep = {}, collections.defaultdict(list)
    if task == "dolly":
        rp = f"{F}/repair_dolly_s00_07_early_clean{OLD_SUFFIX}/episodes.jsonl"
        if _exists(rp):
            for l in open_jsonl(rp):
                d = json.loads(l)
                if d["spec"]["id"] in want:
                    rep[d["spec"]["id"]].append(d)
        else:
            c["dolly_repair_missing"] += 1
    for s in range(16):
        if task == "corr":
            path = f"{F}/8b_s{s:02d}_corr_clean{OLD_SUFFIX}/episodes.jsonl"
        elif task in ("gsm8k", "null"):
            path = f"{F}/agg_v8_relayout_8b/8b_s{s:02d}_math_clean{OLD_SUFFIX}/episodes.jsonl"
        else:
            path = f"{F}/8b_s{s:02d}_dolly_clean{OLD_SUFFIX}/episodes.jsonl"
        if not _exists(path):
            c[f"old_{task}_shard_missing"] += 1
            continue
        eps = collections.defaultdict(list)
        for l in open_jsonl(path):
            d = json.loads(l)
            sid = d["spec"]["id"]
            if sid in want and d["spec"]["task"] == task and sid not in out:
                eps[sid].append(d)
        for sid, ds in eps.items():
            use = rep[sid] if (task == "dolly" and s < 8 and sid in rep) else ds
            key = ((lambda d: ((d.get("resume") or {}).get("fallback", False),
                               (d.get("resume") or {}).get("attempt", d["spec"].get("round", 0))))
                   if task == "dolly" else (lambda d: d["spec"].get("round", 0)))
            k = first_accepted(use, tok, pf, key)
            if k is not None:
                out[sid] = k
    return out


def new_clean(run):
    return f"{run}_clean{NEW_SUFFIX}" if NEW_SUFFIX and _exists(f"{run}_clean{NEW_SUFFIX}/episodes.jsonl") else f"{run}_clean"


def new_episodes(run, tok, pf, open_jsonl):
    by = collections.defaultdict(list)
    for l in open_jsonl(f"{new_clean(run)}/episodes.jsonl"):
        d = json.loads(l)
        if d["spec"].get("round", 0) <= 1:
            by[d["spec"]["id"]].append(d)
    out = {}
    for sid, ds in by.items():
        k = first_accepted(ds, tok, pf, lambda d: (d["spec"].get("round", 0), d["spec"].get("cand", 0)))
        if k is not None:
            out[sid] = k
    return out


def main(out_dir, *preds, baseline_dir=None):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer
    import rtstream.p2_filter as pf
    from rtstream import p3_data
    from rtstream.jsonl_io import open_jsonl
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    os.makedirs(out_dir, exist_ok=True)
    c = collections.Counter()
    # placeholder predictions (scorer pass): key "name|cell|spec_id" -> placeholder_ok
    ph, rmt = {}, {}
    for p in preds:
        for l in open(p):
            r = json.loads(l)
            ph[r["key"].split("|", 2)[-1]] = (r.get("pred") or {}).get("placeholder_ok")
            rmt[r["key"].split("|", 2)[-1]] = (r.get("pred") or {}).get("rm_target")
    from rtstream import reject_rules as RR
    excl_aqua = {json.loads(l)["id"] for f in glob.glob(f"{S}/runs/fullrun_specs/*/aqua_optiondep_v6/mix_exclude.jsonl")
                 for l in open(f)}
    vote8_rm = ids_of(f"{F}/agg_v9_8b/vote8_remove.txt")
    sources = []                                    # (task, source, {sid: episode})
    for task in OLD_TASKS:
        want = ids_of(f"{F}/agg_v9_8b/kept_{task}.txt")
        c[f"old_{task}_kept_ids"] = len(want)
        if task != "dolly":
            c[f"old_{task}_vote8_removed"] = len(want & vote8_rm)
            want -= vote8_rm
        eps = old_episodes(task, want, tok, pf, open_jsonl, c)
        c[f"old_{task}_after_rebuild"] = len(eps)
        sources.append((task, "old_p2", eps))
    new_cells = dict(dolly=["frf_general", "frf_formats", "frf_wildchat"], gsm8k=["fr_gsm8k"], null=["fr_null"], corr=["frf_corr"],
                     lmath=["frf_lmath_s0", "frf_lmath_s1", "frf_lmath_s2", "frf_lmath_s3", "frf_lmath_retry"])
    for task, cells in new_cells.items():
        eps = {}
        for cell in cells:
            if not os.path.exists(f"{P}/{cell}/DONE"):
                c[f"new_{cell}_not_done"] += 1
                continue
            e = new_episodes(f"{P}/{cell}", tok, pf, open_jsonl)
            c[f"new_{cell}_kept"] = len(e)
            c[f"new_{cell}_clean_dir:{os.path.basename(new_clean(f'{P}/{cell}'))}"] += 1
            eps.update(e)
        sources.append((task, "new_p2v2", eps))
    # d2: replace repaired ⑤ hits, cut the rest
    d2_state, d2_rep = {}, {}
    if D2_HITS:
        for l in open(D2_HITS):
            j = json.loads(l)
            d2_state[(j["src"], j["id"])] = j.get("state2")
        for p in D2_REPAIRED:
            for l in open(p):
                r = json.loads(l)
                d2_rep.setdefault((r["src"], r["spec"]["id"]), r)
        for i, (task, src, eps) in enumerate(sources):
            if task != "null":
                continue
            for sid in list(eps):
                st = d2_state.get((src, sid))
                if st is None:
                    continue
                if st == "5" and (src, sid) in d2_rep:
                    eps[sid] = d2_rep[(src, sid)]
                    c[f"{src}_null_d2_repaired"] += 1
                else:
                    del eps[sid]
                    c[f"{src}_null_excl_d2_cut{st}"] += 1
    # exclusions
    ex_examples = collections.defaultdict(list)
    kept = []                                       # (task, source, sid, episode)
    for task, src, eps in sources:
        for sid, d in sorted(eps.items()):
            reply = pf.final_reply(d, tok) or pf.stream_text(d, tok, "reply")
            why = None
            if src == "new_p2v2" and sid in excl_aqua:
                why = "aqua_option_or_figure"
            elif pf.latex_ext_hits(reply):
                why = "latex_ext"
            elif task == "dolly" and ph.get(sid) is not None and ph[sid] < 0.4 and any(
                    "number_placeholders" in k.get("id", "") for k in d["spec"].get("constraints", [])):
                why = "placeholder_ok<0.4"
            elif rmt.get(sid) is not None and rmt[sid] < FLOOR:
                why = f"rm_target<{FLOOR}"
            elif sid not in rmt:
                c[f"{src}_{task}_no_rm_prediction"] += 1
            if why is None and RULES:
                why = RR.adopted(d, tok)
            if why:
                c[f"{src}_{task}_excl_{why}"] += 1
                if len(ex_examples[why]) < 10:
                    ex_examples[why].append(dict(id=sid, task=task, src=src, reply_end=reply[-240:]))
                continue
            kept.append((task, src, sid, d))
    # branches
    rng = random.Random(20261127)
    elig = []
    for task, src, sid, d in kept:
        b, why = p3_data.branch_of(d, tok, rng.choice([1, 2]))
        c[f"branch_{why}"] += 1
        if b is not None:
            elig.append((task, src, sid))
    n_br = min(len(elig), round(FRAC * len(kept)))
    rng.shuffle(elig)
    br = elig[:n_br]
    # chat share of the final mix
    chat = [json.loads(l) for l in open(f"{SD}/chat_examples_b3.jsonl")]
    stream_n = len(kept) + n_br
    chat_n = min(len(chat), round(CHAT_SHARE / (1 - CHAT_SHARE) * stream_n))
    manual_path = os.environ.get("MIX_EXCLUDE_MANUAL")
    if manual_path:
        if baseline_dir is not None:
            baseline = report(kept, br, chat_n, len(chat), len(elig), c, ex_examples, len(ph))
            write_report(baseline_dir, baseline, kept)
        kept, br, chat_selected, manual = apply_manual(manual_path, kept, br, chat_sample(chat, chat_n))
        chat_n = len(chat_selected)
    else:
        chat_selected = None
    rep = report(kept, br, chat_n, len(chat), len(elig), c, ex_examples, len(ph))
    if manual_path:
        rep["manual_exclusions"] = manual
    write_report(out_dir, rep, kept)
    print(f"{'task':6s} {'source':9s} {'episodes':>8s} {'branch':>6s} {'early':>6s} {'revise':>6s} {'detail':>6s} {'opened':>6s}")
    for r in rep["rows"]:
        print(f"{r['task']:6s} {r['source']:9s} {r['episodes']:8d} {r['branches']:6d} {r['early_pct']:6.1f} "
              f"{r['revise_pct']:6.1f} {r['detail_pct']:6.1f} {r['opened_early_pct']:6.1f}")
    print(json.dumps({k: rep[k] for k in ("streaming_episodes", "branches", "chat", "total_examples", "chat_share")}))


def report(kept, br, chat_n, chat_available, branch_eligible, c, ex_examples, placeholder_preds):
    n_br = len(br)
    br_by = collections.Counter((t, s) for t, s, _ in br)
    # table
    tab = collections.defaultdict(lambda: collections.Counter())
    for task, src, sid, d in kept:
        t = tab[(task, src)]
        t["episodes"] += 1
        sp = d["spec"]
        for k in ("early", "revise", "detail"):
            t[k] += bool(sp.get(k))
        t["opened_early"] += d.get("early_at") is not None
        t["tokens"] += len(d["ids"])
    # null coverage by remark type x position
    cov = collections.Counter()
    for task, src, sid, d in kept:
        if task == "null":
            cov[f"{src}|{d['spec'].get('event_sem')}|{d['spec'].get('event_pos')}"] += 1
    rows = []
    for (task, src), t in sorted(tab.items()):
        n = t["episodes"]
        rows.append(dict(task=task, source=src, episodes=n, branches=br_by[(task, src)],
                         early_pct=round(100 * t["early"] / n, 1), revise_pct=round(100 * t["revise"] / n, 1),
                         detail_pct=round(100 * t["detail"] / n, 1), opened_early_pct=round(100 * t["opened_early"] / n, 1),
                         mean_tokens=round(t["tokens"] / n)))
    total = len(kept) + n_br + chat_n
    return dict(rows=rows, streaming_episodes=len(kept), branches=n_br, branch_eligible=branch_eligible, chat=chat_n,
                chat_available=chat_available, total_examples=total, chat_share=round(chat_n / max(1, total), 3),
                pending=[k for k in c if k.endswith("_not_done")],
                counts=dict(c), exclusion_examples=dict(ex_examples), placeholder_preds=placeholder_preds,
                old_suffix=OLD_SUFFIX, new_suffix=NEW_SUFFIX, rm_floor=FLOOR, rules=RULES, null_coverage=dict(cov),
                d2_hits=D2_HITS, d2_repaired=D2_REPAIRED, exclusions={k: v for k, v in c.items() if "_excl_" in k})


def write_report(out_dir, rep, kept):
    with open(os.path.join(out_dir, "mix_dryrun.json"), "x") as fo:
        json.dump(rep, fo, indent=1)
    with open(os.path.join(out_dir, "mix_dryrun_ids.jsonl"), "x") as fo:
        for task, src, sid, d in kept:
            fo.write(json.dumps(dict(task=task, source=src, id=sid)) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
