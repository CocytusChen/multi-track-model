"""Full-run P2v2 specs (scenario G3; CPU). Short math without a vote for gsm8k / null, corr only on
changed questions that pass a vote4 (analysis/exp02/vote8.py with RT_VOTE_N=4 RT_VOTE_MAJ=3), lmath one pass over the
unused MATH train L4-5 items. The per-cell builders are rtstream.p2v2_specs' (the pilot's code), with the tag "fr".

Bases (mode bases): the short-math pools of p2v2_specs.short_pool (MATH train L1-3, Numina olympiads) plus AQuA
(data/p2v2/clean_aqua.jsonl, numeric answers, deduplicated against the other pools by aqua_source.select), each
seeded-shuffled. Excluded: every base item already in a P2v2 spec file (pilot, smokes, the concurrency test) and every
gold the vote8 runs refuted (known wrong). Mix G3: AQuA 70 / MATH L1-3 15 / Numina 15; a pool that runs out passes its
share to AQuA.

Volumes (mode plan K): K thousand new GSM-level kept episodes, a third each gsm8k / null / corr. Spec counts from the
measured keep rates at <= 2 resample rounds (p15_gsm8k_conc456 and p8_corr, gated): gsm8k / null keep per spec
KEEP_GN (unvoted: the unconfirmed share is lost), corr keep per voted spec KEEP_CORR, and a vote4 gold for
VOTE4_GOLD of the changed questions. gsm8k and null specs share bases (one of each per base); corr variants come
from their own run of bases (an item may also be a gsm8k / null base).

Modes:
  plan K OUT_DIR       OUT_DIR/plan.json: spec counts per cell and pool, bases needed, pool limits
  build K OUT_DIR      OUT_DIR/fr_gsm8k.jsonl, fr_null.jsonl, fr_corr_pending.jsonl (gold pending vote4),
                       vote4/items.jsonl (kind clean: the changed questions, for vote8.py run / decide),
                       fr_lmath.jsonl (pass 1), build_report.json
  general KEPT OUT_DIR  fr_general / fr_formats / fr_wildchat for KEPT kept episodes per cell (lmeval venv)
  lmath_retry RUN DEST the retry-only second lmath pass for the pass-1 items RUN kept nothing for (tag fr2)
  attach OUT_DIR       RT_ANSWER_REF=offline2: after the offline solve (vote8.py run OUT_DIR/offline with
                       RT_VOTE_N=2): fr_gsm8k / fr_null / fr_corr.jsonl with offline_ref (offline_attach_report.json)
  RT_ANSWER_REF=offline2 with build: no vote; fr_{gsm8k,null,corr}_pending.jsonl and offline/items.jsonl (one item per
                       gsm8k / null base question and per corr changed question); RT_FR_CAP=N caps the cells (smoke)
  corr OUT_DIR         after the vote4 (OUT_DIR/vote4/decisions.json): fr_corr.jsonl with the majority as gold
                       (gold_source vote4); no majority -> dropped
Usage (lm_eval-free; vLLM or training venv): PYTHONPATH=. python -m rtstream.fullrun_specs MODE ...
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import glob
import json
import os
import random
import re
import sys

S = rtpaths.root()
P = f"{S}/data/p2v2"
SEED = 20261127
MIX = dict(aqua_rat=0.70, math_l13=0.15, numina_olympiads=0.15)
# measured (26 Nov), gated keep per spec at <= 2 resample rounds, unvoted gsm8k / null: confirmed-share x keep
KEEP_GN = dict(aqua_rat=0.938 * 0.875 * 65 / 80, math_l13=0.843 * 0.875, numina_olympiads=0.654 * 0.875 * 321 / 530)
KEEP_CORR = 0.472 * 0.875
VOTE4_GOLD = 122 / 200
# RT_ANSWER_REF=offline2 : kept if the streaming answer equals either of 2 offline teacher
# answers; no vote. Keep relative to a confirmed base from the vote8 pairs (P(agree with either of 2) ~ 1-(1-p)^2;
# p = 0.99 confirmed, 0.906 refuted, 0.109 undecided; corr changed questions 0.913 with a majority, 0.125 without)
OFFLINE2 = os.environ.get("RT_ANSWER_REF", "") == "offline2"
KEEP_GN_OFF = dict(aqua_rat=0.938 * 0.875 * 0.969, math_l13=0.843 * 0.875, numina_olympiads=0.654 * 0.875 * 0.811)
KEEP_CORR_OFF = KEEP_CORR * (VOTE4_GOLD + (1 - VOTE4_GOLD) * 0.234)
CAP = int(os.environ.get("RT_FR_CAP", "0"))
# lmath v2 (27 Nov fix): the cell was validated on data/p2v2/pilot_aux2/pilot_lmath_v2.jsonl = the v1 specs plus these
# two fields; the first full-run build omitted them (think_cap 16384 = the teacher's max_model_len -> the crash)
LMATH_V2_FIELDS = dict(lmath_v2=True, think_cap=8500)
# make_spec sets revise / detail / early (and fmt) only under the teacher env flags at BUILD time (27 Nov: the first
# full-run build ran without them, so no spec had those flags); build refuses to run without them
BUILD_ENV = dict(RT_ARM="A", RT_V3="1", RT_V4="1", RT_V46="1")     # smoke: at most CAP specs per short-math cell and CAP lmath specs


def used_items():
    used = set()
    for f in glob.glob(f"{P}/**/*.jsonl", recursive=True):
        if "/fullrun" in f or os.path.basename(f).startswith(("clean_", "cand_")):
            continue
        try:
            for l in open(f):
                sp = json.loads(l)
                for k in ("src", "src_item"):
                    if isinstance(sp.get(k), str):
                        used.add(sp[k])
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
            continue
    for f in glob.glob(f"{S}/runs/rt_p3/chat_mix/prompts*.jsonl"):   # the plain-chat mix prompts (batches 1-3)
        for l in open(f):
            used.add(json.loads(l)["key"])
    return used


def refuted():
    out = set()
    for run in ("p2v2_vote8", "p2v2_vote8_aqua"):
        d = f"{S}/runs/{run}"
        if not os.path.exists(f"{d}/decisions.json"):
            continue
        dec = json.load(open(f"{d}/decisions.json"))["items"]
        for l in open(f"{d}/items.jsonl"):
            it = json.loads(l)
            if dec.get(it["key"], {}).get("verdict") == "refuted":
                out.add(it.get("base_id") or it["key"].split("|", 1)[-1])
    return out


def pools():
    from . import p2v2_specs as ps
    rng = random.Random(SEED)
    used, bad = used_items(), refuted()
    by = collections.defaultdict(list)
    rep = collections.Counter()
    for x in ps.short_pool():
        by[x["pool"]].append(x)
    for l in open(f"{P}/clean_aqua.jsonl"):
        x = json.loads(l)
        by["aqua_rat"].append(dict(x, gold=str(x["answer"]), pool="aqua_rat"))
    for k in by:
        rep[f"{k}_candidates"] = len(by[k])
        keep = [x for x in by[k] if x["id"] not in used and x["id"] not in bad]
        rep[f"{k}_dropped_used"] = sum(x["id"] in used for x in by[k])
        rep[f"{k}_dropped_refuted"] = sum(x["id"] in bad and x["id"] not in used for x in by[k])
        rng.shuffle(keep)
        by[k] = keep
        rep[f"{k}_available"] = len(keep)
    return by, rep


def split(n, avail):
    """n items over the pools at MIX; a pool short of its share passes the rest to AQuA."""
    want = {k: round(n * w) for k, w in MIX.items()}
    got = {k: min(want[k], avail[k]) for k in want}
    got["aqua_rat"] = min(avail["aqua_rat"], got["aqua_rat"] + sum(want[k] - got[k] for k in want if k != "aqua_rat"))
    return got


def stream(by, reverse=False):
    """Base items in MIX proportions (weighted round robin over the pools); an exhausted pool's turns go to the next
    pool with items left, AQuA first. reverse=True walks each pool from its far end (the corr variants)."""
    lists = {k: (v[::-1] if reverse else list(v)) for k, v in by.items()}
    pos = {k: 0 for k in lists}
    credit = {k: 0.0 for k in MIX}
    while any(pos[k] < len(lists[k]) for k in lists):
        for k in MIX:
            credit[k] += MIX[k]
        k = max(MIX, key=lambda q: credit[q])
        credit[k] -= 1
        if pos[k] >= len(lists[k]):
            k = next((q for q in ("aqua_rat", "math_l13", "numina_olympiads") if pos[q] < len(lists[q])), None)
            if k is None:
                return
        yield lists[k][pos[k]]
        pos[k] += 1


def plan(K, out_dir=None, by=None):
    by = by or pools()[0]
    kept = K * 1000 / 3
    keep_gn = sum(w * (KEEP_GN_OFF if OFFLINE2 else KEEP_GN)[k] for k, w in MIX.items())
    n_gn = round(kept / keep_gn)
    n_corr = round(kept / (KEEP_CORR_OFF if OFFLINE2 else KEEP_CORR))
    n_var = n_corr if OFFLINE2 else round(n_corr / VOTE4_GOLD)
    if CAP:
        n_gn, n_corr, n_var = min(n_gn, CAP), min(n_corr, CAP), min(n_var, CAP)
    avail = {k: len(v) for k, v in by.items()}
    gn = split(n_gn, avail)
    var = split(n_var, {k: avail[k] for k in avail})
    pl = dict(K=K, answer_ref="offline2" if OFFLINE2 else "gold", cap=CAP, kept_per_task=round(kept), keep_gn_mix=round(keep_gn, 3), keep_corr=round(KEEP_CORR_OFF if OFFLINE2 else KEEP_CORR, 3),
              vote4_gold=round(VOTE4_GOLD, 3), gsm8k_specs=n_gn, null_specs=n_gn, corr_specs=n_corr,
              corr_variants_to_vote=n_var, gn_bases_by_pool=gn, corr_variant_bases_by_pool=var, available=avail)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json.dump(pl, open(f"{out_dir}/plan.json", "w"), indent=1)
    print(json.dumps(pl))
    return pl


def build(K, out_dir):
    miss = {k: v for k, v in BUILD_ENV.items() if os.environ.get(k) != v}
    if miss:
        sys.exit(f"build needs the teacher env flags (make_spec sets revise / detail / early from them): {miss}")
    from . import p2v2_specs as ps
    by, rep = pools()
    pl = plan(float(K), out_dir, by)
    vdir = f"{out_dir}/offline" if OFFLINE2 else f"{out_dir}/vote4"
    os.makedirs(vdir, exist_ok=True)
    pend = "_pending" if OFFLINE2 else ""            # offline2: the final files come from attach (offline answers)
    chk = dict(solvable_check="offline2", answer_ref="offline2") if OFFLINE2 else dict(solvable_check="none_G3")
    ng = nn = 0
    pools_used = collections.Counter()
    fo_items = open(f"{vdir}/items.jsonl", "w")
    bases_written = set()

    def orig_item(x):
        if OFFLINE2 and x["id"] not in bases_written:
            bases_written.add(x["id"])
            fo_items.write(json.dumps(dict(key=f"orig|{x['id']}", kind="orig", pool=x["pool"], base_id=x["id"],
                                           question=x["text"], ref=str(x.get("gold")))) + "\n")
    with open(f"{out_dir}/fr_gsm8k{pend}.jsonl", "w") as fg, open(f"{out_dir}/fr_null{pend}.jsonl", "w") as fn:
        for x in stream(by):                           # one gsm8k and (if the base allows) one null spec per base
            if ng >= pl["gsm8k_specs"] and nn >= pl["null_specs"]:
                break
            if ng < pl["gsm8k_specs"]:
                fg.write(json.dumps(dict(ps.gsm8k_spec(x, ng, tag="fr", seed=SEED), **chk)) + "\n")
                orig_item(x)
                ng += 1
                pools_used[f"gsm8k_{x['pool']}"] += 1
            if nn < pl["null_specs"]:
                sp, why = ps.null_spec(x, nn, tag="fr", seed=SEED)
                if sp is None:
                    rep[why] += 1
                    continue
                fn.write(json.dumps(dict(sp, **chk)) + "\n")
                orig_item(x)
                nn += 1
                pools_used[f"null_{x['pool']}"] += 1
    rep.update(gsm8k_specs=ng, null_specs=nn)
    # corr variants: their own stream, from the far end of each pool (distinct from the gsm8k / null bases where the
    # pool allows)
    nc = 0
    with open(f"{out_dir}/fr_corr_pending.jsonl", "w") as fc:
        fv = fo_items
        for x in stream(by, reverse=True):
            if nc >= pl["corr_variants_to_vote"]:
                break
            sp, why = ps.corr_spec(x, nc, tag="fr", seed=SEED)
            if sp is None:
                rep[why] += 1
                continue
            if OFFLINE2:
                sp.update(gold_pending="offline2", **chk)
            else:
                sp.update(gold_pending="vote4", solvable_check="vote4_clean")
            fc.write(json.dumps(sp) + "\n")
            fv.write(json.dumps(dict(key=f"clean|{sp['id']}", kind="clean", cell="corr", pool=x["pool"],
                                     spec_id=sp["id"], base_id=x["id"], question=sp["clean_question"],
                                     ref=None)) + "\n")
            nc += 1
            pools_used[f"corr_{x['pool']}"] += 1
    fo_items.close()
    rep.update(pools_used)
    rep["corr_variants_written"] = nc
    rep["offline_items" if OFFLINE2 else "vote4_items"] = len(bases_written) + nc if OFFLINE2 else nc
    # lmath pass 1: every unused MATH train L4-5 item with an answer
    used = used_items()
    text_only = lambda a: bool(re.search(r"\\text\{", str(a))) and not re.search(r"\d", str(a))   # noqa: E731
    lm = [dict(x, pool="math_l45") for x in ps.load("math_train") if x["level"] in ("Level 4", "Level 5") and x["answer"]
          and x["id"] not in used and not text_only(x["answer"])]
    random.Random(SEED + 3).shuffle(lm)
    if CAP:
        lm = lm[:CAP]
    forced = 0
    with open(f"{out_dir}/fr_lmath.jsonl", "w") as fl:
        for j, x in enumerate(lm):
            sp, f = ps.lmath_spec(x, j, tag="fr", seed=SEED)
            sp.update(LMATH_V2_FIELDS)
            forced += f
            fl.write(json.dumps(sp) + "\n")
    rep.update(lmath_specs=len(lm), lmath_latex_forced_text_form=forced)
    rep["lmath_by_level"] = dict(collections.Counter(x["level"] for x in lm))   # (Counter.update would add a dict)
    json.dump(dict(rep), open(f"{out_dir}/build_report.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(rep), sort_keys=True))


GENERAL_KEEP = dict(general=0.975, formats=0.715, wildchat=0.915)   # 8B, _clean_tc (26 Nov); formats 32B 0.705


def general(kept_per_cell, out_dir):
    miss = {k: v for k, v in BUILD_ENV.items() if os.environ.get(k) != v}
    if miss:
        sys.exit(f"general needs the teacher env flags (make_spec sets revise / early from them): {miss}")
    """general / formats / wildchat specs for KEPT_PER_CELL kept episodes each (needs lm_eval: the lmeval venv):
    the pilot's pools (Dolly + oasst2 first turns; WildChat) minus every item already in a P2v2 spec file."""
    from . import p2v2_specs as ps
    from smodel import sb_general as sg
    rng = random.Random(SEED + 4)
    used = used_items()
    gen = [dict(x, pool="dolly") for x in ps.load("dolly")] + [dict(x, pool="oasst2") for x in ps.load("oasst2")]
    wc = [dict(x, pool="wildchat") for x in ps.load("wildchat")]
    gen = [x for x in gen if x["id"] not in used]
    wc = [x for x in wc if x["id"] not in used]
    rng.shuffle(gen)
    rng.shuffle(wc)
    rep = collections.Counter(general_available=len(gen), wildchat_available=len(wc))
    want = {c: round(float(kept_per_cell) / GENERAL_KEEP[c]) for c in GENERAL_KEEP}
    os.makedirs(out_dir, exist_ok=True)
    gi = iter(gen)
    with open(f"{out_dir}/fr_general.jsonl", "w") as fo:
        for j in range(want["general"]):
            x = next(gi)
            fo.write(json.dumps(ps.dolly_spec("general", j, x, [x["text"]], [], tag="fr", seed=SEED)) + "\n")
    test = sg._test_grams()
    ids = sorted({c["id"] for l in open(f"{S}/data/stage_b/general_train.jsonl") for c in json.loads(l)["constraints"]})
    half = want["formats"] // 2
    fpool = [x for _, x in zip(range(half * 3), gi)] + wc[want["wildchat"]:want["wildchat"] + half * 3]
    rng.shuffle(fpool)
    nf = 0
    with open(f"{out_dir}/fr_formats.jsonl", "w") as fo:
        for x in fpool:
            if nf >= want["formats"]:
                break
            res = ps.formats_item(x, ids, test, rep, seed=SEED)
            if res is None:
                continue
            rounds, cons = res
            fo.write(json.dumps(ps.dolly_spec("formats", nf, x, rounds, cons, tag="fr", seed=SEED)) + "\n")
            nf += 1
    with open(f"{out_dir}/fr_wildchat.jsonl", "w") as fo:
        for j, x in enumerate(wc[:want["wildchat"]]):
            fo.write(json.dumps(ps.dolly_spec("wildchat", j, x, [x["text"]], [], tag="fr", seed=SEED)) + "\n")
    rep.update({f"{c}_specs": want[c] for c in want}, formats_written=nf)
    json.dump(dict(rep), open(f"{out_dir}/general_report.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(rep), sort_keys=True))


def _lmath_retry_env_check():
    miss = {k: v for k, v in BUILD_ENV.items() if os.environ.get(k) != v}
    if miss:
        sys.exit(f"lmath_retry needs the teacher env flags: {miss}")


def lmath_retry(run, dest):
    """the retry-only second lmath pass: a new spec (tag fr2: a new input form, events and seed) for
    every pass-1 item without a kept episode in RUN (RUN_clean through p2_filter.accept, as kept_by_spec). RUN may be
    a comma-separated list (27 Nov: lmath runs as 4 shards)."""
    _lmath_retry_env_check()
    import importlib.util
    from transformers import AutoTokenizer
    from . import p2v2_specs as ps
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "exp02", "teacher_compare.py")
    spec = importlib.util.spec_from_file_location("teacher_compare", here)
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    kept, specs = set(), []
    for r in run.split(","):
        k, _ = tc.kept_by_spec(r, tok)
        kept |= set(k)
        specs += json.load(open(f"{r}/specs.json"))
    items = {x["id"]: x for x in ps.load("math_train")}
    n = 0
    with open(dest, "w") as fo:
        for sp in specs:
            if sp["id"] in kept or sp.get("src") not in items:
                continue
            x = dict(items[sp["src"]], pool="math_l45")
            new, _ = ps.lmath_spec(x, n, tag="fr2", seed=SEED + 5)
            new.update(LMATH_V2_FIELDS)
            fo.write(json.dumps(new) + "\n")
            n += 1
    print(f"{n} retry specs ({len(specs) - n} kept or not retried) -> {dest}")


def attach(out_dir, cells="gsm8k,null,corr", pending=None):
    """offline2: the 2 offline teacher answers (OUT_DIR/offline/votes_*.jsonl, analysis/exp02/vote8.py run with
    RT_VOTE_N=2) into fr_gsm8k / fr_null / fr_corr.jsonl as offline_ref. A spec whose 2 offline samples both give no
    answer is dropped before generation (the rule rejects it anyway) and reported; corr specs take the first offline
    answer as gold (gold_source offline_ref_audit_only: p2_audit's accuracy only, the filter uses offline_ref)."""
    votes = {}
    for f in glob.glob(f"{out_dir}/offline*/votes_*.jsonl"):     # offline/, offline_gn/, offline_corr/
        for l in open(f):
            v = json.loads(l)
            votes[v["key"]] = v["samples"]
    rep = collections.Counter(offline_items_answered=len(votes))
    for cell in cells.split(","):
        if os.path.exists(f"{out_dir}/fr_{cell}.jsonl"):
            sys.exit(f"{out_dir}/fr_{cell}.jsonl exists: attach writes each cell once")
        with open(f"{out_dir}/fr_{cell}.jsonl", "w") as fo:
            src = pending if (pending and len(cells.split(",")) == 1) else f"{out_dir}/fr_{cell}_pending.jsonl"
            for l in open(src):     # PENDING (one cell): a subset file (corr cut to ~3,000 specs)
                sp = json.loads(l)
                key = f"clean|{sp['id']}" if cell == "corr" else f"orig|{sp['src'] if cell == 'gsm8k' else sp['src_item']}"
                smp = votes.get(key)
                if smp is None:
                    rep[f"{cell}_missing_offline"] += 1
                    continue
                refs = [x["answer"] for x in smp[:2]]
                rep[f"{cell}_prose_offline_answers"] += sum(r is not None and _prose(r) for r in refs)
                if all(r is None or _prose(r) for r in refs):
                    rep[f"{cell}_dropped_no_offline_answer"] += 1
                    rep[f"{cell}_dropped_no_offline_answer_{sp.get('base_pool')}"] += 1
                    continue
                sp.update(offline_ref=refs, offline_finish=[x["finish"] for x in smp[:2]], answer_ref="offline2")
                if cell == "corr":
                    sp.update(gold=str(next(r for r in refs if r is not None)), gold_source="offline_ref_audit_only")
                    sp.pop("gold_pending", None)
                else:
                    rep[f"{cell}_offline_disagrees_gold"] += not any(_eq(r, sp["gold"]) for r in refs if r is not None)
                rep[f"{cell}_specs"] += 1
                rep[f"{cell}_refs_agree"] += refs[0] is not None and refs[1] is not None and _eq(refs[0], refs[1])
                fo.write(json.dumps(sp) + "\n")
    if any(k.endswith("_missing_offline") for k in rep):
        print("WARNING: specs without offline answers (offline solve incomplete?)", flush=True)
    json.dump(dict(rep), open(f"{out_dir}/offline_attach_report_{cells.replace(',', '_')}.json", "w"), indent=1,
              sort_keys=True)
    print(json.dumps(dict(rep), sort_keys=True))
    return 0 if not any(k.endswith("_missing_offline") for k in rep) else 3


def _prose(r):
    from rtstream.p2_filter import text_payload
    return text_payload(r)


def _eq(a, b):
    from rtstream.p2_filter import _same_answer_any
    return _same_answer_any(a, b)


def corr(out_dir):
    dec = json.load(open(f"{out_dir}/vote4/decisions.json"))["items"]
    c = collections.Counter()
    with open(f"{out_dir}/fr_corr.jsonl", "w") as fo:
        for l in open(f"{out_dir}/fr_corr_pending.jsonl"):
            sp = json.loads(l)
            r = dec.get(f"clean|{sp['id']}")
            if r is None or r.get("majority") is None:
                c["dropped_no_majority" if r else "dropped_no_vote"] += 1
                continue
            sp.update(gold=str(r["majority"]), gold_source="vote4")
            sp.pop("gold_pending", None)
            fo.write(json.dumps(sp) + "\n")
            c["kept"] += 1
    print(dict(c))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "plan":
        plan(float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
    elif mode == "build":
        build(sys.argv[2], sys.argv[3])
    elif mode == "corr":
        corr(sys.argv[2])
    elif mode == "attach":
        sys.exit(attach(*sys.argv[2:5]))
    elif mode == "general":
        general(sys.argv[2], sys.argv[3])
    elif mode == "lmath_retry":
        lmath_retry(sys.argv[2], sys.argv[3])
