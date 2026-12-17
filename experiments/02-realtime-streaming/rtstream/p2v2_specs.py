"""P2v2 pilot specs (CPU): about 200 specs per new cell, from the decontaminated candidates of
rtstream.p2v2_sources (data/p2v2/clean_*.jsonl), through rtstream.p2_build.make_spec (input forms, events, flags as
in P2). Decisions : no cn_k12; every Numina row tagged with its subset; corr gold by teacher vote.
Cells:
  gsm8k / null / corr  short math from new base items: MATH train L1-3 with a numeric answer and no / light LaTeX,
                 and olympiads (Numina) with an integer answer, no LaTeX, 80-400 characters, >= 2 numbers in the text.
                 Disjoint base items per cell in the pilot. Every new base item must pass the solvability check
                 (GPU, later): the teacher solves the original question to the dataset gold with a majority >= 6/8.
                 null: a NULL_TRAIN remark (p2_build.alloc_sources null_on), gold unchanged.
                 corr: N = a number that occurs once in the question, N2 = a perturbation of it, wording from the
                 8 P2 correction templates; gold = the teacher's majority (>= 6/8) on clean_question (the question
                 with N2 in place of N): spec gold None, gold_pending "vote8" until the vote job has run.
  lmath          long-thought math: MATH train L4-5 and DeepScaleR (numeric or checkable answers). think_cap 16384,
                 horizon 300 s, status_first (a short status sentence within about 1 s of the end, then the long
                 thought); LaTeX-heavy texts (> 2 "$" or "\\") only as paste / typing, the rest by the P2 form mix.
  general        Dolly (unused) + oasst2 English first turns, no constraints (the dolly path, one round).
  formats        the same prompt pools + WildChat first turns, with 1-3 IFEval-style constraints
                 (smodel.sb_general.build_constraints, the constraint types of stage_b general_train), the item text
                 sharing no word 8-gram with an IFEval test prompt.
  wildchat       WildChat first turns (filtered), no constraints.
Usage (training venv, lm_eval for the constraints): PYTHONPATH=. python -I -m rtstream.p2v2_specs OUT_DIR [N]
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
import os
import random
import re
import sys

S = rtpaths.root()
P = f"{S}/data/p2v2"
SEED = 20261125
CORR_TPL = ["Actually, make that {N2} instead of {N}.", "Wait, I made a mistake: replace {N} with {N2}.",
            "Let me correct that: {N2} not {N}.", "Correction: it should be {N2} not {N}.", "Sorry, I meant {N2} not {N}.",
            "Please change {N} to {N2}.", "Sorry, typo: {N} should read {N2}.", "Oops, that {N} should be {N2}."]
INT = re.compile(r"^-?\d+$")


NUMBERING = re.compile(r"^\s*(?:#+\s*)?(?:(?:Problem|Example|Task|Exercise|Question|Zadatak|Aufgabe)\s*)?"
                       r"(?:[\dIVX]+(?:[.\-]\d+)*|[A-Z]-?\d+(?:[.\-]\d+)*)[.)]?\s*(?:\(\d+\s*points?\))?\s*[:.]?\s+(?=[A-Z(\"'$])")
URL = re.compile(r"https?://|www\.", re.I)


def clean_text(t: str) -> str:
    """Strip a leading problem number ("13.335.", "Problem 4.", "## Task 2 (5 points)") from scraped problems."""
    for _ in range(2):
        t2 = NUMBERING.sub("", t, count=1)
        if t2 == t:
            break
        t = t2
    return t.strip()


def latex(t: str) -> int:
    return t.count("$") + t.count("\\")


def load(name):
    xs = [json.loads(l) for l in open(f"{P}/clean_{name}.jsonl")]
    if name in ("math_train", "deepscaler", "numina"):
        for x in xs:
            x["text"] = clean_text(x["text"])
    xs = [x for x in xs if not URL.search(x["text"])]   # a web page or a figure link the model cannot open
    return xs


def short_pool():
    out = []
    # (problem numbers stripped below, in load())
    for x in load("math_train"):
        if x["level"] in ("Level 1", "Level 2", "Level 3") and x["numeric"] and latex(x["text"]) <= 2:
            out.append(dict(x, gold=str(x["answer"]), pool="math_l13"))
    for x in load("numina"):
        a = str(x["answer"]).strip()
        if x["subsource"] == "olympiads" and INT.match(a) and latex(x["text"]) == 0 and 80 <= len(x["text"]) <= 400 \
                and len(re.findall(r"\d+", x["text"])) >= 2:
            out.append(dict(x, gold=a, pool="numina_olympiads"))
    return out


def perturb(n: str, rng: random.Random, text: str) -> str | None:
    try:
        v = float(n.replace(",", ""))
    except ValueError:
        return None
    is_int = v == int(v) and "." not in n
    for _ in range(20):
        if is_int:
            iv = int(v)
            w = rng.choice([iv + rng.randint(1, max(2, abs(iv) // 4)), iv * 2, max(1, iv - rng.randint(1, max(1, abs(iv) // 4)))])
            if w <= 0 or w == iv:
                continue
            s = str(w)
        else:
            s = f"{v + rng.choice([0.5, 1.0, 1.5, 2.0]):g}"
        if not re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text):
            return s
    return None


def gsm8k_spec(x, k, tag="p2v2", seed=None):
    """One gsm8k spec from a short-math base item x (text, gold, id, pool); tag / seed name the spec rng and the id
    (pilot: "p2v2" / SEED; full run: its own tag, so no spec repeats a pilot spec's draws)."""
    from rtstream import p2_build as pb
    seed = SEED if seed is None else seed
    sp = pb.make_spec("gsm8k", (None, x["text"], x["gold"]), pb.spec_rng(f"{tag}_gsm8k/{k}", seed), f"{tag}_{k}")
    sp.update(id=f"gsm8k/{tag}_{k}", src=x["id"], base_pool=x["pool"], subsource=x.get("subsource"),
              solvable_check="vote8_orig")
    return sp


def null_spec(x, k, tag="p2v2", seed=None):
    """One null spec (a NULL_TRAIN remark, gold unchanged) or (None, reason)."""
    from analysis.interaction.build_o1 import split_sentences
    from smodel.interact.items import NULL_TRAIN, unique_number
    from rtstream import p2_build as pb
    seed = SEED if seed is None else seed
    r = random.Random(f"{seed}/null/{x['id']}")
    num = unique_number(x["text"], r)
    tpl = r.choice(NULL_TRAIN)
    if "{N}" in tpl and num is None:
        tpl = NULL_TRAIN[0]
    segs = split_sentences(x["text"])
    if len(segs) < 2:
        return None, "null_skip_one_sentence"
    ev = tpl.format(N=num)
    grp = dict(id=f"p2v2/{x['id']}/null_any", gsm8k_idx=None, op="null_any", segments=segs, p=len(segs) - 1,
               gold=x["gold"], branches=[dict(src="real", event=ev, gold_chain=x["gold"], question=x["text"] + " " + ev)])
    sp = pb.make_spec("null", grp, pb.spec_rng(f"{tag}_null/{k}", seed), f"{tag}_{k}")
    sp.update(id=f"null/{tag}_{k}", src_item=x["id"], base_pool=x["pool"], subsource=x.get("subsource"),
              solvable_check="vote8_orig")
    return sp, None


def corr_spec(x, k, tag="p2v2", seed=None):
    """One corr spec (N -> N2 in a CORR_TPL correction; gold pending the vote of clean_question) or (None, reason)."""
    from analysis.interaction.build_o1 import split_sentences
    from smodel.interact.items import unique_number
    from rtstream import p2_build as pb
    seed = SEED if seed is None else seed
    r = random.Random(f"{seed}/corr/{x['id']}")
    num = unique_number(x["text"], r)
    segs = split_sentences(x["text"])
    n2 = perturb(num, r, x["text"]) if num else None
    if num is None or n2 is None or len(segs) < 2:
        return None, "corr_skip_no_unique_number"
    ev = r.choice(CORR_TPL).format(N=num, N2=n2)
    clean_q = re.sub(rf"(?<![\d.]){re.escape(num)}(?![\d])", n2, x["text"], count=1)
    op = "o1_mid" if r.random() < 0.5 else "o1_endq"
    grp = dict(id=f"p2v2/{x['id']}/{op}", gsm8k_idx=None, op=op, segments=segs, p=len(segs) - 1, gold=None,
               N=num, N2=n2, branches=[dict(src="real", event=ev, cont=ev, gold_chain=None,
                                            question=x["text"] + " " + ev, clean_question=clean_q)])
    sp = pb.make_spec("corr", grp, pb.spec_rng(f"{tag}_corr/{k}", seed), f"{tag}_{k}")
    sp.update(id=f"corr/{tag}_{k}", src_item=x["id"], base_pool=x["pool"], subsource=x.get("subsource"),
              gold=None, gold_old=x["gold"], gold_pending="vote8", clean_question=clean_q,
              solvable_check="vote8_orig")
    return sp, None


def lmath_spec(x, j, tag="p2v2", seed=None):
    """One lmath spec (status-first long thought) and whether a LaTeX-heavy text was forced to a text input form."""
    from rtstream import p2_build as pb
    seed = SEED if seed is None else seed
    r = pb.spec_rng(f"{tag}_lmath/{j}", seed)
    sp = pb.make_spec("gsm8k", (None, x["text"], str(x["answer"])), r, f"{tag}_{j}")
    forced = 0
    if latex(x["text"]) > 2 and sp["kind"] == "speech":
        sp.update(kind=r.choice(["paste", "typing"]), tier=None, case="ontime")
        sp["detail"] = False
        sp["early"] = False
        forced = 1
    sp.update(id=f"lmath/{tag}_{j}", task="lmath", src=x["id"], base_pool=x["pool"], numeric=x.get("numeric"),
              think_cap=16384, horizon_s=300, status_first=True, b_chunk=400, answer_check="math_ok")
    return sp, forced


def dolly_spec(cell, j, x, rounds, cons, tag="p2v2", seed=None):
    """One spec of a general / formats / wildchat cell (the dolly path)."""
    from rtstream import p2_build as pb
    seed = SEED if seed is None else seed
    item = dict(id=x["id"], rounds=rounds, constraints=cons)
    sp = pb.make_spec("dolly", item, pb.spec_rng(f"{tag}_{cell}/{j}", seed), f"{tag}_{j}")
    sp.update(id=f"{cell}/{tag}_{j}", cell=cell, base_pool=x["pool"], category=x.get("category"))
    return sp


def formats_item(x, ids, test, rep, seed=None):
    """1-3 IFEval-style constraints for item x (p2v2_formats.build; no IFEval 8-gram overlap): (rounds, constraints)
    or None (counted in rep)."""
    from smodel import sb_general as sg
    from smodel.rl.episodes import sentences
    from rtstream.p2v2_formats import build as fbuild
    seed = SEED if seed is None else seed
    r = random.Random(f"{seed}/fmt/{x['id']}")
    k = r.choice([1, 1, 2, 2, 3])
    # (RM stage 1 finding c): the extra conflicts, no count of 1, and a constructively checked reply
    cons, finfo = fbuild(r, k, ids)
    for kk in ("rejected_conflict", "rejected_count_one", "rejected_unsat"):
        rep[f"formats_{kk}"] += finfo[kk]
    if cons is None:
        rep["formats_no_valid_set"] += 1
        return None
    rep["formats_lang_rule_only"] += finfo["lang_rule_only"]
    if sg._grams(x["text"] + "\n\n" + " ".join(c["text"] for c in cons)) & test:
        rep["formats_ifeval_8gram"] += 1
        return None
    rounds = [x["text"]] + [s for c in cons for s in (sentences(c["text"]) or [c["text"]])]
    return rounds, cons


def main(out_dir, n="200"):
    from analysis.interaction.build_o1 import split_sentences
    from smodel.interact.items import NULL_TRAIN, unique_number
    from rtstream import p2_build as pb
    N = int(n)
    rng = random.Random(SEED)
    os.makedirs(out_dir, exist_ok=True)
    specs = collections.defaultdict(list)
    rep = collections.Counter()

    # ---- short math: disjoint base items per cell
    pool = short_pool()
    rng.shuffle(pool)
    rep["short_pool"] = len(pool)
    rep.update({f"short_pool_{k}": v for k, v in collections.Counter(x["pool"] for x in pool).items()})
    it = iter(pool)
    for x in it:                                   # gsm8k
        if len(specs["gsm8k"]) >= N:
            break
        specs["gsm8k"].append(gsm8k_spec(x, len(specs["gsm8k"])))
    for x in it:                                   # null
        if len(specs["null"]) >= N:
            break
        sp, why = null_spec(x, len(specs["null"]))
        if sp is None:
            rep[why] += 1
            continue
        specs["null"].append(sp)
    for x in it:                                   # corr
        if len(specs["corr"]) >= N:
            break
        sp, why = corr_spec(x, len(specs["corr"]))
        if sp is None:
            rep[why] += 1
            continue
        specs["corr"].append(sp)

    # ---- long-thought math
    lm = [dict(x, pool="math_l45") for x in load("math_train") if x["level"] in ("Level 4", "Level 5") and x["answer"]]
    ds = [dict(x, pool="deepscaler") for x in load("deepscaler") if x["answer"]]
    rng.shuffle(lm)
    rng.shuffle(ds)
    for j, x in enumerate(lm[:N // 2] + ds[:N - N // 2]):
        sp, forced = lmath_spec(x, j)
        rep["lmath_latex_forced_text_form"] += forced
        specs["lmath"].append(sp)

    # ---- general / formats / wildchat (the dolly path)
    gen = [dict(x, pool="dolly") for x in load("dolly")] + [dict(x, pool="oasst2") for x in load("oasst2")]
    wc = [dict(x, pool="wildchat") for x in load("wildchat")]
    rng.shuffle(gen)
    rng.shuffle(wc)

    gi = iter(gen)
    for j in range(N):
        x = next(gi)
        specs["general"].append(dolly_spec("general", j, x, [x["text"]], []))
    from smodel import sb_general as sg
    from smodel.rl.episodes import sentences
    test = sg._test_grams()
    ids = sorted({c["id"] for l in open(f"{S}/data/stage_b/general_train.jsonl") for c in json.loads(l)["constraints"]})
    rep["format_constraint_types"] = len(ids)
    fpool = [x for _, x in zip(range(N * 3), gi)] + wc[N:N * 3]
    rng.shuffle(fpool)
    for x in fpool:
        if len(specs["formats"]) >= N:
            break
        res = formats_item(x, ids, test, rep)
        if res is None:
            continue
        rounds, cons = res
        specs["formats"].append(dolly_spec("formats", len(specs["formats"]), x, rounds, cons))
    for j, x in enumerate(wc[:N]):
        specs["wildchat"].append(dolly_spec("wildchat", j, x, [x["text"]], []))

    for cell, xs in specs.items():
        with open(f"{out_dir}/pilot_{cell}.jsonl", "w") as fo:
            for sp in xs:
                fo.write(json.dumps(sp) + "\n")
        forms = collections.Counter(sp["kind"] for sp in xs)
        rep[f"{cell}_n"] = len(xs)
        rep.update({f"{cell}_form_{k}": v for k, v in forms.items()})
        if cell in ("gsm8k", "null", "corr", "lmath"):
            rep.update({f"{cell}_pool_{k}": v for k, v in collections.Counter(sp["base_pool"] for sp in xs).items()})
    json.dump(dict(rep), open(f"{out_dir}/pilot_report.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(rep), sort_keys=True))





# ---- the afterthought pause m_a (an assumption, no corpus measurement)
M_A_MIX = ((0.0, 0.5), (0.5, 0.3), (1.5, 0.2))            # full run: 50% 0 s, 30% 0.5 s, 20% 1.5 s per spec


def draw_m_a(spec_id: str) -> float:
    import zlib
    u = (zlib.crc32(f"m_a_mix|{spec_id}".encode()) % 10000) / 10000
    acc = 0.0
    for v, p in M_A_MIX:
        acc += p
        if u < acc:
            return v
    return M_A_MIX[-1][0]


def rule_afterthought_chars(spec: dict) -> list:
    """Rule rendering: the afterthoughts are the appended requirement sentences of a dolly-path spec; their start
    offsets in spec["text"] (= " ".join(rounds), the request first)."""
    if not spec.get("constraints"):
        return []
    starts, text = [], spec["text"]
    for c in spec["constraints"]:
        i = text.find(c["text"].split(". ")[0][:40])
        if i > 0:
            starts.append(i)
    return sorted(set(starts))


def arms(pilot_dir: str):
    """The m_a pilot arms of the formats cell (rule rendering): the same 200 specs with m_a 0 / 0.5 / 1.5 s. The
    rewriter arms are made from the rewrite job's output with the same m_a values."""
    xs = [json.loads(l) for l in open(f"{pilot_dir}/pilot_formats.jsonl")]
    rep = {}
    for m in (0.0, 0.5, 1.5):
        with open(f"{pilot_dir}/pilot_formats_ma{m:g}.jsonl", "w") as fo:
            n = 0
            for sp in xs:
                ch = rule_afterthought_chars(sp)
                n += bool(ch)
                fo.write(json.dumps(dict(sp, id=sp["id"] + f"/ma{m:g}", m_a=m, afterthought_chars=ch)) + "\n")
        rep[m] = n
    print("formats specs with an afterthought boundary per arm:", rep)


if __name__ == "__main__":
    if sys.argv[1] == "arms":
        arms(sys.argv[2])
    else:
        main(*sys.argv[1:])
