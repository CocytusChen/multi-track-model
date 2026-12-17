"""P3 held-out eval specs and the leakage check (review).

Items (Exp 01 / P1 held-out sets):
  gsm8k   400: data/cf/gsm8k_test groups, cf_eval.select (the P1 / pause_probe items)
  corr    300: data/cf/t7 groups (T7), cf_eval.select; gold_old from the GSM8K test answer
  null    300: data/t7/null_items.jsonl (GSM8K test questions, NULL_TEST remarks); positions and semantics drawn as
          in P2 (the like_correction remark is the item's NULL_TEST remark; fillers / irrelevant remarks /
          backchannels come from p2_build's lists)
  dolly   300: data/stage_b/general_eval.jsonl
Each item is rendered in 4 input forms: speech slow / mid / fast (P2 tiers; punctuation case drawn with the P2
weights) and paste. Spec ids: {task}/{item}/{form}. `sweep` marks the first 100 items per task (for the tau sweep).
Leakage check: the normalised question text of every held-out item (lower case, punctuation removed) against every
P2 spec text (all *_clean episode files, unique spec ids): exact match, and near-duplicates by word 5-gram shingles
(share of the item's shingles found in one P2 text >= 0.5). Flagged items are dropped; the check passes when no
dropped item remains in the specs and the drop count is reported.
Usage (vLLM venv, CPU): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt PYTHONPATH=. python -m rtstream.p3_eval_specs OUT_DIR
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import collections
import glob
import json
import os
import random
import re

S = rtpaths.root()
D = f"{S}/data"
F = f"{S}/runs/rt_p2/full"
FORMS = [("speech", "slow"), ("speech", "mid"), ("speech", "fast"), ("paste", None)]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


def shingles(t: str, k: int = 5) -> set:
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def items():
    from datasets import load_dataset

    from analysis.interaction.build_o1 import split_sentences
    from smodel.eval.cf_eval import select
    test = load_dataset("openai/gsm8k", "main")["test"]
    tgold = {i: x["answer"].split("####")[-1].strip().replace(",", "") for i, x in enumerate(test)}
    out = collections.defaultdict(list)
    for g in select([json.loads(l) for l in open(f"{D}/cf/gsm8k_test/groups.jsonl")], 400, 1):
        i = int(g["gsm8k_idx"])
        out["gsm8k"].append(dict(key=f"gsm8k_test/{i}", question=test[i]["question"], src=(i, test[i]["question"], tgold[i])))
    for g in select([json.loads(l) for l in open(f"{D}/cf/t7/groups.jsonl")], 300, 1):
        g = dict(g, _gold_old=tgold[int(g["gsm8k_idx"])])
        q = next(b for b in g["branches"] if b["src"] == "real")["question"]
        out["corr"].append(dict(key=g["id"], question=q, src=g))
    for it in map(json.loads, open(f"{D}/t7/null_items.jsonl")):
        segs = split_sentences(it["question"])
        grp = dict(id=f"null_test/{it['id']}", gsm8k_idx=it["id"], op="null_test", segments=segs,
                   p=min(int(it["mid_after"]) + 1, len(segs) - 1), gold=it["gold_orig"],
                   branches=[dict(src="real", event=it["event"], gold_chain=it["gold_orig"], question=it["question"])])
        out["null"].append(dict(key=grp["id"], question=it["question"], src=grp))
    for it in map(json.loads, open(f"{D}/stage_b/general_eval.jsonl")):
        first = next(r for r in it["rounds"] if r.strip())     # the instruction (+ context); not the constraint
        out["dolly"].append(dict(key=it["id"], question=first, src=it))  # sentences, which are shared templates
    return out


def p2_texts():
    seen, texts = set(), []
    for f in glob.glob(f"{F}/*_clean/episodes.jsonl") + glob.glob(f"{F}/agg_v8_relayout_*/*_clean/episodes.jsonl"):
        for l in open(f):
            sp = json.loads(l)["spec"]
            k = (sp["id"], sp.get("src"))
            if k in seen:
                continue
            seen.add(k)
            t = sp.get("text", "")
            if sp.get("task") == "dolly" and sp.get("filler_until_word"):
                t = " ".join(t.split()[:sp["filler_until_word"]])   # the instruction part only (see items())
            texts.append((sp["id"], t))
    return texts


def leakage(its, texts):
    idx = collections.defaultdict(set)
    sh = []
    exact = {}
    for j, (sid, t) in enumerate(texts):
        s = shingles(t)
        sh.append(s)
        for x in s:
            idx[x].add(j)
        exact.setdefault(norm(t), sid)
    flagged, best_all = {}, []
    for task, lst in its.items():
        for it in lst:
            q = norm(it["question"])
            a = shingles(it["question"])
            cand = collections.Counter()
            for x in a:
                for j in idx.get(x, ()):
                    cand[j] += 1
            best = max(((n / len(a), j) for j, n in cand.items()), default=(0.0, None))
            best_all.append(best[0])
            hit_exact = q in exact or any(q and q in norm(texts[j][1]) for _, j in [best] if j is not None and best[0] > 0.9)
            if hit_exact or best[0] >= 0.5:
                flagged[it["key"]] = dict(task=task, overlap=round(best[0], 3), p2_id=texts[best[1]][0] if best[1] is not None else None,
                                          exact=bool(hit_exact), question=it["question"][:160],
                                          p2_text=texts[best[1]][1][:160] if best[1] is not None else None)
    return flagged, best_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=202611)
    a = ap.parse_args()
    import rtstream.p2_build as pb
    os.makedirs(a.out, exist_ok=True)
    its = items()
    texts = p2_texts()
    flagged, best = leakage(its, texts)
    bins = collections.Counter(min(int(b * 10), 9) / 10 for b in best)
    rep = dict(p2_texts=len(texts), items={t: len(v) for t, v in its.items()}, flagged=len(flagged),
               flagged_by_task=dict(collections.Counter(v["task"] for v in flagged.values())),
               overlap_hist=dict(sorted(bins.items())), flagged_items=flagged)
    # specs
    orig_form = pb.input_form
    n = collections.Counter()
    with open(os.path.join(a.out, "specs.jsonl"), "w") as fo:
        for task, lst in its.items():
            kept = [it for it in lst if it["key"] not in flagged]
            for k, it in enumerate(kept):
                for kind, tier in FORMS:
                    rng = random.Random(f"{a.seed}/{it['key']}/{kind}/{tier}")
                    case = rng.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0] if kind == "speech" else "ontime"
                    pb.input_form = lambda r, _f=(kind, tier, case): _f  # noqa: E731
                    sp = pb.make_spec(task, it["src"], rng, k)
                    pb.input_form = orig_form
                    sp["id"] = f"{task}/{k}/{kind}{'_' + tier if tier else ''}"
                    sp["heldout_key"] = it["key"]
                    sp["sweep"] = k < 100
                    if task == "gsm8k":
                        sp["src"] = it["key"]
                    if task == "corr":
                        sp["gold_old"] = it["src"]["_gold_old"]
                    fo.write(json.dumps(sp) + "\n")
                    n[task] += 1
    # the check: no flagged item left in the specs
    left = sum(1 for l in open(os.path.join(a.out, "specs.jsonl")) if json.loads(l)["heldout_key"] in flagged)
    rep.update(specs=dict(n), flagged_left_in_specs=left, passed=left == 0)
    json.dump(rep, open(os.path.join(a.out, "leakage.json"), "w"), indent=1, ensure_ascii=False)
    for k, v in list(flagged.items())[:12]:
        print("FLAG", k, v["task"], v["overlap"], v["exact"], "|", v["question"][:90].replace("\n", " "), "||",
              (v["p2_text"] or "")[:90].replace("\n", " "))
    print(json.dumps({k: v for k, v in rep.items() if k != "flagged_items"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
