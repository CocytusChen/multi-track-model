"""AQuA-RAT as a P2v2 short-math source (docs/data_sources.md).
Modes:
  select OUT_DIR      data/p2v2/aqua_rat_26b64ed/train.json -> OUT_DIR/clean_aqua.jsonl + aqua_select_report.json:
                      the correct option must be a pure number (an integer or a simple decimal, commas allowed); the
                      question has no LaTeX ($ or \\) and 80-500 characters; options and rationale are dropped (never
                      stored). Within the set: items with the same number tuple (the sorted numbers of the question)
                      and word 5-gram Jaccard >= 0.5 form one cluster, one item kept. Against the references: the eval
                      sets and the used P2 prompts (rtstream.p2v2_sources.ref_texts), plus the P2v2 base pools
                      (clean_math_train / clean_numina / clean_deepscaler) and the pilot spec texts: dropped at
                      5-gram overlap >= 0.5 or an exact match, as for the other sources.
  vote_items OUT N    N random clean items (seed 20261126) -> OUT/items.jsonl for analysis/exp02/vote8.py run
  vote_decide OUT     OUT/decisions.json: per item the answer clusters (vote8.clusters), the majority (>= 6 / 8) and
                      the verdict confirmed (majority == gold) / refuted (majority != gold) / undecided (no majority)
  specs OUT N DEST    the first N confirmed items as gsm8k-cell specs (rtstream.p2_build.make_spec, the P2v2 seed
                      scheme) -> DEST (one task per pilot file)
Usage (vLLM venv for vote_decide; HF cache for select): PYTHONPATH=. python -m rtstream.aqua_source MODE ...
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
SRC = f"{P}/aqua_rat_26b64ed/train.json"
NUM = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^-?\d+(?:\.\d+)?$")
NUMS = re.compile(r"\d+(?:\.\d+)?")


def option_value(opt: str) -> str | None:
    m = re.match(r"^\s*[A-E]\s*\)\s*(.*?)\s*$", opt)
    v = (m.group(1) if m else opt).strip()
    return v.replace(",", "") if NUM.match(v) else None


def select(out_dir):
    from .p2v2_sources import Index, ref_texts, shingles
    os.makedirs(out_dir, exist_ok=True)
    c = collections.Counter()
    cand = []
    for i, l in enumerate(open(SRC)):
        x = json.loads(l)
        c["items"] += 1
        q = x["question"].strip()
        opts = {o.strip()[:1]: o for o in x.get("options") or []}
        gold = option_value(opts.get(x.get("correct", ""), "")) if x.get("correct") in opts else None
        if gold is None:
            c["drop_answer_not_number"] += 1
            continue
        if "$" in q or "\\" in q:
            c["drop_latex"] += 1
            continue
        if not 80 <= len(q) <= 500:
            c["drop_length"] += 1
            continue
        cand.append(dict(id=f"aqua/{i}", text=q, answer=gold, numeric=True, subsource="aqua_rat"))
    c["selected"] = len(cand)
    # within the set: number tuple + 5-gram Jaccard >= 0.5
    groups = collections.defaultdict(list)
    for x in cand:
        groups[tuple(sorted(NUMS.findall(x["text"])))].append(x)
    reps, sizes = [], collections.Counter()
    for tup, xs in groups.items():
        clusters = []                                    # [shingles of the representative, item, size]
        for x in xs:
            sh = shingles(x["text"])
            for cl in clusters:
                inter = len(sh & cl[0])
                if inter and inter / len(sh | cl[0]) >= 0.5:
                    cl[2] += 1
                    break
            else:
                clusters.append([sh, x, 1])
        for cl in clusters:
            reps.append(cl[1])
            sizes[min(cl[2], 10)] += 1
    c["clusters"] = len(reps)
    c["dup_removed"] = len(cand) - len(reps)
    # against the references (eval sets, used P2 prompts, P2v2 base pools and pilot specs)
    R = Index()
    refs = ref_texts()
    for k, i, t in refs:
        R.add(k, i, t)
    for f in ("clean_math_train.jsonl", "clean_numina.jsonl", "clean_deepscaler.jsonl"):
        if os.path.exists(f"{P}/{f}"):
            for l in open(f"{P}/{f}"):
                x = json.loads(l)
                R.add("used:p2v2_pool", x["id"], x["text"])
    import glob
    for f in glob.glob(f"{P}/pilot_v6/pilot_*.jsonl"):
        for l in open(f):
            x = json.loads(l)
            R.add("used:p2v2_pilot", x["id"], x.get("text", ""))
    kept, ex = [], collections.defaultdict(list)
    for x in reps:
        ov, j, exact = R.hit(x["text"])
        if exact or ov >= 0.5:
            kind = R.meta[j][0]
            c[f"drop_{kind}"] += 1
            if len(ex[kind]) < 3:
                ex[kind].append(dict(id=x["id"], ref=R.meta[j][1], overlap=round(ov, 3), text=x["text"][:140]))
            continue
        kept.append(x)
    c["kept"] = len(kept)
    with open(f"{out_dir}/clean_aqua.jsonl", "w") as fo:
        for x in kept:
            fo.write(json.dumps(x) + "\n")
    rep = dict(counts=dict(c), cluster_sizes={str(k) + ("+" if k == 10 else ""): v for k, v in sorted(sizes.items())},
               examples=dict(ex))
    json.dump(rep, open(f"{out_dir}/aqua_select_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def vote_items(out, n):
    os.makedirs(out, exist_ok=True)
    xs = [json.loads(l) for l in open(f"{P}/clean_aqua.jsonl")]
    random.Random(20261126).shuffle(xs)
    with open(f"{out}/items.jsonl", "w") as fo:
        for x in xs[:int(n)]:
            fo.write(json.dumps(dict(key=x["id"], kind="aqua", question=x["text"], gold=x["answer"])) + "\n")


def vote_decide(out):
    import importlib.util
    from analysis.interaction.rescore_last import math_ok
    spec = importlib.util.spec_from_file_location("vote8", os.path.join(os.path.dirname(__file__), "..", "analysis",
                                                                         "exp02", "vote8.py"))
    v8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v8)
    items = {json.loads(l)["key"]: json.loads(l) for l in open(f"{out}/items.jsonl")}
    votes = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("votes_") and f.endswith(".jsonl"):
            for l in open(f"{out}/{f}"):
                v = json.loads(l)
                votes[v["key"]] = v
    res, c = {}, collections.Counter()
    for key, it in items.items():
        v = votes.get(key)
        if v is None:
            c["missing"] += 1
            continue
        cl = v8.clusters([s["answer"] for s in v["samples"]])
        top = cl[0] if cl else []
        if len(top) >= v8.MAJ:
            ok = bool(math_ok(top[0], it["gold"]) or math_ok(it["gold"], top[0]))
            verdict = "confirmed" if ok else "refuted"
        else:
            verdict = "undecided"
        c[verdict] += 1
        res[key] = dict(verdict=verdict, gold=it["gold"], majority=top[0] if top else None, top=len(top),
                        clusters=[(x[0], len(x)) for x in cl[:4]])
    n = max(1, sum(c[k] for k in ("confirmed", "refuted", "undecided")))
    summary = dict(counts=dict(c), refuted_pct=round(100 * c["refuted"] / n, 1),
                   undecided_pct=round(100 * c["undecided"] / n, 1), confirmed_pct=round(100 * c["confirmed"] / n, 1))
    json.dump(dict(summary=summary, items=res), open(f"{out}/decisions.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def specs(out, n, dest):
    from . import p2_build as pb
    dec = json.load(open(f"{out}/decisions.json"))["items"]
    items = [json.loads(l) for l in open(f"{out}/items.jsonl")]
    conf = [it for it in items if dec.get(it["key"], {}).get("verdict") == "confirmed"][:int(n)]
    with open(dest, "w") as fo:
        for k, it in enumerate(conf):
            sp = pb.make_spec("gsm8k", (None, it["question"], it["gold"]), pb.spec_rng(f"p2v2_aqua/{k}", 20261125),
                              f"p2v2_aqua_{k}")
            sp.update(id=f"gsm8k/aqua_{k}", src=it["key"], base_pool="aqua_rat", gold_source="dataset+vote8")
            fo.write(json.dumps(sp) + "\n")
    print(f"{len(conf)} specs -> {dest}")


if __name__ == "__main__":
    {"select": select, "vote_items": vote_items, "vote_decide": vote_decide, "specs": specs}[sys.argv[1]](*sys.argv[2:])
