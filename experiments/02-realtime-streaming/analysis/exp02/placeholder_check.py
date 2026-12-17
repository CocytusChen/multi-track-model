"""Placeholder-bracket check on the training Dolly episodes (CPU, report only). The IFEval
number_placeholders checker passes any [...]; rubric v1.2.1 rule (o) says brackets around real content do not meet
the requirement. For the kept Dolly episodes of agg_v9 (8B kept_dolly.txt; the 1.7B control train_select_dolly.txt)
whose spec has detectable_content:number_placeholders, this writes every bracketed span of the reply and a heuristic
class per span:
  question   the span has a "?"
  slot       a generic blank: a short noun phrase made of slot words / determiners / "insert", "your", digits as an
             index ("blank1"), all caps (SHAPE), or a non-Latin generic word (the reader pass decides those)
  content    anything else (a specific entity, a value, an answer, a sentence)
The per-item record (request, the required count, spans, classes) goes to a JSONL file for the reader pass, which
decides slot vs content per span (rule (o) / the P2v2 rule: a generic noun phrase, not a specific entity or answer).
An item meets the rule only if at least the required number of spans are slots.
Selection as dolly_final.py: per spec, candidates (8B shards 0-7: the repair run, non-fallback first, by attempt;
otherwise by round); the first that passes p2_filter.accept is the kept episode.
Mode eval (after the reader pass, labels_*.json from batch_*.txt; CPU, no venv needed): reader rates per set and
the precision / recall of rtstream.p2_filter.placeholder_class against the readers -> eval.json.
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1 RT_ARM=A
    PYTHONPATH=. python analysis/exp02/placeholder_check.py OUT_DIR
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
PH = "detectable_content:number_placeholders"
SLOT_WORDS = set("""name date time address location city country state number phone email company product person title
item amount price place destination event day month year age job role position school team brand website link url topic
subject activity food dish type organization occupation quantity value blank field detail details info information
recipient sender signature contact street zip code postal ingredient size color colour hobby sport movie book song
author artist band style genre language animal plant word phrase keyword example reason option choice category step
number amount percentage percent duration distance weight height unit currency salary budget cost fee rate account
username password id reference project department manager client customer user friend family member partner spouse
child children kid pet game platform device model version feature service tool app application industry field degree
university college course major class grade level skill skills goal goals interest interests experience years period
season holiday occasion venue hotel restaurant shop store market neighborhood region area district province town
village island river mountain lake beach park building room floor company's person's your their his her my our the a an
of for to and or insert enter add here specific relevant appropriate preferred favorite favourite chosen desired
first last full middle start end due current new old other main primary secondary local nearby x y z n""".split())
LATIN = re.compile(r"[A-Za-z]")


def span_class(s: str) -> str:
    t = s.strip()
    if "?" in t:
        return "question"
    if not t or t in ("...", "…", "_", "___") or re.fullmatch(r"[_.…\s-]+", t):
        return "slot"
    if not LATIN.search(t):
        return "slot" if len(t) <= 12 and not re.search(r"\d", t) else "content"
    ws = re.findall(r"[A-Za-z']+|\d+", t.lower().replace("_", " ").replace("-", " ").replace("/", " "))
    if len(ws) > 6:
        return "content"
    if t.isupper() and len(ws) <= 3:
        return "slot"
    if all(w in SLOT_WORDS or re.fullmatch(r"\d+", w) or re.fullmatch(r"[a-z]+\d+", w) for w in ws):
        return "slot"
    return "content"


def main(out, render=None):
    """render="render": the same selection, written as scorer inputs ({key, text_full} in the rm_dataset rendering)
    to OUT/items_render.jsonl, in the order of items.jsonl."""
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    import rtstream.p2_filter as pf
    from rtstream.jsonl_io import open_jsonl
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    os.makedirs(out, exist_ok=True)
    rep_all = {}
    if render:
        import importlib.util
        spec = importlib.util.spec_from_file_location("rm_stage1", os.path.join(os.path.dirname(__file__), "rm_stage1.py"))
        rs1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rs1)
    fo = open(f"{out}/items_render.jsonl" if render else f"{out}/items.jsonl", "w")
    for set_, lst in (("8b", "kept_dolly.txt"), ("1p7b", "train_select_dolly.txt")):
        want = {x.strip() for x in open(f"{F}/agg_v9_{set_}/{lst}") if x.strip()}
        rep = collections.defaultdict(list)
        if set_ == "8b":
            for l in open_jsonl(f"{F}/repair_dolly_s00_07_early_clean/episodes.jsonl"):
                d = json.loads(l)
                if d["spec"]["id"] in want:
                    rep[d["spec"]["id"]].append(d)
        c = collections.Counter(listed=len(want))
        for s in range(16):
            eps = collections.defaultdict(list)
            for l in open_jsonl(f"{F}/{set_}_s{s:02d}_dolly_clean/episodes.jsonl"):
                d = json.loads(l)
                if d["spec"]["id"] in want:
                    eps[d["spec"]["id"]].append(d)
            for sid, ds in eps.items():
                use = rep[sid] if (set_ == "8b" and s < 8 and sid in rep) else ds
                use = sorted(use, key=lambda d: ((d.get("resume") or {}).get("fallback", False),
                                                 (d.get("resume") or {}).get("attempt", d["spec"].get("round", 0))))
                k = next((d for d in use if pf.accept(d, tok)), None)
                if k is None:
                    c["kept_not_reproduced"] += 1
                    continue
                c["kept"] += 1
                cons = [x for x in k["spec"]["constraints"] if x["id"] == PH]
                if not cons:
                    continue
                need = int((cons[0].get("kwargs") or {}).get("num_placeholders") or 1)
                reply = pf.stream_text(k, tok, "reply")
                spans = re.findall(r"\[([^\[\]]{0,200})\]", reply)
                cls = [span_class(x) for x in spans]
                n_slot = sum(x == "slot" for x in cls)
                ok = n_slot >= need
                c["ph_items"] += 1
                c["ph_heur_ok" if ok else "ph_heur_fail"] += 1
                c["ph_any_question"] += "question" in cls
                c["ph_any_content"] += "content" in cls
                if render:
                    txt = rs1.render(k, tok, 0)
                    fo.write(json.dumps(dict(key=f"{set_}|{sid}", text_full="EPISODE\n" + txt.split("\n", 1)[1])) + "\n")
                    continue
                fo.write(json.dumps(dict(set=set_, id=sid, need=need, request=k["spec"].get("text", "")[:600],
                                         spans=spans, heur=cls, heur_ok=ok, reply=reply[:1500])) + "\n")
        rep_all[set_] = dict(c)
        print(set_, json.dumps(dict(c)), flush=True)
    if not render:
        json.dump(rep_all, open(f"{out}/heuristic.json", "w"), indent=1)


def evaluate(out):
    from rtstream.p2_filter import placeholder_class
    items = [json.loads(l) for l in open(f"{out}/items.jsonl")]
    mp = json.load(open(f"{out}/map.json"))
    lab = {}
    for b in sorted({m["batch"] for m in mp}):
        for x in json.load(open(f"{out}/labels_{b}.json")):
            lab[(b, int(x["item"]))] = x
    per, conf, span, mism = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter(), 0
    for it, m in zip(items, mp):
        L = lab[(m["batch"], m["item"])]
        cl = L["classes"]
        if len(cl) != len(it["spans"]):          # a reader skipped or merged spans: missing ones count as content
            mism += 1
            cl = (cl + ["content"] * len(it["spans"]))[:len(it["spans"])]
        meets = sum(x == "slot" for x in cl) >= it["need"]
        hid = bool(L.get("answer_hidden"))
        c = per[it["set"]]
        c["items"] += 1
        c["reader_fails"] += not meets
        c["answer_hidden"] += hid
        c["fails_or_hidden"] += (not meets) or hid
        c["any_question"] += "question" in cl
        h = [placeholder_class(x, it["request"]) for x in it["spans"]]
        keeps = sum(x == "slot" for x in h) >= it["need"]
        conf[f"rule_{'keeps' if keeps else 'rejects'}|reader_{'meets' if meets else 'fails'}"] += 1
        for a, b in zip(h, cl):
            span[f"{a}|{b}"] += 1
    tp, fp = conf["rule_rejects|reader_fails"], conf["rule_rejects|reader_meets"]
    fn = conf["rule_keeps|reader_fails"]
    res = dict(per_set={k: dict(v) for k, v in per.items()}, item_confusion=dict(conf), span_confusion=dict(span),
               span_count_mismatches=mism, precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3))
    json.dump(res, open(f"{out}/eval.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def scorer_test(out, pred_path):
    """does the trained scorer catch the reader-flagged placeholder items (fewer slots than required, or a
    slot hiding the answer)? AUC of (1 - predicted helpful) and (1 - predicted rm_target) for flagged vs not flagged,
    and the mean predictions per group."""
    from smodel.rm_scorer import auc
    ev = json.load(open(f"{out}/eval.json"))
    items = [json.loads(l) for l in open(f"{out}/items.jsonl")]
    mp = json.load(open(f"{out}/map.json"))
    lab = {}
    for b in sorted({m["batch"] for m in mp}):
        for x in json.load(open(f"{out}/labels_{b}.json")):
            lab[(b, int(x["item"]))] = x
    pred = {json.loads(l)["key"]: json.loads(l)["pred"] for l in open(pred_path)}
    # items whose episode is in the scorer's training split are left out (8B Dolly strata -> 8b, control -> 1p7b)
    seen = set()
    for l in open(f"{S}/runs/p2v2_rm/dataset/train.jsonl"):
        r = json.loads(l)
        if r["task"] == "dolly":
            seen.add(("1p7b" if r["stratum"].startswith("ctrl") else "8b", r["spec_id"]))
    grp = collections.defaultdict(list)
    n_train_overlap = 0
    for it, m in zip(items, mp):
        L = lab[(m["batch"], m["item"])]
        cl = (L["classes"] + ["content"] * len(it["spans"]))[:len(it["spans"])]
        fails = sum(x == "slot" for x in cl) < it["need"]
        hid = bool(L.get("answer_hidden"))
        p = pred.get(f"{it['set']}|{it['id']}")
        if p is None:
            continue
        if (it["set"], it["id"]) in seen:
            n_train_overlap += 1
            continue
        g = "fails" if fails else "hidden" if hid else "ok"
        grp[g].append(p)
    res = dict(n={k: len(v) for k, v in grp.items()}, left_out_in_scorer_train=n_train_overlap,
               heuristic_precision=ev.get("precision"))
    for h in [x for x in ("helpful", "rm_target", "overall_v52", "constraints_met") if all(x in p for v in grp.values() for p in v)]:
        res[f"mean_{h}"] = {k: round(sum(p[h] for p in v) / len(v), 3) for k, v in grp.items()}
        ok = [-p[h] for p in grp["ok"]]
        res[f"auc_{h}_fails_vs_ok"] = auc([-p[h] for p in grp["fails"]], ok)
        res[f"auc_{h}_hidden_vs_ok"] = auc([-p[h] for p in grp["hidden"]], ok)
    json.dump(res, open(os.path.splitext(pred_path)[0] + "_test.json", "w"), indent=1)   # next to the predictions
    print(json.dumps(res, indent=1))


def aux(out):
    """training rows for a placeholder_ok head of the RM scorer (rm_scorer: masked on every other row):
    label 1 if the reply has at least the required number of reader-labelled slots, else 0 (the answer-hidden flag is
    not used here; rule (j) covers it). Split by spec id: items whose (set, spec) is in the RM test split -> test,
    in the RM train split -> train, the rest 80 / 20 (seed 20261125). Writes OUT/aux_train.jsonl, aux_test.jsonl."""
    import random
    items = [json.loads(l) for l in open(f"{out}/items.jsonl")]
    rend = {json.loads(l)["key"]: json.loads(l)["text_full"] for l in open(f"{out}/items_render.jsonl")}
    mp = json.load(open(f"{out}/map.json"))
    lab = {}
    for b in sorted({m["batch"] for m in mp}):
        for x in json.load(open(f"{out}/labels_{b}.json")):
            lab[(b, int(x["item"]))] = x
    rm = {}
    for sp in ("train", "test"):
        for l in open(f"{S}/runs/p2v2_rm/dataset/{sp}.jsonl"):
            r = json.loads(l)
            if r["task"] == "dolly":
                rm[("1p7b" if r["stratum"].startswith("ctrl") else "8b", r["spec_id"])] = sp
    rng = random.Random(20261125)
    c = collections.Counter()
    with open(f"{out}/aux_train.jsonl", "w") as ft, open(f"{out}/aux_test.jsonl", "w") as fs:
        for it, m in zip(items, mp):
            L = lab[(m["batch"], m["item"])]
            cl = (L["classes"] + ["content"] * len(it["spans"]))[:len(it["spans"])]
            ok = float(sum(x == "slot" for x in cl) >= it["need"])
            k = (it["set"], it["id"])
            sp = rm.get(k) or ("test" if rng.random() < 0.2 else "train")
            row = dict(key=f"{it['set']}|{it['id']}", spec_id=it["id"], set=it["set"], stratum="placeholder_aux",
                       stage="placeholder", batch=m["batch"], episode=m["item"], text_full=rend[f"{it['set']}|{it['id']}"],
                       labels=dict(placeholder_ok=ok), answer_hidden=bool(L.get("answer_hidden")), split=sp)
            (fs if sp == "test" else ft).write(json.dumps(row) + "\n")
            c[f"{sp}_{int(ok)}"] += 1
    print(dict(c))


if __name__ == "__main__":
    if sys.argv[1] == "aux":
        aux(sys.argv[2])
    elif sys.argv[1] == "eval":
        evaluate(sys.argv[2])
    elif sys.argv[1] == "render":
        main(sys.argv[2], "render")
    elif sys.argv[1] == "scorer":
        scorer_test(sys.argv[2], sys.argv[3])
    else:
        main(*sys.argv[1:])
