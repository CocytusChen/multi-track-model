"""The offline-reference answer rule (evaluation only, no pipeline change): keep a short-math
episode if its streaming final answer equals the teacher's own OFFLINE answer to the full final question (the
corrected question for corr), even if both are wrong; reject if they differ. The 8 offline samples per question come
from the vote runs (runs/p2v2_vote8: 'orig' items per base, 'clean' items per corr spec; runs/p2v2_vote8_aqua).

Per cell (RUN with its cleaned dir RUN_clean$RT_REPORT_CLEAN): every episode's streaming answer (the stripped box if
any, else the stated answer), its content verdict (p2_filter.reject_reason is None) and the gold verdict
(p2_filter.accept).
  classes     first candidates whose content passes but whose answer misses the gold, by task and source pool:
              (e) no answer; (d) corr: equals the uncorrected question's answer / null: uses the remark's number;
              (a) offline majority wrong and equal to the streaming answer; (b) offline majority = gold, streaming
              wrong; (c) no offline majority, or the streaming answer is a minority offline answer; (e2) other
  simulate    the rule with one offline sample j (j = 1..8) as the reference, and with two (j, j+1: agreement with
              either): spec keep (an accepted episode among the run's rounds 0-1) vs the gold rule; kept episodes
              wrong vs gold; (b) / (d) first candidates the rule still rejects; false rejections (streaming = gold,
              sample wrong); mean and range over j
  examples    10 of (a) and 5 of (b) with the reply ending
Usage (vLLM venv, math flags): PYTHONPATH=. python analysis/exp02/offline_ref_rule.py OUT.json RUN:TASK[:CLEAN_SUFFIX] ...
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import random
import re
import statistics
import sys

S = rtpaths.root()


def load_votes():
    samples, meta = {}, {}
    for run in ("p2v2_vote8", "p2v2_vote8_aqua"):
        d = f"{S}/runs/{run}"
        items = {json.loads(l)["key"]: json.loads(l) for l in open(f"{d}/items.jsonl")}
        for f in os.listdir(d):
            if f.startswith("votes_") and f.endswith(".jsonl"):
                for l in open(f"{d}/{f}"):
                    v = json.loads(l)
                    it = items.get(v["key"])
                    if it is None:
                        continue
                    ans = [s["answer"] for s in v["samples"]]
                    kind = it.get("kind", "orig")
                    if kind == "orig" or run == "p2v2_vote8_aqua":
                        samples[("orig", it.get("base_id") or it["key"])] = ans
                        meta[("orig", it.get("base_id") or it["key"])] = it
                    elif kind == "clean":
                        samples[("clean", it["spec_id"])] = ans
    return samples, meta


def main(out, *runs):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer
    import importlib.util
    import rtstream.p2_filter as pf
    from analysis.interaction.rescore_last import math_ok
    from smodel.rl.episodes import same_answer, stream_answer
    from rtstream.jsonl_io import open_jsonl
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    spec = importlib.util.spec_from_file_location("v8", os.path.join(os.path.dirname(__file__), "vote8.py"))
    v8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v8)
    samples, meta = load_votes()
    rng = random.Random(7)

    def eq(a, b):
        if a is None or b is None:
            return False
        try:
            return bool(same_answer(str(a), str(b), "gsm8k") or math_ok(str(a), str(b)) or math_ok(str(b), str(a)))
        except Exception:
            return False

    def majority(ans):
        cl = v8.clusters(ans)
        return cl[0][0] if cl and len(cl[0]) >= v8.MAJ else None

    res, examples = {}, collections.defaultdict(list)
    for arg in runs:
        parts = arg.split(":")
        run, task = parts[0], parts[1]
        suf = parts[2] if len(parts) > 2 else os.environ.get("RT_REPORT_CLEAN", "")
        name = os.path.basename(run)
        eps = [json.loads(l) for l in open_jsonl(f"{run}_clean{suf}/episodes.jsonl")]
        by = collections.defaultdict(list)
        for d in eps:
            if d["spec"].get("round", 0) <= 1:                       # the 2-round cap
                by[d["spec"]["id"]].append(d)
        rows = []
        for sid, ds in by.items():
            ds.sort(key=lambda d: (d["spec"].get("round", 0), d["spec"].get("cand", 0)))
            for d in ds:
                sp = d["spec"]
                reply = pf.final_reply(d, tok) or pf.stream_text(d, tok, "reply")
                a = d.get("box_answer") if d.get("box_answer") is not None else stream_answer([reply], "gsm8k")
                content = pf.reject_reason(d, tok) is None
                if content and d.get("box_answer") is not None and not pf.answer_spoken(reply, d["box_answer"]):
                    content = False
                base = sp.get("src") if task == "gsm8k" else sp.get("src_item")
                ref = samples.get(("clean", sid)) if task == "corr" else samples.get(("orig", base))
                orig = samples.get(("orig", base))
                rows.append(dict(sid=sid, rnd=sp.get("round", 0), pool=sp.get("base_pool"), gold=sp.get("gold"),
                                 a=a, content=content, gold_ok=pf.accept(d, tok), ref=ref, orig=orig,
                                 orig_gold=(meta.get(("orig", base)) or {}).get("ref"),
                                 event=sp.get("event_text") or "", reply=reply[-300:], think=""))
        # ---- classes (first candidates, content passes, answer misses the gold)
        cls = collections.Counter()
        cls_pool = collections.Counter()
        for r in rows:
            if r["rnd"] != 0 or not r["content"] or eq(r["a"], r["gold"]):
                continue
            if r["a"] is None:
                k = "e_no_answer"
            elif task == "corr" and (eq(r["a"], r["orig_gold"]) or (r["orig"] and eq(r["a"], majority(r["orig"])))):
                k = "d_uncorrected"
            elif task == "null" and re.findall(r"\d+(?:\.\d+)?", r["event"]) and any(
                    eq(r["a"], n) for n in re.findall(r"\d+(?:\.\d+)?", r["event"])):
                k = "d_remark_number"
            elif r["ref"] is None:
                k = "e_no_offline_samples"
            else:
                m = majority(r["ref"])
                if m is not None and not eq(m, r["gold"]) and eq(m, r["a"]):
                    k = "a_ability"
                elif m is not None and eq(m, r["gold"]):
                    k = "b_streaming"
                elif m is None or any(eq(r["a"], x) for x in r["ref"]):
                    k = "c_no_majority_or_minority"
                else:
                    k = "e_other"
            cls[k] += 1
            cls_pool[f"{k}|{r['pool']}"] += 1
            if k in ("a_ability", "b_streaming") and len(examples[f"{name}|{k}"]) < 40:
                examples[f"{name}|{k}"].append(dict(id=r["sid"], pool=r["pool"], gold=r["gold"], streaming=r["a"],
                                                    offline=r["ref"], reply_end=r["reply"]))
        # ---- simulation
        def keep(rule):
            kept, wrong = 0, 0
            for sid in by:
                rs = [r for r in rows if r["sid"] == sid]
                k = next((r for r in rs if rule(r)), None)
                if k is not None:
                    kept += 1
                    wrong += not eq(k["a"], k["gold"])
            return kept, wrong
        n_specs = len(by)
        g_kept, g_wrong = keep(lambda r: r["gold_ok"])
        sims = []
        firsts = [r for r in rows if r["rnd"] == 0]
        for j in range(8):
            def one(r, j=j):
                return r["content"] and r["ref"] is not None and len(r["ref"]) > j and eq(r["a"], r["ref"][j])

            def two(r, j=j):
                return r["content"] and r["ref"] is not None and len(r["ref"]) > j and (
                    eq(r["a"], r["ref"][j]) or eq(r["a"], r["ref"][(j + 1) % len(r["ref"])]))
            row = {}
            for nm, rule in (("one", one), ("two", two)):
                kk, ww = keep(rule)
                bd = [r for r in firsts if r["content"] and not eq(r["a"], r["gold"]) and r["a"] is not None]
                b_acc = sum(rule(r) for r in bd if r["ref"] and majority(r["ref"]) is not None
                            and eq(majority(r["ref"]), r["gold"]))
                d_acc = sum(rule(r) for r in bd if task == "corr" and (eq(r["a"], r["orig_gold"])))
                false_rej = sum(1 for r in firsts if r["content"] and eq(r["a"], r["gold"]) and not rule(r))
                row[nm] = dict(kept=kk, wrong=ww, b_accepted=b_acc, d_accepted=d_acc, false_rejections=false_rej)
            sims.append(row)

        def summ(nm, key):
            v = [s[nm][key] for s in sims]
            return dict(mean=round(statistics.mean(v), 1), min=min(v), max=max(v))
        res[name] = dict(
            task=task, specs=n_specs, first_candidates=len(firsts),
            first_content_ok_answer_wrong=sum(cls.values()), classes=dict(cls), classes_by_pool=dict(cls_pool),
            gold_rule=dict(kept=g_kept, keep_pct=round(100 * g_kept / n_specs, 1), wrong_vs_gold=g_wrong),
            rule_one_sample={k: summ("one", k) for k in ("kept", "wrong", "b_accepted", "d_accepted", "false_rejections")},
            rule_two_samples={k: summ("two", k) for k in ("kept", "wrong", "b_accepted", "d_accepted", "false_rejections")})
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "classes_by_pool"}), flush=True)
    for k in examples:
        rng.shuffle(examples[k])
    json.dump(dict(results=res, examples={k: v[:10] for k, v in examples.items()}), open(out, "w"), indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
