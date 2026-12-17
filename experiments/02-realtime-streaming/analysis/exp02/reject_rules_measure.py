"""Measure the candidate reject rules (rtstream.reject_rules, nothing is applied) on the mix sources as
analysis/exp02/mix_dryrun.py selects them (old P2 8B set from the consolidated rebuild, the finished P2v2 cells), after
its exclusions (AQuA option detector, extended LaTeX gate, placeholder rule) and the rm_target < 0.15 floor where a
scorer prediction exists. Writes:
  reject_rules_counts.json   hits per rule / sub-rule per (task, source), with overlaps against the other rules
  reject_rules_hits.jsonl    every hit (task, source, id, rule, evidence)
  judge_rule_<r>_blind.jsonl / _map.json   15 random hits per sub-rule, rendered as the scorer rows, shuffled, blind
  judge_base_<cell>_blind.jsonl / _map.json  N random kept episodes per cell (BASE_N, default 20; lmath LMATH_N=10)
Usage (vLLM venv, CPU): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_ARM=A RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1
    PYTHONPATH=. python analysis/exp02/reject_rules_measure.py OUT_DIR PRED.jsonl ...
"""
from rtstream import paths as rtpaths

import collections
import glob
import importlib.util
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S = rtpaths.root()
BASE_N, LMATH_N, RULE_N, FLOOR = int(os.environ.get("BASE_N", "20")), int(os.environ.get("LMATH_N", "10")), 15, 0.15


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(out_dir, *preds):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer
    import rtstream.p2_filter as pf
    from rtstream import reject_rules as RR
    from rtstream.jsonl_io import open_jsonl
    md, rs1 = _mod("mix_dryrun"), _mod("rm_stage1")
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    os.makedirs(out_dir, exist_ok=True)
    c = collections.Counter()
    pred = {}
    for p in preds:
        for l in open(p):
            r = json.loads(l)
            pred[r["key"].split("|", 2)[-1]] = r.get("pred") or {}
    excl_aqua = {json.loads(l)["id"] for f in glob.glob(f"{S}/runs/fullrun_specs/*/aqua_optiondep_v6/mix_exclude.jsonl")
                 for l in open(f)}
    vote8_rm = md.ids_of(f"{md.F}/agg_v9_8b/vote8_remove.txt")
    sources = []
    for task in md.OLD_TASKS:
        want = md.ids_of(f"{md.F}/agg_v9_8b/kept_{task}.txt")
        if task != "dolly":
            want -= vote8_rm
        sources.append((task, "old_p2", md.old_episodes(task, want, tok, pf, open_jsonl, c)))
    new_cells = dict(dolly=["frf_general"], gsm8k=["fr_gsm8k"], null=["fr_null"], corr=["frf_corr"],
                     lmath=["frf_lmath_s0", "frf_lmath_s1", "frf_lmath_s2", "frf_lmath_s3", "frf_lmath_retry"])
    for task, cells in new_cells.items():
        eps = {}
        for cell in cells:
            if os.path.exists(f"{md.P}/{cell}/DONE"):
                eps.update(md.new_episodes(f"{md.P}/{cell}", tok, pf, open_jsonl))
            else:
                c[f"new_{cell}_not_done"] += 1
        sources.append((task, "new_p2v2", eps))
    kept = collections.defaultdict(list)            # (task, src) -> [(sid, d)]
    for task, src, eps in sources:
        for sid, d in sorted(eps.items()):
            reply = pf.final_reply(d, tok) or pf.stream_text(d, tok, "reply")
            p = pred.get(sid, {})
            if src == "new_p2v2" and sid in excl_aqua or pf.latex_ext_hits(reply) or (
                    task == "dolly" and p.get("placeholder_ok") is not None and p["placeholder_ok"] < 0.4 and any(
                        "number_placeholders" in k.get("id", "") for k in d["spec"].get("constraints", []))):
                c[f"{src}_{task}_excluded_dryrun"] += 1
                continue
            if p.get("rm_target") is not None and p["rm_target"] < FLOOR:
                c[f"{src}_{task}_floor"] += 1
                continue
            c[f"{src}_{task}_scored"] += "rm_target" in p
            kept[(task, src)].append((sid, d))
    counts, allhits = {}, []
    by_sub = collections.defaultdict(list)          # sub-rule -> [(task, src, sid, d, evidence)]
    for (task, src), L in sorted(kept.items()):
        cc = collections.Counter()
        for sid, d in L:
            h = RR.hits(d, tok)
            fired = {r for r, v in h.items() if v}
            for r, v in h.items():
                subs = {x[0] for x in v}
                if v:
                    cc[r] += 1
                    cc[f"{r}_only"] += fired == {r}
                for s in subs:
                    sub = f"{r}_{s}" if r in "ab" else s
                    cc[sub] += 1
                    ev = [x for x in v if x[0] == s][0][1]
                    by_sub[sub].append((task, src, sid, d, ev))
                    allhits.append(dict(task=task, source=src, id=sid, rule=sub, evidence=ev))
            cc["any"] += bool(fired)
        counts[f"{task}|{src}"] = dict(episodes=len(L), **cc)
        print(f"{task:6s} {src:9s} n {len(L):5d} " + " ".join(f"{k} {v}" for k, v in sorted(cc.items())), flush=True)
    with open(os.path.join(out_dir, "reject_rules_hits.jsonl"), "w") as fo:
        fo.writelines(json.dumps(x, default=str) + "\n" for x in allhits)

    def text(d):
        return ("EPISODE\n" + re.sub(r"^EPISODE \d+\n", "", rs1.render(d, tok, 0)))[-6000:]

    def blind(name, items):
        rng = random.Random(f"{name}-20261127")
        rng.shuffle(items)
        with open(os.path.join(out_dir, f"judge_{name}_blind.jsonl"), "w") as fo:
            for j, it in enumerate(items):
                fo.write(json.dumps(dict(item=j, text=it["text"])) + "\n")
        json.dump([dict(item=j, **{k: v for k, v in it.items() if k != "text"}) for j, it in enumerate(items)],
                  open(os.path.join(out_dir, f"judge_{name}_map.json"), "w"), indent=1, default=str)

    rng = random.Random(20261127)
    for sub, L in sorted(by_sub.items()):
        pick = rng.sample(L, min(RULE_N, len(L)))
        blind(f"rule_{sub}", [dict(task=t, source=s, id=i, evidence=e, text=text(d)) for t, s, i, d, e in pick])
    for (task, src), L in sorted(kept.items()):
        if not L:
            continue
        n = LMATH_N if task == "lmath" else BASE_N
        pick = rng.sample(L, min(n, len(L)))
        blind(f"base_{task}_{src}", [dict(task=task, source=src, id=i, rules={r: v for r, v in RR.hits(d, tok).items()
                                                                              if v}, text=text(d)) for i, d in pick])
    json.dump(dict(counts=counts, totals=dict(c), floor=FLOOR, preds=len(pred)),
              open(os.path.join(out_dir, "reject_rules_counts.json"), "w"), indent=1)
    print(json.dumps(dict(c)))


if __name__ == "__main__":
    main(*sys.argv[1:])
