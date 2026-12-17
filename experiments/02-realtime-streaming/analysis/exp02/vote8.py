"""vote8 (GPU): the 8B teacher's 8-sample vote on short-math questions. Qwen3-8B, thinking on, 8 samples
per question (temperature 0.6, top_p 0.95, top_k 20 as Qwen's thinking-mode defaults), the final \\boxed{} answer
(analysis.interaction.rescore_last.last_payload); answers are clustered by math_verify equivalence (math_ok), and a
question has a majority answer if its largest cluster has >= 6 of 8.
Items (mode build -> OUT/items.jsonl):
  orig      every P2v2 pilot short-math base item (gsm8k / null / corr cells, pilot_v5): the original question against
            the dataset gold; solvable = the majority answer equals the gold (design §1: >= 6/8)
  clean     the P2v2 corr cells: clean_question (N2 in place of N); its majority answer becomes the spec gold, no
            majority -> the spec is dropped
  old_orig / old_corr  the 65 reader-flagged suspect golds (data/p2v2/vote8_old_suspects.jsonl): the original
            question against the original gold, the corrected question against the gold the dataset used
Modes:
  build OUT                        items.jsonl
  run OUT SHARD NSHARD             votes_SHARD.jsonl (vLLM; resumable: items already in the shard file are skipped)
  specs OUT PILOT_DIR NEW_DIR      the pilot specs with the vote applied: gsm8k / null / corr specs whose base item is
                                   not solvable (orig verdict != confirmed) are dropped; corr specs take the clean
                                   majority as gold (gold_source vote8), no majority -> dropped; every other cell file is
                                   copied unchanged; NEW_DIR/vote8_specs_report.json
  decide OUT                       decisions.json: per item the clusters, the majority answer and the verdict;
                                   the corr gold table, solvable rates per cell / pool, the old-suspect verdicts and the
                                   7 excluded episodes' outcome (confirmed / refuted / undecided)
Usage (vLLM venv): PYTHONPATH=. python analysis/exp02/vote8.py MODE ...
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm
import collections
import json
import os
import sys

S = rtpaths.root()
P = f"{S}/data/p2v2"
T8 = rtpaths.teacher_model()
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
N, MAJ = int(os.environ.get("RT_VOTE_N", "8")), int(os.environ.get("RT_VOTE_MAJ", "6"))   # vote4: RT_VOTE_N=4 RT_VOTE_MAJ=3


def build(out):
    os.makedirs(out, exist_ok=True)
    base = {}
    for f in ("clean_math_train.jsonl", "clean_numina.jsonl"):
        for l in open(f"{P}/{f}"):
            x = json.loads(l)
            base[x["id"]] = x
    items, seen = [], set()
    for cell in ("gsm8k", "null", "corr"):
        for l in open(f"{P}/pilot_v5/pilot_{cell}.jsonl"):
            sp = json.loads(l)
            bid = sp.get("src") if cell == "gsm8k" else sp.get("src_item")
            b = base[bid]
            gold = sp["gold_old"] if cell == "corr" else sp["gold"]
            if bid not in seen:
                seen.add(bid)
                items.append(dict(key=f"orig|{bid}", kind="orig", cell=cell, spec_id=sp["id"], base_id=bid,
                                  pool=sp.get("base_pool"), question=b["text"], ref=str(gold)))
            if cell == "corr":
                items.append(dict(key=f"clean|{sp['id']}", kind="clean", cell=cell, spec_id=sp["id"], base_id=bid,
                                  pool=sp.get("base_pool"), question=sp["clean_question"], ref=None))
    for l in open(f"{P}/vote8_old_suspects.jsonl"):
        x = json.loads(l)
        items.append(dict(key=f"old_orig|{x['spec_id']}", kind="old_orig", spec_id=x["spec_id"], src=x["src"],
                          question=x["original_question"], ref=str(x["original_gold"])))
        if x.get("corrected_question"):
            items.append(dict(key=f"old_corr|{x['spec_id']}", kind="old_corr", spec_id=x["spec_id"], src=x["src"],
                              question=x["corrected_question"], ref=str(x["corrected_gold"])))
    with open(f"{out}/items.jsonl", "w") as fo:
        for it in items:
            fo.write(json.dumps(it) + "\n")
    print(len(items), dict(collections.Counter(it["kind"] for it in items)))


def run(out, shard, nshard):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from analysis.interaction.rescore_last import last_payload
    shard, nshard = int(shard), int(nshard)
    items = [json.loads(l) for l in open(f"{out}/items.jsonl")]
    mine = [it for i, it in enumerate(items) if i % nshard == shard]
    path = f"{out}/votes_{shard}.jsonl"
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    todo = [it for it in mine if it["key"] not in done]
    print(f"shard {shard}/{nshard}: {len(mine)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    llm = load_vllm(LLM, T8, gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.6")), max_model_len=16384, seed=shard)
    sp = SamplingParams(n=N, temperature=0.6, top_p=0.95, top_k=20, max_tokens=15000, seed=shard)
    step = int(os.environ.get("VOTE8_STEP", "64"))    # items per generate call (resume granularity)
    for k in range(0, len(todo), step):
        part = todo[k:k + step]
        prompts = [tok.apply_chat_template([dict(role="user", content=it["question"] + SUFFIX)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for it in part]
        outs = llm.generate(prompts, sp)
        with open(path, "a") as fo:
            for it, o in zip(part, outs):
                ans = []
                for c in o.outputs:
                    txt = c.text.split("</think>")[-1] if "</think>" in c.text else ""
                    ans.append(dict(answer=last_payload(txt) if txt else None, finish=c.finish_reason,
                                    n_tok=len(c.token_ids)))
                fo.write(json.dumps(dict(key=it["key"], samples=ans)) + "\n")
        print(f"shard {shard}: {k + len(part)}/{len(todo)}", flush=True)


def clusters(answers):
    from analysis.interaction.rescore_last import math_ok
    cl = []
    for a in answers:
        if a is None:
            continue
        for c in cl:
            try:
                same = math_ok(a, c[0]) or math_ok(c[0], a)
            except Exception:
                same = a.strip() == c[0].strip()
            if same:
                c.append(a)
                break
        else:
            cl.append([a])
    return sorted(cl, key=len, reverse=True)


def decide(out):
    from analysis.interaction.rescore_last import math_ok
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
        ans = [s["answer"] for s in v["samples"]]
        cl = clusters(ans)
        top = cl[0] if cl else []
        maj = top[0] if len(top) >= MAJ else None
        r = dict(kind=it["kind"], spec_id=it.get("spec_id"), ref=it.get("ref"), sizes=[len(x) for x in cl],
                 reps=[x[0] for x in cl][:4], majority=maj, n_none=sum(a is None for a in ans),
                 n_truncated=sum(s["finish"] == "length" for s in v["samples"]))
        if it.get("ref") is not None:
            ref_votes = sum(len(x) for x in cl if math_ok(x[0], it["ref"]) or math_ok(it["ref"], x[0]))
            r["ref_votes"] = ref_votes
            if maj is None:
                r["verdict"] = "undecided"
            else:
                r["verdict"] = "confirmed" if (math_ok(maj, it["ref"]) or math_ok(it["ref"], maj)) else "refuted"
        else:
            r["verdict"] = "gold" if maj is not None else "no_majority"
        res[key] = r
        c[f"{it['kind']}_{r['verdict']}"] += 1
        if it["kind"] == "orig":
            c[f"orig_{it['cell']}_{r['verdict']}"] += 1
            c[f"orig_{it['pool']}_{r['verdict']}"] += 1
    # the 7 excluded episodes: their (src, gold) matched a suspect; the verdict of the corrected (corr) or the original
    # (gsm8k) question against that gold
    exc = json.load(open(f"{P}/excluded_pending_vote8.json"))["excluded"]
    sus = [json.loads(l) for l in open(f"{P}/vote8_old_suspects.jsonl")]
    excl = []
    for e in exc:
        m = [s for s in sus if s["src"] == e["src"]]
        outc = []
        for s in m:
            for kind, g in (("old_corr", s.get("corrected_gold")), ("old_orig", s.get("original_gold"))):
                r = res.get(f"{kind}|{s['spec_id']}")
                if r and g is not None and str(g) == str(e["gold"]):
                    outc.append(dict(suspect=s["spec_id"], kind=kind, verdict=r["verdict"], majority=r["majority"],
                                     sizes=r["sizes"]))
        verdicts = {o["verdict"] for o in outc}
        final = "refuted" if "refuted" in verdicts else "confirmed" if verdicts == {"confirmed"} else "undecided"
        excl.append(dict(e, vote8=outc, outcome=final))
    corr_gold = {r["spec_id"]: r["majority"] for k, r in res.items() if r["kind"] == "clean"}
    json.dump(dict(counts=dict(c), excluded=excl, corr_gold=corr_gold, items=res), open(f"{out}/decisions.json", "w"),
              indent=1)
    print(json.dumps(dict(sorted(c.items())), indent=1))
    print("excluded outcomes:", collections.Counter(e["outcome"] for e in excl))


def specs(out, pilot_dir, new_dir):
    import shutil
    dec = json.load(open(f"{out}/decisions.json"))["items"]
    os.makedirs(new_dir, exist_ok=True)
    rep = collections.Counter()
    for f in sorted(os.listdir(pilot_dir)):
        if not f.endswith(".jsonl"):
            continue
        cell = f[len("pilot_"):-len(".jsonl")] if f.startswith("pilot_") else None
        if cell not in ("gsm8k", "null", "corr"):
            if os.path.exists(f"{new_dir}/{f}"):
                raise SystemExit(f"{new_dir}/{f} exists")
            shutil.copy(f"{pilot_dir}/{f}", f"{new_dir}/{f}")
            continue
        with open(f"{new_dir}/{f}", "x") as fo:
            for l in open(f"{pilot_dir}/{f}"):
                sp = json.loads(l)
                bid = sp.get("src") if cell == "gsm8k" else sp.get("src_item")
                o = dec.get(f"orig|{bid}", {})
                rep[f"{cell}_in"] += 1
                if o.get("verdict") != "confirmed":
                    rep[f"{cell}_drop_unsolvable_{o.get('verdict', 'missing')}"] += 1
                    continue
                if cell == "corr":
                    cdec = dec.get(f"clean|{sp['id']}", {})
                    if cdec.get("majority") is None:
                        rep["corr_drop_no_majority"] += 1
                        continue
                    sp = dict(sp, gold=cdec["majority"], gold_source="vote8", gold_votes=cdec["sizes"][0])
                    sp.pop("gold_pending", None)
                rep[f"{cell}_kept"] += 1
                try:
                    float(str(sp["gold"]).replace(",", ""))
                except ValueError:
                    rep[f"{cell}_kept_nonnumeric_gold"] += 1     # \frac / % golds: the gsm8k answer check compares
                fo.write(json.dumps(sp) + "\n")
    json.dump(dict(rep), open(f"{new_dir}/vote8_specs_report.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(rep.items())), indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    {"build": build, "run": run, "decide": decide, "specs": specs}[mode](*sys.argv[2:])
