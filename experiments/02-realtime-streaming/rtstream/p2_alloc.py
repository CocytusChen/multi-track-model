"""P2 full-scale allocation : which source item every spec uses,
which input forms it must avoid, its shard, and its rank for the 1.7B control subset.
  corr    every correction group once: data/cf/events_train/groups.jsonl (o1_endq / o1_mid) + groups_new_corr.jsonl
  gsm8k   any GSM8K train problem; null   a null event on any GSM8K train problem (the null_endq / null_mid groups first,
          with their own event; other problems get a NULL_TRAIN remark in p2_build)
          Both: at most 2 specs per problem and task. A problem gets the next spec only if no problem carries fewer
          specs in total (corr problems start at 1); among those, a problem this task has not used comes first (a
          cross-task reuse changes the text, a same-task second spec only the input form); then gsm8k prefers
          problems no group uses, null the null groups' problems.
  dolly   the 3,000 constraint items, at most 2 specs per item
  avoid   a second spec of the same item in the same task must use another input form (kind, tier, case) than the
          first: p2_build draws the form again until it differs
  shards  per task shuffled and dealt round-robin into N shards, so every shard has every task in proportion
  control control_rank: a random rank per task; the 1.7B control set takes the lowest ranks (its size is set after
          the smoke shard measures the 1.7B keep rate)
Writes OUT/alloc.jsonl and OUT/alloc_report.json (counts, reuse per task).
Usage: python -m rtstream.p2_alloc --out $RTSTREAM_ROOT/runs/rt_p2/full [--gsm8k 4350 --null 4350 --dolly 4450
       --shards 16 --seed 2026]
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import collections
import json
import os
import random

S = rtpaths.root()
EV = os.path.join(S, "data", "cf", "events_train")


def build(n_gsm8k: int, n_null: int, n_dolly: int, shards: int, seed: int):
    from datasets import load_dataset
    rng = random.Random(seed)
    groups = [json.loads(l) for l in open(os.path.join(EV, "groups.jsonl"))]
    new_corr = [json.loads(l) for l in open(os.path.join(EV, "groups_new_corr.jsonl"))]
    corr = [g for g in groups if g["op"] in ("o1_endq", "o1_mid")] + new_corr
    null_groups = {int(g["gsm8k_idx"]): g for g in groups if g["op"] in ("null_endq", "null_mid")}
    used_any = {int(g["gsm8k_idx"]) for g in groups + new_corr}
    n_train = len(load_dataset("openai/gsm8k", "main")["train"])
    load = collections.Counter()            # specs per GSM8K problem, all tasks
    per_task = collections.defaultdict(collections.Counter)
    entries = []
    for g in corr:
        i = int(g["gsm8k_idx"])
        load[i] += 1
        per_task["corr"][i] += 1
        entries.append(dict(task="corr", src=g["id"], gsm8k_idx=i))
    tie = {i: rng.random() for i in range(n_train)}

    def pick(task, prefer):
        best = min((i for i in range(n_train) if per_task[task][i] < 2),
                   key=lambda i: (load[i], per_task[task][i], 0 if i in prefer else 1, tie[i]))
        load[best] += 1
        per_task[task][best] += 1
        return best
    fresh = set(range(n_train)) - used_any
    want = {"gsm8k": n_gsm8k, "null": n_null}
    done = {"gsm8k": 0, "null": 0}
    while done["gsm8k"] < want["gsm8k"] or done["null"] < want["null"]:
        for task, prefer in (("gsm8k", fresh), ("null", set(null_groups))):
            if done[task] >= want[task]:
                continue
            i = pick(task, prefer)
            src = f"null_group:{null_groups[i]['id']}" if task == "null" and i in null_groups and \
                per_task["null"][i] == 1 else f"gsm8k_train/{i}"
            entries.append(dict(task=task, src=src, gsm8k_idx=i))
            done[task] += 1
    dolly = [json.loads(l) for l in open(os.path.join(S, "data", "stage_b", "general_train.jsonl"))]
    order = list(range(len(dolly)))
    rng.shuffle(order)
    for k in range(n_dolly):
        entries.append(dict(task="dolly", src=dolly[order[k % len(order)]]["id"], gsm8k_idx=None))
    # ids, avoid lists, shards, control ranks
    by_task = collections.defaultdict(list)
    for e in entries:
        by_task[e["task"]].append(e)
    out = []
    for task, es in by_task.items():
        rng.shuffle(es)
        seen = collections.defaultdict(list)
        ranks = list(range(len(es)))
        rng.shuffle(ranks)
        for n, e in enumerate(es):
            key = (task, e["src"] if task != "null" or not e["src"].startswith("null_group") else
                   f"gsm8k_train/{e['gsm8k_idx']}")
            e.update(id=f"{task}/{n}", rep=len(seen[key]), avoid_of=[x for x in seen[key]], shard=n % shards,
                     control_rank=ranks[n])
            seen[key].append(e["id"])
            out.append(e)
    return out, load


def extend_dolly(alloc_path: str, out_path: str, n_extra: int, shards: int, seed: int):
    """alloc_v2 (the user, 20 Nov: Dolly format items with v7 keep about 65-70%, so more Dolly specs within the budget
    of 2 per item): every row of alloc.jsonl unchanged, plus n_extra second specs for Dolly items that have only one
    (another input form, avoid_of = the first spec), dealt round-robin into the shards; their control ranks come after
    the existing ones, so the control subset does not change."""
    rows = [json.loads(l) for l in open(alloc_path)]
    dolly = [r for r in rows if r["task"] == "dolly"]
    count = collections.Counter(r["src"] for r in dolly)
    first = {}
    for r in dolly:
        first.setdefault(r["src"], r["id"])
    single = [src for src, c in count.items() if c == 1]
    rng = random.Random(seed + 1)
    rng.shuffle(single)
    if n_extra > len(single):
        raise SystemExit(f"only {len(single)} Dolly items have a single spec")
    base = len(dolly)
    ranks = list(range(n_extra))
    rng.shuffle(ranks)
    for k, src in enumerate(single[:n_extra]):
        rows.append(dict(task="dolly", src=src, gsm8k_idx=None, id=f"dolly/{base + k}", rep=1, avoid_of=[first[src]],
                         shard=k % shards, control_rank=base + ranks[k]))
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(dict(rows=len(rows), dolly=base + n_extra, extra=n_extra,
                          dolly_items_with_2=sum(1 for c in count.values() if c == 2) + n_extra)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extend_dolly", type=int, default=0, help="write alloc_v2.jsonl: alloc.jsonl + N Dolly second specs")
    ap.add_argument("--gsm8k", type=int, default=4350)
    ap.add_argument("--null", type=int, default=4350)
    ap.add_argument("--dolly", type=int, default=4450)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "alloc.jsonl")
    if a.extend_dolly:
        v2 = os.path.join(a.out, "alloc_v2.jsonl")
        if os.path.exists(v2):
            raise SystemExit(f"{v2} exists")
        return extend_dolly(path, v2, a.extend_dolly, a.shards, a.seed)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; the allocation is written once (shards depend on it)")
    entries, load = build(a.gsm8k, a.null, a.dolly, a.shards, a.seed)
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    tasks = collections.Counter(e["task"] for e in entries)
    math = [e for e in entries if e["gsm8k_idx"] is not None]
    reuse = {t: round(100 * sum(1 for e in math if e["task"] == t and load[e["gsm8k_idx"]] >= 2) / tasks[t], 1)
             for t in ("corr", "gsm8k", "null")}
    same_task_second = {t: sum(1 for e in entries if e["task"] == t and e["rep"] > 0) for t in tasks}
    rep = dict(specs=dict(tasks), gsm8k_problems_used=len(load), problems_by_load=dict(collections.Counter(load.values())),
               math_specs_on_a_shared_problem_pct=reuse,
               second_spec_same_item_same_task=same_task_second,
               shards={s: dict(collections.Counter(e["task"] for e in entries if e["shard"] == s)) for s in range(a.shards)})
    json.dump(rep, open(os.path.join(a.out, "alloc_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "shards"}, indent=1))
    print("shard 0:", rep["shards"][0])


if __name__ == "__main__":
    main()
