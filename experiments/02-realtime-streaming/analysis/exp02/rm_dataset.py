"""P2v2 RM scorer dataset (CPU): the 2,400 labelled P2 responses (stage 1: 250, rubric v1; stage 2:
2,150, v1.1), with the v1.2 relabels (runs/p2v2_rm/relabel_v12) overriding the labels they cover; split by spec id
into train / test (about 1,920 / 480 labels, no spec id in both).
Per label:
  labels       overall_v52, helpful, correct, spoken_style, thinking_use, fact_error_high (a high-confidence fact),
               rm_target = (helpful + correct + spoken_style - 2 * fact_error_high - 2 * main_answer_wrong) / 8 (correct
               null counted as 2; main_answer_wrong: rubric v1.2.2 (r), absent before v1.2.2)
  rubric       v1 | v1.1 | v1.2 (the version the label was made with)
  label_r2     the second reader's label where the batch was double-read (for agreement on the test split)
  text_full    the episode as the readers saw it (header + compact timeline: User / Thinking / Reply / Wait rows)
  text_reply   the request as finally stated, the format requirements, and the spoken reply only (Reply rows joined)
Usage: RTSTREAM_ROOT=... python analysis/exp02/rm_dataset.py OUT_DIR [TEST_LABELS]
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import random
import re
import sys

S = rtpaths.root()
B = f"{S}/runs/p2v2_rm"
SEED = 20261125
STAGES = (("stage1b", 10, "v1"), ("stage2", 86, "v1.1"))


def blocks(path):
    parts = re.split(r"(?m)^EPISODE (\d+)\n", open(path).read())
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def reply_view(block: str) -> str:
    lines = block.splitlines()
    head = [l for l in lines[:6] if l.startswith(("the complete request", "format requirements", "task:"))]
    reply = " ".join(re.sub(r"^\s*\S+\s+Reply\s+", "", l) for l in lines if re.match(r"^\s*\S+\s+Reply\s", l))
    return "\n".join(head + [f"spoken reply: {reply.strip()}"])


def norm(x):
    fe = any(f.get("confidence") == "high" for f in (x.get("facts") or []))
    # rubric v1.2.2 (r), option 1 : a confidently wrong main answer (tag main_answer_wrong) counts like a
    # second high-confidence fact error; labels before v1.2.2 never carry the tag, so their targets are unchanged
    mw = "main_answer_wrong" in (x.get("tags") or [])
    h, c, st = x.get("helpful"), x.get("correct"), x.get("spoken_style")
    tgt = None if h is None or st is None else round((h + (2 if c is None else c) + st - 2 * fe - 2 * mw) / 8, 4)
    return dict(overall_v52=x.get("overall_v52"), helpful=h, correct=c, spoken_style=st,
                thinking_use=x.get("thinking_use"), fact_error_high=int(fe), rm_target=tgt,
                tags=x.get("tags") or [], constraints=x.get("constraints") or [])


def main(out, n_test="480"):
    relabel = {}
    mp = f"{B}/relabel_v12/map.json"
    if os.path.exists(mp):
        for m in json.load(open(mp)):
            p = f"{B}/relabel_v12/scores_{m['relabel_batch']}.json"
            if os.path.exists(p):
                rs = {int(x["episode"]): x for x in json.load(open(p))}
                if m["relabel_episode"] in rs:
                    relabel[(m["stage"], m["batch"], m["episode"])] = rs[m["relabel_episode"]]
    rows = []
    changed = collections.Counter()
    for stage, nb, ver in STAGES:
        key = {(k["batch"], k["episode"]): k for k in json.load(open(f"{B}/{stage}/key.json"))}
        for b in range(nb):
            p1 = f"{B}/{stage}/scores_{b}_r1.json"
            if not os.path.exists(p1):
                continue
            bl = blocks(f"{B}/{stage}/batch_{b}.txt")
            r1 = {int(x["episode"]): x for x in json.load(open(p1))}
            p2 = f"{B}/{stage}/scores_{b}_r2.json"
            r2 = {int(x["episode"]): x for x in json.load(open(p2))} if os.path.exists(p2) else {}
            for e, x in r1.items():
                k = key[(b, e)]
                lab, v = norm(x), ver
                if (stage, b, e) in relabel:
                    new = norm(relabel[(stage, b, e)])
                    changed["relabelled"] += 1
                    for f in ("overall_v52", "helpful", "correct", "spoken_style"):
                        changed[f"{f}_changed"] += new[f] != lab[f]
                    changed["any_changed"] += any(new[f] != lab[f] for f in ("overall_v52", "helpful", "correct",
                                                                              "spoken_style"))
                    lab, v = new, "v1.2"
                rows.append(dict(spec_id=k["spec_id"], stratum=k["stratum"], task=k["task"], stage=stage, batch=b,
                                 episode=e, rubric=v, labels=lab, label_r2=norm(r2[e]) if e in r2 else None,
                                 text_full=f"EPISODE\n{bl[e]}", text_reply=reply_view(bl[e])))
    # split by spec id: shuffled spec ids, fill the test split to about n_test labels
    by = collections.defaultdict(list)
    for r in rows:
        by[r["spec_id"]].append(r)
    ids = sorted(by)
    random.Random(SEED).shuffle(ids)
    test, nt = set(), 0
    for i in ids:
        if nt >= int(n_test):
            break
        test.add(i)
        nt += len(by[i])
    os.makedirs(out, exist_ok=True)
    cnt = collections.Counter()
    with open(f"{out}/train.jsonl", "w") as ft, open(f"{out}/test.jsonl", "w") as fs:
        for r in rows:
            sp = "test" if r["spec_id"] in test else "train"
            r["split"] = sp
            (fs if sp == "test" else ft).write(json.dumps(r) + "\n")
            cnt[sp] += 1
            cnt[f"{sp}_{r['stratum']}"] += 1
            cnt[f"rubric_{r['rubric']}"] += 1
    rep = dict(labels=len(rows), spec_ids=len(by), **cnt, **changed)
    json.dump(rep, open(f"{out}/report.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(rep, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
