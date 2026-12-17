"""Speech Dolly eval v2: matched constraint-count prior.

Items: the v1 held-out Dolly items (data/stage_b/general_eval.jsonl, kept by rtstream.p3_eval_specs' leakage check;
order and index as in v1's runs/rt_p3/eval_specs/specs.jsonl). Each item keeps its request and its first k constraint
rounds. k is assigned seeded and stratified so the shares match the training spoken Dolly distribution
(arm_S_ts_z source: 3,105 / 1,989 / 1,506 / 513 of 7,113 for k = 0 / 1 / 2 / 3), largest-remainder counts, from
k = 3 downwards among items with enough constraints. One speech form per item (slow / mid / fast by index % 3);
rendering exactly as v1 (p2_build.make_spec, v1's per-item rng string, case weights).
Outputs (OUT_DIR):
  specs.jsonl                eval specs (no teacher flags, as v1);
  specs_teacher_flags.jsonl  the same specs with flags by make_spec's formula (revise / detail / early / fmt), for the
                             8B teacher denominator run (as runs/rt_p3/eval_p2v2/hazard_1p7b/*_flags.jsonl in v1);
  report.json                realised k shares, exclusions, leakage re-check, flag counts.
Usage (vLLM venv, CPU): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt PYTHONPATH=. python -m rtstream.dolly_eval_v2_specs OUT_DIR
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import collections
import json
import os
import random
import zlib

S = rtpaths.root()
TRAIN_COUNTS = {0: 3105, 1: 1989, 2: 1506, 3: 513}
TIERS = ("slow", "mid", "fast")


def target_counts(n: int, counts=TRAIN_COUNTS) -> dict:
    total = sum(counts.values())
    raw = {k: n * v / total for k, v in counts.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def split_rounds(item: dict):
    """(request rounds, constraint rounds in round order, constraints in round order) or None if they do not match."""
    rounds = [r.strip() for r in item["rounds"] if r.strip()]
    spans = []                        # (first round, n rounds) per constraint; a constraint may be split over rounds
    for c in item["constraints"]:     # by the sentence splitter (e.g. "... e.g." | "[city], into the text.")
        text = " ".join(c["text"].split())
        hit = next(((i, n) for n in (1, 2, 3) for i in range(len(rounds) - n + 1)
                    if " ".join(" ".join(rounds[i:i + n]).split()) == text), None)
        if hit is None:
            return None
        spans.append(hit)
    used = [i for s, n in spans for i in range(s, s + n)]
    if len(set(used)) != len(used):
        return None
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    request = [r for i, r in enumerate(rounds) if i not in set(used)]
    if not request:
        return None
    return (request, [" ".join(rounds[spans[i][0]:spans[i][0] + spans[i][1]]) for i in order],
            [item["constraints"][i] for i in order])


def assign_k(avail: dict, targets: dict, seed: int) -> dict:
    """Stratified seeded assignment: k = 3 first among items with >= 3 constraints, then 2, 1; the rest get 0."""
    rng = random.Random(f"dolly_v2/k/{seed}")
    keys = sorted(avail)
    rng.shuffle(keys)
    out = {}
    for k in (3, 2, 1):
        pool = [key for key in keys if key not in out and avail[key] >= k]
        if len(pool) < targets[k]:
            raise ValueError(f"only {len(pool)} items can take k = {k}, need {targets[k]}")
        for key in pool[: targets[k]]:
            out[key] = k
    for key in keys:
        out.setdefault(key, 0)
    return out


def teacher_flags(spec: dict, early_share: int, fmt_types) -> dict:
    """Flags by p2_build.make_spec's formula (V2 / V4 / V46 branch) without changing any other field."""
    h = lambda tag: zlib.crc32(f"{tag}|{spec['seed']}".encode()) % 100  # noqa: E731
    out = dict(spec, revise=h("revise") < 25, detail=False, early=spec["kind"] != "paste" and h("early") < early_share)
    out["fmt"] = any(c["id"].startswith(fmt_types) for c in spec["constraints"])
    out["eval_teacher_flags"] = "make_spec formula (dolly_eval_v2_specs)"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=202611)
    ap.add_argument("--v1_specs", default=f"{S}/runs/rt_p3/eval_specs/specs.jsonl")
    ap.add_argument("--items", default=f"{S}/data/stage_b/general_eval.jsonl")
    a = ap.parse_args()
    import rtstream.p2_build as pb
    from rtstream.p3_eval_specs import leakage, p2_texts

    os.makedirs(a.out, exist_ok=True)
    src = {it["id"]: it for it in map(json.loads, open(a.items))}
    v1 = [json.loads(l) for l in open(a.v1_specs)]
    kept, seen = [], set()
    for sp in v1:                                   # v1 order and index (one entry per item)
        if sp["task"] == "dolly" and sp["heldout_key"] not in seen:
            seen.add(sp["heldout_key"])
            kept.append((int(sp["id"].split("/")[1]), sp["heldout_key"]))
    excluded, parsed = {}, {}
    for idx, key in kept:
        p = split_rounds(src[key])
        if p is None:
            excluded[key] = "constraint rounds do not match the constraint texts"
        else:
            parsed[key] = (idx, *p)
    targets = target_counts(len(parsed))
    ks = assign_k({key: len(v[3]) for key, v in parsed.items()}, targets, a.seed)
    orig_form = pb.input_form
    specs, flagged_specs = [], []
    for key, (idx, request, con_rounds, cons) in sorted(parsed.items(), key=lambda kv: kv[1][0]):
        k = ks[key]
        item = dict(src[key], rounds=request + con_rounds[:k], constraints=cons[:k])
        tier = TIERS[idx % 3]
        rng = random.Random(f"{a.seed}/{key}/speech/{tier}")       # v1's per-item rng string
        case = rng.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0]
        pb.input_form = lambda r, _f=("speech", tier, case): _f  # noqa: E731
        sp = pb.make_spec("dolly", item, rng, idx)
        pb.input_form = orig_form
        sp.update(id=f"dolly_v2/{idx}/speech_{tier}", heldout_key=key, k_constraints=k, sweep=True, eval_set="dolly_v2")
        specs.append(sp)
        flagged_specs.append(teacher_flags(sp, pb.EARLY_SHARE, pb.FMT_TYPES))
    with open(os.path.join(a.out, "specs.jsonl"), "w") as fo:
        fo.writelines(json.dumps(sp) + "\n" for sp in specs)
    with open(os.path.join(a.out, "specs_teacher_flags.jsonl"), "w") as fo:
        fo.writelines(json.dumps(sp) + "\n" for sp in flagged_specs)
    # leakage re-check on the request texts (v2 text is a subset of v1's: request + fewer constraints)
    its = {"dolly": [dict(key=key, question=" ".join(parsed[key][1]), src=src[key]) for key in parsed]}
    flagged, _best = leakage(its, p2_texts())
    realised = collections.Counter(sp["k_constraints"] for sp in specs)
    rep = dict(items=len(kept), excluded=excluded, specs=len(specs), targets=targets, realised=dict(sorted(realised.items())),
               realised_share={k: round(v / len(specs), 3) for k, v in sorted(realised.items())},
               train_share={k: round(v / sum(TRAIN_COUNTS.values()), 3) for k, v in TRAIN_COUNTS.items()},
               tiers=dict(collections.Counter(sp["tier"] for sp in specs)),
               cases=dict(collections.Counter(sp["case"] for sp in specs)),
               leakage_flagged=len(flagged), leakage_flagged_keys=sorted(flagged),
               teacher_flags=dict(early=sum(f["early"] for f in flagged_specs), fmt=sum(f["fmt"] for f in flagged_specs),
                                  revise=sum(f["revise"] for f in flagged_specs)),
               passed=not flagged and sum(realised.values()) == len(specs))
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "leakage_flagged_keys"}, indent=1))


if __name__ == "__main__":
    main()
