"""Stage A follow-ups table: every GRPO and RFT cell next to its cold start.

GRPO cells: the in-run CF evals at steps 50 / 100 / 150 (eval_<step>_<set>.json; no records), T7 re-run with
records on the final weights (final_eval/cf_t7: explicit / unjustified claims by position, discard / reuse, correct
share of claims), MATH500 and retention on the final weights. RFT cells: the full eval suite (sa_eval).
Cold starts: their sa_eval (L2s-f1 / fcf: sa_eval_r1024, cap 1024).
Usage: python -m analysis.stage_a.followups > table.json
"""

from __future__ import annotations

import glob
import json
import os

from turnstream.eval.claims import score_records
from turnstream.paths import lazy, ROOT

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
R = lazy("runs")
COLD = dict(sa_e_l2sf1="sa_eval_r1024", sa_e_l2sfcf="sa_eval_r1024")


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _ret(d):
    out = {}
    for task, key in (("mmlu", "acc,none"), ("ifeval_end_think", "prompt_level_strict_acc,none")):
        f = sorted(glob.glob(f"{d}/retention/{task}/*/results*.json"))
        out[task] = round(100 * json.load(open(f[-1]))["results"][task][key], 1) if f else None
    m = _j(f"{d}/math500/summary.json")
    out["math500"] = m["acc"] if m else None
    return out


def _main(m):
    m = m.get("main", m)
    return {k: m.get(k) for k in ("acc_tgt", "acc_gold", "n_post", "pre_split_claim", "pre_share", "truncated",
                                  "discard", "reuse", "invariance_pairs")}


def t7_claims(rec):
    if not os.path.exists(rec):
        return None
    groups = {g["id"]: g for g in map(json.loads, open(f"{S}/data/cf/t7/groups.jsonl"))}
    return score_records(groups, [json.loads(l) for l in open(rec)])


def cold(run):
    d = f"{R}/{run}/{COLD.get(run, 'sa_eval')}"
    sets = {s: _main(_j(f"{d}/cf_{s}/summary.json")["metrics"]) for s in ("gsm8k", "t7", "squad")
            if os.path.exists(f"{d}/cf_{s}/summary.json")}
    return dict(run=run, dir=d, sets=sets, t7_claims=t7_claims(f"{d}/cf_t7/records.jsonl"), retention=_ret(d))


def grpo(run):
    info = _j(f"{R}/{run}/rl_info.json")["args"]
    steps = {}
    for st in (50, 100, 150):
        steps[st] = {s: _main(_j(f"{R}/{run}/eval_{st}_{s}.json")["metrics"]) for s in ("gsm8k", "t7", "squad")
                     if os.path.exists(f"{R}/{run}/eval_{st}_{s}.json")}
    fe = f"{R}/{run}/final_eval"
    t7f = _j(f"{fe}/cf_t7/summary.json")
    return dict(run=run, init=os.path.basename(os.path.dirname(info["init"])), mode=info["mode"], srcs=info.get("srcs"),
                max_round=info["max_round"], steps=steps, t7_final=_main(t7f["metrics"]) if t7f else None,
                t7_claims=t7_claims(f"{fe}/cf_t7/records.jsonl"), retention=_ret(fe))


def main():
    out = dict(grpo=[], rft=[], cold={})
    for p in sorted(glob.glob(f"{R}/sa_g_*/done.json")):
        run = p.split("/")[-2]
        g = grpo(run)
        out["grpo"].append(g)
        if g["init"] not in out["cold"]:
            out["cold"][g["init"]] = cold(g["init"])
    for p in sorted(glob.glob(f"{R}/sa_r_*/sa_eval/EVAL_DONE")):
        run = p.split("/")[-3]
        c = cold(run)
        c["init"] = _j(f"{R}/{run}/run_info.json").get("init") if os.path.exists(f"{R}/{run}/run_info.json") else None
        out["rft"].append(c)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
