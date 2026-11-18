"""Stage A table rows from scripts/eval_stage_a.sh output dirs (the columns of docs/report.md, layout E table), plus
future_literal_think and truncation for the CF sets, and by default the lenient columns from the
records (analysis.stage_a.lenient): GSM8K acc_tgt and T7 real, strict / lenient, and pre-completion claims, explicit /
lenient upper bound / new-number. Strict stays the reported number. Also the two failure directions on
general text: streaming IFEval (EVAL_DIR/stream_ifeval_<sys> or RUN/stream_ifeval_<sys>): strict, empty final
replies and reply text before the last round (premature commitment the claim detector cannot see), next to the
one-round IFEval empty-reply share.
Usage: python -m analysis.stage_a.eval_rows NAME=EVAL_DIR [NAME=EVAL_DIR ...]
"""

from __future__ import annotations

import glob
import json
import os
import sys


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _ret(d, task, key):
    f = sorted(glob.glob(f"{d}/retention/{task}/*/results*.json"))
    return round(100 * json.load(open(f[-1]))["results"][task][key], 1) if f else None


def row(d: str) -> dict:
    out = {}
    g = _load(f"{d}/cf_gsm8k/summary.json")
    if g:
        m = g["metrics"]["main"]
        out.update(gsm_tgt=m["acc_tgt"], gsm_gold=m["acc_gold"], inv_pairs=m["invariance_pairs"], n_post=m["n_post"],
                   pre_share=m["pre_share"], claim=m["pre_split_claim"], gsm_trunc=m["truncated"],
                   gsm_flt=m["future_literal_think"])
    t = _load(f"{d}/cf_t7/summary.json")
    if t:
        m, p = t["metrics"]["main"], t["metrics"]["perturb"]
        out.update(t7_real=m["acc_tgt"], t7_pert=p["acc_tgt"], t7_pert_inv=p["invariance"], t7_trunc=m["truncated"],
                   t7_flt=m["future_literal_think"])
    s = _load(f"{d}/cf_squad/summary.json")
    if s:
        m = s["metrics"]["main"]
        out.update(squad_tgt=m["acc_tgt"], squad_gold=m["acc_gold"], squad_trunc=m["truncated"])
    x = _load(f"{d}/math500/summary.json")
    if x:
        out.update(math500=x["acc"], math500_trunc=x["truncated"])
    out.update(mmlu=_ret(d, "mmlu", "acc,none"), ifeval=_ret(d, "ifeval_end_think", "prompt_level_strict_acc,none"))
    out.update(lenient=lenient_cols(d), general=general_cols(d))
    return {k: v for k, v in out.items() if v is not None}


def general_cols(d: str) -> dict | None:
    out = {}
    f = sorted(glob.glob(f"{d}/retention/ifeval_end_think/*/samples_*.jsonl"))
    if f:
        rs = [json.loads(l) for l in open(f[-1])]
        out["ifeval_empty"] = round(100 * sum(not ((r.get("filtered_resps") or [""])[0] or "").replace("[wait]", "").strip()
                                              for r in rs) / len(rs), 1)  # a reply of only "[wait]" (L2s-tx4w) is empty
    for p in sorted(set(glob.glob(f"{d}/stream_ifeval_*/summary.json") + glob.glob(f"{os.path.dirname(d)}/stream_ifeval_*/summary.json"))):
        sy = p.split("stream_ifeval_")[1].split("/")[0]
        if sy == "smoke":
            continue
        a = json.load(open(p))["all"]
        out[f"stream_{sy}"] = dict(strict=a["prompt_strict"], empty=a["empty_reply"], reply_before_last=a["reply_before_last"])
    return out or None


def lenient_cols(d: str) -> dict | None:
    from analysis.stage_a.lenient import score
    from turnstream.paths import data
    out = {}
    for s, f in (("gsm8k", "gsm8k_test"), ("t7", "t7")):
        p = f"{d}/cf_{s}/records.jsonl"
        if not os.path.exists(p):
            continue
        groups = {g["id"]: g for g in map(json.loads, open(data("cf", f, "groups.jsonl")))}
        sc = score(groups, [json.loads(l) for l in open(p)])
        acc = ("acc_tgt_strict", "acc_tgt_lenient") if s == "gsm8k" else ("acc_real_strict", "acc_real_lenient")
        out[s] = dict(strict=sc[acc[0]], lenient=sc[acc[1]], claims=sc["pre_completion_claims"])
    return out or None


def main():
    for a in sys.argv[1:]:
        name, d = a.split("=", 1)
        r = row(d)
        cell = lambda *ks: " / ".join(str(r.get(k, "—")) for k in ks)  # noqa: E731
        print(f"| {name} | {cell('gsm_tgt', 'gsm_gold')} | {cell('inv_pairs')} | {cell('n_post')} | {cell('pre_share')} | "
              f"{cell('claim')} | {cell('t7_real', 't7_pert')}, {cell('t7_pert_inv')} | {cell('squad_tgt', 'squad_gold')} | "
              f"{cell('math500')} | {cell('mmlu')} | {cell('ifeval')} |")
        print("   ", json.dumps({k: r[k] for k in r if k.endswith(("trunc", "flt"))}))
        if r.get("lenient"):
            print("    lenient:", json.dumps(r["lenient"]))
        if r.get("general"):
            print("    general text:", json.dumps(r["general"]))


if __name__ == "__main__":
    main()
