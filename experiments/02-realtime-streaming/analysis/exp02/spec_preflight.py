"""Pre-flight spec check (after two spec-builder omissions: lmath without its v2 fields, every full-run
cell without the make_spec flags). scripts/p2v2_pilot.sh runs it on the cell's specs (the first LIMIT) before the
cell starts and refuses the cell on a failure (exit 5).
Per task:
  every spec    think_cap (THINK_CAP 6,144 when absent) + CTX_OVERHEAD (4,096) + REPLY_ROOM (2,048) <= max_model_len
                (16,384), i.e. think_cap <= 10,240; the make_spec flags revise / early present (detail for non-dolly,
                fmt for dolly)
  gsm8k/null/corr   answer_ref == offline2 and a non-empty offline_ref (after attach)
  lmath         lmath_v2 is True, think_cap <= 8,500
  shares (when >= 100 specs, the pilots' ranges with noise): revise 10-40%; early 5-30% (lmath 1-15%, paste-only 0%); detail
                10-40% for gsm8k / null / corr, 3-20% for lmath
Usage: python analysis/exp02/spec_preflight.py TASK SPECS(.json|.jsonl) [LIMIT]
"""
import json
import sys

MAX_MODEL_LEN, CTX_OVERHEAD, REPLY_ROOM, THINK_CAP = 16384, 4096, 2048, 6144
SHARE_MIN_N = 100


def load(path):
    return json.load(open(path)) if path.endswith(".json") else [json.loads(l) for l in open(path)]


def check(task, specs):
    fails = []
    n = len(specs)
    if not n:
        return ["no specs"]
    need = ["revise", "early"] + (["fmt"] if task == "dolly" else ["detail"])
    for k in need:
        miss = sum(k not in s for s in specs)
        if miss:
            fails.append(f"{miss} / {n} specs without '{k}' (make_spec flags: build with RT_ARM=A RT_V3=1 RT_V4=1 RT_V46=1)")
    caps = [s.get("think_cap", THINK_CAP) for s in specs]
    bad = sum(c + CTX_OVERHEAD + REPLY_ROOM > MAX_MODEL_LEN for c in caps)
    if bad:
        fails.append(f"{bad} specs with think_cap + {CTX_OVERHEAD} + {REPLY_ROOM} > max_model_len {MAX_MODEL_LEN} "
                     f"(max think_cap {max(caps)})")
    if task in ("gsm8k", "null", "corr"):
        bad = sum(s.get("answer_ref") != "offline2" or not any(r is not None for r in (s.get("offline_ref") or []))
                  for s in specs)
        if bad:
            fails.append(f"{bad} / {n} specs without answer_ref=offline2 and an offline answer (attach not run?)")
    if task == "lmath":
        bad = sum(s.get("lmath_v2") is not True for s in specs)
        if bad:
            fails.append(f"{bad} / {n} lmath specs without lmath_v2=True")
        bad = sum(s.get("think_cap", THINK_CAP) > 8500 for s in specs)
        if bad:
            fails.append(f"{bad} / {n} lmath specs with think_cap > 8,500")
    if n >= SHARE_MIN_N:
        rng = dict(revise=(10, 40), early=(1, 15) if task == "lmath" else (5, 30))
        if all(s.get("kind") == "paste" for s in specs):
            # make_spec gives pasted inputs no deliberate early opening.
            rng["early"] = (0, 0)
        if task in ("gsm8k", "null", "corr"):
            rng["detail"] = (10, 40)
        elif task == "lmath":
            rng["detail"] = (3, 20)
        for k, (lo, hi) in rng.items():
            sh = 100 * sum(bool(s.get(k)) for s in specs) / n
            if not lo <= sh <= hi:
                fails.append(f"'{k}' share {sh:.1f}% outside {lo}-{hi}% (the pilots' range)")
    return fails


def main(task, path, limit="0"):
    specs = load(path)
    if int(limit):
        specs = specs[:int(limit)]
    fails = check(task, specs)
    if fails:
        print(f"SPEC PREFLIGHT FAILED ({task}, {path}, {len(specs)} specs):\n  " + "\n  ".join(fails), flush=True)
        return 5
    print(f"spec preflight ok ({task}, {len(specs)} specs)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
