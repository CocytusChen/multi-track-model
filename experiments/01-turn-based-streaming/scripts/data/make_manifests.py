"""Write the small in-tree data files that the code reads from the experiment folder's data/ directory.

From SOURCE (a data directory in the work layout of this round, i.e. $TURNSTREAM_ROOT/data of the original runs):
  dolly/manifests/general_excl_b4t2.json   {"general_keys_used": [...]}: the B3 general items used by the B4t2 SFT
                                            (sa/coldstart_b4t2_b2p_mix.stats.json); left out of the RL general pool
                                            (--general_excl) and of the C2 items
  dolly/manifests/dolly_used_timing.json   {"keys": [...]}: the Dolly keys of the B4 timing items
                                            (stage_b/timing_{sft,rl,eval}.jsonl, field "source")
  dolly/manifests/dolly_used_b4t3.json     {"keys": [...]}: the Dolly keys of the B4t3 format items (stage_b/b4t3_gen.jsonl)
  squad_hotpotqa/manifests/squad_dev_dropped_ids.json   {"ids": [...]}: SQuAD v1.1 validation ids whose question
                                            (stripped, lower-cased) is a training question of the Multi-Stream LLMs
                                            SQuAD data (--ms_squad, its data.jsonl); needs `datasets` (rajpurkar/squad)
  ami_pauses/ami_pauses.json, ami_pauses_vad2.json   byte copies of stage_b/ami_pauses{,_vad2}.json
  ami_pauses/audio_SHA256SUMS.txt          byte copy of ami_audio/SHA256SUMS.txt (the 161 headset WAVs: names, hashes)
  ami_pauses/audio_plan.json               ami_audio/plan.json (the 40-meeting sample) with its "rule" text replaced
                                            by the docstring of turnstream/data/ami/audio_sample.py
The B4 builders and that third-party data are not part of this release; only these key lists are. Only "dolly/..."
keys are kept in the Dolly lists (the code checks Dolly keys only). Output is deterministic (sorted keys; the B4t2
list keeps its recorded order). Every written file is checked with scripts/check_scrub.py's patterns.

Usage: python scripts/data/make_manifests.py SOURCE TREE [--ms_squad DATA.jsonl]
       TREE: the experiment folder's data/ directory (or a staging copy of it)
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))


def scrub_patterns():
    p = os.path.join(REPO, "scripts", "check_scrub.py")
    spec = importlib.util.spec_from_file_location("check_scrub", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.patterns(os.path.join(REPO, ".scrub_local"))


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    print(f"wrote {path}")


def dolly_keys(values) -> list[str]:
    return sorted({v for v in values if isinstance(v, str) and v.startswith("dolly/")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("tree")
    ap.add_argument("--ms_squad", default=None, help="data.jsonl of the Multi-Stream LLMs SQuAD training data")
    a = ap.parse_args()
    S, T = a.source, a.tree
    out = []
    st = json.load(open(os.path.join(S, "sa", "coldstart_b4t2_b2p_mix.stats.json")))
    p = os.path.join(T, "dolly", "manifests", "general_excl_b4t2.json")
    write_json(p, {"general_keys_used": list(st["general_keys_used"])})
    out.append(p)
    timing = [json.loads(l)["source"] for s in ("sft", "rl", "eval") for l in open(os.path.join(S, "stage_b", f"timing_{s}.jsonl"))]
    p = os.path.join(T, "dolly", "manifests", "dolly_used_timing.json")
    write_json(p, {"keys": dolly_keys(timing)})
    out.append(p)
    b4t3 = [json.loads(l)["key"] for l in open(os.path.join(S, "stage_b", "b4t3_gen.jsonl"))]
    p = os.path.join(T, "dolly", "manifests", "dolly_used_b4t3.json")
    write_json(p, {"keys": dolly_keys(b4t3)})
    out.append(p)
    if a.ms_squad:
        from datasets import load_dataset
        train_q = set()
        for line in open(a.ms_squad):
            first = json.loads(line)["input"].split("\n")[0]
            train_q.add(first.split(" based on the provided context")[0].strip().lower())
        ds = load_dataset("rajpurkar/squad")["validation"]
        ids = sorted({ex["id"] for ex in ds if ex["question"].strip().lower() in train_q})
        p = os.path.join(T, "squad_hotpotqa", "manifests", "squad_dev_dropped_ids.json")
        write_json(p, {"ids": ids})
        out.append(p)
    else:
        print("skipped squad_dev_dropped_ids.json (no --ms_squad)", file=sys.stderr)
    for name in ("ami_pauses.json", "ami_pauses_vad2.json"):
        p = os.path.join(T, "ami_pauses", name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        shutil.copyfile(os.path.join(S, "stage_b", name), p)
        print(f"wrote {p}")
        out.append(p)
    p = os.path.join(T, "ami_pauses", "audio_SHA256SUMS.txt")
    shutil.copyfile(os.path.join(S, "ami_audio", "SHA256SUMS.txt"), p)
    print(f"wrote {p}")
    out.append(p)
    plan = json.load(open(os.path.join(S, "ami_audio", "plan.json")))
    src = os.path.join(os.path.dirname(os.path.dirname(HERE)), "turnstream", "data", "ami", "audio_sample.py")
    plan["rule"] = ast.get_docstring(ast.parse(open(src).read())).split("Usage:")[0].strip()
    p = os.path.join(T, "ami_pauses", "audio_plan.json")
    write_json(p, plan)
    out.append(p)
    pats, hits = scrub_patterns(), 0
    for p in out:
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            for k, pat in pats:
                if pat.search(line):
                    hits += 1
                    print(f"SCRUB HIT {p}:{n} [{k}]", file=sys.stderr)
    print(f"{len(out)} files, {hits} scrub hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
