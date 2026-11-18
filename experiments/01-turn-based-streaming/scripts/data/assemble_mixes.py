"""Rebuild the training mixes and the item files as JSONL from the Hugging Face dataset (Parquet) and the id manifests
in data/mixes/.

Mixes (data/mixes/<mix>.ids.jsonl, in order): each trace is taken from its config's `trace_json`, and the mix's render
settings (source.pause_render / source.pause_index) are put back at their recorded position in `source`.
  c1dvu -> sa/coldstart_c1dvu_mix.jsonl, b2p -> sa/coldstart_b2p_mix.jsonl, c2 -> sa/c2_traces.jsonl,
  qfirst -> sa/qfirst_traces.jsonl
Item files (data/mixes/files.jsonl): the rows' `item_json`, in their original line order.
Usage:
  python assemble_mixes.py [--hf DATASET] --out OUT_ROOT [--mixes c1dvu b2p ...] [--items] [--check REF_ROOT]
DATASET is a local folder with the dataset, or a Hugging Face dataset id. The default is
CocytusChen/multi-track-model-01-turn-based-streaming, downloaded with huggingface_hub.snapshot_download into the
local Hugging Face cache. With
--check, every rebuilt file is compared byte for byte with REF_ROOT/<same path>, after rewriting
source.generator.model to the hub id exactly as the export does. The exit status is 1 on any difference.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
HF_DATASET = "CocytusChen/multi-track-model-01-turn-based-streaming"
MANIFESTS = os.path.join(HERE, "..", "..", "data", "mixes")
MIX_FILES = {"c1dvu": "sa/coldstart_c1dvu_mix.jsonl", "b2p": "sa/coldstart_b2p_mix.jsonl", "c2": "sa/c2_traces.jsonl",
             "qfirst": "sa/qfirst_traces.jsonl"}
BASE_MODEL = "Qwen/Qwen3-1.7B"
SITE = re.compile(r"(?:^|[\s\"'=])/[\w.-]+/[\w.-]+/")  # an absolute filesystem path (local metadata)


def read(hf, cfg, split, cols):
    files = sorted(glob.glob(os.path.join(hf, cfg, f"{split}-*.parquet")))
    if not files:
        raise SystemExit(f"no Parquet files for {cfg}/{split} under {hf}")
    for f in files:
        t = pq.read_table(f, columns=cols)
        yield from zip(*[t.column(c).to_pylist() for c in cols])


def scrubbed(line: str) -> str:
    d = json.loads(line)
    g = (d.get("source") or {}).get("generator")
    if isinstance(g, dict) and isinstance(g.get("model"), str) and SITE.search(g["model"]):
        g["model"] = BASE_MODEL
    return json.dumps(d) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=HF_DATASET, help=f"local dataset folder or hub dataset id (default {HF_DATASET})")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mixes", nargs="*", default=list(MIX_FILES))
    ap.add_argument("--items", action="store_true", help="also rebuild the item files listed in files.jsonl")
    ap.add_argument("--check", default=None, help="reference root to compare against, byte for byte")
    a = ap.parse_args()
    if not os.path.isdir(a.hf):
        from huggingface_hub import snapshot_download
        a.hf = snapshot_download(repo_id=a.hf, repo_type="dataset")
    traces = {}
    for cfg in sorted(os.listdir(a.hf)):
        if cfg.endswith("_traces"):
            traces.update(dict(read(a.hf, cfg, "train", ["id", "trace_json"])))
    built = []
    for mix in a.mixes:
        out = os.path.join(a.out, MIX_FILES[mix])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            for line in open(os.path.join(MANIFESTS, f"{mix}.ids.jsonl")):
                e = json.loads(line)
                d = json.loads(traces[e["id"]])
                items = list(d["source"].items())
                for pos, k, v in sorted(e["patch"]):
                    items.insert(pos, (k, v))
                d["source"] = dict(items)
                f.write(json.dumps(d) + "\n")
        built.append((MIX_FILES[mix], True))
    if a.items:
        files = [json.loads(l) for l in open(os.path.join(MANIFESTS, "files.jsonl"))]
        for rel in dict.fromkeys(e["file"] for e in files):
            rows = []
            for e in (x for x in files if x["file"] == rel):
                rows += [(int(i.split("/")[-1]), j) for i, j in read(a.hf, e["config"], e["split"], ["id", "item_json"])]
            out = os.path.join(a.out, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as f:
                for _, j in sorted(rows):
                    f.write(j + "\n")
            built.append((rel, False))
    bad = 0
    for rel, is_mix in built:
        msg = "built"
        if a.check:
            ref = os.path.join(a.check, rel)
            want = "".join(scrubbed(l) for l in open(ref)) if is_mix else open(ref).read()
            got = open(os.path.join(a.out, rel)).read()
            ok = got == want
            bad += not ok
            msg = "IDENTICAL" if ok else "DIFFERS"
        print(f"{rel}: {msg} ({sum(1 for _ in open(os.path.join(a.out, rel)))} lines)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
