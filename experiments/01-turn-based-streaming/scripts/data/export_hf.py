"""Export the experiment's data as a Hugging Face dataset folder: one config per licence subset and kind, Parquet with
a fixed schema per config, plus the id manifests that rebuild the training mixes byte for byte.

Inputs: a SOURCE data root with the files produced by the data-generation scripts (sa/coldstart_<mix>_mix.jsonl,
sa/c2_traces.jsonl, sa/qfirst_traces.jsonl, cf/*/groups.jsonl, t7/*.jsonl, r4/items.jsonl, stage_b/general_*.jsonl,
stage_c/qfirst_{eval,rl}.jsonl, eval/squad_items.jsonl, stage_b/ami_pauses*.json).
Outputs:
  OUT/<config>/<split>-NNNNN-of-NNNNN.parquet   the dataset (each file < 50 MB)
  MANIFESTS/<mix>.ids.jsonl                     per mix, in order: {"id", "config", "patch": [[pos, key, value], ...]}
  MANIFESTS/files.jsonl                         per exported item file: {"file", "config", "split", "rows"}
Traces:
  - Stored once per id, render-agnostic: the keys source.pause_render / source.pause_index are removed. They are the
    per-mix render settings, and differ between mixes for the same trace. The manifest of each mix holds them, with
    their position in `source`.
  - `trace_json` holds the exact JSON of the trace (json.dumps round-trips every source line); `rounds` is a
    convenience view: one struct per user segment, {user, think, reply, event}.
Items: one row per source line; `item_json` holds the exact line, so the item files rebuild byte-identically.
Scrub: source.generator.model is rewritten to "Qwen/Qwen3-1.7B". Any other string holding a site path is reported,
and the export fails rather than shipping it.
Usage: python export_hf.py SOURCE OUT MANIFESTS
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

BASE_MODEL = "Qwen/Qwen3-1.7B"
SITE = re.compile(r"(?:^|[\s\"'=])/[\w.-]+/[\w.-]+/")  # an absolute filesystem path (local metadata)
RENDER_KEYS = ("pause_render", "pause_index")
MAX_BYTES = 40_000_000  # target shard size before compression is far above the 50 MB limit after zstd; checked below

LICENSE = {"gsm8k": "MIT", "dolly": "CC BY-SA 3.0", "squad_hotpotqa": "CC BY-SA 4.0", "musique": "CC BY 4.0",
           "ami_pauses": "CC BY 4.0"}
DATASET_SUBSET = {"openai/gsm8k": "gsm8k", "databricks/databricks-dolly-15k": "dolly", "stage_b_general": "dolly",
                  "rajpurkar/squad": "squad_hotpotqa", "hotpotqa/hotpot_qa": "squad_hotpotqa",
                  "dgslibisey/MuSiQue": "musique"}
SOURCE_NAME = {"stage_b_general": "databricks/databricks-dolly-15k (+ constraint templates)"}
QF_SRC = {"squad": "rajpurkar/squad", "hotpot": "hotpotqa/hotpot_qa", "musique": "dgslibisey/MuSiQue"}
MIXES = {"c1dvu": "sa/coldstart_c1dvu_mix.jsonl", "b2p": "sa/coldstart_b2p_mix.jsonl", "c2": "sa/c2_traces.jsonl",
         "qfirst": "sa/qfirst_traces.jsonl"}
# item files: (relative path, subset or None = per row, config suffix, split, kind, readable-text keys)
ITEMS = [
    ("cf/gsm8k_train/groups.jsonl", "gsm8k", "cf_groups", "gsm8k_train", "cf_group", ("prefix",)),
    ("cf/gsm8k_test/groups.jsonl", "gsm8k", "cf_groups", "gsm8k_test", "cf_group", ("prefix",)),
    ("cf/events_train/groups.jsonl", "gsm8k", "cf_groups", "events_train", "cf_group", ("prefix",)),
    ("cf/t7/groups.jsonl", "gsm8k", "cf_groups", "t7", "cf_group", ("prefix",)),
    ("t7/o1_items.jsonl", "gsm8k", "items", "t7_o1", "t7_item", ("question",)),
    ("t7/null_items.jsonl", "gsm8k", "items", "t7_null", "t7_item", ("question",)),
    ("r4/items.jsonl", "gsm8k", "items", "event_items", "event_item", ("sentences",)),
    ("stage_b/general_train.jsonl", "dolly", "general_items", "train", "general_item", ("prompt",)),
    ("stage_b/general_eval.jsonl", "dolly", "general_items", "eval", "general_item", ("prompt",)),
    ("stage_c/qfirst_eval.jsonl", None, "qfirst_items", "eval", "qfirst_item", ("q",)),
    ("stage_c/qfirst_rl.jsonl", None, "qfirst_items", "rl", "qfirst_item", ("q",)),
    ("eval/squad_items.jsonl", "squad_hotpotqa", "squad_eval", "items", "squad_item", ("question",)),
    ("cf/squad/groups.jsonl", "squad_hotpotqa", "squad_eval", "cf_groups", "cf_group", ("prefix",)),
]
ROUND = pa.struct([("user", pa.string()), ("think", pa.string()), ("reply", pa.string()), ("event", pa.bool_())])
TRACE_SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("license", pa.string()), ("kind", pa.string()),
                          ("task", pa.string()), ("rounds", pa.list_(ROUND)), ("answer_json", pa.string()),
                          ("trace_json", pa.string())])
ITEM_SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("license", pa.string()), ("kind", pa.string()),
                         ("key", pa.string()), ("text", pa.string()), ("item_json", pa.string())])
PMF_SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("license", pa.string()), ("kind", pa.string()),
                        ("tau", pa.float64()), ("within_sent", pa.list_(pa.float64())),
                        ("end_turn", pa.list_(pa.float64())), ("meta_json", pa.string())])


def site_strings(o, path="", out=None):
    out = [] if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            site_strings(v, f"{path}.{k}", out)
    elif isinstance(o, list):
        for v in o:
            site_strings(v, f"{path}[]", out)
    elif isinstance(o, str) and SITE.search(o):
        out.append(path)
    return out


def scrub(d: dict) -> dict:
    g = (d.get("source") or {}).get("generator")
    if isinstance(g, dict) and isinstance(g.get("model"), str) and SITE.search(g["model"]):
        g["model"] = BASE_MODEL
    bad = site_strings(d)
    if bad:
        raise SystemExit(f"site path left in {d.get('id')}: {bad}")
    return d


def rounds_of(d: dict) -> list[dict]:
    ins = [g for st in d["streams"] if st["role"] == "input" for g in st["segments"]]
    outs = [g for st in d["streams"] if st["role"] == "output" for g in st["segments"]]
    by = collections.defaultdict(lambda: {"think": [], "reply": []})
    for g in outs:
        by[int(g["id"][1:])]["think" if g.get("kind") == "think" else "reply"].append(g["text"])
    return [dict(user=u["text"], think="".join(by[int(u["id"][1:])]["think"]),
                 reply="".join(by[int(u["id"][1:])]["reply"]), event=bool(u.get("at"))) for u in ins]


def write(table_rows, schema, out_dir, split):
    os.makedirs(out_dir, exist_ok=True)
    shards, cur, size = [], [], 0
    for r in table_rows:
        b = sum(len(v) for v in r.values() if isinstance(v, str))
        if cur and size + b > MAX_BYTES:
            shards.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += b
    shards.append(cur)
    paths = []
    for i, rows in enumerate(shards):
        p = os.path.join(out_dir, f"{split}-{i:05d}-of-{len(shards):05d}.parquet")
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), p, compression="zstd", row_group_size=2000)
        if os.path.getsize(p) >= 50_000_000:
            raise SystemExit(f"{p} is over 50 MB")
        if pq.read_schema(p) != schema:
            raise SystemExit(f"{p}: schema drift")
        paths.append(p)
    return paths


def main():
    src, out, man = sys.argv[1:4]
    os.makedirs(man, exist_ok=True)
    traces, manifests, counts = {}, {}, collections.Counter()
    for mix, rel in MIXES.items():
        ent = []
        for line in open(os.path.join(src, rel)):
            assert json.dumps(json.loads(line)) == line.rstrip("\n"), f"{rel}: a line does not round-trip"
            d = scrub(json.loads(line))
            s = d["source"]
            keys = list(s)
            patch = [[keys.index(k), k, s[k]] for k in RENDER_KEYS if k in s]
            for k in RENDER_KEYS:
                s.pop(k, None)
            base = json.dumps(d)
            subset = DATASET_SUBSET[s["dataset"]]
            if d["id"] in traces:
                assert traces[d["id"]]["trace_json"] == base, f"{d['id']}: traces differ beyond the render keys"
            else:
                traces[d["id"]] = dict(id=d["id"], source=SOURCE_NAME.get(s["dataset"], s["dataset"]),
                                       license=LICENSE[subset], kind="trace", task=d.get("task") or "",
                                       rounds=rounds_of(d), answer_json=json.dumps(d.get("answer")), trace_json=base,
                                       _subset=subset)
            ent.append(dict(id=d["id"], config=f"{subset}_traces", patch=patch))
        manifests[mix] = ent
        with open(os.path.join(man, f"{mix}.ids.jsonl"), "w") as f:
            for e in ent:
                f.write(json.dumps(e) + "\n")
    report = {}
    by = collections.defaultdict(list)
    for t in traces.values():
        by[t.pop("_subset")].append(t)
    for subset, rows in sorted(by.items()):
        cfg = f"{subset}_traces"
        report[cfg] = {"train": (len(rows), write(rows, TRACE_SCHEMA, os.path.join(out, cfg), "train"))}
    files = []
    for rel, subset, suffix, split, kind, tkeys in ITEMS:
        rows = collections.defaultdict(list)
        for i, line in enumerate(open(os.path.join(src, rel))):
            d = json.loads(line)
            bad = site_strings(d)
            if bad:
                raise SystemExit(f"{rel}:{i + 1}: site path in {bad}")
            sub = subset or DATASET_SUBSET[QF_SRC[d["src"]]]
            srcname = QF_SRC[d["src"]] if subset is None else {"gsm8k": "openai/gsm8k",
                                                              "dolly": "databricks/databricks-dolly-15k (+ constraint templates)",
                                                              "squad_hotpotqa": "rajpurkar/squad"}[sub]
            text = next((d[k] for k in tkeys if k in d), "")
            text = " ".join(text) if isinstance(text, list) else str(text)
            rows[sub].append(dict(id=f"{split}/{i:06d}", source=srcname, license=LICENSE[sub], kind=kind,
                                  key=str(d.get("id", d.get("key", ""))), text=text, item_json=line.rstrip("\n")))
            assert line.endswith("\n")
        for sub, rr in rows.items():
            cfg = f"{sub}_{suffix}"
            report.setdefault(cfg, {})[split] = (len(rr), write(rr, ITEM_SCHEMA, os.path.join(out, cfg), split))
            files.append(dict(file=rel, config=cfg, split=split, rows=len(rr)))
    with open(os.path.join(man, "files.jsonl"), "w") as f:
        for e in files:
            f.write(json.dumps(e) + "\n")
    pm = []
    for name, rel in (("aligned", "stage_b/ami_pauses.json"), ("vad2", "stage_b/ami_pauses_vad2.json")):
        d = json.load(open(os.path.join(src, rel)))
        if site_strings(d):
            raise SystemExit(f"{rel}: site path in {site_strings(d)}")
        p = d.get("pmf", {})
        pm.append(dict(id=name, source="AMI Meeting Corpus (AMI Consortium)", license=LICENSE["ami_pauses"],
                       kind="pause_pmf", tau=float(d.get("tau", 0.2)), within_sent=[float(x) for x in p.get("within_sent", [])],
                       end_turn=[float(x) for x in p.get("end_turn", [])],
                       meta_json=json.dumps(dict({k: v for k, v in d.items() if k != "pmf"},
                                                 pmf_other={k: v for k, v in p.items() if k not in ("within_sent", "end_turn")}))))
    report["ami_pauses"] = {"train": (len(pm), write(pm, PMF_SCHEMA, os.path.join(out, "ami_pauses"), "train"))}
    json.dump({c: {s: [n, [os.path.relpath(p, out) for p in ps]] for s, (n, ps) in v.items()} for c, v in report.items()},
              open(os.path.join(man, "configs.json"), "w"), indent=1)
    for c, v in sorted(report.items()):
        print(c, {s: n for s, (n, _) in v.items()})


if __name__ == "__main__":
    main()
