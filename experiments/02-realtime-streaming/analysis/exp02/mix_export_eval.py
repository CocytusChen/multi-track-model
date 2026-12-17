"""Question and source-ID index for the P2v2 export audit.

Usage: see mix_export.py check.
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import json
from pathlib import Path
import re
from string import Formatter
from unittest.mock import patch


PARA_WHITELIST = Path(__file__).with_name("data") / "contam_whitelist_para.txt"
RESIDUAL_FIELDS = ("id", "kind", "eval_set", "eval_id", "residual_13grams", "train_q", "eval_q")


def para_patterns():
    from smodel.sb_general import PARA

    for key, templates in PARA.items():
        for i, template in enumerate(templates):
            pattern = "".join(re.escape(text) + (".{1,300}?" if field is not None else "")
                              for text, field, _, _ in Formatter().parse(template))
            yield key, i, pattern


def load_para_whitelist(path=PARA_WHITELIST):
    patterns = list(para_patterns())
    generated = "".join(f"{key}\t{i}\t{pat}\n" for key, i, pat in patterns).encode()
    if path.read_bytes() != generated:
        raise ValueError(f"PARA whitelist differs from the generated patterns: {path}")
    return tuple(re.compile(pat) for _, _, pat in patterns)


def residual_grams(text, whitelist):
    for pattern in whitelist:
        text = pattern.sub(" ", text)
    return grams(normalize(text))


def hit_key(row):
    return row["id"], row["eval_set"], row["eval_id"]


def load_accepted(path):
    accepted = {}
    fields = (set(RESIDUAL_FIELDS) - {"residual_13grams"}) | {"reason"}
    for row in read_rows(path):
        if (not isinstance(row, dict) or row.keys() != fields
                or any(not isinstance(v, str) or not v for v in row.values())
                or row["kind"] not in ("streaming", "branch", "chat")
                or row["reason"].split() != [row["reason"]]):
            raise ValueError(f"Invalid accepted residual in {path}: {row}")
        key = hit_key(row)
        if key in accepted:
            raise ValueError(f"Duplicate accepted residual in {path}: {key}")
        accepted[key] = row
    return accepted


def residual_rows(hits, review=False):
    for hit in hits:
        if hit.get("residual_13grams"):
            row = {k: hit[k] for k in RESIDUAL_FIELDS}
            if review:
                del row["residual_13grams"]
                row["reason"] = ""
            yield row


def read_rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def question(item):
    text = item.get("text") or item.get("question") or item.get("prompt")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Missing question text for {item.get('id')}")
    snippets = [item.get(k) for k in ("event_text", "event", "correction", "remark", "wait_cue")]
    snippets += [e.get("text") for e in item.get("events", []) if isinstance(e, dict)]
    pos, event = item.get("event_char"), item.get("event_text")
    if type(pos) is int and event and text[pos:pos + len(event)] == event:
        text = text[:pos] + " " + text[pos + len(event):]
        snippets = [s for s in snippets if s != event]
    elif item.get("event_pos") not in (None, "inside"):
        # The separately scheduled event is already outside the question.
        snippets = [s for s in snippets if s != event]
    for snippet in dict.fromkeys(s for s in snippets if isinstance(s, str) and s.strip()):
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, snippet.split())) + r"(?!\w)"
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text


def source_ids(item, training=False):
    ids = {str(item[k]) for k in ("src", "src_item", "alloc_src", "heldout_key", "dataset_id", "source_id", "key")
           if isinstance(item.get(k), (str, int)) and not isinstance(item.get(k), bool) and item[k] != ""}
    for sid in sorted(ids):
        m = re.search(r"(?:^|/)(gsm8k_(?:train|test)/\d+)(?:/|$)", sid)
        if m:
            ids.add(m[1])
        m = re.match(r"(?:t7|null_test|null_heldout)/(\d+)(?:/|$)", sid)
        if m:
            ids.add(f"gsm8k_test/{m[1]}")
    idx = item.get("gsm8k_idx")
    if idx is not None:
        split = item.get("split") or ("train" if training else "test")
        if not any(s.startswith("gsm8k_train/") or s.startswith("gsm8k_test/") for s in ids):
            ids.add(f"gsm8k_{split}/{idx}")
    dataset = item.get("dataset") or item.get("base_pool")
    if dataset and item.get("dataset_id") is not None:
        ids.discard(str(item["dataset_id"]))
        ids.add(f"{dataset}/{item['dataset_id']}")
    return ids


def normalize(text):
    return " ".join(re.sub(r"[^\w\s]|_", "", text.lower()).split())


def grams(text):
    words = text.split()
    return {" ".join(words[i:i + 13]) for i in range(len(words) - 12)}


def chat_question(ex, tok):
    prompt = tok.decode(ex["input_ids"][:ex["prompt_len"]], clean_up_tokenization_spaces=False)
    message = re.match(r"<\|im_start\|>user\n(.*)<\|im_end\|>\s*<\|im_start\|>assistant\n",
                       prompt, flags=re.DOTALL)
    if not message or not message[1].strip():
        raise ValueError(f"Expected one user message in chat prompt {ex.get('id')}")
    return message[1]


def general_source_aliases(storage):
    general = {
        r["id"]: r["key"] for split in ("train", "eval")
        for r in read_rows(storage / f"data/stage_b/general_{split}.jsonl")
    }
    general_aliases = collections.defaultdict(set)
    for spec_id, dataset_id in general.items():
        general_aliases[dataset_id].update((spec_id, dataset_id))
    return {alias: keys for keys in general_aliases.values() for alias in keys}


def eval_source_ids(spec, aliases):
    ids = source_ids(spec)
    return ids.union(*(aliases.get(sid, ()) for sid in ids))


def eval_items(storage, *, math_arrow=None):
    """Yield (set, item ID, question, source IDs) for the named frozen evaluation suites."""
    from datasets import Dataset
    from analysis.exp02 import p3_retention
    from smodel.eval.stream_ifeval import load_docs

    root = storage / "runs/rt_p3"
    final = root / "final_tests"
    wait = sorted(final.glob("specs_wait*.jsonl"))
    if not wait:
        raise FileNotFoundError(f"No held-out wait specs in {final}")
    general_aliases = general_source_aliases(storage)
    paths = [
        ("p3_eval_specs", root / "eval_specs/specs.jsonl"),
        ("null_remarks_checked", root / "null_remarks_checked/specs_null_heldout.jsonl"),
        ("null_remarks_original", root / "null_remarks/specs_null_heldout.jsonl"),
        *((f"ret_{name}", final / f"specs_ret_{name}.jsonl") for name in ("gsm8k", "ifeval", "math500", "t7")),
        *((path.stem, path) for path in wait),
    ]
    for name, path in paths:
        for r in read_rows(path):
            ids = eval_source_ids(r, general_aliases)
            tag = f"p3_eval_specs/{r['task']}" if name == "p3_eval_specs" else name
            yield tag, r["id"], question(r), ids
    for r in read_rows(storage / "data/t7/null_items.jsonl"):
        yield "null_items", str(r["id"]), question(r), {f"gsm8k_test/{r['id']}"}
    for r in read_rows(storage / "data/stage_b/general_eval.jsonl"):
        yield "dolly_general_eval_items", r["id"], question(r), general_aliases[r["key"]]

    cf = storage / "data/cf"
    groups = {
        set_: {g["id"]: g for g in read_rows(cf / directory / "groups.jsonl")}
        for set_, directory in (("gsm8k", "gsm8k_test"), ("t7", "t7"))
    }
    ifeval = load_docs()
    # The retention item loader uses datasets.load_dataset for MATH-500. Read the
    # existing Arrow artifact via datasets to avoid rewriting any shared cache locks.
    math = ([math_arrow] if math_arrow is not None else
            list((rtpaths.datasets_cache(storage)).glob("HuggingFaceH4___math-500/*/*/*/math-500-test.arrow")))
    if len(math) != 1:
        raise ValueError(f"Expected one cached MATH-500 Arrow shard under {storage}, found {math}")

    def local_dataset(repo):
        if repo != "HuggingFaceH4/MATH-500":
            raise ValueError(f"Unexpected dataset in the retention loader: {repo}")
        return {"test": Dataset.from_file(str(math[0]))}

    with patch("datasets.load_dataset", local_dataset):
        retained = p3_retention.items()
    for r in retained:
        set_, sid = r["set"], r["id"]
        if set_ in groups:
            gid = sid.rsplit("/b", 1)[0]
            g = groups[set_][gid]
            actual = next(b for b in g["branches"] if b["src"] == "real")
            text = question(dict(r, event=actual.get("event")))
            ids = {gid, f"gsm8k_test/{g['gsm8k_idx']}"}
        else:
            text = question(r)
            ids = {f"{set_}/{sid}"}
            if set_ == "ifeval":
                ids.add(f"ifeval_key/{ifeval[int(sid)]['key']}")
        yield f"chat_retention/{set_}", sid, text, ids


class EvalIndex:
    def __init__(self, items, whitelist=()):
        self.items = []
        self.whitelist = whitelist
        self.counts = collections.Counter()
        self.ids = collections.defaultdict(set)
        self.exact = collections.defaultdict(set)
        self.ngrams = collections.defaultdict(set)
        for name, sid, text, source in items:
            item = len(self.items)
            norm = normalize(text)
            if not norm:
                raise ValueError(f"Empty normalized question for {name}/{sid}")
            self.items.append((name, sid, text))
            self.counts[name] += 1
            for key in source:
                self.ids[key].add(item)
            self.exact[norm].add(item)
            for g in residual_grams(text, whitelist):
                self.ngrams[g].add(item)

    def hits(self, ex_id, kind, text, source):
        norm = normalize(text)
        hits = collections.defaultdict(dict)
        for key in sorted(source):
            for item in self.ids.get(key, ()):
                hits[item].setdefault("source_ids", []).append(key)
        for item in self.exact.get(norm, ()):
            hits[item]["exact"] = norm
        for g in sorted(residual_grams(text, self.whitelist)):
            for item in self.ngrams.get(g, ()):
                hits[item].setdefault("residual_13grams", []).append(g)
        for item, match in sorted(hits.items()):
            name, sid, eval_q = self.items[item]
            yield dict(id=ex_id, kind=kind, eval_set=name, eval_id=sid, train_q=text, eval_q=eval_q, **match)
