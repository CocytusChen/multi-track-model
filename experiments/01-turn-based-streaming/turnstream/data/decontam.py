"""Word 8-gram decontamination against the evaluation prompts.

grams(text)       the set of lower-cased word n-grams (default n 8) of a text
ifeval_grams()    the 8-grams of the 541 IFEval prompts (google/IFEval, via lm-eval)
test_grams()      ifeval_grams() plus the SQuAD eval texts (data/cf/squad/groups.jsonl segments and
                  data/eval/squad_items.jsonl user texts); used by the question-first builder
"""

from __future__ import annotations

import json
import re


def grams(text: str, n: int = 8) -> set:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def ifeval_grams() -> set:
    from turnstream.eval.stream_ifeval import load_docs
    return set().union(*[grams(d["prompt"]) for d in load_docs()])


def test_grams() -> set:
    from turnstream.paths import data
    g = ifeval_grams()
    for l in open(data("cf/squad/groups.jsonl")):
        g |= grams(" ".join(json.loads(l)["segments"]))
    for l in open(data("eval/squad_items.jsonl")):
        e = json.loads(l)
        g |= grams(e.get("user_text") or " ".join(e.get("sentences", [])))
    return g
