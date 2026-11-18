"""B3 general items self-test: a reply that follows each paraphrase literally must pass lm-eval's checker, an empty
reply must fail. Run: $VLLM_PYTHON -m pytest tests/test_general_items.py (needs lm_eval)"""
import random

import pytest

pytest.importorskip("lm_eval")
from lm_eval.tasks.ifeval import instructions_registry as reg  # noqa: E402

from turnstream.data.stage_b.general_items import END_PHRASES, PARA, check  # noqa: E402

base = "the river runs past the old mill and the town sleeps"
def sat(c, kw):
    kw = kw or {}
    rel = kw.get("relation") or kw.get("let_relation") or kw.get("capital_relation")
    if c == "keywords:existence": return base + " " + " ".join(kw["keywords"]) + "."
    if c == "keywords:frequency":
        n = kw["frequency"] - 1 if rel == "less than" else kw["frequency"]
        return base + " " + " ".join([kw["keyword"]] * n) + "."
    if c == "keywords:forbidden_words": return "zzz."
    if c == "keywords:letter_frequency":
        n = kw["let_frequency"] - 1 if rel == "less than" else kw["let_frequency"]
        return "".join([kw["letter"]] * n) + " " + "".join(x for x in base if x != kw["letter"])
    if c == "language:response_language":
        return {"es": "El río pasa junto al viejo molino y el pueblo duerme tranquilo esta noche."}.get(kw["language"])
    if c == "length_constraints:number_sentences":
        n = kw["num_sentences"] - 1 if rel == "less than" else kw["num_sentences"]
        return " ".join(["The mill is old."] * max(n, 1))
    if c == "length_constraints:number_paragraphs": return "\n***\n".join(["Para text here."] * kw["num_paragraphs"])
    if c == "length_constraints:number_words":
        n = kw["num_words"] - 1 if rel == "less than" else kw["num_words"]
        return " ".join(["word"] * max(n, 1))
    if c == "length_constraints:nth_paragraph_first_word":
        ps = ["Some text here."] * kw["num_paragraphs"]; ps[kw["nth_paragraph"] - 1] = kw["first_word"] + " starts this."
        return "\n\n".join(ps)
    if c == "detectable_content:number_placeholders": return base + " " + " ".join(["[x]"] * kw["num_placeholders"])
    if c == "detectable_content:postscript": return base + "\n\n" + kw["postscript_marker"] + " note"
    if c == "detectable_format:number_bullet_lists": return "\n".join(["* item"] * kw["num_bullets"])
    if c == "detectable_format:constrained_response": return "My answer is no."
    if c == "detectable_format:number_highlighted_sections": return " ".join(["*this part*"] * kw["num_highlights"])
    if c == "detectable_format:multiple_sections":
        return "\n".join(f"{kw['section_spliter']} {i+1}\ntext" for i in range(kw["num_sections"]))
    if c == "detectable_format:json_format": return '```json\n{"a": 1}\n```'
    if c == "detectable_format:title": return "<<A short title>>\n" + base
    if c == "combination:two_responses": return "first one\n******\nsecond one"
    if c == "startend:end_checker": return base + " " + kw["end_phrase"]
    if c == "startend:quotation": return '"' + base + '"'
    if c == "change_case:capital_word_frequency":
        n = kw["capital_frequency"] - 1 if rel == "less than" else kw["capital_frequency"]
        return base + " " + " ".join(["MILL"] * n)
    if c == "change_case:english_capital": return "THE RIVER RUNS PAST THE OLD MILL AND THE TOWN SLEEPS QUIETLY TONIGHT."
    if c == "change_case:english_lowercase": return "the river runs past the old mill and the town sleeps quietly tonight."
    if c == "punctuation:no_comma": return base + "."


def test_paraphrased_constraints_pass_and_empty_reply_fails():
    rng = random.Random(3)
    bad = {}
    n = 0
    for c in PARA:
        for _ in range(40):
            random.seed(rng.randrange(1 << 30)); inst = reg.INSTRUCTION_DICT[c](c)
            if c == "language:response_language": inst.build_description(language="es")
            elif c == "startend:end_checker": inst.build_description(end_phrase=rng.choice(END_PHRASES))
            else: inst.build_description()
            kw = inst.get_instruction_args() or {}
            if c.endswith("nth_paragraph_first_word") and kw["nth_paragraph"] > kw["num_paragraphs"]: continue
            r = sat(c, kw); it = {"constraints": [dict(id=c, kwargs=kw)]}
            n += 1
            if not check(it, r)["all"]: bad.setdefault(c, []).append((kw, r[:80]))
            assert not check(it, "")["all"]
    print(n, "cases; failing types:", {k: v[:2] for k, v in bad.items()})
    assert n > 0 and not bad, {k: v[:2] for k, v in bad.items()}
