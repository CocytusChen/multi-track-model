"""P2v2 formats constraints (after RM stage 1): constraint sets for the formats cell that can be
satisfied, with no degenerate counts.
  conflicts      lm-eval's INSTRUCTION_CONFLICTS (used by smodel.sb_general.build_constraints) plus the pairs it
                 misses, found by the constructive check below: a non-Latin-script response language with any rule on
                 capital words or Latin letters; lowercase / all-caps with a multiple-sections splitter (the checker's
                 splitter is case-sensitive)
  no count of 1  sections, paragraphs (number_paragraphs, nth_paragraph_first_word), bullets, highlights and
                 placeholders are redrawn while their count is 1 ("1 blocks of text", "Use 1 sections")
  satisfiable    construct: a minimal reply built to meet every constraint (paragraph / section / bullet structure,
                 keywords, letters, capital words, placeholders, highlights, title, postscript, end phrase, quotes,
                 case, word and sentence counts), then checked with the IFEval checkers (smodel.sb_general.check);
                 a set is kept only if its constructed reply passes. Response-language constraints are rule-checked
                 only (no verified text in the target language is constructed), marked lang_rule_only
  build        build_constraints with all of the above (up to 200 draws)
  pairs        the constructive check over every type pair (n draws each): the satisfiable share per pair
Usage (vLLM venv, lm_eval): PYTHONPATH=. python -m rtstream.p2v2_formats pairs [N]
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import itertools
import json
import random
import re
import sys

NON_LATIN = {"ar", "bn", "bg", "fa", "gu", "he", "hi", "ja", "kn", "ko", "ml", "mr", "ne", "pa", "ru", "ta", "te",
             "th", "uk", "ur", "zh"}
COUNT_KEYS = {"detectable_format:multiple_sections": "num_sections", "length_constraints:number_paragraphs": "num_paragraphs",
              "length_constraints:nth_paragraph_first_word": "num_paragraphs",
              "detectable_format:number_bullet_lists": "num_bullets",
              "detectable_format:number_highlighted_sections": "num_highlights",
              "detectable_content:number_placeholders": "num_placeholders"}
EXTRA = {("change_case:english_lowercase", "detectable_format:multiple_sections"),
         ("change_case:english_capital", "detectable_format:multiple_sections")}
VOCAB = ("this is a short plain line about the topic so we keep it simple and clear with one more point now "
         "here our view on it might be good for you to read today").split()


def extra_conflict(cons: list) -> str | None:
    ids = {c["id"] for c in cons}
    for a, b in EXTRA:
        if a in ids and b in ids:
            return f"{a}+{b}"
    lang = next((c["kwargs"].get("language") for c in cons if c["id"] == "language:response_language"), None)
    if lang in NON_LATIN and ids & {"change_case:capital_word_frequency", "keywords:letter_frequency"}:
        return f"language:{lang}+latin_case_or_letter"
    return None


def count_one(cons: list) -> bool:
    return any(k in COUNT_KEYS and (c["kwargs"] or {}).get(COUNT_KEYS[k]) == 1 for c in cons for k in [c["id"]])


def _words_without(letter: str | None, n: int, avoid: set) -> list:
    pool = [w for w in VOCAB if (letter is None or letter not in w) and w not in avoid] or ["ok"]
    return [pool[i % len(pool)] for i in range(n)]


def construct(cons: list):
    """A minimal reply meant to satisfy every constraint, or None (a response-language constraint: rule-only)."""
    kw = {c["id"]: dict(c["kwargs"] or {}) for c in cons}
    if "language:response_language" in kw:
        return None
    if "detectable_format:constrained_response" in kw:
        return "My answer is yes."
    let = kw.get("keywords:letter_frequency", {})
    letter = (let.get("letter") or "").lower() or None
    let_less = let.get("let_relation") == "less than"
    avoid = {w.lower() for w in kw.get("keywords:forbidden_words", {}).get("forbidden_words") or []}
    free_letter = letter if let_less else None

    def sentence(i: int, n: int = 4) -> str:
        ws = _words_without(free_letter, n + i % 3, avoid)
        return " ".join(ws).capitalize() + "."

    extra = []                                         # words that must appear somewhere
    for k in kw.get("keywords:existence", {}).get("keywords") or []:
        extra.append(k)
    fr = kw.get("keywords:frequency", {})
    if fr and fr.get("relation") == "at least":
        extra += [fr["keyword"]] * int(fr["frequency"])
    if let and not let_less:
        extra.append(letter * int(let["let_frequency"]))
    cw = kw.get("change_case:capital_word_frequency", {})
    if cw and cw.get("capital_relation") == "at least":
        extra += ["NOTE"] * int(cw["capital_frequency"])
    if "keywords:existence" in kw or extra:
        pass
    if "detectable_format:json_format" in kw:
        body = " ".join(extra + [sentence(0)])
        return json.dumps({"answer": body})
    n_par = kw.get("length_constraints:number_paragraphs", {}).get("num_paragraphs")
    nth = kw.get("length_constraints:nth_paragraph_first_word", {})
    n_sec = kw.get("detectable_format:multiple_sections", {}).get("num_sections")
    split = kw.get("detectable_format:multiple_sections", {}).get("section_spliter", "Section")
    blocks = int(n_par or nth.get("num_paragraphs") or (n_sec or 1))
    secs = int(n_sec or 0)
    paras = [sentence(i) for i in range(blocks)]
    if nth:
        j = int(nth["nth_paragraph"]) - 1
        paras[j] = nth["first_word"].capitalize() + " " + paras[j][0].lower() + paras[j][1:]
    if extra:
        paras[0] = paras[0] + " " + " ".join(extra) + "."
    nb = kw.get("detectable_format:number_bullet_lists", {}).get("num_bullets")
    if nb:
        paras[0] = paras[0] + "\n" + "\n".join(f"* {sentence(i, 2)}" for i in range(int(nb)))
    nh = kw.get("detectable_format:number_highlighted_sections", {}).get("num_highlights")
    if nh:                                           # highlights inside the first line, before any bullet line
        hl = " ".join(f"*{w}*" for w in _words_without(free_letter, int(nh), avoid))
        first, _, rest = paras[0].partition("\n")
        paras[0] = first + " " + hl + ("\n" + rest if rest else "")
    npl = kw.get("detectable_content:number_placeholders", {}).get("num_placeholders")
    if npl:
        paras[-1] = paras[-1] + " " + " ".join(f"[{w}]" for w in _words_without(free_letter, int(npl), avoid))
    if secs:                                         # section i heads paragraph i; extra sections go in the last one
        for i in range(secs):
            if i < len(paras):
                paras[i] = f"{split} {i + 1}\n{paras[i]}"
            else:
                paras[-1] += f"\n{split} {i + 1}\n" + sentence(i)
    sep = "\n\n***\n\n" if n_par else "\n\n"
    # padding for "at least" word / sentence counts: more sentences in the last block
    from lm_eval.tasks.ifeval import instructions_util as iu
    wmin = kw.get("length_constraints:number_words", {})
    smin = kw.get("length_constraints:number_sentences", {})

    def text_of(ps):
        t = sep.join(ps)
        if "detectable_format:title" in kw:
            t = "<<" + " ".join(_words_without(free_letter, 2, avoid)).title() + ">>\n" + t
        ps_ = kw.get("detectable_content:postscript", {}).get("postscript_marker")
        if ps_:                                      # in the last paragraph (no extra paragraph); lower case when
            low = "change_case:english_lowercase" in kw or cw.get("capital_relation") == "less than"   # capitals are limited
            t += "\n" + (ps_.lower() if low else ps_) + " " + sentence(7, 3)
        end = kw.get("startend:end_checker", {}).get("end_phrase")
        if end:
            t += " " + end
        if "combination:two_responses" in kw:
            t = t + "\n******\n" + t.replace(".", "!", 1)
        if "change_case:english_capital" in kw:
            t = t.upper()
        if "change_case:english_lowercase" in kw:
            t = t.lower()
        if "startend:quotation" in kw:
            t = f"\"{t}\""
        return t
    t = text_of(paras)
    for i in range(400):
        need_w = wmin.get("relation") == "at least" and iu.count_words(t) < int(wmin["num_words"])
        need_s = smin.get("relation") == "at least" and iu.count_sentences(t) < int(smin["num_sentences"])
        if not (need_w or need_s):
            break
        paras[-1] = paras[-1] + " " + sentence(i, 8)
        t = text_of(paras)
    return t


def satisfiable(cons: list) -> bool | None:
    from smodel.sb_general import check
    if extra_conflict(cons):
        return False
    r = construct(cons)
    if r is None:
        return None
    return bool(check(dict(constraints=cons), r)["all"])


def build(rng: random.Random, k: int, ids: list, tries: int = 200):
    """1-3 IFEval-style constraints with every P2v2 rule: lm-eval conflicts, the extra conflicts, no count of 1, and a
    passing constructed reply (rule-only for a response language). Returns (constraints, info) or (None, info)."""
    from smodel import sb_general as sg
    info = dict(rejected_conflict=0, rejected_count_one=0, rejected_unsat=0, lang_rule_only=False)
    for _ in range(tries):
        cons = sg.build_constraints(rng, k, ids)
        if len(cons) < k:
            continue
        if extra_conflict(cons):
            info["rejected_conflict"] += 1
            continue
        if count_one(cons):
            info["rejected_count_one"] += 1
            continue
        s = satisfiable(cons)
        if s is False:
            info["rejected_unsat"] += 1
            continue
        info["lang_rule_only"] = s is None
        return cons, info
    return None, info


def pairs(n="5"):
    """The constructive check over every pair of constraint types (lm-eval-conflicting pairs skipped)."""
    import os
    from lm_eval.tasks.ifeval import instructions_registry as reg
    from smodel import sb_general as sg
    S = rtpaths.root()
    ids = sorted({c["id"] for l in open(f"{S}/data/stage_b/general_train.jsonl") for c in json.loads(l)["constraints"]})
    rng = random.Random(20261125)
    res, bad = {}, []
    for a, b in itertools.combinations(ids, 2):
        if b in reg.INSTRUCTION_CONFLICTS.get(a, set()) or a in reg.INSTRUCTION_CONFLICTS.get(b, set()):
            continue
        ok = tot = rule = 0
        for _ in range(int(n)):
            for _try in range(50):
                cons = sg.build_constraints(rng, 2, [a, b])
                if len(cons) == 2 and not count_one(cons):
                    break
            s = satisfiable(cons)
            if s is None:
                rule += 1
                continue
            tot += 1
            ok += bool(s)
            if not s and len(bad) < 40:
                bad.append(dict(pair=[a, b], kwargs=[c["kwargs"] for c in cons], why=extra_conflict(cons) or "construct_fails",
                                reply=(construct(cons) or "")[:160]))
        res[f"{a}|{b}"] = dict(ok=ok, checked=tot, rule_only=rule)
    full = sum(1 for v in res.values() if v["checked"] and v["ok"] == v["checked"])
    part = {k: v for k, v in res.items() if v["checked"] and v["ok"] < v["checked"]}
    print(json.dumps(dict(pairs=len(res), all_draws_satisfiable=full, with_unsat_draws=len(part),
                          rule_only_pairs=sum(1 for v in res.values() if not v["checked"])), indent=1))
    for k, v in sorted(part.items()):
        print("  unsat draws:", k, v)
    json.dump(dict(pairs=res, examples=bad), open(f"{S}/data/p2v2/formats_pairs.json", "w"), indent=1)


if __name__ == "__main__":
    {"pairs": pairs}[sys.argv[1]](*sys.argv[2:])
