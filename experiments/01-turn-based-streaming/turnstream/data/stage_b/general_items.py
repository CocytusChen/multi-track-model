"""Stage B3 verifiable general-instruction items (docs/method.md).

Each item is an unused Dolly task plus 1-3 constraints of IFEval's instruction types. The kwargs come from lm-eval's
own instruction classes (`build_description`, random kwargs, seeded), and so does the checker (`check_following`, the
same kwargs), with no judge. The constraint text is hand-paraphrased (PARA: >= 3 templates per type), not
lm-eval's canonical wording. Conflicting types are excluded (lm-eval's INSTRUCTION_CONFLICTS).
- Test prompts are never reused: an item is dropped if its full text (task + constraint text) shares any word 8-gram
  with one of the 541 IFEval test prompts. A type whose paraphrases cannot avoid that is dropped and listed
  (general_stats.json: dropped_types).
- End phrases (startend:end_checker) are our own list (END_PHRASES), not lm-eval's two test-set phrases; the checker
  takes the phrase as its kwarg.
- Dolly tasks: the sa_tx2 categories, length and math-word filters; not used by L2s-tx2 / tx3, nor by the B4 timing
  items (their Dolly keys ship as the manifest data/dolly/manifests/dolly_used_timing.json; the B4 builders are not
  part of this release).
- Streaming: one sentence per round, constraints after the task (natural order), so a reply before the completing
  segment misses them.
- Reward (B3): 1 if after the question-completing segment there is a non-[wait] reply that satisfies every
  constraint; a reply before the completing segment scores 0 (structural rule).
Usage: python -m turnstream.data.stage_b.general_items build     writes data/stage_b/general_{train,eval}.jsonl and general_stats.json
       python -m turnstream.data.stage_b.general_items check ITEMS.jsonl   self-check: an empty reply fails, the checkers run
"""

from __future__ import annotations

import collections
import json
import os
import random
import re

from turnstream.data.decontam import grams as _grams, ifeval_grams as _test_grams
from turnstream.paths import ROOT, lazy, manifest, raw

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
OUT = lazy("data", "stage_b")
N_TRAIN, N_EVAL = 3000, 300
SKIP = {"combination:repeat_prompt"}  # needs the prompt repeated verbatim; kept out of the streamed setting


END_PHRASES = ("Hope that helps.", "That is all for now.", "Let me know what you think.", "Thanks for reading!",
               "Happy to say more.", "Over to you.")
REL = {"less than": ("fewer than", "less than", "under"), "at least": ("at least", "no fewer than", "a minimum of")}

# Hand-paraphrased constraint text, >= 3 per type. Slots: kwargs of lm-eval's instruction (relations rendered through
# REL, the language code as its name, word lists as quoted words joined in text).
PARA = {
    "keywords:existence": [
        "Somewhere in your answer, use the words {kws}.",
        "Work the terms {kws} into what you write.",
        "Your reply has to mention {kws}.",
        "Make sure {kws} each show up in the text."],
    "keywords:frequency": [
        "Use the word \"{keyword}\" {rel} {frequency} times.",
        "The term \"{keyword}\" should occur {rel} {frequency} times in what you write.",
        "Count your uses of \"{keyword}\": it has to be {rel} {frequency}."],
    "keywords:forbidden_words": [
        "Avoid the words {fws} entirely.",
        "Never write {fws} anywhere in the reply.",
        "Keep {fws} out of your answer."],
    "keywords:letter_frequency": [
        "The letter \"{letter}\" must occur {rel} {let_frequency} times in your text.",
        "Count the letter \"{letter}\" in what you write: {rel} {let_frequency} occurrences.",
        "Write so that \"{letter}\" appears {rel} {let_frequency} times overall."],
    "language:response_language": [
        "Write the whole thing in {lang}, without switching to any other language.",
        "Reply only in {lang}.",
        "Use {lang} and nothing else for every part of the reply."],
    "length_constraints:number_sentences": [
        "Write {rel} {num_sentences} sentences.",
        "Keep the sentence count {rel} {num_sentences}.",
        "In total, use {rel} {num_sentences} sentences."],
    "length_constraints:number_paragraphs": [
        "Split the reply into {num_paragraphs} paragraphs, with a line of three asterisks (***) between neighbouring "
        "ones.",
        "Write {num_paragraphs} paragraphs and put *** on its own line between each pair.",
        "Give me {num_paragraphs} blocks of text divided by *** markers."],
    "length_constraints:number_words": [
        "Use {rel} {num_words} words.",
        "Keep the length {rel} {num_words} words.",
        "The word count of your reply should be {rel} {num_words}."],
    "length_constraints:nth_paragraph_first_word": [
        "Write exactly {num_paragraphs} paragraphs separated by single blank lines; paragraph number {nth_paragraph} "
        "opens with the word \"{first_word}\".",
        "Use {num_paragraphs} paragraphs with a blank line between them, and begin paragraph {nth_paragraph} with "
        "\"{first_word}\".",
        "Organise it as {num_paragraphs} blank-line-separated paragraphs; the first word of paragraph "
        "{nth_paragraph} is \"{first_word}\"."],
    "detectable_content:number_placeholders": [
        "Leave {rel_al} {num_placeholders} fill-in slots in square brackets, like [name].",
        "Include {rel_al} {num_placeholders} bracketed placeholders such as [date].",
        "Put {rel_al} {num_placeholders} blanks in square brackets, e.g. [city], into the text."],
    "detectable_content:postscript": [
        "Close with a postscript that begins with {postscript_marker}",
        "Add a note at the very end, starting with {postscript_marker}",
        "Finish by adding a postscript introduced by {postscript_marker}"],
    "detectable_format:number_bullet_lists": [
        "Format it as exactly {num_bullets} markdown bullets, each line starting with \"* \".",
        "Use {num_bullets} bullet points, no more and no fewer, written as \"* item\" lines.",
        "Give exactly {num_bullets} items as a markdown list with * at the start of each line."],
    "detectable_format:constrained_response": [
        "Reply with only one of these: \"My answer is maybe.\" or \"My answer is no.\" or, failing those, "
        "\"My answer is yes.\"",
        "Pick one sentence to reply with, either \"My answer is no.\" or else \"My answer is yes.\" or else "
        "\"My answer is maybe.\"",
        "Answer with exactly one of three sentences, listed here in no particular order: \"My answer is maybe.\" / "
        "\"My answer is no.\" / \"My answer is yes.\""],
    "detectable_format:number_highlighted_sections": [
        "Mark {rel_al} {num_highlights} parts as highlighted by wrapping them in single asterisks, like *this part*.",
        "Emphasise {rel_al} {num_highlights} passages with *asterisks* around them.",
        "Use markdown emphasis (*...*) on {rel_al} {num_highlights} spans of text."],
    "detectable_format:multiple_sections": [
        "Organise the reply into {num_sections} parts, each opening with a header line \"{section_spliter} 1\", "
        "\"{section_spliter} 2\", and so on.",
        "Break it into {num_sections} numbered sections; start each with the label {section_spliter} followed by "
        "its number.",
        "Use {num_sections} sections, headed {section_spliter} 1, {section_spliter} 2 and onward."],
    "detectable_format:json_format": [
        "Format the whole reply as valid JSON; a ```json code fence around it is fine.",
        "Return nothing but a JSON object (code fences allowed).",
        "Everything you write must parse as JSON."],
    "detectable_format:title": [
        "Give the reply a title enclosed in double angle brackets, for example <<a short title>>.",
        "Start with a heading written as <<Your Title Here>>.",
        "Put a title in <<double angle brackets>> somewhere in the reply."],
    "combination:two_responses": [
        "Write two distinct answers, with a line of six asterisks (******) between them and nowhere else.",
        "Offer two different versions, divided by ****** and with no other use of that marker.",
        "Give me two alternative replies separated by six stars: ******"],
    "startend:end_checker": [
        "End with the exact words \"{end_phrase}\" and write nothing after them.",
        "The last thing in your reply must be \"{end_phrase}\", with nothing following.",
        "Close the reply with \"{end_phrase}\" as the final words."],
    "startend:quotation": [
        "Put the entire reply inside one pair of double quotes.",
        "Enclose everything you write in double quotation marks, from the first character to the last.",
        "Your reply should begin and end with a \" character."],
    "change_case:capital_word_frequency": [
        "Use {rel} {capital_frequency} fully capitalised words, LIKE THIS.",
        "Write {rel} {capital_frequency} words entirely in upper case.",
        "The number of all-caps words should be {rel} {capital_frequency}."],
    "change_case:english_capital": [
        "Respond in English, using uppercase letters throughout.",
        "Write it in English and in capitals only, every letter.",
        "Answer in English with no lowercase letters at all."],
    "change_case:english_lowercase": [
        "Respond in English and keep every letter lowercase; no capitals.",
        "Write it in English using only small letters, even at the start of sentences.",
        "Answer in English without a single uppercase letter."],
    "punctuation:no_comma": [
        "Don't use a single comma anywhere.",
        "Avoid commas completely.",
        "Write it without any commas."],
}


def _words(ws):
    q = [f"\"{w}\"" for w in ws]
    return q[0] if len(q) == 1 else ", ".join(q[:-1]) + " and " + q[-1]


def render(cid: str, kw: dict, rng: random.Random, template: int | None = None):
    from lm_eval.tasks.ifeval.instructions_util import LANGUAGE_CODES
    t = rng.randrange(len(PARA[cid])) if template is None else template
    f = dict(kw or {})
    rel = f.get("relation") or f.get("let_relation") or f.get("capital_relation")
    if rel:
        f["rel"] = rng.choice(REL[rel])
    f["rel_al"] = rng.choice(REL["at least"])
    if "keywords" in f:
        f["kws"] = _words(f["keywords"])
    if "forbidden_words" in f:
        f["fws"] = _words(f["forbidden_words"])
    if "language" in f:
        f["lang"] = LANGUAGE_CODES[f["language"]]
    return t, PARA[cid][t].format(**f)


def build_constraints(rng: random.Random, k: int, ids: list):
    from lm_eval.tasks.ifeval import instructions_registry as reg
    chosen = []
    for _ in range(50):
        if len(chosen) == k:
            break
        c = rng.choice(ids)
        if c in chosen or any(c in reg.INSTRUCTION_CONFLICTS.get(x, set()) or x in reg.INSTRUCTION_CONFLICTS.get(c, set())
                              for x in chosen):
            continue
        chosen.append(c)
    out = []
    state = random.getstate()
    random.seed(rng.randrange(1 << 30))  # lm-eval draws its kwargs with the global random module
    try:
        for c in chosen:
            inst = reg.INSTRUCTION_DICT[c](c)
            if c == "startend:end_checker":
                inst.build_description(end_phrase=rng.choice(END_PHRASES))
            else:
                inst.build_description()
            args = inst.get_instruction_args() or {}
            if c == "length_constraints:nth_paragraph_first_word" and args["nth_paragraph"] > args["num_paragraphs"]:
                # lm-eval draws nth_paragraph from randint(1, num_paragraphs + 1): the last value cannot be satisfied
                args["nth_paragraph"] = rng.randint(1, args["num_paragraphs"])
                inst.build_description(**args)
                args = inst.get_instruction_args()
            t, text = render(c, args, rng)
            out.append(dict(id=c, kwargs=args, template=t, text=text))
    finally:
        random.setstate(state)
    return out


def check(item: dict, reply: str) -> dict:
    from lm_eval.tasks.ifeval import instructions_registry as reg
    ok = []
    for c in item["constraints"]:
        inst = reg.INSTRUCTION_DICT[c["id"]](c["id"])
        kw = {k: v for k, v in (c["kwargs"] or {}).items() if v is not None}
        inst.build_description(**kw)
        ok.append(bool(reply.strip()) and bool(inst.check_following(reply)))
    return dict(all=all(ok), each=ok)


def dolly_pool():
    from turnstream.data.stage_a.general_one_round import CATS, MATH
    from turnstream.episodes import sentences
    D = f"{S}/data/sa"
    excl = {json.loads(l)["key"] for l in open(f"{D}/tx2_gen.jsonl")} | {json.loads(l)["key"] for l in open(f"{D}/tx3_genm.jsonl")}
    excl |= set(json.load(open(manifest("dolly", "dolly_used_timing.json")))["keys"])  # Dolly tasks of the B4 items
    out = []
    for i, l in enumerate(open(raw("dolly", "databricks-dolly-15k.jsonl"))):
        d, key = json.loads(l), f"dolly/{i}"
        if d["category"] not in CATS or key in excl:
            continue
        pr = d["instruction"].strip() + ("\n\n" + d["context"].strip() if d["context"].strip() else "")
        if len(pr) <= 1500 and not MATH.search(pr):
            out.append(dict(key=key, category=d["category"], task=pr, sents=sentences(pr) or [pr]))
    return out


def template_overlap(test, n=300, seed=0):
    """Per type and template: share of renderings (random kwargs) whose text alone shares an 8-gram with the test set."""
    from lm_eval.tasks.ifeval import instructions_registry as reg
    rng, res = random.Random(seed), {}
    for c in PARA:
        for t in range(len(PARA[c])):
            hit = 0
            for _ in range(n):
                random.seed(rng.randrange(1 << 30))
                inst = reg.INSTRUCTION_DICT[c](c)
                inst.build_description(**({"end_phrase": rng.choice(END_PHRASES)} if c == "startend:end_checker" else {}))
                hit += bool(_grams(render(c, inst.get_instruction_args() or {}, rng, t)[1]) & test)
            res[f"{c}#{t}"] = hit / n
    return res


def cmd_build():
    from turnstream.episodes import sentences
    test = _test_grams()
    ov = template_overlap(test)
    # a type is dropped when none of its templates renders free of test 8-grams; templates that always overlap are
    # not dropped individually (the per-item filter below removes their items)
    dropped = sorted(c for c in PARA if all(ov[f"{c}#{t}"] >= 1.0 for t in range(len(PARA[c]))))
    ids = [c for c in PARA if c not in dropped and c not in SKIP]
    pool = dolly_pool()
    rng = random.Random(0)
    rng.shuffle(pool)
    st = collections.Counter()
    items = []
    for src in pool:
        if len(items) >= N_TRAIN + N_EVAL:
            break
        k = rng.choice([1, 1, 2, 2, 3])
        cons = build_constraints(rng, k, ids)
        if len(cons) < k:
            st["dropped_conflicts"] += 1
            continue
        prompt = src["task"] + "\n\n" + " ".join(c["text"] for c in cons)
        if _grams(prompt) & test:  # the full item text must share no word 8-gram with a test prompt
            st["dropped_8gram_" + ("task" if _grams(src["task"]) & test else "constraints")] += 1
            for c in cons:
                st[f"dropped_8gram_with/{c['id']}#{c['template']}"] += 1
            continue
        sents = list(src["sents"]) + [s for c in cons for s in (sentences(c["text"]) or [c["text"]])]
        items.append(dict(key=src["key"], category=src["category"], prompt=prompt, rounds=sents, constraints=cons,
                          complete=len(sents) - 1, task="general"))
    os.makedirs(OUT, exist_ok=True)
    for name, part in (("eval", items[:N_EVAL]), ("train", items[N_EVAL:])):
        with open(f"{OUT}/general_{name}.jsonl", "w") as f:
            for j, it in enumerate(part):
                it["id"] = f"general/{name}/{j}"
                f.write(json.dumps(it) + "\n")
                st[f"{name}"] += 1
                for c in it["constraints"]:
                    st[f"{name}_id/{c['id']}"] += 1
                    st[f"{name}_tpl/{c['id']}#{c['template']}"] += 1
                st[f"{name}_k{len(it['constraints'])}"] += 1
    out = dict(sorted(st.items()))
    out.update(dropped_types=dropped, skipped_types=sorted(SKIP), template_overlap=ov)
    json.dump(out, open(f"{OUT}/general_stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "template_overlap"}))
    print("templates with any overlap:", {k: v for k, v in ov.items() if v})


def cmd_check(path):
    its = [json.loads(l) for l in open(path)]
    bad = sum(check(it, "")["all"] for it in its)
    print(f"{len(its)} items; empty reply passes in {bad} (must be 0)")
    it = its[0]
    print(json.dumps({k: it[k] for k in ("id", "key", "prompt", "complete")})[:800])
    print("constraints:", [(c["id"], c["kwargs"]) for c in it["constraints"]])


def main():
    import sys
    if sys.argv[1] == "check":
        return cmd_check(sys.argv[2])
    if sys.argv[1] == "overlap":
        ov = template_overlap(_test_grams())
        return print(json.dumps({k: v for k, v in ov.items() if v}, indent=1))
    cmd_build()


if __name__ == "__main__":
    main()
