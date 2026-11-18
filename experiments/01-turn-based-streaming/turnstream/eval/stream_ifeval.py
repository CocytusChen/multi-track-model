"""Streaming IFEval on layout E (input form and task type as separate factors; eval only).

Each IFEval prompt (google/IFEval, 541) arrives one sentence per round (turnstream.episodes.sentences, the MATH500
splitter), "[end of input]" on the last round; one-sentence prompts stay one round and are reported separately.
Greedy episodes (run_episodes), round cap 1024, final cap 4096. The final round's reply is scored with lm-eval's
IFEval checkers (lm_eval.tasks.ifeval.utils.process_results, the port of Google's instruction checkers).
The one-round IFEval in the retention suite (`ifeval_end_think`) stays the retention measure.

run    (vLLM venv)  OUT/records.jsonl
score  (vLLM venv: lm_eval is installed there)  OUT/summary.json:
       prompt-level / instruction-level strict accuracy (all, multi-sentence, one-sentence), empty final replies,
       reply text before the last round, truncation, n_post; and, for the multi-sentence prompts, where the
       constraints sit (cue words per instruction type, a heuristic): a constraint cue in the last sentence, all cues
       only in the last sentence, instructions without a cue; accuracy split by "a cue in the last sentence".
Usage: python -m turnstream.eval.stream_ifeval run --model M --out DIR --sys SYS [--max_final 4096] [--limit N]
       python -m turnstream.eval.stream_ifeval score --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics

from turnstream.render.event import END_MARK
from turnstream.prompts import SYS_NAMES
from turnstream.paths import hf_kw, vllm_kw

IFEVAL_REPO, IFEVAL_REV, IFEVAL_FILE = "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl"
LANGS = ("arabic|bengali|bulgarian|chinese|finnish|french|german|gujarati|hindi|italian|japanese|kannada|korean|"
         "marathi|nepali|persian|portuguese|punjabi|russian|spanish|swahili|tamil|telugu|thai|urdu|vietnamese")
CUES = {
    "punctuation:no_comma": r"comma",
    "length_constraints:number_words": r"\bwords\b",
    "length_constraints:number_sentences": r"sentences?\b",
    "keywords:forbidden_words": r"\b(not|n't|without|avoid|never|exclude)\b",
    "detectable_format:number_highlighted_sections": r"highlight|markdown|\*",
    "keywords:frequency": None,  # the keyword itself (kwargs)
    "combination:repeat_prompt": r"repeat",
    "startend:quotation": r"quot|wrap",
    "change_case:english_lowercase": r"lower|capital|uppercase",
    "keywords:existence": None,
    "detectable_format:title": r"title",
    "keywords:letter_frequency": r"letter",
    "detectable_format:number_bullet_lists": r"bullet",
    "language:response_language": rf"language|\b({LANGS})\b",
    "detectable_content:number_placeholders": r"placeholder|square bracket",
    "length_constraints:number_paragraphs": r"paragraph",
    "startend:end_checker": r"\bend\b|finish|phrase",
    "detectable_content:postscript": r"p\.\s?s|postscript",
    "change_case:english_capital": r"capital|upper ?case|all caps",
    "change_case:capital_word_frequency": r"capital|upper ?case|all caps",
    "combination:two_responses": r"two .*responses|asterisk|\*{6}",
    "detectable_format:json_format": r"json",
    "detectable_format:multiple_sections": r"section|\bpart\b",
    "length_constraints:nth_paragraph_first_word": r"paragraph",
    "detectable_format:constrained_response": r"my answer is|options",
}


def load_docs() -> list[dict]:
    """The 541 IFEval prompts (google/IFEval at a pinned revision, from the Hugging Face hub cache)."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(IFEVAL_REPO, IFEVAL_FILE, repo_type="dataset", revision=IFEVAL_REV)
    return [json.loads(l) for l in open(p)]


def cue_positions(doc: dict, sents: list[str]) -> list[list[int]]:
    """Per instruction, the sentence indices whose text carries its cue (empty: no cue found)."""
    out = []
    for iid, kw in zip(doc["instruction_id_list"], doc["kwargs"]):
        pat = CUES.get(iid)
        if pat is None:  # keyword instructions: the keyword(s) named in the kwargs
            words = [w for w in ([kw.get("keyword")] if kw.get("keyword") else []) + (kw.get("keywords") or []) if w]
            pat = "|".join(re.escape(w) for w in words) or r"$^"
        if iid == "keywords:forbidden_words":  # a negation in the same sentence as one of the forbidden words
            fw = "|".join(re.escape(w) for w in (kw.get("forbidden_words") or [])) or r"$^"
            out.append([k for k, s in enumerate(sents) if re.search(pat, s, re.I) and re.search(fw, s, re.I)])
            continue
        out.append([k for k, s in enumerate(sents) if re.search(pat, s, re.I)])
    return out


def cmd_run(a):
    from transformers import AutoTokenizer
    from vllm import LLM

    from turnstream.episodes import run_episodes, sentences
    from turnstream.prompts import sys_prompt
    specs = []
    for i, d in enumerate(load_docs()[:a.limit or None]):
        rounds = sentences(d["prompt"]) or [d["prompt"]]
        rounds[-1] += END_MARK
        specs.append(dict(eid=str(i), group=str(d["key"]), branch="real", bidx=0, sys=sys_prompt(a.sys), rounds=rounds,
                          split=len(rounds), a_tgt=None, gold=None, L_ref=256, nr=a.sys == "livemind_nr"))
    tk = AutoTokenizer.from_pretrained(a.model, **hf_kw(a.model))
    llm = LLM(a.model, **vllm_kw(a.model), dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem, max_model_len=8192,
              enable_prefix_caching=True)
    res = run_episodes(llm, tk, specs, n=1, temperature=0.0, max_round=a.max_round, max_final=a.max_final)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("ids", "gen")}) + "\n")


def cmd_score(a):
    from lm_eval.tasks.ifeval.utils import process_results

    from turnstream.episodes import sentences
    docs = load_docs()
    R = {int(r["eid"]): r for r in map(json.loads, open(os.path.join(a.out, "records.jsonl")))}
    rows = []
    for i, d in enumerate(docs):
        if i not in R:  # a --limit run (smoke test)
            continue
        r = R[i]
        T = r["turns"]
        reply = T[-1]["out"] if T else ""
        m = process_results(d, [reply])
        sents = sentences(d["prompt"]) or [d["prompt"]]
        pos = cue_positions(d, sents)
        last = len(sents) - 1
        rows.append(dict(multi=len(sents) > 1, strict=m["prompt_level_strict_acc"], inst=m["inst_level_strict_acc"],
                         empty=not reply.strip(), pre_last=any(t["out"].strip() for t in T[:-1]),
                         trunc=r["truncated"] > 0, n_post=r["n_post"],
                         cue_last=any(last in p for p in pos), cue_only_last=all(p and set(p) == {last} for p in pos),
                         no_cue=sum(not p for p in pos), n_inst=len(pos)))
        R[i]["ifeval"] = dict(strict=m["prompt_level_strict_acc"], inst=m["inst_level_strict_acc"], cue_pos=pos)
    pct = lambda xs: round(100 * statistics.mean(xs), 1) if xs else None  # noqa: E731

    def block(rs):
        return dict(n=len(rs), prompt_strict=pct([x["strict"] for x in rs]),
                    inst_strict=pct([v for x in rs for v in x["inst"]]), empty_reply=pct([x["empty"] for x in rs]),
                    reply_before_last=pct([x["pre_last"] for x in rs]), truncated=pct([x["trunc"] for x in rs]),
                    n_post=round(statistics.mean(x["n_post"] for x in rs), 1) if rs else None)
    mu = [x for x in rows if x["multi"]]
    s = dict(all=block(rows), multi=block(mu), single=block([x for x in rows if not x["multi"]]),
             constraint_position=dict(n_multi=len(mu), cue_in_last=pct([x["cue_last"] for x in mu]),
                                      all_cues_only_last=pct([x["cue_only_last"] for x in mu]),
                                      inst_without_cue=pct([v for x in mu for v in [1] * x["no_cue"] + [0] * (x["n_inst"] - x["no_cue"])]),
                                      strict_cue_in_last=pct([x["strict"] for x in mu if x["cue_last"]]),
                                      strict_no_cue_in_last=pct([x["strict"] for x in mu if not x["cue_last"]])))
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "records_scored.jsonl"), "w") as f:
        for i in sorted(R):
            f.write(json.dumps(R[i]) + "\n")
    print(json.dumps(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_round", type=int, default=1024)
    ap.add_argument("--max_final", type=int, default=4096)
    ap.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke test)")
    ap.add_argument("--sys", default="default", choices=SYS_NAMES)
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_score)(a)


if __name__ == "__main__":
    main()
