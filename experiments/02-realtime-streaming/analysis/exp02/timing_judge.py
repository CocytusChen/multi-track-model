"""Strict, one-token respondability scores for timing policy."""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import argparse
import json
import math
from pathlib import Path

from analysis.exp02.timing_devset import read_rows, sweep

PROMPT = """A user is speaking a request to an assistant. The words arrive one by one, and the user may still be speaking.
Here is everything the user has said so far:

«{x}»

Could the assistant reasonably start answering right now? Answer Yes only if BOTH hold:
1. the user has already asked a question or given an instruction, and
2. the last words close a complete phrase: nothing grammatically required is missing at the end.
Answer No if the user has only stated facts so far without asking anything, or if the text stops in the middle of a
phrase, a number, a name, a list, a formula or code (for example after "the", "of", "does", "divided by", "less than
127", or a trailing comma).

Examples:
"How many apples does Tom have" -> Yes
"How many apples does" -> No
"Tom has 5 apples and gives 2 to Sara." -> No
"Describe the history of the Roman" -> No
"Write a poem about autumn. Use fewer than 50" -> No
"Write a poem about autumn. Use fewer than 50 words." -> Yes
"Classify these as fruit or vegetable: apple, carrot," -> No
"What is the capital of France" -> Yes

Answer with Yes or No."""

MODELS = {size.lower(): rtpaths.teacher_model(size) for size in ("8B", "32B")}


def chat_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": PROMPT.format(x=text.strip())}],
                                   add_generation_prompt=True, enable_thinking=False, tokenize=False)


def answer_ids(tok, words):
    return {tok.encode(word, add_special_tokens=False)[0] for word in words}


def yes_score(logprobs, yes_ids, no_ids):
    candidates = [(tid, value.logprob) for tid, value in logprobs.items() if tid in yes_ids or tid in no_ids]
    if not candidates or not math.isfinite(offset := max(lp for _, lp in candidates)):
        raise ValueError("Top-20 logprobs contain no finite Yes or No mass")
    weights = [(tid, math.exp(lp - offset)) for tid, lp in candidates]
    return sum(weight for tid, weight in weights if tid in yes_ids) / sum(weight for _, weight in weights)


def judge(texts, model):
    if not texts:
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    snapshot = rtpaths.model_snapshot(MODELS[model])
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if model == "32b":
        llm = load_vllm(LLM, model=snapshot, max_model_len=2048, gpu_memory_utilization=.92, enable_prefix_caching=True)
    else:
        llm = load_vllm(LLM, model=snapshot, max_model_len=4096, gpu_memory_utilization=.5, enable_prefix_caching=True)
    yes = answer_ids(tok, ("Yes", " Yes", "yes"))
    no = answer_ids(tok, ("No", " No", "no"))
    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    for start in range(0, len(texts), 2_000):
        batch = texts[start:start + 2_000]
        outputs = llm.generate([chat_prompt(tok, text) for text in batch], params, use_tqdm=False)
        for prefix, result in zip(batch, outputs, strict=True):
            try:
                yield yes_score(result.outputs[0].logprobs[0], yes, no)
            except ValueError as exc:
                raise ValueError(f"{exc} for prefix {prefix!r}") from exc
        print(f"Judged {start + len(batch):,} / {len(texts):,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("dev")
    dev.add_argument("--dev", type=Path, required=True, help="directory with dev.jsonl and labels.jsonl")
    relabel = sub.add_parser("relabel")
    relabel.add_argument("--prefixes", type=Path, required=True)
    relabel.add_argument("--shard", type=int, required=True)
    relabel.add_argument("--nshard", type=int, required=True)
    for command in (dev, relabel):
        command.add_argument("--model", type=str.lower, choices=MODELS, default="8b")
        command.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "dev":
        rows = list(read_rows(args.dev / "dev.jsonl"))
        scores = list(judge([r["prefix"] for r in rows], args.model))
        pred = args.out / f"pred_{args.model}.jsonl"
        with pred.open("w") as stream:
            for row, score in zip(rows, scores, strict=True):
                stream.write(json.dumps(dict(id=row["id"], score=score)) + "\n")
        report = json.dumps(sweep(args.dev, pred), indent=2)
        (args.out / f"dev_{args.model}.json").write_text(report + "\n")
        print(report, flush=True)
    else:
        if not 0 <= args.shard < args.nshard:
            parser.error("--shard must be in [0, --nshard)")
        prefixes = sorted({r["prefix"].strip() for r in read_rows(args.prefixes)})[args.shard::args.nshard]
        scores = dict(zip(prefixes, judge(prefixes, args.model), strict=True))
        path = args.out / f"relabel_{args.model}_{args.shard}_of_{args.nshard}.json"
        path.write_text(json.dumps(scores, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
