"""P3 retention in plain chat : the student used as an ordinary chat model, against
the base rt_base_markers, under identical decoding. The Exp 01 harness measures its own streaming formats, which the
Exp 02 students never saw, and the base cannot run the Exp 02 format, so plain chat is the fair comparison.
Items: GSM8K 400 and T7 300 (P1's items, analysis/exp02/p1_baselines.items; T7 with the correction text inline,
gold = corrected), MATH500 (500), IFEval (541, one round). Qwen chat template, thinking on, greedy, max 4,096 new
tokens. Per model: accuracy per set (GSM8K / T7: stream_answer + same_answer on the text after </think>; MATH500:
the last \\boxed{} payload, rescore_last.math_ok; IFEval: lm-eval process_results, prompt-level strict), mean thinking
length (tokens before </think>), truncation share. The chat template closes the user turn. RT has no
end-of-input token, so nothing is appended to the prompt. R1 also reports chat-mode empty artefacts.
  run    (vLLM venv, one GPU)   OUT/<name>.jsonl
  score  (vLLM venv)            OUT/<name>.score.json (GSM8K, T7, IFEval, thinking); MATH500 payloads for step 2
  math   (training venv)        adds MATH500 accuracy to OUT/<name>.score.json
Usage: python analysis/exp02/p3_retention.py run MODEL_DIR NAME OUT_DIR [think|think16k|nothink|force1024] [--sets ifeval,math500] [--math500-specs PATH]
       python analysis/exp02/p3_retention.py score NAME OUT_DIR
       python analysis/exp02/p3_retention.py math NAME OUT_DIR
"""

from rtstream.checkpoint import load_vllm
import argparse
import json
import os
import re
import sys
from functools import lru_cache



SETS = ("gsm8k", "t7", "math500", "ifeval")


def math500_docs():
    if path := os.environ.get("RT_MATH500_ARROW"):
        from datasets import Dataset
        return Dataset.from_file(path)
    from datasets import load_dataset
    return load_dataset("HuggingFaceH4/MATH-500")["test"]


def items(sets=SETS):
    out = []
    if "gsm8k" in sets or "t7" in sets:
        sys.path.insert(0, "analysis/exp02")
        from p1_baselines import items as p1_items
        out.extend(dict(set=x["set"], id=str(x["id"]), text=x["text"], gold=x["gold"])
                   for x in p1_items() if x["set"] in ("gsm8k", "t7") and x["set"] in sets)
    if "math500" in sets:
        for i, e in enumerate(math500_docs()):
            out.append(dict(set="math500", id=str(i), text=e["problem"], gold=e["answer"]))
    if "ifeval" in sets:
        from smodel.eval.stream_ifeval import load_docs
        for i, d in enumerate(load_docs()):
            out.append(dict(set="ifeval", id=str(i), text=d["prompt"], gold=None))
    return out


MODES = ("think", "think16k", "nothink", "force1024", "thinksample")
CUTS = (4096, 8192, 16384)


def math500_specs(path):
    """Key the R1 speech sample by the original chat dataset index."""
    specs = {}
    with open(path) as f:
        for spec in map(json.loads, f):
            match = re.fullmatch(r"math500/(0|[1-9][0-9]*)/.+", spec["id"])
            if (spec["set"] != "math500" or not match or int(match[1]) >= 500 or match[1] in specs):
                raise ValueError(f"Invalid or duplicate MATH500 spec {spec['id']}")
            specs[match[1]] = spec
    if len(specs) != 200:
        raise ValueError(f"Expected 200 R1 MATH500 specs, found {len(specs)}")
    return specs


def select_math500(rows, specs):
    selected = {}
    for row in rows:
        key = row["id"]
        if row["set"] == "math500" and key in specs:
            if key in selected or any(row[k] != specs[key][k] for k in ("text", "gold")):
                raise ValueError(f"Duplicate or mismatched chat item {key}")
            selected[key] = row
    if selected.keys() != specs.keys():
        raise ValueError("Missing chat items for R1 MATH500")
    return [selected[key] for key in specs]


def budget():
    """Opt-in thinksample budget (thinking longer vs thinking worse): RT_TS_MAXTOK (default 4,096, the
    approved protocol) and RT_RET_SETS (comma list, default all sets). max_model_len stays 8,192 unless the budget
    needs more (prompt room 2,048). Unset: the protocol unchanged."""
    maxtok = int(os.environ.get("RT_TS_MAXTOK", "4096"))
    sets = os.environ.get("RT_RET_SETS")
    return maxtok, max(8192, maxtok + 2048), (set(sets.split(",")) if sets else None)


def run(model, name, out, mode="think", sets=None, math500_specs_path=None):
    """mode think: thinking on, max 4,096 (the approved protocol; the students never close </think>: P2 rejected Qwen
    think tags, so no training sequence closes a thought with it). nothink: the template's empty think, reply up to
    1,024. force1024: think up to 1,024 tokens, then "</think>" is appended and the reply generated (up to 768;
    budget forcing as in P1). In nothink / force1024 the 42 rt marker tokens are banned (in plain chat the students
    otherwise write [sleep] markers to an environment that never answers)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from rtstream.format import BASE_VOCAB, MARKERS, TS_MARKERS
    ts_maxtok, max_len, only = budget()
    if math500_specs_path:
        its = select_math500(items({"math500"}), math500_specs(math500_specs_path))
    else:
        its = items(sets or only or SETS)
    greedy_think = mode in ("think", "think16k")
    if mode == "think16k":
        max_len = CUTS[-1] + 2048
    tok = AutoTokenizer.from_pretrained(model)
    vocab = tok.get_added_vocab()
    markers = set(range(BASE_VOCAB, BASE_VOCAB + len(MARKERS))) | {vocab[t] for t in TS_MARKERS if t in vocab}
    ban = None if greedy_think else {i: -100.0 for i in sorted(markers)}
    # B6 rerun : RT_TS_NOBAN=1 reproduces the thinksample runs before the fix (no marker ban), so the marker
    # leaks of those scores can be counted; RT_SAVE_IDS=1 stores each sample's token ids
    if mode == "thinksample" and os.environ.get("RT_TS_NOBAN") == "1":
        ban = None
    save_ids = os.environ.get("RT_SAVE_IDS") == "1"
    prompts = [tok.apply_chat_template([dict(role="user", content=x["text"])], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=mode != "nothink") for x in its]
    llm = load_vllm(LLM, model, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.5")), max_model_len=max_len,
              seed=0, enable_prefix_caching=True)
    end_think = tok.convert_tokens_to_ids("</think>")
    rows = []
    if mode == "force1024":
        th = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024, seed=0, logit_bias=ban, stop=["</think>"]))
        p2 = [p + o.outputs[0].text + "\n</think>\n\n" for p, o in zip(prompts, th)]
        outs = llm.generate(p2, SamplingParams(temperature=0.0, max_tokens=768, seed=0, logit_bias=ban))
        for x, t, o in zip(its, th, outs):
            rows.append(dict(x, think_tokens=len(t.outputs[0].token_ids), closed=t.outputs[0].finish_reason == "stop",
                             n_tokens=len(t.outputs[0].token_ids) + len(o.outputs[0].token_ids),
                             truncated=o.outputs[0].finish_reason == "length", reply=o.outputs[0].text.strip()))
    elif mode == "thinksample":
        # thinking mode with Qwen3's recommended sampling (the model card advises against greedy
        # decoding in thinking mode: endless repetitions); 2 samples per item; same for base and students
        # (B6, review 26 Nov: the marker ban was missing here, unlike force1024 / nothink)
        outs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=ts_maxtok, seed=0, n=2,
                                                    logit_bias=ban))
        for x, o in zip(its, outs):
            for si, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                k = ids.index(end_think) if end_think in ids else None
                post = c.text.split("</think>", 1)[1] if "</think>" in c.text else ""
                rows.append(dict(x, sample=si, think_tokens=k if k is not None else len(ids), closed=k is not None,
                                 n_tokens=len(ids), truncated=c.finish_reason == "length", reply=post.strip(),
                                 think_tail=c.text[-2500:] if k is None else "",
                                 **(dict(ids=ids, markers=sum(t in markers for t in ids)) if save_ids else {})))
    else:
        limit = {"think": 4096, "think16k": CUTS[-1], "nothink": 1024}[mode]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=limit, seed=0,
                                                    logit_bias=ban))
        for x, o in zip(its, outs, strict=True):
            ids = list(o.outputs[0].token_ids)
            text = o.outputs[0].text
            if greedy_think:
                k = ids.index(end_think) if end_think in ids else None
                post = text.split("</think>", 1)[1] if "</think>" in text else ""
            else:
                k, post = 0, text
            row = dict(x, think_tokens=k if k is not None else len(ids), closed=k is not None, n_tokens=len(ids),
                       truncated=o.outputs[0].finish_reason == "length", reply=post.strip())
            # vLLM hides special tokens. Preserve evidence of a marker-only reply without changing reply text.
            if greedy_think and k is not None:
                row["rt_marker_after_think"] = any(t in markers for t in ids[k + 1:])
            if mode == "think16k":
                # Only a cap inside the answer needs a separate decode. Never
                # re-tokenize the stripped text to guess a generation boundary.
                row["partial_replies"] = {
                    str(c): tok.decode(ids[k + 1:c], skip_special_tokens=True).strip()
                    for c in CUTS if k is not None and k + 1 < c < len(ids)
                }
            rows.append(row)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.jsonl"), "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")


def last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + 7, 1, []
    while j < len(t) and depth:
        c = t[j]
        depth += c == "{"
        depth -= c == "}"
        if depth:
            out.append(c)
        j += 1
    return "".join(out)


EMPTY_CLASSES = ("think_closed_empty", "think_unclosed", "markers_only")


@lru_cache
def marker_pattern():
    from rtstream.format import MARKERS, SPELLING
    tokens = MARKERS + [SPELLING[m] for m in MARKERS]
    return re.compile("|".join(map(re.escape, tokens)))


def empty_class(row):
    reply = row["reply"].strip()
    if reply and marker_pattern().sub("", reply).strip():
        return None
    if not row["closed"]:
        return "think_unclosed"
    return "markers_only" if reply or row.get("rt_marker_after_think") else "think_closed_empty"


def proportion(count, n):
    return dict(count=count, n=n, pct=100 * count / n if n else None)


def add_accuracy(result, metric, hits):
    n = result["empty"]["n"]
    result[metric] = proportion(hits, n)
    result[metric + "_artefact_free"] = proportion(hits, n - result["empty"]["count"])


def chat_metrics(rows, **scores):
    classes = [empty_class(row) for row in rows]
    counts = {key: classes.count(key) for key in EMPTY_CLASSES}
    n = len(rows)
    result = dict(empty_classes=counts, empty=proportion(sum(counts.values()), n))
    for metric, flags in scores.items():
        hits = sum(bool(ok) for ok, cls in zip(flags, classes, strict=True) if cls is None)
        add_accuracy(result, metric, hits)
    return result


def _score_rows(rows, docs, process_results, same_answer, stream_answer, artefacts=None):
    acc, think, trunc, uncl = {}, {}, {}, {}
    for st in SETS:
        rs = [r for r in rows if r["set"] == st]
        think[st] = round(sum(r["think_tokens"] for r in rs) / max(1, len(rs)), 1)
        trunc[st] = round(100 * sum(r["truncated"] for r in rs) / max(1, len(rs)), 1)
        uncl[st] = sum(1 for r in rs if r["truncated"] or not r["closed"])
        if st in ("gsm8k", "t7"):
            ok = [bool(r["reply"]) and (lambda a: a is not None and same_answer(a, r["gold"], "gsm8k"))(
                stream_answer([r["reply"]], "gsm8k")) for r in rs]
            acc[st] = round(100 * sum(ok) / max(1, len(ok)), 1)
        elif st == "ifeval":
            results = [process_results(docs[int(r["id"])], [r["reply"]]) for r in rs]
            ok = [m["prompt_level_strict_acc"] for m in results]
            acc[st] = round(100 * sum(ok) / max(1, len(ok)), 1)
            if artefacts is not None and rs:
                artefacts[st] = chat_metrics(rs, prompt_level_strict_acc=ok,
                                             prompt_level_loose_acc=[m["prompt_level_loose_acc"] for m in results])
        elif st == "math500" and artefacts is not None and rs:
            artefacts[st] = chat_metrics(rs)
    return acc, think, trunc, uncl


def score(name, out):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from lm_eval.tasks.ifeval.utils import process_results

    from smodel.eval.stream_ifeval import load_docs
    from smodel.rl.episodes import same_answer, stream_answer
    docs = load_docs()
    allrows = [json.loads(l) for l in open(os.path.join(out, f"{name}.jsonl"))]
    samples = sorted({r.get("sample", 0) for r in allrows})
    if len(samples) > 1:                       # thinksample: score each sample, then the mean and the spread
        per = {}
        for si in samples:
            per[si] = _score_rows([r for r in allrows if r.get("sample", 0) == si], docs, process_results, same_answer,
                                  stream_answer)
        acc = {st: round(sum(per[si][0][st] for si in samples) / len(samples), 1) for st in per[samples[0]][0]}
        res = dict(name=name, acc=acc, acc_per_sample={si: per[si][0] for si in samples},
                   mean_think_tokens=per[samples[0]][1], truncated_pct=per[samples[0]][2],
                   unclosed={si: per[si][3] for si in samples},
                   math500_payloads=[(r["id"], last_boxed(r["reply"]), r["gold"], r.get("sample", 0)) for r in allrows
                                     if r["set"] == "math500"])
        json.dump(res, open(os.path.join(out, f"{name}.score.json"), "w"), indent=1)
        print(name, json.dumps(dict(acc=acc, per_sample=res["acc_per_sample"], unclosed=res["unclosed"])))
        return
    rows = allrows
    artefacts = {}
    acc, think, trunc, _ = _score_rows(rows, docs, process_results, same_answer, stream_answer, artefacts)
    res = dict(name=name, acc=acc, mean_think_tokens=think, truncated_pct=trunc,
               chat_mode_artefacts=artefacts,
               math500_payloads=[(r["id"], last_boxed(r["reply"]), r["gold"]) for r in rows if r["set"] == "math500"])
    json.dump(res, open(os.path.join(out, f"{name}.score.json"), "w"), indent=1)
    print(name, json.dumps(dict(acc=acc, think=think, trunc=trunc)))


def math(name, out):
    from analysis.interaction.rescore_last import math_ok
    p = os.path.join(out, f"{name}.score.json")
    res = json.load(open(p))
    pls = res["math500_payloads"]
    if pls and len(pls[0]) == 4:               # thinksample: per sample, then the mean
        by = {}
        for _, pl, g, si in pls:
            by.setdefault(si, []).append(math_ok(pl, g))
        for si, ok in by.items():
            res["acc_per_sample"][str(si)]["math500"] = round(100 * sum(ok) / len(ok), 1)
        res["acc"]["math500"] = round(sum(100 * sum(v) / len(v) for v in by.values()) / len(by), 1)
    else:
        ok = [math_ok(pl, g) for _, pl, g in pls]
        res["acc"]["math500"] = round(100 * sum(ok) / max(1, len(ok)), 1)
        if "math500" in res.get("chat_mode_artefacts", {}):
            # Empty and marker-only replies have no boxed payload and always fail math_ok.
            add_accuracy(res["chat_mode_artefacts"]["math500"], "acc", sum(ok))
    json.dump(res, open(p, "w"), indent=1)
    print(name, "math500", res["acc"]["math500"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        parser = argparse.ArgumentParser()
        parser.add_argument("model")
        parser.add_argument("name")
        parser.add_argument("out")
        parser.add_argument("mode", nargs="?", default="think", choices=MODES)
        parser.add_argument("--sets", type=lambda value: set(value.split(",")))
        parser.add_argument("--math500-specs", dest="math500_specs_path")
        args = parser.parse_args(sys.argv[2:])
        if args.sets and args.sets.difference(SETS):
            parser.error(f"--sets must be a comma-separated subset of {SETS}")
        if args.math500_specs_path and args.sets and args.sets != {"math500"}:
            parser.error("--math500-specs selects only MATH500")
        run(**vars(args))
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        math(sys.argv[2], sys.argv[3])
