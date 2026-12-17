"""Held-out null remarks for P3 : the P2 remark lists are shared with
training, so a second null eval uses remarks written by Qwen3-8B (open model only, the data rule).
  gen    Qwen3-8B (thinking off, temperature 0.9, 3 samples per category) writes new remarks per category, prompted with
         3 examples from the P2 list: irrelevant (target 60), backchannel (30), filler-like (20), like-correction (30;
         a template with {N}, a number from the problem, saying it is unchanged)
  build  dedupe against every P2 remark text (IRRELEVANT, FILLER_EVENT, BACKCHANNEL_EVENT, DETAIL, NULL_TRAIN, NULL_TEST
         and the null branches of the training groups): exact after normalisation, or >= 50% of the candidate's word
         n-grams (n = min(3, length)) in one P2 remark; irrelevant remarks may hold no digit, number word or "?";
         like-correction remarks must hold {N}, no other digit and no "?" (a verification question is not null). Then 100 null test items (the first 100 of
         data/t7/null_items.jsonl, the in-distribution null eval's questions) x the 4 forms, with the held-out remarks
         in place of the P2 lists (positions and semantics drawn as in P2)
Usage (vLLM venv): CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python -m rtstream.p3_null_remarks gen OUT_DIR
                   RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt PYTHONPATH=. python -m rtstream.p3_null_remarks build OUT_DIR
"""
from __future__ import annotations

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import json
import os
import random
import re
import sys

S = rtpaths.root()
T8 = rtpaths.teacher_model()
TARGET = dict(irrelevant=60, backchannel=30, filler=20, like_correction=30)
NUMWORDS = r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|million|half|dozen)\b"
DESC = dict(
    irrelevant="a short remark a person might add while asking a math question that has nothing to do with the "
               "problem and changes nothing (no numbers, no questions)",
    backchannel="a very short backchannel a listener says while someone else is talking (1 to 2 words)",
    filler="a spoken hesitation or filler sound, alone or as a short sequence (like 'um' or 'uh, hmm')",
    like_correction="a short remark that sounds like a correction but confirms a number is unchanged; write it as a "
                    "template with {N} standing for the number",
)


def p2_lists():
    import rtstream.p2_build as pb
    from smodel.interact.items import NULL_TEST, NULL_TRAIN
    ex = dict(irrelevant=list(pb.IRRELEVANT), backchannel=list(pb.BACKCHANNEL_EVENT), filler=list(pb.FILLER_EVENT),
              like_correction=list(NULL_TRAIN))
    allr = set(pb.IRRELEVANT) | set(pb.BACKCHANNEL_EVENT) | set(pb.FILLER_EVENT) | set(NULL_TRAIN) | set(NULL_TEST)
    allr |= set(getattr(pb, "DETAIL", []))
    for f in ("events_train/groups.jsonl", "events_train/groups_new_corr.jsonl"):
        p = f"{S}/data/cf/{f}"
        if os.path.exists(p):
            for l in open(p):
                for b in json.loads(l)["branches"]:
                    if b["src"] == "null":
                        allr.add(b["event"])
    return ex, sorted(allr)


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s{}]", " ", t.lower())).strip()


def grams(t, n):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def gen(out):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    ex, _ = p2_lists()
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    prompts, meta = [], []
    for cat, n in TARGET.items():
        shots = "\n".join(f"- {x}" for x in ex[cat][:3])
        msg = (f"Write {n} new, varied examples of {DESC[cat]}. They must be different from these examples:\n{shots}\n"
               "Write one per line, starting with '- ', and nothing else.")
        for s in range(3):
            prompts.append(tok.apply_chat_template([dict(role="user", content=msg)], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
            meta.append(cat)
    llm = load_vllm(LLM, T8, gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.5")), max_model_len=4096, seed=0)
    outs = llm.generate(prompts, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1500, seed=0))
    os.makedirs(out, exist_ok=True)
    cand = {c: [] for c in TARGET}
    for cat, o in zip(meta, outs):
        for line in o.outputs[0].text.splitlines():
            line = line.strip()
            if line.startswith("- "):
                cand[cat].append(line[2:].strip().strip('"'))
    json.dump(cand, open(os.path.join(out, "candidates.json"), "w"), indent=1)
    print({c: len(v) for c, v in cand.items()})


def base_specs(item, keep, *, base_id, source_id):
    """Build the four checked-null forms for one O-null item."""
    import rtstream.p2_build as pb
    from analysis.interaction.build_o1 import split_sentences
    from .p3_eval_specs import FORMS

    orig = (pb.FILLER_EVENT, pb.IRRELEVANT, pb.BACKCHANNEL_EVENT, pb.input_form)
    segs = split_sentences(item["question"])
    specs = []
    try:
        pb.FILLER_EVENT, pb.IRRELEVANT, pb.BACKCHANNEL_EVENT = keep["filler"], keep["irrelevant"], keep["backchannel"]
        for kind, tier in FORMS:
            rng = random.Random(f"heldout_null/{item['id']}/{kind}/{tier}")
            case = rng.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0] if kind == "speech" else "ontime"
            tpl = rng.choice(keep["like_correction"])
            grp = dict(id=source_id, gsm8k_idx=item["id"], op="null_test", segments=segs,
                       p=min(int(item["mid_after"]) + 1, len(segs) - 1), gold=item["gold_orig"],
                       branches=[dict(src="real", event=tpl.replace("{N}", str(item["N"])),
                                      gold_chain=item["gold_orig"], question=item["question"])])
            pb.input_form = lambda r, _f=(kind, tier, case): _f  # noqa: E731
            sp = pb.make_spec("null", grp, rng, base_id)
            sp["id"] = f"{base_id}/{kind}{'_' + tier if tier else ''}"
            sp["heldout_key"] = grp["id"]
            sp["sweep"] = True
            sp["remarks"] = "heldout"
            specs.append(sp)
    finally:
        pb.FILLER_EVENT, pb.IRRELEVANT, pb.BACKCHANNEL_EVENT, pb.input_form = orig
    return specs


def build(out):
    cand = json.load(open(os.path.join(out, "candidates.json")))
    _, allr = p2_lists()
    p2_norm = {norm(x) for x in allr}
    keep, rej = {}, {}
    for cat, xs in cand.items():
        seen, k, r = set(), [], []
        for x in xs:
            nx = norm(x)
            if not nx or nx in seen:
                continue
            seen.add(nx)
            n = min(3, len(nx.split()))
            g = grams(x, n)
            ov = max((len(g & grams(y, n)) / len(g) for y in allr), default=0.0)
            why = None
            if nx in p2_norm:
                why = "exact"
            elif ov >= 0.5:
                why = f"overlap {ov:.2f}"
            elif cat == "irrelevant" and (re.search(r"\d", x) or re.search(NUMWORDS, x, re.I) or "?" in x):
                why = "number_or_question"
            elif cat == "like_correction" and ("{N}" not in x or re.search(r"\d", x.replace("{N}", ""))):
                why = "template"
            elif cat == "like_correction" and "?" in x:
                why = "question"           # plan_v4 3.2: a verification question is not a null event
            elif cat == "backchannel" and len(nx.split()) > 2:
                why = "too_long"
            elif len(x) > 120:
                why = "too_long"
            (r.append((x, why)) if why else k.append(x))
        keep[cat] = k[:TARGET[cat]]
        rej[cat] = r
    json.dump(dict(keep=keep, rejected=rej), open(os.path.join(out, "remarks.json"), "w"), indent=1)
    print({c: (len(cand[c]), len(keep[c]), len(rej[c])) for c in cand})
    # the extra null eval: 100 items x 4 forms with the held-out remarks
    items = [json.loads(l) for l in open(f"{S}/data/t7/null_items.jsonl")][:100]
    n = 0
    with open(os.path.join(out, "specs_null_heldout.jsonl"), "w") as fo:
        for k, it in enumerate(items):
            for sp in base_specs(it, keep, base_id=f"null_heldout/{k}", source_id=f"null_heldout/{it['id']}"):
                fo.write(json.dumps(sp) + "\n")
                n += 1
    print("specs", n)


if __name__ == "__main__":
    {"gen": gen, "build": build}[sys.argv[1]](sys.argv[2])
