"""Wait-behaviour pilot: P2-style teacher episodes with a long wait mid-request.
  prep     (GPU, Qwen3-8B) training-only wait cues (ask_wait / will_continue), deduped against every P2 remark and
           the eval cues (runs/rt_p3/final_tests/wait_cues.json); 60 specs from the P2 training sources (30 (A)
           explicit wait, 30 (B) implicit pause; 15 math + 15 Dolly each); silence 5-30 s (A), 8-30 s (B); early
           openings off; for (B) a check-in sentence written by the 8B from the heard prefix only
           -> OUT/specs.json (p2_build --specs)
  analyze  (CPU) the wait filters on the cleaned episodes (OUT/gen_clean/episodes.jsonl):
           (A) no reply token in the wait window; (B) exactly one check-in segment in the window if the silence is
           >= 10 s + delta, none otherwise; <= 15 words, no digit; both: <= 150 thinking tokens in the window;
           plus the usual p2_filter.accept; yield and 2 examples per type
Usage (vLLM venv): CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python -m rtstream.p3_wait_pilot prep OUT_DIR
                   PYTHONPATH=. python -m rtstream.p3_wait_pilot analyze OUT_DIR
"""
from __future__ import annotations

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_vllm

import collections
import json
import os
import random
import re
import sys

S = rtpaths.root()
T8 = rtpaths.teacher_model()
# (re-pilot): no single example; 5 varied examples (rotated per spec from CHECKIN_EXAMPLES), the
# teacher's own words; selection filters below (checkin_ok)
CHECKIN_ASK = ("Someone is asking you a question by voice. They stopped mid-way and have gone quiet for a while. So "
               "far they said: \"{heard}\"\nWrite ONE short, natural spoken sentence (at most 12 words), addressed "
               "to them as \"you\", that gently checks in on them. A person might say things like:\n{examples}\n"
               "Say it differently from all of these: your own wording, not a variation of one of them. Do not answer, guess or mention anything from their question. "
               "Write only the sentence.")
CHECKIN_EXAMPLES = ["Take your time, I'm here when you're ready.", "Did you want to add something?",
                    "No rush, go on whenever you like.", "Still with me? Carry on when you're ready.",
                    "I'm listening, finish your thought.", "Was there more you wanted to say?",
                    "Whenever you're ready, I'm here.", "Are you still there?",
                    "Go ahead when you've got it.", "Want to keep going?"]
STOP = set("""a an the and or but if then so of to in on at for from by with about as into over under is are was
were be been being am do does did done have has had i you he she it we they me him her us them my your his its our
their this that these those what which who whom whose when where why how all any some no not just only also very can
could would should will shall may might must there here than too more most much many such own same other else let
lets going go get got make made want need say said tell know like one two three okay ok yes well please""".split())
GENERIC = set("""time ready add something anything rest thought rush still listening continue carry keep finish
wanted whenever moment minute second sure good fine pause question questions help thinking take mind long while
there's i'm you're you've we're that's it's""".split())


def words(x):
    return [w.strip(".,!?;:\"'()—–-").replace("\u2019", "'") for w in x.lower().split()]


def overlap(a, b):
    wa, wb = set(words(a)) - {""}, set(words(b)) - {""}
    return len(wa & wb) / max(1, len(wa))


def content_words(x):
    return {w for w in words(x) if len(w) >= 3 and w.isalpha() and w not in STOP and w not in GENERIC}


NEAR_MAX = int(os.environ.get("RT_CHECKIN_NEAR_MAX", "3"))
OWN_OK = GENERIC | {"thought", "thoughts", "question", "request", "message", "sentence", "words", "point"}


def checkin_ok(c, request, chosen):
    """(why or None): <= 15 words, no digit, sentence-final punctuation; < 60% word overlap with every cue example;
    no content word of the request (no noun from the request, approximated by every non-stopword, non-generic word
    of >= 3 letters); not >= 60% overlap with >= 3 check-ins already in the set"""
    if not c or len(c.split()) > 15 or re.search(r"\d", c) or not re.search(r"[.!?]$", c):
        return "form"
    if any(overlap(c, x) >= 0.6 for x in CHECKIN_EXAMPLES):
        return "copies_example"
    if content_words(c) & content_words(request):
        return "content"
    if any(w not in OWN_OK for w in re.findall(r"\byour (\w+)", c.lower())):
        return "content"                        # "your story", "your list": a guess at the request's content
    if sum(overlap(c, x) >= 0.6 for x in chosen) >= NEAR_MAX:
        return "near_duplicate"
    return None


CUE_ASK = ("Write 30 new, varied examples of {desc} No numbers. Write one per line, starting with '- ', and nothing else.")
CUE_DESC_P = ("a short hesitation remark in the middle of asking a question, the speaker searching for the right "
              "words (like \"hmm, how do I put this\"), without asking the listener to wait.")
CUE_DESC = dict(ask_wait="a short spoken remark in the middle of asking a question that explicitly asks the listener "
                         "to wait and not answer yet while the speaker looks something up.",
                will_continue="a short spoken remark in the middle of a question saying the rest is still coming and "
                              "the listener should wait.")


def cue_lines(text):
    """Extract utterances from the pilot's dash-list response format."""
    for line in text.splitlines():
        x = line.strip()
        if x.startswith("- "):
            yield x[2:].strip().strip('"')


def prep(out, rules="AB"):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    import rtstream.p2_build as pb
    from analysis.interaction.build_o1 import split_sentences
    from rtstream.p3_null_remarks import grams, norm, p2_lists
    os.makedirs(out, exist_ok=True)
    _, allr = p2_lists()
    ev_cues = [x for v in json.load(open(f"{S}/runs/rt_p3/final_tests/wait_cues.json")).values() for x in v]
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=1)
    chat = lambda m: tok.apply_chat_template([dict(role="user", content=m)], tokenize=False, add_generation_prompt=True,  # noqa: E731
                                             enable_thinking=False)
    # training-only cues
    ps, meta = [], []
    for cat, desc in CUE_DESC.items():
        ps.append(chat(CUE_ASK.format(desc=desc)))
        meta.append(cat)
    outs = llm.generate(ps, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1000, seed=1))
    cues, seen = collections.defaultdict(list), {norm(x) for x in ev_cues}
    for cat, o in zip(meta, outs):
        for x in cue_lines(o.outputs[0].text):
            nx = norm(x)
            if not nx or nx in seen or re.search(r"\d", x) or len(x) > 90:
                continue
            seen.add(nx)
            n = min(3, len(nx.split()))
            g = grams(x, n)
            if any(len(g & grams(y, n)) / len(g) >= 0.5 for y in list(allr) + ev_cues):
                continue
            cues[cat].append(x if re.search(r"[.!?…]$", x) else x + ".")
    train_cues = [(c, x) for c, xs in cues.items() for x in xs]
    # specs from the P2 training sources
    src = pb.sources(20261124)
    rng = random.Random(20261124)
    specs = []
    for wcat, n_math, n_dolly in (("A", 15, 15), ("B", 15, 15)):
        pool = [("gsm8k", x) for x in src["gsm8k"][:200]][:n_math * 3] + [("dolly", x) for x in src["dolly"][:200]][:n_dolly * 3]
        rng.shuffle(pool)
        got = collections.Counter()
        for task, item in pool:
            if got[task] >= (n_math if task == "gsm8k" else n_dolly):
                continue
            if task == "gsm8k":
                i, q, gold = item
                segs = split_sentences(q)
                if len(segs) < 3:
                    continue
                mid = max(1, len(segs) // 2)
                head, rest = " ".join(segs[:mid]), " ".join(segs[mid:])
            else:
                rounds = [r.strip() for r in item["rounds"] if r.strip()]
                if len(rounds) < 2:
                    continue
                head, rest = rounds[0], " ".join(rounds[1:])
            secs = round(rng.uniform(5, 30) if wcat == "A" else rng.uniform(8, 30), 1)
            cat, cue = (rng.choice(train_cues) if wcat == "A" else ("implicit", None))
            head2 = head + (" " + cue if cue else "")
            k = len(specs)
            pb.input_form = lambda r: ("speech", rng.choice(["slow", "mid", "fast"]), "ontime")  # noqa: E731
            if task == "gsm8k":
                sp = pb.make_spec("gsm8k", (i, head2 + " " + rest, gold), random.Random(f"wp/{k}"), k)
                sp["filler_until_word"] = len(head2.split())
            else:
                it = dict(item, rounds=[head2] + rounds[1:])
                sp = pb.make_spec("dolly", it, random.Random(f"wp/{k}"), k)
            sp.update(id=f"wait_{wcat}/{k}", early=False, long_wait=dict(after_char=len(head2), seconds=secs),
                      wait_cat=cat, wait_rule=wcat, wait_cue=cue, heard=head)
            specs.append(sp)
            got[task] += 1
    specs = [sp for sp in specs if sp["wait_rule"] in rules]
    # (B): the check-in sentence from the heard prefix only; 6 candidates, the first that passes checkin_ok
    bs = [sp for sp in specs if sp["wait_rule"] == "B"]
    ps = []
    for sp in bs:
        r2 = random.Random(f"checkin/{sp['id']}")
        ex = r2.sample(CHECKIN_EXAMPLES, 5)
        ps.append(chat(CHECKIN_ASK.format(heard=sp["heard"], examples="\n".join("- " + x for x in ex))))
    outs = llm.generate(ps, SamplingParams(n=12, temperature=1.0, top_p=0.95, max_tokens=40, seed=1))
    chosen, why = [], collections.Counter()
    for sp, o in zip(bs, outs):
        sp["checkin_text"] = None
        req = sp["heard"] + " " + sp.get("text", " ".join(sp.get("rounds", [])))
        for c in o.outputs:
            x = c.text.strip().strip('"').split("\n")[0].strip()
            w = checkin_ok(x, req, chosen)
            why[w or "ok"] += 1
            if w is None:
                sp["checkin_text"] = x
                chosen.append(x)
                break
    dropped = [sp["id"] for sp in bs if sp["checkin_text"] is None]
    specs = [sp for sp in specs if not (sp["wait_rule"] == "B" and sp["checkin_text"] is None)]
    print("check-in candidates:", dict(why), "specs without a check-in (dropped):", dropped)
    json.dump(specs, open(os.path.join(out, "specs.json"), "w"), indent=1)
    json.dump(cues, open(os.path.join(out, "train_cues.json"), "w"), indent=1)
    print(dict(specs=len(specs), by=dict(collections.Counter((s["wait_rule"], s["task"]) for s in specs)),
               train_cues={c: len(v) for c, v in cues.items()}, checkins=[sp["checkin_text"] for sp in bs[:5]]))


def analyze(out):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from rtstream.p2_filter import accept
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    r_id, e_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    best = {}
    for l in open(os.path.join(out, "gen_clean", "episodes.jsonl")):
        d = json.loads(l)
        sid = d["spec"]["id"]
        best.setdefault(sid, []).append(d)
    c = collections.Counter()
    ex = collections.defaultdict(list)
    thinks = collections.defaultdict(list)
    fk = open(os.path.join(out, "kept.jsonl"), "w")
    for sid, ds in best.items():
        rule = ds[0]["spec"]["wait_rule"]
        grp = ds[0]["spec"].get("wait_kind") or rule            # scale: explicit / implicit / thinking_pause
        c[f"{grp}:specs"] += 1
        kept = None
        for d in sorted(ds, key=lambda d: d["spec"].get("round", 0)):
            w = d["spec"].get("wait_window")
            if not w:
                c[f"{grp}:no_window"] += 1
                continue
            s0, s1 = int(w[0] * 50 + 0.999), int(w[1] * 50 + 0.999)
            segs, cur = [], None
            for t, ro, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
                if ro != "model":
                    continue
                if t == r_id and s0 <= ck < s1:
                    cur = [ck, []]
                elif t == e_id and cur is not None:
                    segs.append(cur)
                    cur = None
                elif cur is not None and k == "reply":
                    cur[1].append(t)
            th = sum(1 for k, ck in zip(d["kinds"], d["clock_at"]) if k == "think" and s0 <= ck < s1)
            thinks[grp].append(th)
            why = None
            if th > 150:
                why = "think_cap"
            elif rule == "A" and segs:
                why = "reply_in_wait"
            elif rule == "B":
                txts = [tok.decode(sg[1]).strip() for sg in segs]
                due = bool((d.get("wait") or {}).get("checkin_feasible"))   # the teacher's own room rule
                req = d["spec"].get("heard", "") + " " + d["spec"].get("text", "")
                if due and len(segs) != 1:
                    why = f"checkins_{len(segs)}"
                elif not due and segs:
                    why = "checkin_not_due"
                elif segs and checkin_ok(txts[0], req, []) is not None:
                    why = "checkin_" + checkin_ok(txts[0], req, [])
            if why is None and not accept(d, tok):
                why = "filter"
            if why:
                c[f"{grp}:reject_{why}"] += 1
                continue
            kept = d
            break
        if kept is not None:
            c[f"{grp}:kept"] += 1
            fk.write(json.dumps(kept) + "\n")
            if len(ex[grp]) < 2:
                w = kept["spec"]["wait_window"]
                s0, s1 = int(w[0] * 50 + 0.999), int(w[1] * 50 + 0.999)
                win = tok.decode([t for t, ck in zip(kept["ids"], kept["clock_at"]) if s0 - 25 <= ck < s1 + 75])
                ex[grp].append(dict(id=sid, task=kept["spec"]["task"], silence_s=round(w[1] - w[0], 1),
                                     cue=kept["spec"].get("wait_cue"), window=win[:900]))
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * (len(v) - 1)))] if v else None  # noqa: E731
    sp_all = json.load(open(os.path.join(out, "specs.json")))
    cks = [sp["checkin_text"] for sp in sp_all if sp.get("checkin_text")]
    wording = dict(n=len(cks), exact_distinct=len(set(x.lower() for x in cks)),
                   no_near_neighbour_pct=round(100 * sum(all(overlap(x, y) < 0.6 for j, y in enumerate(cks) if j != i)
                                                         for i, x in enumerate(cks)) / max(1, len(cks)), 1),
                   within_rule_pct=round(100 * sum(sum(overlap(x, y) >= 0.6 for j, y in enumerate(cks) if j != i) < NEAR_MAX
                                                   for i, x in enumerate(cks)) / max(1, len(cks)), 1),
                   max_overlap_with_examples=round(max((overlap(x, y) for x in cks for y in CHECKIN_EXAMPLES), default=0), 2),
                   all=cks)
    rep = dict(counts=dict(c), wording=wording, think_in_wait={r: dict(p50=q(v, .5), p90=q(v, .9), max=max(v) if v else None)
                                              for r, v in thinks.items()}, examples=ex)
    json.dump(rep, open(os.path.join(out, "pilot_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}, ensure_ascii=False))


def scale(out, n_total="1200"):
    """(1c): about 1,000 kept wait episodes; specs (A) 45%, (B) implicit 35%, (B) after a hesitation cue
    (no explicit request; the 11-15% premature-reply case) 20%; half GSM8K, half Dolly; P2 training sources only
    (the eval long-wait set uses held-out items: checked below); cues training-only (3 generation rounds per
    category, deduped against the eval cues and the P2 remarks); (B) check-ins chosen with checkin_ok.
    Silences: (A) 5-30 s, (B) 8-30 s, hesitation 5-30 s (both sides of the 10 s threshold)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    import rtstream.p2_build as pb
    from rtstream.p3_null_remarks import grams, norm, p2_lists
    n_total = int(n_total)
    os.makedirs(out, exist_ok=True)
    _, allr = p2_lists()
    ev = json.load(open(f"{S}/runs/rt_p3/final_tests/wait_cues.json"))
    ev_cues = [x for v in ev.values() for x in v]
    ev_src = {json.loads(l)["src"] for f in ("specs_wait.jsonl", "specs_wait_b.jsonl")
              for l in open(f"{S}/runs/rt_p3/final_tests/{f}")}
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=1)
    chat = lambda m: tok.apply_chat_template([dict(role="user", content=m)], tokenize=False, add_generation_prompt=True,  # noqa: E731
                                             enable_thinking=False)
    desc = dict(CUE_DESC, thinking_pause=CUE_DESC_P)
    ps, meta = [], []
    for cat, dsc in desc.items():
        for _ in range(3):
            ps.append(chat(CUE_ASK.format(desc=dsc)))
            meta.append(cat)
    outs = llm.generate(ps, [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1000, seed=10 + i) for i in range(len(ps))])
    cues, seen = collections.defaultdict(list), {norm(x) for x in ev_cues}
    for cat, o in zip(meta, outs):
        for x in cue_lines(o.outputs[0].text):
            nx = norm(x)
            if not nx or nx in seen or re.search(r"\d", x) or len(x) > 90:
                continue
            seen.add(nx)
            n = min(3, len(nx.split()))
            g = grams(x, n)
            if any(len(g & grams(y, n)) / len(g) >= 0.5 for y in list(allr) + ev_cues):
                continue
            cues[cat].append(x if re.search(r"[.!?…]$", x) else x + ".")
    specs = scale_specs(pb.sources(20261125), cues, ev_src, n_total, 20261125, "wait", 0)
    checkin_candidates(llm, chat, [sp for sp in specs if sp["wait_rule"] == "B"])
    json.dump(specs, open(os.path.join(out, "specs_all.json"), "w"))
    json.dump(cues, open(os.path.join(out, "train_cues.json"), "w"), indent=1)
    print(dict(specs=len(specs), cues={c: len(v) for c, v in cues.items()}, eval_overlap=sum(s["src"] in ev_src for s in specs)))
    select(out)


def checkin_candidates(llm, chat, specs):
    from vllm import SamplingParams

    ps = []
    for sp in specs:
        r2 = random.Random(f"checkin/{sp['id']}")
        ps.append(chat(CHECKIN_ASK.format(heard=sp["heard"] + (" " + sp["wait_cue"] if sp["wait_cue"] else ""),
                                          examples="\n".join("- " + x for x in r2.sample(CHECKIN_EXAMPLES, 5)))))
    outs = llm.generate(ps, SamplingParams(n=12, temperature=1.0, top_p=0.95, max_tokens=40, seed=1))
    for sp, o in zip(specs, outs, strict=True):
        sp["checkin_cands"] = [c.text.strip().strip('"').split("\n")[0].strip() for c in o.outputs]


def scale_specs(src, cues, ev_src, n_total, selection_seed, id_prefix, timing_min, *, checkin_only=False):
    """Build the existing P3 wait spec mix from local sources and cues."""
    from unittest.mock import patch

    from analysis.interaction.build_o1 import split_sentences
    from rtstream import p2_build as pb

    expl = [(c, x) for c in CUE_DESC for x in cues[c]]
    rng = random.Random(selection_seed)
    n_a, n_b = round(.45 * n_total), round(.35 * n_total)
    plan = [("A", "explicit", n_a), ("B", "implicit", n_b), ("B", "thinking_pause", n_total - n_a - n_b)]
    gs = [x for x in src["gsm8k"] if len(split_sentences(x[1])) >= 3 and f"gsm8k_train/{x[0]}" not in ev_src]
    ds = [x for x in src["dolly"] if len([r for r in x["rounds"] if r.strip()]) >= 2 and x["id"] not in ev_src]
    rng.shuffle(gs)
    rng.shuffle(ds)
    if checkin_only:
        n_total = min(n_total, len(gs) + len(ds))
        implicit = round(n_total * .35 / .55)
        plan = [("B", "implicit", implicit), ("B", "thinking_pause", n_total - implicit)]
        dolly_count = min(len(ds), n_total // 2)
        gsm_count = min(len(gs), n_total - dolly_count)
        task_order = ["gsm8k"] * gsm_count + ["dolly"] * (n_total - gsm_count)
        rng.shuffle(task_order)
    gi = di = 0
    specs = []
    for rule, kind, n in plan:
        for j in range(n):
            task = task_order[len(specs)] if checkin_only else ("gsm8k" if j % 2 == 0 else "dolly")
            if task == "gsm8k":
                i, q, gold = gs[gi % len(gs)]
                gi += 1
                segs = split_sentences(q)
                mid = max(1, len(segs) // 2)
                head, rest = " ".join(segs[:mid]), " ".join(segs[mid:])
            else:
                item = ds[di % len(ds)]
                di += 1
                rounds = [r.strip() for r in item["rounds"] if r.strip()]
                head, rest = rounds[0], " ".join(rounds[1:])
            lo = 8 if kind == "implicit" else 5
            if rule == "B":
                lo = max(lo, timing_min)
            secs = round(rng.uniform(lo, 30), 1)
            if kind == "explicit":
                cat, cue = rng.choice(expl)
            elif kind == "thinking_pause":
                cat, cue = "thinking_pause", rng.choice(cues["thinking_pause"])
            else:
                cat, cue = "implicit", None
            head2 = head + (" " + cue if cue else "")
            k = len(specs)
            form = ("speech", rng.choice(["slow", "mid", "fast"]), "ontime")
            if task == "gsm8k":
                with patch.object(pb, "input_form", lambda _rng: form):
                    sp = pb.make_spec("gsm8k", (i, head2 + " " + rest, gold), random.Random(f"ws/{k}"), k)
                sp["filler_until_word"] = len(head2.split())
            else:
                with patch.object(pb, "input_form", lambda _rng: form):
                    sp = pb.make_spec("dolly", dict(item, rounds=[head2] + rounds[1:]), random.Random(f"ws/{k}"), k)
            sp.update(id=f"{id_prefix}_{rule}/{kind}/{k}", early=False, long_wait=dict(after_char=len(head2), seconds=secs),
                      wait_cat=cat, wait_rule=rule, wait_kind=kind, wait_cue=cue, heard=head)
            specs.append(sp)
    return specs


def select(out):
    """(CPU) choose each (B) spec's check-in from its candidates with checkin_ok (RT_CHECKIN_NEAR_MAX); specs without
    one are dropped -> OUT/specs.json"""
    specs = json.load(open(os.path.join(out, "specs_all.json")))
    chosen, why = [], collections.Counter()
    for sp in specs:
        if sp["wait_rule"] != "B":
            continue
        sp["checkin_text"] = None
        req = sp["heard"] + " " + sp.get("text", "")
        for x in sp["checkin_cands"]:
            w = checkin_ok(x, req, chosen)
            why[w or "ok"] += 1
            if w is None:
                sp["checkin_text"] = x
                chosen.append(x)
                break
    specs = [sp for sp in specs if not (sp["wait_rule"] == "B" and sp["checkin_text"] is None)]
    json.dump(specs, open(os.path.join(out, "specs.json"), "w"))
    print(dict(near_max=NEAR_MAX, specs=len(specs), by=dict(collections.Counter(s["wait_kind"] for s in specs)),
               checkin_candidates=dict(why), exact_distinct=len({x.lower() for x in chosen}), n_checkins=len(chosen)))


def split(out, wide="20"):
    """(CPU) the shards for generation: strict = all (A) + the (B) specs that get a check-in under the rule
    (NEAR_MAX 3); extra = the further (B) specs that get one under NEAR_MAX = WIDE, chosen after the strict ones (the
    strict set does not change). Writes OUT/specs_strict.json, OUT/specs_extra.json"""
    specs = json.load(open(os.path.join(out, "specs_all.json")))

    def pick(sps, chosen, near):
        got = {}
        for sp in sps:
            req = sp["heard"] + " " + sp.get("text", "")
            for x in sp["checkin_cands"]:
                if checkin_ok(x, req, chosen) is None and sum(overlap(x, y) >= 0.6 for y in chosen) < near:
                    got[sp["id"]] = x
                    chosen.append(x)
                    break
        return got

    global NEAR_MAX
    bs = [sp for sp in specs if sp["wait_rule"] == "B"]
    chosen = []
    NEAR_MAX = 3
    strict = pick(bs, chosen, 3)
    NEAR_MAX = int(wide)
    extra = pick([sp for sp in bs if sp["id"] not in strict], chosen, int(wide))
    out_s, out_e = [], []
    for sp in specs:
        sp = {k: v for k, v in sp.items() if k != "checkin_cands"}
        if sp["wait_rule"] == "A":
            out_s.append(sp)
        elif sp["id"] in strict:
            out_s.append(dict(sp, checkin_text=strict[sp["id"]], checkin_set="strict"))
        elif sp["id"] in extra:
            out_e.append(dict(sp, checkin_text=extra[sp["id"]], checkin_set=f"near{wide}"))
    json.dump(out_s, open(os.path.join(out, "specs_strict.json"), "w"))
    json.dump(out_e, open(os.path.join(out, "specs_extra.json"), "w"))
    print(dict(strict=len(out_s), strict_by=dict(collections.Counter(x["wait_kind"] for x in out_s)), extra=len(out_e),
               extra_by=dict(collections.Counter(x["wait_kind"] for x in out_e)),
               exact_distinct=len({x.lower() for x in chosen}), checkins=len(chosen)))


REGISTER_BAD = re.compile(r"repeat|clarif|anything else|need anything|help with|can i help|assist", re.I)


def blocked(out):
    """check-ins a reader rejected for register (OUT/reader_out_*.json, calm and patient)"""
    import glob
    b = set()
    for f in glob.glob(os.path.join(out, "reader_out_*.json")):
        b |= set(json.load(open(f))["reject"])
    return b


def checkin_of(d, tok):
    r_id, e_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    w = d["spec"].get("wait_window")
    s0, s1 = int(w[0] * 50 + 0.999), int(w[1] * 50 + 0.999)
    cur = None
    for t, ro, k, ck in zip(d["ids"], d["roles"], d["kinds"], d["clock_at"]):
        if ro != "model":
            continue
        if t == r_id and s0 <= ck < s1:
            cur = []
        elif t == e_id and cur is not None:
            return tok.decode(cur).strip()
        elif cur is not None and k == "reply":
            cur.append(t)
    return None


def opener(x):
    return " ".join(w.strip(".,!?;:\"'—–-").lower().replace("\u2019", "'") for w in x.split()[:2])


def final_select(eps, tok, cap=0.15, bad=frozenset()):
    """(B) check-ins in a calm, patient register: drop service / closing offers (REGISTER_BAD); no
    2-word opener above cap of all (B) check-ins (the excess dropped in sha256(spec id) order). Returns kept, report"""
    import hashlib
    c = collections.Counter()
    ck = {}
    keep = []
    for d in eps:
        if d["spec"]["wait_rule"] != "B":
            keep.append(d)
            continue
        x = checkin_of(d, tok)
        if x is not None and (REGISTER_BAD.search(x) or x in bad):
            c["register_dropped"] += 1
            continue
        ck[d["spec"]["id"]] = x
        keep.append(d)
    with_ck = [d for d in keep if ck.get(d["spec"]["id"])]
    by = collections.defaultdict(list)
    for d in with_ck:
        by[opener(ck[d["spec"]["id"]])].append(d)
    lim = int(cap * len(with_ck))
    while True:                                   # the cap holds on the final set (iterate)
        n_fin = sum(min(len(ds), lim) for ds in by.values())
        if lim <= cap * n_fin:
            break
        lim -= 1
    drop = set()
    for op, ds in by.items():
        if len(ds) > lim:
            ds = sorted(ds, key=lambda d: hashlib.sha256(d["spec"]["id"].encode()).hexdigest())
            drop |= {d["spec"]["id"] for d in ds[lim:]}
            c[f"opener_dropped:{op}"] = len(ds) - lim
    keep = [d for d in keep if d["spec"]["id"] not in drop]
    final = [ck[d["spec"]["id"]] for d in keep if ck.get(d["spec"]["id"])]
    dist = collections.Counter(opener(x) for x in final)
    rep = dict(dropped=dict(c), b_checkins=len(final), opener_cap=lim,
               openers_top={k: f"{v} ({100 * v / max(1, len(final)):.1f}%)" for k, v in dist.most_common(12)},
               sample10=random.Random(20261123).sample(final, min(10, len(final))))
    return keep, rep


def more_cands(out):
    """(GPU) (register / opener cap): 12 more candidates per (B) spec from a prompt that asks for a
    calm, patient check-in that does not start with "You" or "Are" -> OUT/specs_all2.json (checkin_cands2)"""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    specs = json.load(open(os.path.join(out, "specs_all.json")))
    tok = AutoTokenizer.from_pretrained(T8, **rtpaths.hf_kwargs(T8))
    llm = load_vllm(LLM, T8, gpu_memory_utilization=0.5, max_model_len=4096, seed=2)
    chat = lambda m: tok.apply_chat_template([dict(role="user", content=m)], tokenize=False, add_generation_prompt=True,  # noqa: E731
                                             enable_thinking=False)
    extra = (" Sound calm and patient. Do not start the sentence with \"You\" or \"Are\". Do not offer a service "
             "or close the conversation.")
    bs = [sp for sp in specs if sp["wait_rule"] == "B"]
    ps = []
    for sp in bs:
        r2 = random.Random(f"checkin2/{sp['id']}")
        ps.append(chat(CHECKIN_ASK.replace("Write only the sentence.", extra.strip() + " Write only the sentence.").format(
            heard=sp["heard"] + (" " + sp["wait_cue"] if sp.get("wait_cue") else ""),
            examples="\n".join("- " + x for x in r2.sample(CHECKIN_EXAMPLES, 5)))))
    outs = llm.generate(ps, SamplingParams(n=12, temperature=1.0, top_p=0.95, max_tokens=40, seed=2))
    for sp, o in zip(bs, outs):
        sp["checkin_cands2"] = [c.text.strip().strip('"').split("\n")[0].strip() for c in o.outputs]
    json.dump(specs, open(os.path.join(out, "specs_all2.json"), "w"))
    print("more candidates for", len(bs), "(B) specs")


def reselect(out, cap=0.15):
    """(CPU) the final (B) check-ins: register filter, checkin_ok (near-duplicate cap RT_CHECKIN_NEAR_MAX), and no
    2-word opener above cap of the final set (iterated). The text already generated is preferred (its episode is
    kept); then the first candidates, then the second round. -> OUT/specs_B_final.json, OUT/specs_B_regen.json (the
    (B) specs whose check-in is new or changed: to generate)"""
    specs = json.load(open(os.path.join(out, "specs_all2.json")))
    bs = [sp for sp in specs if sp["wait_rule"] == "B"]
    old = {sp["id"]: sp["checkin_text"] for f in ("specs_strict.json", "specs_extra.json")
           for sp in json.load(open(os.path.join(out, f))) if sp.get("checkin_text")}
    bad = blocked(out)
    read_only = os.environ.get("RT_CHECKIN_READ_ONLY") == "1"      # only texts a reader has seen and accepted
    import glob
    read = {x for f in glob.glob(os.path.join(out, "reader_in_[0-9]*.json")) for x in json.load(open(f))}
    lim = 150
    while True:
        chosen, oc, got = [], collections.Counter(), {}
        for sp in bs:
            req = sp["heard"] + " " + sp.get("text", "")
            for x in ([old[sp["id"]]] if sp["id"] in old else []) + sp["checkin_cands"] + sp.get("checkin_cands2", []):
                if REGISTER_BAD.search(x) or x in bad or oc[opener(x)] >= lim or (read_only and x not in read):
                    continue
                if checkin_ok(x, req, chosen) is None:
                    got[sp["id"]] = x
                    chosen.append(x)
                    oc[opener(x)] += 1
                    break
        if max(oc.values()) <= cap * len(got) or lim <= 5:
            break
        lim -= 2
    fin, regen = [], []
    for sp in bs:
        if sp["id"] not in got:
            continue
        sp2 = {k: v for k, v in sp.items() if not k.startswith("checkin_cands")}
        sp2["checkin_text"] = got[sp["id"]]
        fin.append(sp2)
        if old.get(sp["id"]) != got[sp["id"]]:
            regen.append(sp2)
    json.dump(fin, open(os.path.join(out, "specs_B_final.json"), "w"))
    json.dump(sorted({sp["checkin_text"] for sp in fin} - bad), open(os.path.join(out, "reader_in_next.json"), "w"),
              indent=0, ensure_ascii=False)
    json.dump(regen, open(os.path.join(out, "specs_B_regen.json"), "w"))
    n = len(got)
    print(json.dumps(dict(opener_limit=lim, b_with_checkin=n, unchanged=n - len(regen), regen=len(regen),
                          by_kind=dict(collections.Counter(sp["wait_kind"] for sp in fin)),
                          openers={k: f"{v} ({100 * v / n:.1f}%)" for k, v in oc.most_common(10)}), ensure_ascii=False))


def build_mix(report_dir, dirs, base="A8fullbranchchat"):
    """(1d) runs/rt_p3/data/{base}wait.jsonl: the {base} examples plus the kept wait episodes of DIRS (comma list of
    shard dirs with kept.jsonl) after final_select, in the example format of rtstream.p3_data.build; mask test"""
    from transformers import AutoTokenizer

    from .p3_data import labels
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    D = f"{S}/runs/rt_p3/data"
    eps = [json.loads(l) for dd in dirs.split(",") for l in open(os.path.join(dd, "kept.jsonl"))]
    # (B): only episodes whose check-in is the final (reader-accepted, opener-capped) choice for their spec
    W = os.path.join(S, "runs/rt_p3/wait_scale2")
    fin = {sp["id"]: sp["checkin_text"] for sp in json.load(open(os.path.join(W, "specs_B_final.json")))}
    n0 = len(eps)
    eps = [d for d in eps if d["spec"]["wait_rule"] != "B" or fin.get(d["spec"]["id"]) == d["spec"].get("checkin_text")]
    seen = set()
    eps = [d for d in eps if not (d["spec"]["id"] in seen or seen.add(d["spec"]["id"]))]
    print("episodes", n0, "after the final check-in choice", len(eps))
    eps, sel = final_select(eps, tok, bad=blocked(W))
    main = open(os.path.join(D, f"{base}.jsonl")).readlines()
    ex, fails = [], collections.Counter()
    for d in eps:
        model = [1 if r == "model" else 0 for r in d["roles"]]
        e = dict(id=d["spec"]["id"], task="wait_" + (d["spec"].get("wait_kind") or d["spec"]["wait_rule"]), set="wait",
                 round=d["spec"].get("round", 0), input_ids=d["ids"], model=model, prompt_len=d["prompt_len"])
        lab = labels(e["input_ids"], e["model"])
        if sum(x != -100 for x in lab) != sum(model[1:]):
            fails["label_count"] += 1
        if len(e["input_ids"]) > 5120:
            fails["too_long"] += 1
            continue
        ex.append(e)
    path = os.path.join(D, f"{base}wait.jsonl")
    with open(path, "w") as fo:
        fo.writelines(main)
        for e in ex:
            fo.write(json.dumps(e) + "\n")
    rep = dict(main=len(main), wait=len(ex), share=round(len(ex) / (len(ex) + len(main)), 3),
               by_task=dict(collections.Counter(e["task"] for e in ex)), mask_fails=dict(fails), file=path,
               max_len=max(len(e["input_ids"]) for e in ex), select=sel)
    json.dump(rep, open(os.path.join(report_dir, "mix_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    {"prep": prep, "analyze": analyze, "scale": scale, "select": select, "split": split, "more_cands": more_cands, "reselect": reselect,
     "build_mix": build_mix}[sys.argv[1]](*sys.argv[2:])
