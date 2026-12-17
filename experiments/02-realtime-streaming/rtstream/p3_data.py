"""P3 SFT data : the kept P2 episodes of an arm as training examples, and the mask test.

Arms:
  A8       Qwen3-8B episodes on the 5,779 spec ids shared by the 8B kept set (agg_v9_8b/kept_*) and the control
           selection (agg_v9_1p7b/train_select_*)
  A17      the 1.7B control episodes on the same ids
  A8full   all kept agg_v9 8B episodes (14,916)
The episode per id is the one the agg_v9 scripts kept: corr from {set}_sNN_corr_clean (agg_v9.py), gsm8k / null from
agg_v8_relayout_{set}/{set}_sNN_math_clean (agg_v8), dolly from {set}_sNN_dolly_clean with the 8B early repair merged
for shards 0-7 (dolly_final.py; Dolly rules on; the fact filter is in the id list). Candidates in the same order, the
first that passes p2_filter.accept.
Example: input_ids = the episode's ids (the 23-token chat prompt, then the event stream); model = 1 where the token
was written by the model (roles == "model": thinking, reply and the 13 model markers), else 0. Loss: labels are
pre-shifted (labels[i] = input_ids[i + 1] if model[i + 1] else -100; smodel.model.token_loss), see labels.
Usage (vLLM venv, CPU): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1 RT_ARM=A
    PYTHONPATH=. python -m rtstream.p3_data build OUT_DIR
    PYTHONPATH=. python -m rtstream.p3_data check OUT_DIR [--max_len 4096]     (the mask test; exit 1 on any failure)
    PYTHONPATH=. python -m rtstream.p3_data branch OUT_DIR / check_branch OUT_DIR  (A8 + recovery branches)
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import collections
import hashlib
import json
import os
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
TASKS = ("corr", "gsm8k", "null", "dolly")
MODEL_MARKERS = ("<|rt_t|>", "<|rt_r|>", "<|rt_sleep|>", "<|rt_end|>") + tuple(f"<|rt_sleep_{k}|>" for k in (1, 2, 3, 5, 8, 12, 16, 25, 40))
ENV_PREFIXES = ("<|rt_in_", "<|rt_wake_", "<|rt_now_")


def labels(input_ids: list[int], model: list[int]) -> list[int]:
    """Pre-shifted labels: position i predicts token i + 1, which carries loss only if the model wrote it."""
    n = len(input_ids)
    return [input_ids[i + 1] if i + 1 < n and model[i + 1] else -100 for i in range(n)]


from .jsonl_io import open_jsonl  # noqa: E402


def ids_of(path):
    return {x.strip() for x in open(path) if x.strip()}


def arm_ids():
    k8 = {t: ids_of(f"{F}/agg_v9_8b/kept_{t}.txt") for t in TASKS}
    sel = {t: ids_of(f"{F}/agg_v9_1p7b/train_select_{t}.txt") for t in TASKS}
    shared = {t: k8[t] & sel[t] for t in TASKS}
    return dict(A8=("8b", shared), A17=("1p7b", shared), A8full=("8b", k8))


def episodes_for(set_, task, want, tok):
    """{spec id: the kept episode} for the ids in want."""
    import rtstream.p2_filter as pf
    out = {}
    rep = collections.defaultdict(list)
    if task == "dolly" and set_ == "8b":
        for l in open_jsonl(f"{F}/repair_dolly_s00_07_early_clean/episodes.jsonl"):
            d = json.loads(l)
            if d["spec"]["id"] in want:
                rep[d["spec"]["id"]].append(d)
    for s in range(16):
        if task == "corr":
            path = f"{F}/{set_}_s{s:02d}_corr_clean/episodes.jsonl"
        elif task in ("gsm8k", "null"):
            path = f"{F}/agg_v8_relayout_{set_}/{set_}_s{s:02d}_math_clean/episodes.jsonl"
        else:
            path = f"{F}/{set_}_s{s:02d}_dolly_clean/episodes.jsonl"
        eps = collections.defaultdict(list)
        for l in open_jsonl(path):
            d = json.loads(l)
            sid = d["spec"]["id"]
            if sid in want and d["spec"]["task"] == task and sid not in out:
                eps[sid].append(d)
        for sid, ds in eps.items():
            use = rep[sid] if (task == "dolly" and set_ == "8b" and s < 8 and sid in rep) else ds
            if task == "dolly":
                key = lambda d: ((d.get("resume") or {}).get("fallback", False),  # noqa: E731
                                 (d.get("resume") or {}).get("attempt", d["spec"].get("round", 0)))
            else:
                key = lambda d: d["spec"].get("round", 0)  # noqa: E731
            k = next((d for d in sorted(use, key=key) if pf.accept(d, tok)), None)
            if k is not None:
                out[sid] = k
    return out


def build(out_dir):
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    cache = {}
    for arm, (set_, ids) in arm_ids().items():
        c = collections.Counter()
        path = os.path.join(out_dir, f"{arm}.jsonl")
        h = hashlib.sha256()
        with open(path, "w") as fo:
            for task in TASKS:
                key = (set_, task, frozenset(ids[task]))
                if key not in cache:
                    cache[key] = episodes_for(set_, task, ids[task], tok)
                eps = cache[key]
                c[f"{task}_wanted"] = len(ids[task])
                c[f"{task}_found"] = len(eps)
                for sid in sorted(eps):
                    d = eps[sid]
                    model = [1 if r == "model" else 0 for r in d["roles"]]
                    ex = dict(id=sid, task=task, set=set_, round=d["spec"].get("round", 0),
                              attempt=(d.get("resume") or {}).get("attempt"), input_ids=d["ids"], model=model,
                              prompt_len=d["prompt_len"])
                    line = json.dumps(ex)
                    fo.write(line + "\n")
                    h.update(line.encode())
                    c["examples"] += 1
                    c["tokens"] += len(d["ids"])
                    c["model_tokens"] += sum(model)
        manifest[arm] = dict(counts=dict(c), sha256=h.hexdigest(), file=path)
        print(arm, json.dumps(manifest[arm]["counts"]), flush=True)
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)


def short_branch_timers(delay_ticks: int) -> list[int]:
    """Use as many three-tick timers as possible and a short timer for any remainder."""
    if type(delay_ticks) is not int or delay_ticks < 1:
        raise ValueError("delay_ticks must be a positive integer")
    groups, rem = divmod(delay_ticks, 3)
    return [3] * groups + ([rem] if rem else [])


def short_branch_sleep(ids, delay_ticks: int) -> tuple[list[int], int]:
    from .format import STEPS_PER_TICK

    timers = short_branch_timers(delay_ticks)
    tokens = [tid for k in timers for tid in (ids.sleep_k[k], ids.wake_k[k])]
    # Machine.on_model writes the sleep token before starting the timer.
    return tokens, delay_ticks * STEPS_PER_TICK + len(timers)


def branch_of(d, tok, delay_s: int | None = None, *, delay_ticks: int | None = None):
    """A recovery branch : the model sleeps through its opening o (the first [r] at or after the
    input end) in [sleep 5] steps for delay_s seconds, wakes (<wake 5>), then opens and gives the same reply. The
    branch ends at the reply's [/], or before the first environment token inside the reply (events anchored to the
    reply would arrive at other times). Loss only on the late [r] and the reply (the prefix is trained in the main
    example; the sleeps past the end are never taught). None if not eligible: no opening after the end, an early
    opening before the end (it already teaches waiting; negative control), or an event arriving before the late
    opening (causal: nothing may arrive in the branch). `delay_ticks` opts into short timers and checks
    causality at the exact machine clock, including the decode step for each inserted sleep token."""
    if (delay_s is None) == (delay_ticks is None):
        raise ValueError("specify exactly one of delay_s and delay_ticks")
    c = tok.convert_tokens_to_ids
    R, END, SL5, WK5 = c("<|rt_r|>"), c("<|rt_end|>"), c("<|rt_sleep_5|>"), c("<|rt_wake_5|>")
    SLEEPS = {i for t, i in tok.get_added_vocab().items() if t.startswith("<|rt_sleep")}
    ie = d.get("input_end")
    if ie is None:
        return None, "no_input_end"
    ids, roles, clock = d["ids"], d["roles"], d["clock_at"]
    opens = [i for i, (t, r) in enumerate(zip(ids, roles)) if r == "model" and t == R]
    if any(clock[i] < ie for i in opens):
        return None, "early_opening"
    o = next((i for i in opens if clock[i] >= ie), None)
    if o is None:
        return None, "no_opening"
    if delay_ticks is None:
        sleep = [SL5, WK5] * delay_s
        delay_steps = delay_s * 50
        timing = dict(delay_s=delay_s)
    else:
        from .format import Ids, STEPS_PER_TICK

        sleep, delay_steps = short_branch_sleep(Ids.of(tok), delay_ticks)
        timing = dict(delay_s=delay_ticks * STEPS_PER_TICK / 50, delay_ticks=delay_ticks, delay_steps=delay_steps)
    late = clock[o] + delay_steps
    if any(a[1] != 0 and a[0] <= late for a in d["arrivals"]):
        return None, "event_before_late_opening"
    j, end_kind = o + 1, None
    while j < len(ids):
        if roles[j] != "model":
            end_kind = "env_in_reply"
            break
        if ids[j] == END:
            j += 1
            end_kind = "closed"
            break
        if ids[j] in SLEEPS:
            end_kind = "sleep_in_reply"         # a pause inside the reply: the branch ends before it (no sleep is
            break                               # ever a target in a branch)
        j += 1
    reply = ids[o + 1:j]
    if not [t for t in reply if t != END]:
        return None, "empty_reply"
    pre = ids[:o]
    seq = pre + sleep + [R] + reply
    model = [0] * (len(pre) + len(sleep)) + [1] * (1 + len(reply))
    return dict(input_ids=seq, model=model, prompt_len=d["prompt_len"], branch=dict(timing, o=o,
                end=end_kind or "episode_end")), "ok"


def build_branches(out_dir, arm="A8", frac=0.3, seed=20261122):
    """OUT_DIR/{arm}branch.jsonl: the arm's examples plus recovery branches for about frac of its episodes (chosen
    at random among the eligible; delay 1 or 2 s, drawn per branch)."""
    import random
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    set_, ids = arm_ids()[arm]
    rng = random.Random(seed)
    c = collections.Counter()
    elig = []
    for task in TASKS:
        eps = episodes_for(set_, task, ids[task], tok)
        for sid in sorted(eps):
            d = eps[sid]
            delay = rng.choice([1, 2])
            b, why = branch_of(d, tok, delay)
            c[f"{task}:{why}"] += 1
            if b is not None:
                elig.append((task, sid, b))
    n_total = sum(len(v) for v in ids.values())
    want = min(len(elig), round(frac * n_total))
    rng.shuffle(elig)
    pick = elig[:want]
    out = os.path.join(out_dir, f"{arm}branch.jsonl")
    with open(out, "w") as fo:
        for l in open(os.path.join(out_dir, f"{arm}.jsonl")):
            fo.write(l)
        for task, sid, b in pick:
            fo.write(json.dumps(dict(id=sid + "#branch", task=task, set=set_, **b)) + "\n")
    rep = dict(episodes=n_total, eligible=len(elig), branches=len(pick), branch_share=round(len(pick) / n_total, 3),
               by_task=dict(collections.Counter(t for t, _, _ in pick)),
               delay=dict(collections.Counter(b["branch"]["delay_s"] for _, _, b in pick)),
               end=dict(collections.Counter(b["branch"]["end"] for _, _, b in pick)), reasons=dict(c))
    json.dump(rep, open(os.path.join(out_dir, f"{arm}branch_report.json"), "w"), indent=1)
    print(json.dumps(rep))


def check_branches(out_dir, arm="A8"):
    """Mask test for the branch examples: labels only on the late [r] and the reply; no sleep, wake, env or prefix
    token is a target; the branch keeps the main example's prefix exactly."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    c = tok.convert_tokens_to_ids
    R, SL5, WK5 = c("<|rt_r|>"), c("<|rt_sleep_5|>"), c("<|rt_wake_5|>")
    env_ids = {i for t, i in tok.get_added_vocab().items() if t.startswith(ENV_PREFIXES)}
    main = {}
    fails, n = collections.Counter(), collections.Counter()
    for l in open(os.path.join(out_dir, f"{arm}branch.jsonl")):
        ex = json.loads(l)
        if "branch" not in ex:
            main[ex["id"]] = ex
            n["main"] += 1
            continue
        n["branch"] += 1
        ids, m, b = ex["input_ids"], ex["model"], ex["branch"]
        lab = labels(ids, m)
        o, k = b["o"], b["delay_s"]
        tg = [(i + 1, x) for i, x in enumerate(lab) if x != -100]
        if not tg or tg[0][0] != o + 2 * k or ids[tg[0][0]] != R:
            fails["first_label_not_late_r"] += 1
        if any(x in (SL5, WK5) or x in env_ids for _, x in tg):
            fails["sleep_wake_env_label"] += 1
        if any(p < o + 2 * k for p, _ in tg):
            fails["prefix_label"] += 1
        if ids[o:o + 2 * k] != [SL5, WK5] * k:
            fails["sleep_block"] += 1
        mm = main.get(ex["id"].split("#")[0])
        if mm is None or mm["input_ids"][:o] != ids[:o]:
            fails["prefix_differs"] += 1
        n["labels"] += len(tg)
    print("branch mask test:", dict(n), "PASS" if not fails else f"FAIL {dict(fails)}")
    return not fails


def check(out_dir, max_len=4096):
    """The mask test (review): every label is a model-written token, every model-written token
    after position 0 is a label, no environment marker or prompt token is a label, the labelled text decodes to the
    model streams, and the training collate keeps the labels unchanged."""
    import torch
    from transformers import AutoTokenizer

    from smodel.masks import single_collate
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    env_ids = {i for t, i in tok.get_added_vocab().items() if t.startswith(ENV_PREFIXES)}
    model_marker_ids = {tok.convert_tokens_to_ids(t) for t in MODEL_MARKERS}
    assert len(env_ids) == 29 and len(model_marker_ids) == 13, (len(env_ids), len(model_marker_ids))
    fails = collections.Counter()
    res = {}
    for arm in ("A8", "A17", "A8full"):
        c = collections.Counter()
        batch = []
        for l in open(os.path.join(out_dir, f"{arm}.jsonl")):
            ex = json.loads(l)
            ids, m, pl = ex["input_ids"], ex["model"], ex["prompt_len"]
            lab = labels(ids, m)
            c["examples"] += 1
            n_lab = sum(x != -100 for x in lab)
            c["labels"] += n_lab
            if n_lab != sum(m[1:]):
                fails["label_count"] += 1
            for i, x in enumerate(lab):
                if x == -100:
                    continue
                if not m[i + 1] or x != ids[i + 1]:
                    fails["label_not_model"] += 1
                if x in env_ids:
                    fails["env_marker_label"] += 1
                if i + 1 < pl:
                    fails["prompt_label"] += 1
            if any(m[:pl]):
                fails["model_in_prompt"] += 1
            if sum(x in env_ids for x, mm in zip(ids, m) if mm):
                fails["env_marker_written_by_model"] += 1
            # the labelled tokens decode to the model's own stream (spot check, every 50th example)
            if c["examples"] % 50 == 1:
                a = tok.decode([x for x in lab if x != -100])
                b = tok.decode([x for x, mm in zip(ids[1:], m[1:]) if mm])
                if a != b:
                    fails["decode_mismatch"] += 1
                c["decode_checked"] += 1
            if len(ids) > max_len:
                c["over_max_len"] += 1
            if len(batch) < 8:
                batch.append(dict(input_ids=ids, labels=lab))
        coll = single_collate(batch, tok.pad_token_id)
        for b, s in enumerate(batch):
            n = len(s["input_ids"])
            if not torch.equal(coll["labels"][b, :n], torch.tensor(s["labels"])) or (coll["labels"][b, n:] != -100).any():
                fails["collate_labels"] += 1
        res[arm] = dict(c)
        print(arm, json.dumps(dict(c)), flush=True)
    res["fails"] = dict(fails)
    json.dump(res, open(os.path.join(out_dir, "mask_test.json"), "w"), indent=1)
    print("mask test:", "PASS" if not fails else f"FAIL {dict(fails)}")
    return not fails


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "branch":
        build_branches(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "A8")
    elif sys.argv[1] == "check_branch":
        sys.exit(0 if check_branches(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "A8") else 1)
    else:
        ml = int(sys.argv[sys.argv.index("--max_len") + 1]) if "--max_len" in sys.argv else 4096
        sys.exit(0 if check(sys.argv[2], ml) else 1)
