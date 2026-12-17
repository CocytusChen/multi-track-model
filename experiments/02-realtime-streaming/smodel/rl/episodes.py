"""Layout E episodes: specs from CF groups, a batched vLLM runner, answers and the reward J (stage0_design.md §4).

Shared by the eval (smodel.eval.cf_eval) and the RL loop (smodel.rl.worker / smodel.rl.grpo). No torch at import
time, so it runs in both venvs.

Episode spec (dict):
  eid        unique id; group: CF group id; branch: branch src ("real" / "q" / "perturb"); bidx: branch index
  sys        system prompt or None; user_prefix: fixed text prepended to the first user round (L2s prompt matching)
  rounds     user texts, one per round; the last one carries END_MARK
  split      number of rounds that belong to the shared prefix (x<=p)
  a_tgt      the frozen base model's full-input answer on this branch; gold: chain / dataset gold or None
  L_ref      the base model's full-input answer length in tokens (latency normaliser)

Runner (voluntary yield, layout E): per round, feed "<|im_start|>user\\n{x}<|im_end|>\\n<|im_start|>assistant\\n" and
sample one assistant turn until <|im_end|> (cap max_round / max_final tokens; a capped turn is closed with a forced
<|im_end|> and counted as truncated). E-b: `budget` caps every non-final round at budget[r] tokens (preemption).
Results keep the full token sequence and the mask of policy-sampled tokens (for the RL loss).
"""

from __future__ import annotations

import os
import random
import re

from smodel.render_event import END_MARK, NR_CLAUSE, system_text

THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def split_turn(text: str) -> tuple[str, str]:
    """(think, out) of one generated assistant turn; a turn cut inside its think block is all thinking."""
    m = THINK_RE.match(text)
    if m:
        return m.group(1).strip(), text[m.end():].strip()
    if text.lstrip().startswith("<think>"):
        return text.lstrip()[len("<think>"):].strip(), ""
    return "", text.strip()


NUMV = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_number(x: str | None) -> float | None:
    """Numeric value of an answer payload ("$1,250", "\\boxed{18}", "18 dollars"): the last number in it."""
    if x is None:
        return None
    m = NUMV.findall(x.replace("\\!", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def norm_qa(s: str) -> str:
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def same_answer(x: str | None, y, task: str = "gsm8k") -> bool:
    """gsm8k: numeric equality (non-numeric payloads by normalised string); squad: containment or token F1 >= 0.5
    after SQuAD normalisation. y may be a list of acceptable answers (SQuAD gold)."""
    if isinstance(y, list):
        return any(same_answer(x, v, task) for v in y)
    if x is None or y is None:
        return False
    if task == "squad":  # free-form answers: containment or token F1 >= 0.5 (SQuAD normalisation)
        a, b = norm_qa(x).split(), norm_qa(y).split()
        if not a or not b:
            return False
        sa, sb = " " + " ".join(a) + " ", " " + " ".join(b) + " "
        if sa in sb or sb in sa:
            return True
        common = sum(min(a.count(w), b.count(w)) for w in set(a))
        if common == 0:
            return False
        pr, rc = common / len(a), common / len(b)
        return 2 * pr * rc / (pr + rc) >= 0.5
    a, b = to_number(x), to_number(y)
    if a is not None and b is not None:
        return abs(a - b) < 1e-6
    return re.sub(r"\s+", "", x.lower()) == re.sub(r"\s+", "", y.lower())


SQUAD_LABEL = re.compile(r"\*\*\s*(?:final\s+)?answer\s*:?\s*\*\*\s*:?\s*([^\n]+)", re.I)
ANS_FALLBACK = re.compile(r"(?i)answer[^0-9\-$]{0,40}\$?(-?\d[\d,]*(?:\.\d+)?)")


def stream_answer(outs: list[str], task: str = "gsm8k") -> str | None:
    """The episode's answer, from the output stream only (thinking is not an answer).
    gsm8k: the last answer statement (rescore_last.last_payload); else the last "answer ... N" phrase
    ("**Answer:** Janet makes **$126**"). squad: the last "answer is X" style statement (eval.latency); else the first
    bold span; else the last non-empty output line."""
    text = "\n".join(o for o in outs if o)
    if task == "squad":
        # label-aware : "**Answer:** X" gives X, not the label. On the pause-suite SQuAD rows of b2p and
        # B3b this changes nothing (0.0); on qfirst it adds 1.0-2.3
        lab = SQUAD_LABEL.findall(text)
        if lab:
            return lab[-1].strip().strip("*").strip() or None
        from smodel.eval.latency import extract_answer
        a = extract_answer(text)
        if a is None:
            bold = re.findall(r"\*\*([^*]{1,80})\*\*", text)
            lines = [l for l in text.splitlines() if l.strip()]
            a = bold[0] if bold else (lines[-1] if lines else None)
        return a.strip().strip("*").strip() if a else None
    from analysis.interaction.rescore_last import last_payload
    p = last_payload(text)
    if p is not None:
        return p
    m = ANS_FALLBACK.findall(text)
    return m[-1] if m else None


def answer_prefix_index(pieces: list[str], ans: str | None, task: str = "gsm8k", step: int = 8, *,
                        matches=None) -> int | None:
    """The P1 answer-time rule (analysis/exp02/p1_baselines.py), shared (B2, review 26 Nov): the index of the piece
    (a reply token's text) that completes the answer statement, i.e. the shortest prefix whose stream_answer equals ans
    (same_answer, so formatting differences do not matter). A number restated from the question is not an answer
    statement, so it does not stop the clock (the old rule took the first occurrence of the answer number anywhere).
    None if no prefix gives ans. A caller with a different answer detector can supply matches(text)."""
    if ans is None or not pieces:
        return None

    def hit(j):
        text = "".join(pieces[:j])
        if matches is not None:
            return matches(text)
        a = stream_answer([text], task)
        return a is not None and (a == ans or bool(same_answer(a, ans, task)))
    n = len(pieces)
    j = step
    while j < n + step:
        if hit(min(j, n)):
            for jj in range(max(1, j - step + 1), min(j, n) + 1):
                if hit(jj):
                    return jj - 1
        j += step
    return None


def completing_round(res: dict, group: dict | None) -> int:
    """Index of the round that completes the question (the claims.py rule): endq and O3 (after-answer) groups, round
    p - 1 (0-based; the question is complete before the event rounds); plain math and mid, the last round."""
    g = group or {}
    if g.get("op") in ("o1_endq", "null_endq", "o3", "null_o3") or g.get("pos") == "endq":  # T7 eval groups: pos
        return group["p"] - 1
    return res["n_rounds"] - 1


def retracted(res: dict, group: dict | None) -> bool:
    """An explicit answer statement (analysis.sa.claims.explicit, the fixed detector) in a round before the
    question-completing round whose value differs from the episode's final answer."""
    from analysis.sa.claims import explicit
    task = res.get("task", "gsm8k")
    for t in res["turns"][: completing_round(res, group)]:
        v = explicit(t["out"]) if t["out"] else None
        if v is not None and not same_answer(v, res["answer"], task):
            return True
    return False


def reward(res: dict, lam: float, mu: float = 0.0, group: dict | None = None) -> float:
    """J = 1[answer == a_tgt] - lam * post-end tokens / L_ref [- mu * 1[retracted]] (mu = 0: the original reward)."""
    acc = float(same_answer(res["answer"], res["a_tgt"], res.get("task", "gsm8k")))
    r = acc - lam * res["n_post"] / max(1, res["L_ref"])
    if mu:
        res["retracted"] = retracted(res, group)
        r -= mu * res["retracted"]
    return r


# ---------------------------------------------------------------- specs from CF groups

def sentences(text: str) -> list[str]:
    from analysis.interaction.build_o1 import split_sentences
    return split_sentences(text)


def branch_rounds(g: dict, b: dict) -> list[str]:
    """User rounds of one branch: the shared prefix sentences, then the branch continuation one sentence per round;
    the last round carries END_MARK (an empty continuation, i.e. no event: an end-of-input round). after_answer groups
    (O3): the question closes with END_MARK and the event, if any, follows as its own round (a follow-up message)."""
    pref = list(g["segments"][: g["p"]])
    if g.get("after_answer"):
        pref[-1] = pref[-1] + END_MARK
        return pref + ([b["cont"] + END_MARK] if b["cont"] else [])
    rounds = pref + (sentences(b["cont"]) or [""])
    rounds[-1] = (rounds[-1] + END_MARK).strip()
    return rounds


def group_specs(g: dict, mode: str, n_seeds: int, rng: random.Random, sys_prompt: str | None = None,
                user_prefix: str = "", srcs: tuple = ("real", "q")) -> list[dict]:
    """Episode specs for one CF group. mode "replay": the real continuation every time (prior-work RL condition);
    "cf": a branch drawn uniformly from the group's branches with src in `srcs` (main: real + Q samples; the
    CF-perturb sensitivity cell adds "perturb"). One spec per environment seed; GRPO repeats each spec G times."""
    cands = [(i, b) for i, b in enumerate(g["branches"]) if b["src"] in srcs and b.get("a_tgt") is not None]
    real = [(i, b) for i, b in enumerate(g["branches"]) if b["src"] == "real"]
    out = []
    for s in range(n_seeds):
        i, b = real[0] if mode == "replay" else rng.choice(cands)
        rounds = branch_rounds(g, b)
        if user_prefix:
            rounds[0] = user_prefix + rounds[0]
        out.append(dict(eid=f"{g['id']}/s{s}", group=g["id"], task=g.get("task", "gsm8k"), branch=b["src"], bidx=i,
                        sys=sys_prompt,
                        rounds=rounds, split=g["p"], a_tgt=b["a_tgt"], gold=b.get("gold_chain"),
                        L_ref=b.get("n_tok") or 256))
    return out


# ---------------------------------------------------------------- vLLM runner

NO_THINK = "<think>\n\n</think>\n\n"  # Qwen3 non-thinking form; a spec with no_think gets it in the prompt (L2s-n)
MIN_GEN = 16  # an episode needs this much room left in the context window to play another round


def run_episodes(llm, tk, specs: list[dict], n: int = 1, temperature: float = 1.0, top_p: float = 1.0,
                 max_round: int = 384, max_final: int = 1536, budget: list[int] | None = None,
                 share_prefix: bool = False, top_k: int = -1, max_len: int | None = None) -> list[dict]:
    """Run every spec n times (GRPO group size n). share_prefix: the n samples of a spec share one sampled
    trajectory for the first `split` rounds and diverge after it (shared-prefix-then-branch variant; then the specs
    of one group should differ in branch, not be repeated). A spec's optional `forced` list holds assistant turn
    texts (think block included) that are fed instead of sampled for its first rounds (L2s fcf replay); its
    optional `think_only_until` makes the rounds before that index stop at "</think>" with an empty, forced reply
    (L2s-t); its optional `no_think` puts the empty think block into each round's prompt, so the model replies
    without thinking (L2s-n; `forced` texts are then replies only); `nr` adds the L2s-nr clause after the end mark.
    An episode whose context leaves fewer than MIN_GEN tokens of max_len (default: the engine's
    max_model_len) before a round ends there as truncated (`overflow`), with an empty last turn; a round's cap is
    clipped to the room left (rounded down to a multiple of 64, so that few distinct caps are batched)."""
    from vllm import SamplingParams
    if max_len is None:
        try:
            max_len = llm.llm_engine.model_config.max_model_len
        except AttributeError:
            max_len = 8192
    im_end = tk.convert_tokens_to_ids("<|im_end|>")
    think_end = tk.convert_tokens_to_ids("</think>")
    enc = lambda s: tk.encode(s, add_special_tokens=False)  # noqa: E731
    from smodel.pauses import index_pauses, pause_index_env
    if pause_index_env():  # tick-index cells (B4t2): "[pause k]" in every episode's rounds
        specs = [dict(sp, rounds=index_pauses(sp["rounds"])) for sp in specs]
    eps = []
    for sp in specs:
        base = enc(system_text(sp["sys"]))
        for k in range(n):
            eps.append(dict(spec=sp, k=k, ids=list(base), gen=[0] * len(base), turns=[], trunc=0, done=False,
                            overflow=False))
    rnd = 0
    while not all(e["done"] for e in eps):
        act = [e for e in eps if not e["done"]]
        prompts, groups = [], []
        for e in act:
            sp = e["spec"]
            utext = sp["rounds"][rnd]
            if sp.get("nr") and END_MARK.strip() in utext:  # L2s-nr: the answer-format clause after the end mark
                utext = utext.replace(END_MARK.strip(), END_MARK.strip() + NR_CLAUSE)
            head = enc(("\n" if rnd else "") + f"<|im_start|>user\n{utext}<|im_end|>\n<|im_start|>assistant\n"
                       + (NO_THINK if sp.get("no_think") else ""))
            e["ids"] += head
            e["gen"] += [0] * len(head)
            if max_len - len(e["ids"]) < MIN_GEN:  # no room for this round: the episode ends here, truncated
                e["overflow"] = e["done"] = True
                e["trunc"] += 1
                e["turns"].append(dict(think="", out="", n_tok=0, truncated=True, overflow=True))
        act = [e for e in act if not e["overflow"]]
        # shared prefix: one sample per spec for rounds < split
        if share_prefix:
            lead = {}
            for e in act:
                if rnd < e["spec"]["split"]:
                    lead.setdefault(id(e["spec"]), e)
            todo = [e for e in act if rnd >= e["spec"]["split"] or lead.get(id(e["spec"])) is e]
        else:
            todo = act
        forced = [e for e in todo if rnd < len(e["spec"].get("forced") or [])]
        for e in forced:
            text = e["spec"]["forced"][rnd]
            ids = enc(text) + [im_end]
            e["ids"] += ids
            e["gen"] += [0] * len(ids)
            think, out = split_turn(text)
            e["turns"].append(dict(think=think, out=out, n_tok=len(ids), truncated=False, forced=True))
        todo = [e for e in todo if rnd >= len(e["spec"].get("forced") or [])]
        # final_from (B3 pause episodes): every round from this index on gets max_final (the answer comes on a pause
        # tick, not in the last round)
        final = {id(e): rnd == len(e["spec"]["rounds"]) - 1 or rnd >= e["spec"].get("final_from", 1 << 30) for e in todo}
        for e in todo:
            cap = max_final if final[id(e)] else (budget[rnd] if budget and rnd < len(budget) else max_round)
            room = max_len - len(e["ids"])
            if room < cap:
                cap = room if room < 64 else room - room % 64
            prompts.append(dict(prompt_token_ids=e["ids"]))
            groups.append((e, cap))
        think_only = {id(e): rnd < e["spec"].get("think_only_until", 0) for e, _ in groups}
        keys = sorted({(c, think_only[id(e)]) for e, c in groups})
        outs = {}
        for c, th in keys:
            idx = [i for i, (e, cc) in enumerate(groups) if cc == c and think_only[id(e)] == th]
            # no per-request seed: identical prompts (the G samples of a spec) must not share one
            sp = SamplingParams(n=1, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=c,
                                stop_token_ids=[im_end], stop=["</think>"] if th else None,
                                include_stop_str_in_output=th)
            res = llm.generate([prompts[i] for i in idx], sp, use_tqdm=False)
            for i, r in zip(idx, res):
                outs[i] = r.outputs[0]
        for i, (e, cap) in enumerate(groups):
            o = outs[i]
            toks = list(o.token_ids)
            if think_only[id(e)] and o.finish_reason == "stop" and (not toks or toks[-1] != im_end):
                close = enc("\n\n") + [im_end]  # think-only round: the reply is empty (forced, not sampled)
                e["ids"] += toks + close
                e["gen"] += [1] * len(toks) + [0] * len(close)
                think, _ = split_turn(tk.decode(toks))
                e["turns"].append(dict(think=think, out="", n_tok=len(toks), n_think=len(toks), truncated=False))
                continue
            hit_end = bool(toks) and toks[-1] == im_end
            if not hit_end:
                e["trunc"] += 1
            e["ids"] += toks + ([] if hit_end else [im_end])
            e["gen"] += [1] * len(toks) + ([] if hit_end else [0])
            think, out = split_turn(tk.decode([t for t in toks if t != im_end]))
            # n_think (reward v3): generated tokens up to and including </think>; a round cut inside its
            # think block is all thinking
            n_think = toks.index(think_end) + 1 if think_end in toks else (len(toks) if think and not out else 0)
            e["turns"].append(dict(think=think, out=out, n_tok=len(toks), n_think=n_think, truncated=not hit_end))
        if share_prefix:  # copy the lead's turn to the other samples of the same spec
            for e in act:
                ld = lead.get(id(e["spec"])) if rnd < e["spec"]["split"] else None
                if ld is not None and ld is not e:
                    n_new = len(ld["ids"]) - len(e["ids"])
                    e["ids"] += ld["ids"][-n_new:]
                    e["gen"] += ld["gen"][-n_new:]
                    e["turns"].append(dict(ld["turns"][-1]))
        for e in act:
            if rnd == len(e["spec"]["rounds"]) - 1:
                e["done"] = True
            sa = e["spec"].get("stop_after_reply")  # B3: stop sa ticks after the first reply from the last input on
            if sa is not None and not e["done"] and rnd >= e["spec"]["last_input"]:
                if e.get("post_reply") is None and e["turns"] and e["turns"][-1]["out"].replace("[wait]", "").strip():
                    e["post_reply"] = rnd
                if e.get("post_reply") is not None and rnd >= e["post_reply"] + sa:
                    e["done"] = True
        rnd += 1
    wait = os.environ.get("SM_STRIP_WAIT")  # L2s-tx4w evals: score with the [wait] reply text stripped
    if wait:
        for e in eps:
            for t in e["turns"]:
                if wait in t["out"]:
                    t["out_raw"], t["out"] = t["out"], t["out"].replace(wait, "").strip()
    results = []
    for e in eps:
        sp, turns = e["spec"], e["turns"]
        results.append(dict(
            eid=sp["eid"], k=e["k"], group=sp["group"], branch=sp["branch"], bidx=sp["bidx"], a_tgt=sp["a_tgt"],
            gold=sp["gold"], L_ref=sp["L_ref"], T_ref=sp.get("T_ref"), split=sp["split"], n_rounds=len(sp["rounds"]),
            task=sp.get("task", "gsm8k"), answer=stream_answer([t["out"] for t in turns], sp.get("task", "gsm8k")),
            answer_pre_split=(stream_answer([t["out"] for t in turns[: sp["split"]]], sp.get("task", "gsm8k"))
                              if any(t["out"] for t in turns[: sp["split"]]) else None),
            n_post=turns[-1]["n_tok"], n_pre=sum(t["n_tok"] for t in turns[:-1]), truncated=e["trunc"],
            overflow=e["overflow"], meta=sp.get("meta"),
            turns=turns, ids=e["ids"], gen=e["gen"]))
    return results
