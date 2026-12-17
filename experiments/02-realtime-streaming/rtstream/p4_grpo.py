"""P4 GRPO trainer for the streaming format (training venv; rollouts by rtstream.p4_worker on
another GPU, through files in CTL). Adapted from smodel.rl.grpo (Exp 01; its request / logprob / micro-batch helpers).
Per step:
  1. groups_per_step groups: NULL_AR_SHARE of them from the null after-reply cells, the rest uniform over the other
     pool specs; each pool cell is drawn without replacement (reshuffled when used up). The G rollouts of a group share
     the spec, hence the input process and every arrival.
  2. The worker samples every token at --temperature (no opening rule) and returns the reward terms (p4_reward).
  3. r = s + bonus - mu * interrupt - 0.2 * retract - 0.3 * missed; A = (r - mean_G) / max(std_G, 0.1).
  4. One on-policy update: token loss -sum(A * logp) / n_tokens over the model-written tokens, plus beta * k3 KL to the
     frozen start model.
  5. mu_{k+1} = clip(mu_k + eta * (p_hat_k - p_star), 0, 1) with p_hat_k the step's interruption rate.
  6. The new weights go to CTL/w_<step> (bf16) for the worker; the previous dump there is removed (transport only).
Checkpoints: OUT/ckpt_<k> after k completed steps (policy + tokenizer, bf16), plus OUT/resume_<k>.pt for --resume.
A v6 gate stop saves RNG and gate history, with policy and optimizer state subject to available disk space.
Start a new worker with --model OUT/ckpt_<k> and a fresh CTL when that model checkpoint was saved.
Rollouts (reward terms, decoded reply text, native token IDs and policy scores) go to
OUT/rollouts_<step>.jsonl.gz for the steps in --dump_at. Log: OUT/rl_log.jsonl.
--audit N: no training; one request of N groups at the start model, then the pre-RL audit (plan_v4 §4.5) to
OUT/audit.json and the rollouts to OUT/rollouts_audit.jsonl.gz.
Usage: CUDA_VISIBLE_DEVICES=T PYTHONPATH=. python -m rtstream.p4_grpo --init SFT/final --pool POOL.jsonl --out RUN
           --ctl CTL [--steps 50] [--save_at 50] [--resume RUN/resume_50.pt --ref SFT/final]
"""
from __future__ import annotations

from rtstream.checkpoint import checkpoint_options, load_hf

import argparse

from rtstream import paths as rtpaths
import collections
import gzip
import json
import math
import os
import random
import shutil
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch

import torch.nn.functional as F

from smodel.rl.grpo import micro_batches, pad, request
from . import turnstate_rl as ts_rl

R = 50.0
GIB = 2 ** 30
STOP_CKPT_FLOOR_GIB = 25
DISK_OMITTED = "omitted (disk)"


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, **rtpaths.hf_kwargs(path), **checkpoint_options(path, tokenizer=True))


def load_policy(path, dtype):
    from transformers import AutoModelForCausalLM

    return load_hf(AutoModelForCausalLM, path, dtype=dtype, attn_implementation="sdpa",
                                               **checkpoint_options(path))


def split_mask(row):
    mask = [0] * len(row["ids"])
    for pos in row.get("split", ()):
        mask[pos] = 1
    for pos in row.get("blocked", ()):
        if mask[pos] != 1:
            raise ValueError("Blocked opening outside a listening step")
        mask[pos] = 2
    return mask


def split_logweights(lp0, temperature):
    la = lp0 / temperature
    lb = torch.log1p(-torch.exp(lp0).clamp(max=1 - 1e-6)) / temperature
    z = torch.logaddexp(la, lb)
    return la - z, lb - z


def tempered_logprobs(model, ids, att, gen, split, T_c, T_r, r_id, ban, chunk=2048, with_p0=False, detach_r=False,
                      *, ts_ids=None, ts_grammar=None, with_ts_pair=False, with_terms=False):
    """Logprobs of the sampled tokens under the tempered policy (= the rollout policy of p4_worker):
    at split positions (outside a reply) P([r]) = tempered(pi0([r]), T_r) with pi0 = softmax(z), and any other token
    (1 - P([r])) * softmax(z / T_c without [r]); elsewhere softmax(z / T_c). Banned tokens get -100 as in the rollouts.
    Turn-state rollouts use the driver's raw opening split and its request grammar for the content draw.
    A sampled judgement gets the tempered mass of the pair times its untempered conditional probability.
    Returns the flat vector in row-major order of gen[:, 1:] (token t+1 predicted at position t)."""
    split_from = os.environ.get("RL_SPLIT_FROM", "raw")
    if split_from not in ("raw", "banned"):
        raise ValueError("RL_SPLIT_FROM must be raw or banned")
    if with_terms and ts_ids is not None:
        raise ValueError("Separate terms require native tsample")
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    sel = gen[:, 1:].bool()
    hs, tgt, sp = h[:, :-1][sel], ids[:, 1:][sel], split[:, 1:][sel]
    from torch.utils.checkpoint import checkpoint

    grammar = ts_grammar[:, 1:][sel] if ts_ids is not None else None

    def piece(hc, t, s_, g):
        lg = model.lm_head(hc).float()
        if ts_ids is not None:
            cont, end = ts_ids.judgements
            pair = lg[:, [cont, end]]
            pair_lp = F.log_softmax(pair, dim=-1)
            # The step rule inspects raw logprobs, before any sampling bias or grammar mask.
            raw_other = torch.logaddexp(torch.logsumexp(lg[:, :r_id], -1), torch.logsumexp(lg[:, r_id + 1:], -1))
            odds = lg[:, r_id] - raw_other
            lr, lnr = F.logsigmoid(odds / T_r), F.logsigmoid(-odds / T_r)
            aux_odds = odds
            if detach_r:
                zr = hc.float() @ model.lm_head.weight[r_id].detach().float()
                aux_odds = zr - raw_other
            lp0 = F.logsigmoid(aux_odds)
            vocab = torch.arange(lg.shape[-1], device=t.device)
            modes = torch.isin(vocab, t.new_tensor(ts_ids.modes))
            allowed = torch.ones((4, lg.shape[1]), device=t.device, dtype=torch.bool)
            allowed[ts_rl.REPLY, [cont, end]] = False
            allowed[ts_rl.AFTER_THOUGHT_JUDGEMENT] = (vocab < ts_ids.t) | modes
            allowed[ts_rl.AFTER_THOUGHT_JUDGEMENT, ban] = False
            allowed[ts_rl.AFTER_OTHER_JUDGEMENT] = modes
            lc = lg.clone()
            lc[:, ban] -= 100.0
            lc.masked_fill_(~allowed[g], float("-inf")).div_(T_c)
            chosen = lc.gather(1, t[:, None]).squeeze(1)
            judgement = (t == cont) | (t == end)
            pair_choice = pair_lp.gather(1, (t == end).long()[:, None]).squeeze(1)
            chosen = torch.where(judgement & allowed[g, t], torch.logsumexp(pair / T_c, -1) + pair_choice, chosen)
            full = chosen - torch.logsumexp(lc, -1)
            no_r = lc.index_fill(1, t.new_tensor([r_id]), float("-inf"))
            split_lp = torch.where(t == r_id, lr, lnr + chosen - torch.logsumexp(no_r, -1))
            return torch.cat((torch.stack((torch.where(s_.bool(), split_lp, full), lp0)), pair_lp.T))
        # Keep raw logits intact for the split (including its auxiliary gradient).
        biased = lg.clone()
        biased[:, ban] -= 100.0
        if split_from == "banned":
            lg = biased
            lp0 = lg[:, r_id] - torch.logsumexp(lg, -1)
            lr, lnr = split_logweights(lp0, T_r)
        else:
            raw_other = torch.logaddexp(torch.logsumexp(lg[:, :r_id], -1), torch.logsumexp(lg[:, r_id + 1:], -1))
            odds = lg[:, r_id] - raw_other
            lp0 = F.logsigmoid(odds)
            lr, lnr = F.logsigmoid(odds / T_r), F.logsigmoid(-odds / T_r)
        lc = biased / T_c
        chosen = lc.gather(1, t[:, None]).squeeze(1)
        full = chosen - torch.logsumexp(lc, -1)
        lc_nr = lc.index_fill(1, t.new_tensor([r_id]), float("-inf"))
        other = chosen - torch.logsumexp(lc_nr, -1)
        # 0 = reply, 1 = listening, 2 = listening with opening blocked.
        # Both listening states exclude [r] from content.
        decision = torch.where(s_ == 1, torch.where(t == r_id, lr, lnr), 0.)
        content = torch.where(s_ == 0, full, torch.where(t == r_id, 0., other))
        lp0_out = lp0
        if detach_r:
            # (arm B1): the aux log P([r]) with the [r] output row e_r detached, so the aux gradient reaches
            # z_r = h . e_r only through the hidden state h (e_r, a global bias for z_r, is moved by GRPO only); the value
            # is unchanged
            zr = hc.float() @ model.lm_head.weight[r_id].detach().float()
            lg_o = lg.index_fill(1, torch.tensor([r_id], device=lg.device), float("-inf"))
            lp0_out = zr - torch.logaddexp(torch.logsumexp(lg_o, -1), zr)
        terms = [decision + content, lp0_out]
        if with_terms:
            terms.extend([decision, content])
        return torch.stack(terms)
    out = []
    for i in range(0, hs.shape[0], chunk):
        sl = slice(i, i + chunk)
        out.append(checkpoint(piece, hs[sl], tgt[sl], sp[sl], grammar[sl] if grammar is not None else None,
                              use_reentrant=False))
    res = torch.cat(out, 1) if out else torch.zeros(4 if ts_ids is not None or with_terms else 2, 0, device=ids.device)
    # with_p0 (v5): also log pi0([r]) at every gen position, the untempered P([r]) the split uses (T_r 1)
    if with_terms:
        return res[2], res[3]
    if with_ts_pair:
        return res[0], res[1], res[2:].T
    return (res[0], res[1]) if with_p0 else res[0]


def aux_timing_loss(lp0, rows, lab_n, lab_y, n_rows):
    """(v5): per episode  sum_{t in N} -log(1 - p_t) - log(1 - prod_{t in Y} (1 - p_t)),  p_t = pi0([r]).
    lp0: flat log p_t over the gen positions; rows: the episode (row) of each position; lab_n / lab_y: 0/1 masks over
    the same positions. Returns (per-row loss [n_rows], per-row log P(no N opening), per-row log P(no Y opening), has_Y)."""
    l1p = torch.log1p(-torch.exp(lp0).clamp(max=1 - 1e-6))           # log(1 - p_t)
    zero = torch.zeros(n_rows, device=lp0.device, dtype=l1p.dtype)
    s_n = zero.index_add(0, rows, l1p * lab_n)                       # log P(no opening at N steps)
    s_y = zero.index_add(0, rows, l1p * lab_y)                       # log P(no opening in the Y window)
    has_y = zero.index_add(0, rows, lab_y) > 0
    term_y = torch.where(has_y, -torch.log(-torch.expm1(s_y.clamp(max=-1e-7))), torch.zeros_like(s_y))
    return -s_n + term_y, s_n, s_y, has_y


def q(v, f, digits=3):
    v = sorted(x for x in v if x is not None)
    return round(v[min(len(v) - 1, int(f * (len(v) - 1)))], digits) if v else None


class Sampler:
    def __init__(self, pool, share, rng):
        self.rng, self.share = rng, share
        self.cells = dict(ar=[s for s in pool if s["pool_cell"] == "null_after_reply"],
                          rest=[s for s in pool if s["pool_cell"] != "null_after_reply"])
        self.order = {k: [] for k in self.cells}

    def draw(self, cell):
        if not self.order[cell]:
            self.order[cell] = list(range(len(self.cells[cell])))
            self.rng.shuffle(self.order[cell])
        return self.cells[cell][self.order[cell].pop()]

    def step(self, n):
        n_ar = sum(self.rng.random() < self.share for _ in range(n))
        return [self.draw("ar") for _ in range(n_ar)] + [self.draw("rest") for _ in range(n - n_ar)]


REWARD = "v1"


def keys():
    """(mu-charged key, cheap key) of the active reward version"""
    return {"v1": ("interrupt", "early_cheap"), "v2": ("interrupt_mu", "early_cheap"),
            "v3": ("interrupt_mu3", "early_cheap3"), "v4": ("interrupt_mu3", "early_cheap3")}[REWARD]


def combine(t, mu):
    if REWARD == "rl_b":
        return t["s"]
    from .p4_reward import combine as c_
    return c_(t, mu, REWARD)


def advantages(R_, mu, fixed_reward=None, *, batch_econtent=None, no_latency_for_early_content=False,
               latency_post_end_only=False, credit="rollout", token_options=None, v6_stats=None, timing_policy=False):
    """Normalise rollout rewards or assign v6 content and opening advantages separately."""
    batch_baselines = {}
    if batch_econtent is not None or v6_stats is not None or credit == "token":
        from . import p5_grpo

        families, baselines = p5_grpo.econtent_baselines(R_, use_batch=batch_econtent is not None)
        if batch_econtent is not None and credit == "rollout":
            batch_baselines = {family: stats for family, stats in baselines.items() if not stats["fallback"]}
    suppress_latency = batch_econtent is not None or no_latency_for_early_content
    if suppress_latency or latency_post_end_only or credit == "token":
        from .p5_reward import without_early_content_latency

    by = collections.defaultdict(list)
    for d in R_:
        if timing_policy:
            d["r"] = d["terms"]["r_content"] + d["terms"]["r_timing"]
        elif credit == "token":
            # Review 3 Dec: keep the v6 latency (answer-statement time, 0 without an answer) and zero it for any early
            # opening, so a fast empty or filler opening earns no latency (opening_latency alone would pay it).
            d["terms"] = without_early_content_latency(d["terms"], post_end_only=True)
            d["r"] = fixed_reward(d["terms"], credit="token")
        else:
            if suppress_latency or latency_post_end_only:
                d["terms"] = without_early_content_latency(d["terms"], post_end_only=latency_post_end_only)
            if fixed_reward is None:
                d["r"] = combine(d["terms"], mu[d["spec"]["task"]] if isinstance(mu, dict) else mu)
            elif batch_baselines and p5_grpo.TASK_FAMILY[d["spec"]["task"]] in batch_baselines:
                d["r"] = fixed_reward(d["terms"], lam_e=0.0)
            else:
                d["r"] = fixed_reward(d["terms"])
        by[d["gid"]].append(d)
    n_zero, out = 0, []
    zero_by_cell = collections.defaultdict(list)
    for ds in by.values():
        v = [d["terms"]["r_content"] if timing_policy else d["r"] for d in ds]
        m, sd = statistics.mean(v), statistics.pstdev(v)
        is_zero = sd < 1e-6
        n_zero += is_zero
        if fixed_reward is not None or timing_policy:
            zero_by_cell[ds[0]["terms"]["cell"]].append(is_zero)
        for d, reward in zip(ds, v, strict=True):
            d["adv"] = (reward - m) / max(sd, 0.1)
            out.append(d)
    for family, baseline in batch_baselines.items():
        mean_e, sd_e = baseline["mean_E"], max(baseline["std_E"], 0.1)
        for d in families[family]:
            d["adv"] += -batch_econtent * (d["terms"]["E_content"] - mean_e) / sd_e
    post_baselines = None
    if timing_policy:
        policy_baselines = p5_grpo.assign_policy_advantages(by, **token_options)
        if v6_stats is not None:
            v6_stats["timing_baselines"] = policy_baselines
    elif credit == "token":
        post_baselines = p5_grpo.assign_token_advantages(
            by, families, baselines, batch_econtent=batch_econtent is not None, **token_options)
    if v6_stats is not None:
        v6_stats.update(p5_grpo.family_advantage_stats(families, baselines, post_baselines))
    cell_stats = {cell: dict(n=len(flags), share=statistics.mean(flags)) for cell, flags in zero_by_cell.items()}
    return out, n_zero / max(1, len(by)), by, cell_stats


def update_guard(kl_sum, pg_sum, grad_norm, kl_abort, ts_ce_sum=None):
    """(turn-state RL step 8): a non-finite KL, pg, CE or grad norm counts as a skipped update; a NaN KL must
    not pass `kl_sum > kl_abort` (always False for NaN). Returns (skip, nonfinite)."""
    values = [kl_sum, pg_sum, grad_norm] + ([] if ts_ce_sum is None else [ts_ce_sum])
    nonfinite = not all(math.isfinite(float(v)) for v in values)
    return nonfinite or kl_sum > kl_abort, nonfinite


NAN_ABORT_STEPS = 2   # abort the run at the second step with a non-finite loss term


def advantage_tensor(mb, device, credit):
    if credit == "token":
        return torch.tensor([adv for d in mb for adv in d["token_adv"]], device=device)
    return torch.cat([torch.full((sum(d["gen"][1:]),), float(d["adv"]), device=device) for d in mb])


def expected_early_loss(lp0, mb, temperature, n_tok):
    from .p5_grpo import PRE_END_CLASSES

    cost = lp0.new_tensor([d["expected_early_cost"] if label in PRE_END_CLASSES else 0.0
                           for d in mb for label in d["token_classes"]])
    log_p, _ = split_logweights(lp0, temperature)
    return (cost * log_p.exp()).sum() / max(1, n_tok)


def step_stats(R_, tok_ids):
    """Per-step summary, overall and per task."""
    r_id, t_id = tok_ids["r"], tok_ids["t"]
    rows = collections.defaultdict(list)
    for d in R_:
        t = d["terms"]
        for key in ("all", d["spec"]["task"]):
            rows[key].append(d)
    def n_think(d):
        n_, mode = 0, None
        for x, ro in zip(d["ids"], d["roles"]):
            if ro != "model":
                continue
            if x >= 151669:
                mode = "t" if x == t_id else ("r" if x == r_id else None)
            elif mode == "t":
                n_ += 1
        return n_
    out = {}
    for key, ds in rows.items():
        T = [d["terms"] for d in ds]
        out[key] = dict(n=len(ds), r=round(statistics.mean(d["r"] for d in ds), 4),
                        think_median=statistics.median(n_think(d) for d in ds),
                        s1=round(statistics.mean(t["s"] == 1.0 for t in T), 4),
                        s_neg=round(statistics.mean(t["s"] < 0 for t in T), 4),
                        interrupt=round(statistics.mean(t["interrupt"] for t in T), 4),
                        interrupt_mu=round(statistics.mean(bool(t.get(keys()[0])) for t in T), 4),
                        early_cheap=round(statistics.mean(bool(t.get(keys()[1])) for t in T), 4),
                        frag_tokens_p50=q([t["frag_tokens"] for t in T if t.get(keys()[1])], .5),
                        frag_tokens_p90=q([t["frag_tokens"] for t in T if t.get(keys()[1])], .9),
                        frag_s_p50=q([t["frag_s"] for t in T if t.get(keys()[1])], .5),
                        frag_s_p90=q([t["frag_s"] for t in T if t.get(keys()[1])], .9),
                        ack=round(statistics.mean(t["ack"] for t in T if t.get("ack") is not None), 4)
                        if any(t.get("ack") is not None for t in T) else None,
                        ack_reply=round(statistics.mean(t["ack_reply"] for t in T if t.get("ack_reply") is not None), 4)
                        if any(t.get("ack_reply") is not None for t in T) else None,
                        react_p50=q([t["react_s"] for t in T if t.get("react_s") is not None], .5),
                        react_p90=q([t["react_s"] for t in T if t.get("react_s") is not None], .9),
                        pause_cheap_p50=q([t["pause_s"] for t in T if t.get(keys()[1]) and t.get("pause_s") is not None], .5),
                        no_reply=round(statistics.mean(t["no_reply"] for t in T), 4),
                        talkover=round(statistics.mean(t["talkover"] for t in T), 4),
                        retract=round(statistics.mean(t["retract"] for t in T), 4),
                        missed=round(statistics.mean(t["missed"] for t in T), 4),
                        t_ans_p50=q([t["t_ans"] for t in T], .5), t_ans_p90=q([t["t_ans"] for t in T], .9))
    # thinking before the first reply after the input end, for Dolly with constraints (p4_plan §3)
    th = []
    for d in R_:
        if d["spec"]["task"] != "dolly" or d["input_end"] is None:
            continue
        n, mode = 0, None
        for x, ro, ck in zip(d["ids"], d["roles"], d["clock_at"]):
            if ro != "model":
                continue
            if x == r_id and ck >= d["input_end"]:
                break
            if x == t_id:
                mode = "t"
            elif x >= 151669:
                mode = None
            elif mode == "t" and ck >= d["input_end"]:
                n += 1
        th.append(n)
    cr = [d["terms"] for d in R_ if d["spec"]["task"] == "corr"]
    if cr:
        ci, cir = sum(t.get("corr_in_steps", 0) for t in cr), sum(t.get("corr_in_r", 0) for t in cr)
        cm, cmr = sum(t.get("corr_mid_steps", 0) for t in cr), sum(t.get("corr_mid_r", 0) for t in cr)
        mu_n = sum(bool(t.get("interrupt_mu3")) for t in cr)
        out["corr_situ"] = dict(p_r_in_correction=round(cir / ci, 5) if ci else None, steps_in_correction=ci,
                                p_r_other_mid=round(cmr / cm, 5) if cm else None, steps_other_mid=cm,
                                mu_charged=mu_n, mu_charged_in_correction=sum(bool(t.get("open_in_corr")) for t in cr))
    out["dolly_think_before_reply"] = dict(p50=q(th, .5), p90=q(th, .9), mean=round(statistics.mean(th), 1) if th else None)
    return out


def situ(R_, tok_ids):
    """Per step : the sampled P([r]) outside replies (the T_r 1 split is on-policy, so the sample
    frequency estimates it) at post-end steps right after an env token, post-end in-thought steps, and mid-input steps
    (before the main input's last arrival)."""
    r_id, t_id = tok_ids["r"], tok_ids["t"]
    c = collections.Counter()
    for d in R_:
        ie = d["input_end"]
        ml = max((a[0] for a in d["arrivals"] if a[1] == 0), default=None)
        prev_env, mode = False, None
        for i, (x, ro, ck) in enumerate(zip(d["ids"], d["roles"], d["clock_at"])):
            if i < d["prompt_len"]:
                continue
            if ro != "model":
                prev_env = True
                continue
            if mode != "r" and ie is not None:
                key = ("mid" if ml is not None and ck < ml else
                       ("post_env" if ck >= ie and prev_env else ("post_thought" if ck >= ie and mode == "t" else None)))
                if key:
                    c[key + "_n"] += 1
                    c[key + "_r"] += x == r_id
            mode = "r" if x == r_id else ("t" if x == t_id else (None if x >= 151669 else mode))
            prev_env = False
    return {k: dict(n=c[k + "_n"], p_r=round(c[k + "_r"] / c[k + "_n"], 5) if c[k + "_n"] else None)
            for k in ("post_env", "post_thought", "mid")}


def token_credit_stats(rows, lambda_pre=1.0):
    from .p5_grpo import DECISION_CLASSES, POST_END_CLASSES, PRE_END_CLASSES

    classes = {label: [] for label in DECISION_CLASSES}
    probabilities = dict(pre_end=[], post_end=[])
    abs_all, abs_decision = 0.0, 0.0
    # (smoke review): first-order push of the split logit toward [r], sum A * (1[a = r] - p), per region.
    # Positive = toward opening. pre_end includes the early [r]; post_end the post-end waits and [r].
    push = dict(pre_end=0.0, post_end=0.0)
    for d in rows:
        split_p = dict(zip(d["split"], d["split_p"]))
        generated = (i for i, role in enumerate(d["roles"]) if i and role == "model")
        for i, label, adv in zip(generated, d["token_classes"], d["token_adv"]):
            abs_all += abs(adv)
            if label in classes:
                classes[label].append(adv)
                abs_decision += abs(adv)
            if i in split_p:
                opened = float(label in ("early_r", "post_end_r"))
                if label in PRE_END_CLASSES:
                    probabilities["pre_end"].append(split_p[i])
                    push["pre_end"] += adv * (opened - split_p[i])
                    if "expected_early_cost" in d:   # option B: the dense expected-cost term, same 1 / n_tok scale
                        push["pre_end"] -= lambda_pre * d["expected_early_cost"] * split_p[i] * (1 - split_p[i])
                elif label in POST_END_CLASSES:
                    probabilities["post_end"].append(split_p[i])
                    push["post_end"] += adv * (opened - split_p[i])
    stats = dict(adv_by_class={label: dict(n=len(values), mean=statistics.mean(values) if values else None)
                               for label, values in classes.items()},
                 decision_abs_adv_share=abs_decision / abs_all if abs_all else None,
                 open_push=dict(pre_end=round(push["pre_end"], 4), post_end=round(push["post_end"], 4),
                                ratio_post_to_pre=round(abs(push["post_end"]) / abs(push["pre_end"]), 3)
                                if push["pre_end"] else None))
    sampled = {phase: dict(n=len(values), p10=q(values, .1, 7), p50=q(values, .5, 7),
                           p90=q(values, .9, 7), p99=q(values, .99, 7))
               for phase, values in probabilities.items()}
    return stats, sampled


def timing_credit_stats(rows, r_id):
    from .p5_reward import TIMING_CLASSES

    values = {name: [] for name in TIMING_CLASSES}
    push = dict.fromkeys(TIMING_CLASSES, 0.0)
    total, decisions = 0.0, 0.0
    pre_r_decisions = pre_r_openings = pre_r_opening_rollouts = 0
    for d in rows:
        pre_r = d["terms"]["timing"]["classes"]["pre_R"]
        opened_pre_r = sum(d["ids"][i] == r_id for i in pre_r)
        pre_r_decisions += len(pre_r)
        pre_r_openings += opened_pre_r
        pre_r_opening_rollouts += bool(opened_pre_r)
        split_p = dict(zip(d["split"], d["split_p"], strict=True))
        generated = (i for i, role in enumerate(d["roles"]) if i and role == "model")
        for i, label, adv in zip(generated, d["token_classes"], d["token_adv"], strict=True):
            total += abs(adv)
            if label in values:
                values[label].append(adv)
            if i in split_p:
                decisions += abs(adv)
                push[label] += adv * ((d["ids"][i] == r_id) - split_p[i])
    return dict(adv_by_class={label: dict(n=len(v), mean=statistics.mean(v) if v else None)
                              for label, v in values.items()},
                decision_abs_adv_share=decisions / total if total else None, open_push=push,
                pre_R_r=dict(rollout_rate=pre_r_opening_rollouts / len(rows) if rows else None,
                             decision_rate=pre_r_openings / pre_r_decisions if pre_r_decisions else None))


def dump_token_advantages(path, rows, marker_args):
    from .p5_grpo import token_classes

    with gzip.open(path, "wt") as stream:
        for d in rows:
            labels = d["token_classes"] if "token_classes" in d else list(token_classes(d, **marker_args))
            values = d.get("token_adv", (d["adv"],) * len(labels))
            generated = (i for i, role in enumerate(d["roles"]) if i and role == "model")
            split_p = dict(zip(d.get("split", ()), d.get("split_p", ())))
            tokens = [dict(pos=i, id=d["ids"][i], clock=d["clock_at"][i], label=label, adv=adv,
                           **({"p": split_p[i]} if i in split_p else {}))
                      for i, label, adv in zip(generated, labels, values)]
            row = dict(id=d["spec"].get("pool_id", d["spec"].get("id")), task=d["spec"]["task"], gid=d["gid"],
                       main_last=d["terms"].get("main_last", d.get("main_last")), tokens=tokens)
            if "expected_early_cost" in d:
                row["expected_early_cost"] = d["expected_early_cost"]
            if "timing" in d["terms"]:
                row["timing"] = d["terms"]["timing"]
            stream.write(json.dumps(row) + "\n")


def audit(R_, by, mu, tok_ids, sleep_ids, unb_sleep):
    """plan_v4 §4.5 on the start model's T 1 rollouts."""
    r_id = tok_ids["r"]
    tiers = collections.defaultdict(collections.Counter)
    for d in R_:
        tiers[d["spec"]["task"]][str(d["terms"]["s"])] += 1
    same, mixed, a_same, a_mixed = 0, 0, 0.0, 0.0
    for gid, ds in by.items():
        st = {d["terms"]["s"] for d in ds}
        tot = sum(abs(d["adv"]) for d in ds)
        if len(st) == 1:
            same += 1
            a_same += tot
        else:
            mixed += 1
            a_mixed += tot
    # empirical P([r]) and P([sleep]) per situation (the T 1 sample frequencies at model decision steps)
    sit = collections.defaultdict(collections.Counter)
    inf_sleep_eps = 0
    for d in R_:
        ie = d["input_end"]
        last_arr, prev_env, mode, after_unb = None, None, None, False
        replied_after = False
        for i, (x, ro, ck) in enumerate(zip(d["ids"], d["roles"], d["clock_at"])):
            if i < d["prompt_len"]:
                continue
            if ro != "model":
                if x < 151669:
                    last_arr = ck
                prev_env = x
                continue
            if mode != "r":
                if ie is None or ck < ie:
                    phase = "user_speaking" if last_arr is not None and ck - last_arr <= 25 else "pause_mid_input"
                else:
                    s_ = (ck - ie) / R
                    phase = "end_0-1s" if s_ < 1 else ("end_1-3s" if s_ < 3 else "end_3s+")
                ctx = "after_env" if prev_env is not None else ("in_thought" if mode == "t" else "other")
                for key in (f"{phase}|{ctx}", f"{phase}|all"):
                    c = sit[key]
                    c["n"] += 1
                    c["r"] += x == r_id
                    c["sleep"] += x in sleep_ids
                    c["sleep_unbounded"] += x == unb_sleep
            if x == r_id:
                mode = "r"
                if ie is not None and ck >= ie:
                    replied_after = True
            elif x == tok_ids["t"]:
                mode = "t"
            elif x >= 151669:
                mode = None
                if x == unb_sleep and ie is not None and ck >= ie and not replied_after:
                    after_unb = True
            prev_env = None
        inf_sleep_eps += after_unb and not replied_after
    # within-group diversity : groups whose opening time (first [r], 0.2 s resolution) or correctness differs
    div_open = div_s = div_any = 0
    for gid, ds in by.items():
        op = {(round(d["opens"][0] / 10) if d.get("opens") else None) for d in ds}
        sv = {d["terms"]["s"] for d in ds}
        div_open += len(op) > 1
        div_s += len(sv) > 1
        div_any += len(op) > 1 or len(sv) > 1
    ng = max(1, len(by))
    return dict(tiers={k: dict(v) for k, v in tiers.items()}, zero_var_groups=None,
                groups_opening_differs=round(div_open / ng, 4), groups_correctness_differs=round(div_s / ng, 4),
                groups_either_differs=round(div_any / ng, 4),
                groups_same_tier=same, groups_mixed=mixed,
                abs_adv_share_same_tier=round(a_same / max(1e-9, a_same + a_mixed), 4),
                abs_adv_share_mixed=round(a_mixed / max(1e-9, a_same + a_mixed), 4),
                situations={k: dict(n=v["n"], p_r=round(v["r"] / v["n"], 4), p_sleep=round(v["sleep"] / v["n"], 4),
                                    p_sleep_unbounded=round(v["sleep_unbounded"] / v["n"], 4))
                            for k, v in sorted(sit.items()) if v["n"]},
                unbounded_sleep_after_end_no_reply_eps=inf_sleep_eps, episodes=len(R_), mu=mu)


def c3_stats(rows):
    """Prefix-weighted stats. Missing membership is unknown, never a zero effect."""
    n = sum(len(d["split"]) for d in rows)
    samples = [pair for d in rows for pair in d.get("c3", ())]
    stats = dict(steps=n, observed=len(samples), outside_share=None, mean=None, p999=None, max=None)
    if not n or len(samples) != n:
        return stats
    outside, effects = zip(*samples)
    # A sampled opening outside lookup support has infinite log loss.
    values = sorted(float(x) for x in effects)
    index = .999 * (n - 1)
    lo, hi = math.floor(index), math.ceil(index)
    high = values[hi]
    quantile = high if math.isinf(high) else values[lo] + (index-lo) * (high-values[lo])

    def finite(x):
        return "inf" if math.isinf(x) else x

    stats.update(outside_share=statistics.mean(outside), mean=finite(statistics.mean(values)),
                 p999=finite(quantile), max=finite(values[-1]))
    return stats


def dump_rollouts(path, R_, tk, r_id):
    with gzip.open(path, "wt") as fo:
        for d in R_:
            rep = tk.decode([x for x, ro in zip(d["ids"], d["roles"]) if ro == "model"])
            row = dict(id=d["spec"].get("pool_id"), task=d["spec"]["task"], gid=d["gid"], r=d.get("r"),
                       adv=d.get("adv"), terms=d["terms"], input_end=d["input_end"],
                       n_tokens=len(d["ids"]), model_text=rep[-3000:])
            if "policy_terms" in d:
                row.update(policy_terms=d["policy_terms"], ids=d["ids"], split=d["split"],
                           blocked=d["blocked"], roles=d["roles"], exact_r=d.get("exact_r", False),
                           content_draw=d["content_draw"])
            if "c3" in d:
                row["c3"] = d["c3"]
            if "undelivered_events" in d:
                row.update(undelivered_events=d["undelivered_events"], model_token_cap_hit=d["model_token_cap_hit"])
            if "judgements" in d:
                row.update(judgements=d["judgements"], main_last=d["main_last"],
                           post_end_think_tokens=d["post_end_think_tokens"],
                           model_token_cap_hit=d["model_token_cap_hit"])
            fo.write(json.dumps(row) + "\n")


def stop_checkpoint_variant(policy_state, optimizer_state, free_bytes, min_free_gb):
    # Casting FP32 state entries separately for save_pretrained also copies tied weights.
    model_bytes = sum(t.numel() * torch.bfloat16.itemsize for t in policy_state.values())
    # torch.save preserves shared storages, including the tied FP32 embedding and output weights.
    storages = {t.untyped_storage() for t in policy_state.values()}
    storages.update(t.untyped_storage() for state in optimizer_state["state"].values()
                    for t in state.values() if torch.is_tensor(t))
    # Leave space for tokenizer files, checkpoint metadata, logs and filesystem allocation.
    overhead = 64 * 2 ** 20
    full_bytes = model_bytes + sum(s.nbytes() for s in storages) + overhead
    if free_bytes - full_bytes >= max(min_free_gb, STOP_CKPT_FLOOR_GIB) * GIB:
        return "full"
    if free_bytes - model_bytes - overhead >= STOP_CKPT_FLOOR_GIB * GIB:
        return "light"
    return "skipped"


def main():
    with ExitStack() as cleanup:
        train(cleanup)


def train(cleanup):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--groups_per_step", type=int, default=64)
    ap.add_argument("--steps", type=int, default=50, help="run until this step (exclusive)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--mu0", type=float, default=0.3)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--p_star", type=float, default=0.05)
    ap.add_argument("--null_ar_share", type=float, default=0.15)
    ap.add_argument("--T_c", type=float, default=1.0, help="content temperature of the policy")
    ap.add_argument("--T_r", type=float, default=1.0, help="temperature of the [r]-vs-other split outside replies")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro_tokens", type=int, default=16384)
    ap.add_argument("--save_at", type=int, nargs="*", default=None, help="checkpoint steps (v6 defaults to the last step)")
    ap.add_argument("--dump_at", type=int, nargs="*", default=[0, 50, 99])
    ap.add_argument("--resume", default=None, help="OUT/resume_<k>.pt; use ckpt_<k> as --init and the original --ref")
    ap.add_argument("--resume_log", type=int, default=0, help="K: continue a run stopped by its check after step K - 1 "
                    "(no resume state): policy from --init (its ckpt_K), fresh AdamW with --rewarm, mu from the log's "
                    "mu_next at step K - 1, pool cursors by replaying the sampler K steps (deterministic in --seed)")
    ap.add_argument("--aux_lambda", type=float, default=0.0, help="v5 : weight of the direct timing loss")
    ap.add_argument("--aux_mode", default="ny", choices=["ny", "n", "adaptive"],
                    help="ny: N + Y terms; n: N only (probe); adaptive: N weighted per task by w_N = clip(sum|grad_Y| / "
                         "sum|grad_N|, 1, 30) from the batch's own p_t (the worker's split_p)")
    ap.add_argument("--aux_detach_er", action="store_true", help="arm B1: no aux gradient into the [r] output row e_r")
    ap.add_argument("--aux_target_ratio", type=float, default=0.0,
                    help="calibrate lambda at the first step so that |grad_aux| = ratio x |grad_GRPO| (fixed afterwards)")
    ap.add_argument("--ts_ce_ratio", type=float, default=0.0,
                    help="turn-state pair CE gradient norm relative to PG at step 0 (0 disables CE)")
    ap.add_argument("--stop_y", action="store_true", help="stop if a task's Y p50 (rolling-3) < 0.8 x step 0")
    ap.add_argument("--stop_np99", action="store_true", help="stop if a task's N p99 (rolling-3) > 1.5 x step 0")
    ap.add_argument("--stop_v5", action="store_true", help="v5 test: stop if a task's rolling-5 median thinking < 70%% "
                    "of step 0, or its rolling-5 s1 < the median of steps 0-2 minus 8 points")
    ap.add_argument("--kl_clip", type=float, default=5.0, help="per-token clip of log(pi_ref / pi) in the k3 KL")
    ap.add_argument("--kl_abort", type=float, default=0.1, help="skip the update if the step's KL exceeds this")
    ap.add_argument("--resume_full", action="store_true", help="write the full resume state (fp32 policy + Adam, about "
                    "21 GB) at --save_at steps; default light (storage policy, p4_plan §8)")
    ap.add_argument("--rewarm", type=int, default=5, help="light resume: linear LR re-warmup steps")
    ap.add_argument("--ref", default=None, help="KL reference (default --init; on --resume: the original start model)")
    ap.add_argument("--rotate", action="store_true", help="remove the previous local scratch weight dump each step "
                    "(needs the user's OK: without it every step's 3.4 GB dump stays)")
    ap.add_argument("--nr_margin", type=float, default=0.02,
                    help="stop if rolling math no-reply > max(5%%, step-0 value + this)")
    ap.add_argument("--boxed", action="store_true", help="use last_boxed for boxed-format B models")
    ap.add_argument("--reward", default="v1", choices=["rl_b", "v1", "v2", "v3", "v4", "v6", "timing_policy"],
                    help="rl_b uses binary final-reply correctness. v2  early openings at "
                    "labelled-complete points that stop within 0.4 s cost 0.05, not mu; p_hat on the mu-charged ones")
    ap.add_argument("--lam_e", type=float, default=argparse.SUPPRESS, help="required early-content weight for v6")
    ap.add_argument("--lam_s", type=float, default=argparse.SUPPRESS, help="v6 early-stub weight (default 0.05)")
    ap.add_argument("--lam_l", type=float, default=argparse.SUPPRESS,
                    help="v6 latency or timing_policy lateness weight (default 0.2)")
    ap.add_argument("--econtent_baseline", choices=("group", "batch"), default=argparse.SUPPRESS,
                    help="v6 early-content baseline (default group). Batch uses task families and disables early-content latency credit")
    ap.add_argument("--no_latency_for_early_content", action="store_true", default=argparse.SUPPRESS,
                    help="v6: give early-content rollouts zero latency credit with either baseline")
    ap.add_argument("--credit", choices=("rollout", "token"), default="rollout",
                    help="assign credit per rollout or per token (v6 and timing_policy)")
    ap.add_argument("--timing_labels", type=Path, default=argparse.SUPPRESS,
                    help="structural labels JSON for timing_policy (threshold 0.5)")
    ap.add_argument("--c_open", type=float, default=0.05, help="token credit cost for any early opening")
    ap.add_argument("--timing_scale", choices=("shared", "raw_early", "fixed"), default="shared",
                    help="scale penalties by the post-end std (shared), or keep raw units "
                         "(raw_early for v6, fixed for timing_policy)")
    ap.add_argument("--timing_open_now", action="store_true", default=argparse.SUPPRESS,
                    help="timing_policy: use the absolute post-R return advantage on eligible opening decisions")
    ap.add_argument("--post_end_mult", type=float, default=argparse.SUPPRESS,
                    help="timing_policy: multiply the post-end thinking cost and cap (default 1.0)")
    ap.add_argument("--timing_penalty_mult", type=float, default=argparse.SUPPRESS,
                    help="timing_policy: multiply the too-early, mid-sentence and null-window costs (default 1.0)")
    ap.add_argument("--allow_light_resume", action="store_true",
                    help="timing_policy: allow resuming from a light state (policy from --init, fresh AdamW with "
                         "--rewarm); off by default (W2b segment 2)")
    ap.add_argument("--credit_expected_early", action="store_true",
                    help="use expected early-opening cost on each visited pre-end decision")
    ap.add_argument("--lambda_pre", type=float, default=1.0,
                    help="option B : multiplier on the expected early-opening cost at every pre-end decision "
                         "(--credit_expected_early); pre-registered from the smoke's open_push ratio")
    ap.add_argument("--latency_post_end_only", action="store_true",
                    help="v6: assign zero latency credit after any early opening (implied by token credit)")
    ap.add_argument("--dump_token_adv", default="", metavar="STEPS",
                    help="comma-separated, zero-based steps for per-token advantage dumps")
    ap.add_argument("--max_model_tokens", type=int, default=argparse.SUPPRESS, help="rollout token cap (0 or unset: off)")
    ap.add_argument("--stop_baseline", help="v6 B0 audit.json for drift gates (default: step 0)")
    ap.add_argument("--stop_think", type=float, default=argparse.SUPPRESS, help="v6 rolling thinking drift fraction")
    ap.add_argument("--stop_think_window", type=int, default=5, help="v6 thinking rolling window in steps (default 5)")
    ap.add_argument("--stop_gsm8k", type=float, default=argparse.SUPPRESS, help="v6 rolling GSM8K drop in points")
    ap.add_argument("--stop_gsm8k_window", type=int, default=5, help="v6 GSM8K rolling window in steps (default 5)")
    ap.add_argument("--stop_ckpt_min_free_gb", type=float, default=30,
                    help="minimum free GiB after a full v6 gate-stop checkpoint (default 30)")
    ap.add_argument("--check_gpu", default=argparse.SUPPRESS, help="assigned GPU for asynchronous v6 native checks")
    ap.add_argument("--check_cmd", default=argparse.SUPPRESS, help="native check wrapper (default scripts/p5_paired_check.sh)")
    ap.add_argument("--check_dir", default=argparse.SUPPRESS, help="native check outputs (default OUT/checks)")
    ap.add_argument("--check_tmp", default=argparse.SUPPRESS, help="trigger model directory under the transport directory")
    ap.add_argument("--check_init_cache", default=argparse.SUPPRESS, help="native init cache (default CHECK_DIR/init_cache)")
    ap.add_argument("--check_stop_on", choices=("any", "accuracy"), default="any",
                    help="allow thinking-only failures when stopping on paired accuracy")
    ap.add_argument("--stop_v2", action="store_true", help="Steps 25–50: stop at once if rolling-5 math "
                    "mu-charged interruptions >= 8%%, math no-reply > 8.1%%, or mu > 0.8; accuracy (rolling-5 more than "
                    "5 points below the median of steps 0-2) is only flagged (decided with the next checkpoint's eval)")
    ap.add_argument("--check_at", type=int, default=25, help="the stop check at this step (0: off)")
    ap.add_argument("--audit", type=int, default=0, help="N groups: the pre-RL audit only (no training)")
    a = ap.parse_args()
    try:
        dump_token_steps = {int(step) for step in a.dump_token_adv.split(",")} if a.dump_token_adv else set()
        if any(step < 0 for step in dump_token_steps):
            raise ValueError
    except ValueError:
        ap.error("--dump_token_adv requires comma-separated non-negative step numbers")
    if a.stop_think_window < 1:
        ap.error("--stop_think_window must be positive")
    if a.stop_gsm8k_window < 1:
        ap.error("--stop_gsm8k_window must be positive")
    if not math.isfinite(a.stop_ckpt_min_free_gb) or a.stop_ckpt_min_free_gb < 0:
        ap.error("--stop_ckpt_min_free_gb must be finite and non-negative")
    global REWARD
    REWARD = a.reward
    rl_b = a.reward == "rl_b"
    if a.boxed and not rl_b:
        ap.error("--boxed requires --reward rl_b")
    if rl_b and (a.aux_lambda or a.aux_target_ratio or a.ts_ce_ratio):
        ap.error("Binary B uses only rollout correctness")
    timing_policy = a.reward == "timing_policy"
    v6 = a.reward == "v6" or timing_policy
    if a.credit == "token" and not v6:
        ap.error("--credit token requires --reward v6 or timing_policy")
    if timing_policy:
        if a.credit != "token" or not hasattr(a, "timing_labels") or not a.timing_labels.is_file():
            ap.error("--reward timing_policy requires --credit token and a readable --timing_labels file")
        if (a.credit_expected_early or getattr(a, "econtent_baseline", "group") != "group"
                or getattr(a, "no_latency_for_early_content", False) or a.latency_post_end_only):
            ap.error("--reward timing_policy uses policy timing costs and group content credit")
        a.timing_labels = str(a.timing_labels.resolve())
    elif (a.timing_scale == "fixed" or hasattr(a, "timing_open_now") or hasattr(a, "post_end_mult")
          or hasattr(a, "timing_penalty_mult")):
        ap.error("--timing_scale fixed, --timing_open_now and --post_end_mult require --reward timing_policy")
    if a.credit_expected_early and a.credit != "token":
        ap.error("--credit_expected_early requires --credit token")
    if a.latency_post_end_only and not v6:
        ap.error("--latency_post_end_only requires --reward v6")
    if not math.isfinite(a.c_open) or a.c_open < 0:
        ap.error("--c_open must be finite and non-negative")
    if not math.isfinite(a.ts_ce_ratio) or a.ts_ce_ratio < 0:
        ap.error("--ts_ce_ratio must be finite and non-negative")
    if a.ts_ce_ratio and (a.aux_lambda or a.aux_target_ratio):
        ap.error("--ts_ce_ratio cannot be combined with the P4 timing auxiliary loss")
    a.latency_post_end_only |= a.credit == "token"
    native_check = None
    if hasattr(a, "check_gpu"):
        from .p5_native_check import CHECK_TMP_ROOT, NativeCheck

        if not v6:
            ap.error("--check_gpu requires --reward v6")
        if not a.check_gpu or "," in a.check_gpu or any(c.isspace() for c in a.check_gpu):
            ap.error("--check_gpu requires one assigned GPU ID")
        a.check_cmd = getattr(a, "check_cmd", str(Path(__file__).resolve().parents[1] / "scripts/p5_paired_check.sh"))
        a.check_dir = getattr(a, "check_dir", os.path.join(a.out, "checks"))
        a.check_tmp = getattr(a, "check_tmp", str(CHECK_TMP_ROOT / Path(a.out).resolve().name))
        a.check_init_cache = getattr(a, "check_init_cache", os.path.join(a.check_dir, "init_cache"))
        try:
            native_check = NativeCheck(gpu=a.check_gpu, cmd=a.check_cmd, out=a.out, directory=a.check_dir,
                                       tmp=a.check_tmp, init_cache=a.check_init_cache, stop_on=a.check_stop_on)
        except ValueError as exc:
            ap.error(str(exc))
        cleanup.callback(native_check.close)
    baseline = None
    fixed_reward = None
    advantage_options = {}
    request_options = dict(reward="rl_b", boxed=a.boxed) if rl_b else {}
    if hasattr(a, "max_model_tokens"):
        if a.max_model_tokens < 0:
            ap.error("--max_model_tokens must be non-negative")
        request_options["max_model_tokens"] = a.max_model_tokens
    if v6:
        from functools import partial

        from . import p5_grpo, p5_reward
        if not timing_policy and not hasattr(a, "lam_e"):
            ap.error("--reward v6 requires --lam_e")
        a.lam_s = getattr(a, "lam_s", p5_reward.DEFAULT_LAM_S)
        a.lam_l = getattr(a, "lam_l", p5_reward.DEFAULT_LAM_L)
        if not timing_policy:
            fixed_reward = partial(p5_reward.combine, lam_e=a.lam_e, lam_s=a.lam_s, lam_l=a.lam_l)
        a.econtent_baseline = getattr(a, "econtent_baseline", "group")
        a.no_latency_for_early_content = getattr(a, "no_latency_for_early_content", False)
        advantage_options = dict(batch_econtent=a.lam_e if a.econtent_baseline == "batch" else None,
                                 no_latency_for_early_content=a.no_latency_for_early_content,
                                 latency_post_end_only=a.latency_post_end_only, credit=a.credit)
        request_options["reward"] = a.reward
        if timing_policy:
            if not math.isfinite(a.lam_l) or a.lam_l < 0:
                ap.error("--lam_l must be finite and non-negative")
            request_options.update(timing_labels=a.timing_labels, lam_l=a.lam_l)
            if hasattr(a, "post_end_mult"):
                if not math.isfinite(a.post_end_mult) or a.post_end_mult < 0:
                    ap.error("--post_end_mult must be finite and non-negative")
                request_options["post_end_mult"] = a.post_end_mult
            if hasattr(a, "timing_penalty_mult"):
                if not math.isfinite(a.timing_penalty_mult) or a.timing_penalty_mult < 0:
                    ap.error("--timing_penalty_mult must be finite and non-negative")
                request_options["timing_penalty_mult"] = a.timing_penalty_mult
            advantage_options.update(timing_policy=True, token_options=dict(timing_scale=a.timing_scale))
            if getattr(a, "timing_open_now", False):
                request_options["timing_open_now"] = True
                advantage_options["token_options"]["open_now"] = True
        if a.aux_lambda or a.aux_target_ratio:
            ap.error("The P4 auxiliary loss requires --reward v1 through v4")
        stop_think = getattr(a, "stop_think", None)
        stop_gsm8k = getattr(a, "stop_gsm8k", None)
    if a.save_at is None:
        a.save_at = [a.steps] if v6 or rl_b else [50, 100]
    pool = [json.loads(l) for l in open(a.pool)]
    if v6 and a.stop_baseline is not None:
        try:
            baseline = p5_grpo.load_stop_baseline(
                a.stop_baseline, thinking_tasks={spec["task"] for spec in pool} if stop_think is not None else (),
                require_gsm8k=stop_gsm8k is not None)
            if timing_policy:
                baseline["timing"] = p5_grpo.load_timing_baseline(a.stop_baseline)
        except (OSError, ValueError) as exc:
            ap.error(f"--stop_baseline: {exc}")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ctl, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    if v6:
        shares = collections.Counter(spec["pool_cell"] for spec in pool) if timing_policy else None
        smp = p5_grpo.Sampler(pool, rng, shares=shares)
    else:
        smp = Sampler(pool, 0. if rl_b else a.null_ar_share, rng)
    from .format import Ids, TS_MARKERS, extend_tokenizer_ts

    tk = load_tokenizer(a.init)
    ts_ids = None
    if set(TS_MARKERS) <= tk.get_added_vocab().keys():
        ts_ids = Ids.of(extend_tokenizer_ts(tk))
        request_options["ts_policy"] = "sample"
        if native_check is not None:
            native_check.init = str(Path(a.ref or a.init).resolve())
        if not all(math.isfinite(t) and t > 0 for t in (a.T_c, a.T_r)):
            ap.error("Turn-state training requires finite positive rollout temperatures")
    elif a.ts_ce_ratio:
        ap.error("--ts_ce_ratio requires a turn-state tokenizer")
    if ts_ids is None and os.environ.get("RL_SPLIT_FROM", "raw") != "raw":
        ap.error("Training requires RL_SPLIT_FROM=raw. Use the parity gate for the banned control.")
    tok_ids = dict(r=tk.convert_tokens_to_ids("<|rt_r|>"), t=tk.convert_tokens_to_ids("<|rt_t|>"))
    sleep_ids = {i for t, i in tk.get_added_vocab().items() if t.startswith("<|rt_sleep")}
    unb_sleep = tk.convert_tokens_to_ids("<|rt_sleep|>")
    if a.credit == "token" or dump_token_steps:
        end_id = tk.convert_tokens_to_ids("<|rt_end|>")
        marker_args = dict(r_id=tok_ids["r"], end_id=end_id, reply_markers={tok_ids["r"], tok_ids["t"], end_id, *sleep_ids})
        if a.credit == "token" and not timing_policy:
            advantage_options["token_options"] = dict(**marker_args, lam_e=a.lam_e, lam_s=a.lam_s, lam_l=a.lam_l,
                                                      c_open=a.c_open, expected_early=a.credit_expected_early,
                                                      timing_scale=a.timing_scale)
    from .drivers.common import banned_ids
    ban = banned_ids(tk)
    n_req = [0]

    def ask(req):
        r = request(a.ctl, str(n_req[0]), req)
        n_req[0] += 1
        return r
    while not os.path.exists(os.path.join(a.ctl, "READY")):
        time.sleep(1)
    if a.audit:
        specs = smp.step(a.audit)
        t0 = time.time()
        seed_options = dict(seed=0, content_seed=a.seed) if timing_policy else {}
        res = ask(dict(weights=None, specs=specs, n=a.G, T_c=a.T_c, T_r=a.T_r, tag="audit",
                       **seed_options, **request_options))
        R_, zv, by, cell_zv = advantages(res["results"], a.mu0, fixed_reward, **advantage_options)
        if v6:
            native_options = dict(request_options, ts_policy="greedy") if ts_ids else request_options
            native = ask(dict(weights=None, specs=specs, n=1, T_c=0.0, T_r=1.0, tag="audit_native", **native_options))
            rep = p5_grpo.audit(R_, native["results"], by, zv, cell_zv)
            dump_rollouts(os.path.join(a.out, "rollouts_audit_native.jsonl.gz"), native["results"], tk, tok_ids["r"])
            rep["p_hat"] = statistics.mean(d["terms"]["E_content"] for d in R_)
            if timing_policy:
                rep["timing"] = p5_grpo.timing_stats(R_)
        elif rl_b:
            rep = dict(zero_var_groups=zv, accuracy=statistics.mean(d["r"] for d in R_))
        else:
            rep = audit(R_, by, a.mu0, tok_ids, sleep_ids, unb_sleep)
            rep.update(zero_var_groups=round(zv, 4), stats=step_stats(R_, tok_ids))
        if ts_ids:
            rep["ts"] = ts_rl.judgement_stats(R_, ts_ids.judgements)
        rep.update(t_rollout=res["t_rollout"], model_tokens=res["n_model_tokens"],
                   wall=time.time() - t0, groups=a.audit, G=a.G)
        json.dump(rep, open(os.path.join(a.out, "audit.json"), "w"), indent=1)
        dump_rollouts(os.path.join(a.out, "rollouts_audit.jsonl.gz"), R_, tk, tok_ids["r"])
        open(os.path.join(a.ctl, "STOP"), "w").write("done")
        print(json.dumps({k: v for k, v in rep.items() if k != "situations"}), flush=True)
        return
    dev = "cuda"
    policy = load_policy(a.init, torch.float32).to(dev)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False
    ref = None
    if a.beta > 0:
        ref = load_policy(a.ref or a.init, torch.bfloat16).to(dev).eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    mu, start = (None if v6 else a.mu0), 0
    if a.reward == "v4":
        mu = {t: a.mu0 for t in ("gsm8k", "corr", "null", "dolly")}   # a dual ascent per task
    weights = None
    w_ts = 0.0
    ts_bounds_stop = False
    optimizer_restarted = False
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        assert a.ref, "--resume needs --ref (the start model of the run)"
        if timing_policy and not st.get("full") and not a.allow_light_resume:
            ap.error("Timing policy segments require a full optimizer checkpoint")
        if timing_policy and not st.get("full"):
            print(f"light resume at step {st['step']}: policy from --init, fresh AdamW, rewarm {a.rewarm}", flush=True)
        if st.get("full"):
            policy.load_state_dict(st.pop("policy"))
            opt.load_state_dict(st.pop("opt"))
        mu, start, smp.order, rng_state = st["mu"], st["step"], st["order"], st["rng"]
        rng.setstate(rng_state)
        optimizer_restarted = st.get("optimizer_state") == DISK_OMITTED
        w_ts = st.get("w_ts", 0.0)
        if optimizer_restarted:
            print(f"resume at step {start}: optimizer restarted fresh (disk)", flush=True)
        weights = None                                    # --init is the checkpoint of that step: the worker has it
    if a.resume_log:
        assert a.ref, "--resume_log needs --ref (the start model of the run)"
        rows0 = [json.loads(l) for l in open(os.path.join(a.out, "rl_log.jsonl"))]
        last0 = [r0 for r0 in rows0 if r0["step"] == a.resume_log - 1][-1]
        if not (v6 or rl_b):
            mu = last0["mu_next"]
        start = a.resume_log
        w_ts = last0.get("w_ts", 0.0)
        for _ in range(start):
            smp.step(a.groups_per_step)                   # the same draws as the original run: cursors and rng state
        st = dict(full=False)
    have_saved_history = v6 and a.resume and "v6_history" in st
    hist = st["v6_history"] if have_saved_history else []
    log_path = os.path.join(a.out, "rl_log.jsonl")
    if (a.resume or a.resume_log) and os.path.exists(log_path):
        for l in open(log_path):
            r0 = json.loads(l)
            if have_saved_history:
                if r0["step"] >= start:
                    raise ValueError("The v6 log already extends past this checkpoint. Resume into a fresh --out.")
            elif r0["step"] < start and not rl_b:
                if v6:
                    hist.append(r0["v6"])
                    continue
                m0 = dict(r0["math"])
                m0.setdefault("interrupt_mu", m0["interrupt"])
                hist.append(dict(step=r0["step"], math=m0, acc={t: v["s1"] for t, v in r0["stats"].items()
                                                                if t in ("gsm8k", "corr", "null", "dolly")},
                                 dolly_cheap=r0["stats"].get("dolly", {}).get("early_cheap"),
                                 mu_rate={t: r0["stats"][t].get("interrupt_mu") for t in ("gsm8k", "corr", "null")
                                          if t in r0["stats"]},
                                 corr_ack=r0["stats"].get("corr", {}).get(os.environ.get("RT_P4_ACK", "ack"))))
    if v6:
        if start and stop_think is not None and (not hist or any("think_lengths_by_task" not in h for h in hist)):
            ap.error("Cannot resume the v6 thinking gate without raw thinking lengths in the checkpoint history")
        if start and stop_gsm8k is not None and baseline is None and not hist:
            ap.error("Cannot resume the v6 GSM8K gate without step-0 history or --stop_baseline")
        if baseline is None and hist:
            baseline = p5_grpo.step0_stop_baseline(hist[0])
            if timing_policy:
                baseline["timing"] = p5_grpo.timing_baseline(hist[0]["timing"])
        if timing_policy and start and (baseline is None or any("timing" not in h for h in hist) or len(hist) != start):
            ap.error("Cannot resume timing policy gates without the full timing history")
        if start and ts_ids and (len(hist) != start or any("ts" not in h for h in hist)):
            ap.error("Cannot resume turn-state drift gates without the full turn-state history")
    if start and a.ts_ce_ratio and (w_ts is None or not 0.01 <= w_ts <= 1):
        ap.error("Cannot resume turn-state CE without its calibrated weight")
    if not a.ts_ce_ratio:
        w_ts = 0.0

    def write_info():
        args = vars(a).copy()
        if ts_ids is None:
            args.pop("ts_ce_ratio")
        info = dict(args=args, pool=len(pool), start=start)
        if baseline is not None:
            info["stop_baseline"] = baseline
            print(json.dumps(dict(stop_baseline=baseline)), flush=True)
        with open(os.path.join(a.out, f"rl_info_{start}.json"), "w") as info_file:
            json.dump(info, info_file, indent=1)

    if not v6 or baseline is not None or start >= a.steps:
        write_info()
    if a.resume and "torch_rng" in st:
        torch.set_rng_state(st["torch_rng"])
        if st["cuda_rng"] is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
    log = cleanup.enter_context(open(log_path, "a"))

    def save_trigger_model(path):
        policy.save_pretrained(path, safe_serialization=True,
                               state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
        tk.save_pretrained(path)

    stop_why = None
    MATH = ("gsm8k", "corr", "null")
    nan_steps = 0   # update_guard: steps with a non-finite loss term (abort at NAN_ABORT_STEPS)
    for step in range(start, a.steps):
        t0 = time.time()
        specs = smp.step(a.groups_per_step)
        req = dict(weights=weights, specs=specs, n=a.G, T_c=a.T_c, T_r=a.T_r, tag=f"step{step}", **request_options)
        if v6:
            # Reproduce both rollout RNG streams when the worker's request counter restarts at zero.
            req.update(seed=step, content_seed=a.seed + step)
        res = ask(req)
        t1 = time.time()
        v6_stats = {} if v6 else None
        R_, zv, groups, cell_zv = advantages(res["results"], mu, fixed_reward, v6_stats=v6_stats, **advantage_options)
        ts_stats = ts_rl.judgement_stats(R_, ts_ids.judgements) if ts_ids else None
        ts_stop = None
        timing_check = None
        if step in dump_token_steps:
            dump_token_advantages(os.path.join(a.out, f"token_adv_{step}.jsonl.gz"), R_, marker_args)
        p_hat = None
        if not rl_b:
            charge_key = "E_content" if v6 else keys()[0]
            p_hat = statistics.mean(bool(d["terms"][charge_key]) for d in R_)
        if v6:
            summary = p5_grpo.step_stats(R_, cell_zv)
            summary["dolly_group_early_content"] = p5_grpo.dolly_group_early_content(groups, a.G)
            if ts_ids:
                ts_stats["dolly_content_early"] = summary["by_task"]["dolly"]["E_content"]
                summary["ts"] = ts_stats
            if timing_policy:
                summary["timing"] = p5_grpo.timing_stats(R_)
            hist.append(p5_grpo.gate_history_step(summary, R_))
            if ts_ids:
                ts_stop = ts_rl.stop_check(hist, step)
            summary.update(v6_stats)
            if baseline is None:
                baseline = p5_grpo.step0_stop_baseline(summary)
                if timing_policy:
                    baseline["timing"] = p5_grpo.timing_baseline(summary["timing"])
                write_info()
            check = p5_grpo.stop_check(hist, stop_think, stop_gsm8k, a.stop_gsm8k_window,
                                       stop_think_window=a.stop_think_window, baseline=baseline)
            stop_why = check["why"] if check is not None and native_check is None else None
            if timing_policy:
                timing_check = p5_grpo.timing_stop(hist, baseline["timing"])
                if timing_check and timing_check["stop"]:
                    stop_why = (stop_why or []) + timing_check["why"]
        batch = [d for d in R_ if any(x == "model" for x in d["roles"])]
        for d in batch:
            d["gen"] = [1 if ro == "model" else 0 for ro in d["roles"]]
            if ts_ids:
                d["ts_grammar"] = ts_rl.grammar_at_tokens(d["ids"], d["gen"], ts_ids)
            d["spm"] = split_mask(d)
            for key, lab in (("lnm", "lab_N"), ("lym", "lab_Y"), ("lam", "lab_A")):
                m_ = [0] * len(d["ids"])
                for pos in d.get(lab, []):
                    if pos < len(m_):
                        m_[pos] = 1
                d[key] = m_
        n_tok = sum(sum(d["gen"][1:]) for d in batch)
        n_eps = max(1, len(batch))
        aux_on = a.aux_lambda > 0
        params = [p_ for p_ in policy.parameters() if p_.requires_grad]
        calibrate_ts = a.ts_ce_ratio > 0 and step == 0
        if calibrate_ts:
            pg_grads, ts_grads = [None] * len(params), [None] * len(params)
        if aux_on and "bufs" not in dir():
            bufs = ([torch.zeros_like(p_) for p_ in params], [torch.zeros_like(p_) for p_ in params])
        aux_val = 0.0
        w_task = {}
        if aux_on and a.aux_mode == "adaptive":
            g_n, g_y = collections.Counter(), collections.Counter()
            for d in batch:
                pm = dict(zip(d.get("split", []), d.get("split_p", [])))
                t_ = d["spec"]["task"]
                g_n[t_] += sum(pm.get(i_, 0.0) for i_ in d.get("lab_N", []))
                ys = [pm[i_] for i_ in d.get("lab_Y", []) if i_ in pm]
                if ys:
                    Q = math.exp(sum(math.log(max(1e-9, 1 - x)) for x in ys))
                    if 0 < Q < 1:
                        g_y[t_] += Q / (1 - Q) * (-math.log(Q))
            w_task = {t_: min(30.0, max(1.0, g_y[t_] / g_n[t_])) if g_n[t_] > 0 else 1.0 for t_ in set(g_n) | set(g_y)}
        pv = collections.defaultdict(lambda: collections.defaultdict(list))     # task -> class -> sampled p_t
        pno = collections.defaultdict(list)
        pyo = collections.defaultdict(list)
        policy.train()
        opt.zero_grad(set_to_none=True)
        kl_sum, pg_sum, expected_early_sum = 0.0, 0.0, 0.0
        nan_top = []
        ts_ce_sum = 0.0
        ts_calibration = {}
        d_max, d_top = 0.0, []                           # KL guard diagnostics
        batch.sort(key=lambda d: len(d["ids"]))
        for mb in micro_batches([(d,) for d in batch], a.micro_tokens):
            mb = [x[0] for x in mb]
            ids = pad([d["ids"] for d in mb], tk.pad_token_id, dev)
            att = pad([[1] * len(d["ids"]) for d in mb], 0, dev)
            gen = pad([d["gen"] for d in mb], 0, dev)
            spm = pad([d["spm"] for d in mb], 0, dev)
            ts_options = dict(ts_ids=ts_ids, ts_grammar=pad([d["ts_grammar"] for d in mb], 0, dev)) if ts_ids else {}
            ts_grammar_mb = ts_options.get("ts_grammar")
            if aux_on:
                lnm, lym, lam = (pad([d[k_] for d in mb], 0, dev) for k_ in ("lnm", "lym", "lam"))
            adv = advantage_tensor(mb, ids.device if a.credit == "token" else dev, a.credit)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.ts_ce_ratio:
                    lp, lp0, pair_lp = tempered_logprobs(policy, ids, att, gen, spm, a.T_c, a.T_r, tok_ids["r"], ban,
                                                        **ts_options, with_ts_pair=True)
                elif aux_on:
                    lp, lp0 = tempered_logprobs(policy, ids, att, gen, spm, a.T_c, a.T_r, tok_ids["r"], ban, with_p0=True,
                                                detach_r=a.aux_detach_er, **ts_options)
                elif a.credit_expected_early:
                    lp, lp0 = tempered_logprobs(policy, ids, att, gen, spm, a.T_c, a.T_r, tok_ids["r"], ban,
                                                with_p0=True, **ts_options)
                else:
                    lp = tempered_logprobs(policy, ids, att, gen, spm, a.T_c, a.T_r, tok_ids["r"], ban, **ts_options)
            pg_loss = loss = -(adv * lp).sum() / max(1, n_tok)
            pg_sum += float(pg_loss.detach())
            if a.ts_ce_ratio:
                ts_ce = ts_rl.judgement_ce(pair_lp, mb, n_tok, ts_ids.ts_end)
                ts_ce_sum += float(ts_ce.detach())
                if calibrate_ts:
                    for term, accum in ((pg_loss, pg_grads), (ts_ce, ts_grads)):
                        for i, grad in enumerate(torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)):
                            if grad is not None:
                                if accum[i] is None:
                                    accum[i] = grad.detach()
                                else:
                                    accum[i].add_(grad)
                    del term, accum
                else:
                    loss = loss + w_ts * ts_ce
            if a.credit_expected_early:
                early_loss = a.lambda_pre * expected_early_loss(lp0, mb, a.T_r, n_tok)
                loss = loss + early_loss
                expected_early_sum += float(early_loss.detach())
            if ref is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lr_ = tempered_logprobs(ref, ids, att, gen, spm, a.T_c, a.T_r, tok_ids["r"], ban, **ts_options)
                dlt_raw = lr_ - lp
                dlt = dlt_raw.clamp(-a.kl_clip, a.kl_clip)   # per-token log-ratio clip
                kl = (torch.exp(dlt) - dlt - 1).sum() / max(1, n_tok)
                da = dlt_raw.detach().abs()
                finite = torch.isfinite(lp.detach()) & torch.isfinite(lr_.detach())
                if not bool(finite.all()) and len(nan_top) < 20:
                    rows_n, cols_n = gen[:, 1:].bool().nonzero(as_tuple=True)
                    adv_f = adv.detach().reshape(-1) if adv.numel() == lp.numel() else None
                    for i_ in (~finite).nonzero(as_tuple=True)[0][:20 - len(nan_top)].tolist():
                        b_, c_ = int(rows_n[i_]), int(cols_n[i_]) + 1
                        nan_top.append(dict(id=mb[b_]["spec"].get("pool_id"), task=mb[b_]["spec"]["task"], pos=c_,
                                            token_id=int(mb[b_]["ids"][c_]), token=tk.decode([mb[b_]["ids"][c_]]),
                                            lp=float(lp[i_]), lr=float(lr_[i_]),
                                            adv=None if adv_f is None else float(adv_f[i_]),
                                            split=bool(mb[b_]["spm"][c_]),
                                            grammar=None if ts_grammar_mb is None else int(ts_grammar_mb[b_, c_])))
                da = torch.where(torch.isfinite(da), da, torch.zeros_like(da))
                d_max = max(d_max, float(da.max())) if da.numel() else d_max
                if da.numel():
                    # top tokens of this micro-batch: (|d|, episode, position) via the row-major gen mask
                    k_ = min(5, da.numel())
                    vals, idx = da.topk(k_)
                    rows_, cols_ = gen[:, 1:].bool().nonzero(as_tuple=True)
                    for v_, i_ in zip(vals.tolist(), idx.tolist()):
                        b_, c_ = int(rows_[i_]), int(cols_[i_]) + 1
                        d_top.append(dict(d=round(v_, 3), id=mb[b_]["spec"].get("pool_id"), task=mb[b_]["spec"]["task"],
                                          pos=c_, token=tk.decode([mb[b_]["ids"][c_]]),
                                          lp=round(float(lp[i_]), 3), lr=round(float(lr_[i_]), 3),
                                          split=bool(mb[b_]["spm"][c_])))
                loss = loss + a.beta * kl
                kl_sum += float(kl.detach())
            if not aux_on:
                loss.backward()
                continue
            # v5: the GRPO(+KL) and the aux gradients go to separate buffers (their norms are logged), summed below
            selm = gen[:, 1:].bool()
            rows_f = selm.nonzero(as_tuple=True)[0]
            ln_f, ly_f, la_f = (m_[:, 1:][selm].to(lp0.dtype) for m_ in (lnm, lym, lam))
            aux_rows, s_n, s_y, has_y = aux_timing_loss(lp0, rows_f, ln_f, ly_f, len(mb))
            if a.aux_mode == "n":
                aux_rows = -s_n                                             # probe: the N term only
            elif a.aux_mode == "adaptive":
                w_rows = torch.tensor([w_task.get(d_["spec"]["task"], 1.0) for d_ in mb], device=dev, dtype=s_n.dtype)
                aux_rows = w_rows * (-s_n) + (aux_rows + s_n)               # w_N * N term + Y term
            loss_aux = a.aux_lambda * aux_rows.sum() / n_eps
            aux_val += float(loss_aux)
            with torch.no_grad():
                p_f = lp0.exp()
                for b_, d_ in enumerate(mb):
                    t_ = d_["spec"]["task"]
                    rsel = rows_f == b_
                    for cname, mm in (("N", ln_f), ("Y", ly_f), ("A", la_f)):
                        vv = p_f[rsel & (mm > 0)]
                        if vv.numel():
                            pv[t_][cname].append(vv.float().cpu())
                    pno[t_].append(float(torch.exp(s_n[b_])))
                    if bool(has_y[b_]):
                        pyo[t_].append(float(1 - torch.exp(s_y[b_])))
            loss.backward(retain_graph=True)
            for p_, b_ in zip(params, bufs[0]):
                if p_.grad is not None:
                    b_.add_(p_.grad)
                    p_.grad = None
            if loss_aux.requires_grad:
                loss_aux.backward()
                for p_, b_ in zip(params, bufs[1]):
                    if p_.grad is not None:
                        b_.add_(p_.grad)
                        p_.grad = None
        if calibrate_ts:
            def batch_grad_norm(grads):
                norms = [g.norm() for g in grads if g is not None]
                return float(torch.stack(norms).norm()) if norms else 0.0

            ts_calibration, ts_bounds_stop = ts_rl.calibrate_ce_weight(
                a.ts_ce_ratio, batch_grad_norm(pg_grads), batch_grad_norm(ts_grads), a.out)
            w_ts = ts_calibration["w_ts"]
            if not ts_bounds_stop:
                for param, grad in zip(params, ts_grads, strict=True):
                    if grad is not None:
                        if param.grad is None:
                            param.grad = grad.mul_(w_ts)
                        else:
                            param.grad.add_(grad, alpha=w_ts)
            del pg_grads, ts_grads
        gn_grpo = gn_aux = None
        if aux_on:
            gn_grpo = float(torch.norm(torch.stack([b_.norm() for b_ in bufs[0]])))
            gn_aux = float(torch.norm(torch.stack([b_.norm() for b_ in bufs[1]])))
            if a.aux_target_ratio and not getattr(a, "_calibrated", False) and gn_aux > 0:
                # lambda from a one-step measurement (|grad_aux| is linear in lambda)
                scale = a.aux_target_ratio * gn_grpo / gn_aux
                for b_ in bufs[1]:
                    b_.mul_(scale)
                a.aux_lambda *= scale
                aux_val *= scale
                gn_aux *= scale
                a._calibrated = True
                print(f"lambda calibrated at step {step}: {a.aux_lambda:.5f} (target aux:GRPO {a.aux_target_ratio})", flush=True)
            for p_, b0, b1 in zip(params, bufs[0], bufs[1]):
                p_.grad = b0 + b1
                b0.zero_()
                b1.zero_()
        gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
        skip, nonfinite = update_guard(kl_sum, pg_sum, gn, a.kl_abort, ts_ce_sum if ts_ids else None)
        if nonfinite:
            nan_steps += 1
            json.dump(dict(step=step, kl=str(kl_sum), pg=str(pg_sum), grad_norm=str(gn),
                           ts_ce=str(ts_ce_sum) if ts_ids else None, skipped=True, nan_steps=nan_steps, tokens=nan_top),
                      open(os.path.join(a.out, f"nan_guard_{step}.json"), "w"), indent=1)
            print(f"step {step}: non-finite loss term (kl {kl_sum}, pg {pg_sum}, grad {gn}): update skipped "
                  f"(nan_guard_{step}.json)", flush=True)
            if nan_steps >= NAN_ABORT_STEPS:
                json.dump(dict(step=step, nan_steps=nan_steps), open(os.path.join(a.out, "nan_abort.json"), "w"))
                raise SystemExit(f"step {step}: {nan_steps} steps with non-finite loss terms; aborting (nan_abort.json)")
        if skip or d_max > a.kl_clip:
            d_top.sort(key=lambda x: -x["d"])
            json.dump(dict(step=step, kl=kl_sum, grad_norm=gn, d_max=d_max, skipped=skip, top=d_top[:20]),
                      open(os.path.join(a.out, f"kl_guard_{step}.json"), "w"), indent=1)
        if skip:
            print(f"step {step}: KL {kl_sum:.4f} > {a.kl_abort}: update skipped (kl_guard_{step}.json)", flush=True)
        if timing_policy and kl_sum > a.kl_abort:
            why = f"KL {kl_sum:.4f} > {a.kl_abort}"
            stop_why = (stop_why or []) + [why]
            timing_check = dict(timing_check or {}, stop=True, why=(timing_check or {}).get("why", []) + [why])
        if (a.resume or a.resume_log) and not st.get("full") and step - start < a.rewarm:
            for g_ in opt.param_groups:
                g_["lr"] = a.lr * (step - start + 1) / a.rewarm
        timing_gate_stop = timing_policy and bool(stop_why)
        if not skip and not ts_bounds_stop and not timing_gate_stop:
            opt.step()
        t2 = time.time()
        verdict = None
        native_row = None
        if native_check is not None and not ts_bounds_stop and not timing_gate_stop:
            native_row, verdict = native_check.step(step + 1, None if ts_stop else check, save_trigger_model)
            if native_row["stop"]:
                stop_why = native_row["why"]
        if ts_stop:
            stop_why = (stop_why or []) + ts_stop["why"]
        wdir = None
        if not ts_bounds_stop and (not v6 or (step + 1 < a.steps and not stop_why)):
            wdir = os.path.join(a.ctl, f"w_{step}")
            policy.save_pretrained(wdir, safe_serialization=True,
                                   state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
            tk.save_pretrained(wdir)
        if weights and os.path.isdir(weights) and weights.startswith(a.ctl) and a.rotate:
            shutil.rmtree(weights)                         # the previous transport dump (this run's own, on local scratch)
        weights = wdir
        if v6 or rl_b:
            mu_log = {}
        elif isinstance(mu, dict):
            mu_used = dict(mu)
            p_task = {}
            for t_ in mu:
                dt = [d for d in R_ if d["spec"]["task"] == t_]
                if dt:
                    p_task[t_] = statistics.mean(bool(d["terms"][keys()[0]]) for d in dt)
                    mu[t_] = min(1.0, max(0.0, mu[t_] + a.eta * (p_task[t_] - a.p_star)))
            mu_log = dict(mu={k: round(v, 4) for k, v in mu_used.items()}, mu_next={k: round(v, 4) for k, v in mu.items()},
                          p_hat_task={k: round(v, 4) for k, v in p_task.items()})
        else:
            mu_used = mu
            mu = min(1.0, max(0.0, mu + a.eta * (p_hat - a.p_star)))
            mu_log = dict(mu=round(mu_used, 4), mu_next=round(mu, 4))
        aux_log = {}
        if aux_on:
            aux_log = dict(aux_loss=round(aux_val, 5), grad_norm_grpo=round(gn_grpo, 4), grad_norm_aux=round(gn_aux, 4),
                           aux_grpo_ratio=round(gn_aux / max(gn_grpo, 1e-12), 3), clip_factor=round(min(1.0, 1.0 / max(gn, 1e-12)), 4),
                           aux_lambda=round(a.aux_lambda, 6), aux_mode=a.aux_mode, w_N={k: round(v, 2) for k, v in w_task.items()},
                           p_class={t_: {c_: dict(p50=round(float(torch.cat(v_).median()), 6),
                                                  p99=round(float(torch.quantile(torch.cat(v_)[:2 ** 24], .99)), 5),
                                                  n=int(sum(x.numel() for x in v_)))
                                         for c_, v_ in cl.items()} for t_, cl in pv.items()},
                           p_no_N={t_: round(statistics.mean(v_), 4) for t_, v_ in pno.items()},
                           p_open_Y={t_: round(statistics.mean(v_), 4) for t_, v_ in pyo.items()})
        row = dict(step=step, **mu_log, **aux_log, p_hat=None if rl_b else round(p_hat, 4), kl_d_max=round(d_max, 3),
                   update_skipped=skip or ts_bounds_stop or timing_gate_stop,
                   zero_var_groups=round(zv, 4), n_train_tokens=n_tok, kl=kl_sum, pg=pg_sum, grad_norm=gn,
                   t_rollout=res["t_rollout"], t_score=res.get("t_score"), t_train=t2 - t1, t_step=time.time() - t0,
                   model_tokens=res["n_model_tokens"])
        if any(d.get("exact_r") and "policy_terms" in d for d in R_):
            row["c3"] = c3_stats(R_)
        if ts_ids:
            weighted_ce = abs(w_ts * ts_ce_sum) if not ts_bounds_stop else 0.0
            magnitude = abs(pg_sum) + abs(expected_early_sum) + abs(a.beta * kl_sum) + weighted_ce
            row.update(w_ts=w_ts, ts_ce=ts_ce_sum, ts_ce_share=weighted_ce / magnitude if magnitude else 0.0)
            if not v6:
                row["ts"] = ts_stats
            if ts_calibration:
                row["ts_ce_calibration"] = ts_calibration
        if optimizer_restarted and step == start:
            row["optimizer_state"] = "restarted fresh (disk)"
        if v6:
            summary["kl"] = hist[-1]["kl"] = row["kl"]
            row["v6"] = summary
            if timing_policy:
                row["token_credit"] = timing_credit_stats(R_, tok_ids["r"])
            elif a.credit == "token":
                row["token_credit"], row["situ"] = token_credit_stats(R_, a.lambda_pre if a.credit_expected_early else 1.0)
                if a.credit_expected_early:
                    row["token_credit"]["expected_early_loss"] = expected_early_sum
            if ts_stop:
                row["check"] = dict(native_row or {}, step=step + 1, stop=True, why=stop_why, turnstate=ts_stop)
            elif native_row is not None:
                row["check"] = native_row
            elif check is not None:
                row["check"] = dict(step=step + 1, **check)
            if timing_check is not None:
                row["check"] = dict(row.get("check", {}), step=step + 1, stop=bool(stop_why),
                                    why=stop_why or [], timing=timing_check)
        elif rl_b:
            row.update(accuracy=statistics.mean(d["r"] for d in R_))
        else:
            row.update(stats=step_stats(R_, tok_ids), situ=situ(R_, tok_ids))
            mt = [d for d in R_ if d["spec"]["task"] in MATH]
            row["math"] = dict(interrupt=round(statistics.mean(d["terms"]["interrupt"] for d in mt), 4) if mt else None,
                               interrupt_mu=round(statistics.mean(bool(d["terms"].get(keys()[0])) for d in mt), 4)
                               if mt else None,
                               no_reply=round(statistics.mean(d["terms"]["no_reply"] for d in mt), 4) if mt else None)
            row["math"]["early_cheap"] = round(statistics.mean(bool(d["terms"].get(keys()[1])) for d in mt), 4) if mt else None
            hist.append(dict(step=step, math=row["math"], acc={t: v["s1"] for t, v in row["stats"].items()
                                                             if t in MATH + ("dolly",)},
                             dolly_cheap=row["stats"].get("dolly", {}).get("early_cheap"),
                             mu_rate={t: row["stats"][t]["interrupt_mu"] for t in MATH if t in row["stats"]},
                             corr_ack=row["stats"].get("corr", {}).get(os.environ.get("RT_P4_ACK", "ack"))))
            hist[-1]["math"].setdefault("interrupt_mu", hist[-1]["math"]["interrupt"])
            stop_why = None
            hist[-1]["think"] = {t_: row["stats"][t_]["think_median"] for t_ in MATH + ("dolly",) if t_ in row["stats"]}
            hist[-1]["np99"] = {t_: v_["N"]["p99"] for t_, v_ in (row.get("p_class") or {}).items() if "N" in v_}
            hist[-1]["yp50"] = {t_: v_["Y"]["p50"] for t_, v_ in (row.get("p_class") or {}).items() if "Y" in v_}
            if a.stop_y and len(hist) >= 3 and step - start >= 2:
                why_y = []
                for t_, v0 in hist[0]["yp50"].items():
                    now_ = statistics.mean(h["yp50"].get(t_, v0) for h in hist[-3:])
                    if now_ < 0.8 * v0:
                        why_y.append(f"{t_} Y p50 {now_:.4f} < 0.8 x step 0 ({v0:.4f})")
                if why_y:
                    row["check_y"] = why_y
                    stop_why = (stop_why or []) + why_y
            if a.stop_np99 and len(hist) >= 3 and step - start >= 2:
                why_n = []
                for t_, v0 in hist[0]["np99"].items():
                    now_ = statistics.mean(h["np99"].get(t_, v0) for h in hist[-3:])
                    if now_ > 1.5 * v0:
                        why_n.append(f"{t_} N p99 {now_:.4f} > 1.5 x step 0 ({v0:.4f})")
                if why_n:
                    row["check_np99"] = why_n
                    stop_why = (stop_why or []) + why_n
            if a.stop_v5 and len(hist) >= 5 and step - start >= 4:
                last = hist[-5:]
                why = []
                for t_ in MATH + ("dolly",):
                    th0 = hist[0]["think"].get(t_)
                    thn = statistics.median(h["think"].get(t_, 0) for h in last)
                    if th0 and thn < 0.7 * th0:
                        why.append(f"{t_} thinking {thn} < 70% of step 0 ({th0})")
                    base = statistics.median(h["acc"][t_] for h in hist[:3])
                    now = statistics.mean(h["acc"][t_] for h in last)
                    if now < base - 0.08:
                        why.append(f"{t_} s1 {now:.3f} < {base:.3f} - 0.08")
                row["check"] = dict(step=step + 1, think_step0=hist[0]["think"],
                                    think_now={t_: statistics.median(h["think"].get(t_, 0) for h in last) for t_ in hist[0]["think"]},
                                    stop=bool(why), why=why)
                stop_why = ((stop_why or []) + why) or None
            if a.stop_v2 and len(hist) >= 5 and step - start >= 4:
                last = hist[-5:]
                pm = statistics.mean(h["math"]["interrupt_mu"] for h in last)
                nm = statistics.mean(h["math"]["no_reply"] for h in last)
                base = {t: statistics.median(h["acc"][t] for h in hist[:3]) for t in MATH + ("dolly",)}
                now = {t: statistics.mean(h["acc"][t] for h in last) for t in MATH + ("dolly",)}
                # early_cheap must not take over (Dolly > 60%, math > 10%, rolling-5)
                dc = statistics.mean(h.get("dolly_cheap") or 0 for h in last)
                mc = statistics.mean(h["math"].get("early_cheap") or 0 for h in last)
                mu_max = max(mu.values()) if isinstance(mu, dict) else mu
                # math no-reply limit relative to this run's own first step: max(5%, step 0 + 2 points)
                nr_lim = max(0.05, hist[0]["math"]["no_reply"] + 0.02)
                # v4 : math mu-charged per task; corr acknowledgement against the median of steps 0-2
                per_task = {t: statistics.mean(h["mu_rate"].get(t) or 0 for h in last) for t in MATH} if "mu_rate" in last[0] else {}
                acks = [h.get("corr_ack") for h in hist[:3] if h.get("corr_ack") is not None]
                ack_now = [h.get("corr_ack") for h in last if h.get("corr_ack") is not None]
                ack_drop = (statistics.median(acks) - statistics.mean(ack_now)) if acks and ack_now else 0.0
                why = ([f"dolly early_cheap {dc:.3f} > 0.60"] if dc > 0.60 else []) + \
                      [f"{t} mu-charged interruptions {v:.3f} >= 0.08" for t, v in per_task.items() if v >= 0.08] + \
                      ([f"corr acknowledgement -{100 * ack_drop:.1f} points"] if ack_drop > 0.05 else []) + \
                      ([f"math early_cheap {mc:.3f} > 0.10"] if mc > 0.10 else []) + \
                      ([f"math mu-charged interruptions {pm:.3f} >= 0.08"] if pm >= 0.08 else []) + \
                      ([f"math no-reply {nm:.3f} > {nr_lim:.3f}"] if nm > nr_lim else []) + \
                      ([f"mu {mu_max:.3f} > 0.8"] if mu_max > 0.8 else [])
                flag = {t: round(100 * (base[t] - now[t]), 1) for t in base if base[t] - now[t] > 0.05}
                row["check"] = dict(step=step + 1, p_math_mu=round(pm, 4), no_reply_math=round(nm, 4), mu_max=round(mu_max, 4),
                                    per_task_mu_charged={t: round(v, 4) for t, v in per_task.items()}, corr_ack_drop=round(ack_drop, 4),
                                    dolly_cheap=round(dc, 4), math_cheap=round(mc, 4),
                                    acc_base_median=base, acc_now=now, acc_flag=flag, stop=bool(why), why=why)
                stop_why = why or None
            if a.check_at and step + 1 == a.check_at and not a.stop_v2:
                # rolling over the last 5 steps; accuracy against the mean of the run's first 3 steps
                last = hist[-5:]
                p_math = statistics.mean(h["math"]["interrupt"] for h in last)
                nr_math = statistics.mean(h["math"]["no_reply"] for h in last)
                base = {t: statistics.mean(h["acc"][t] for h in hist[:3] if t in h["acc"]) for t in MATH + ("dolly",)}
                now = {t: statistics.mean(h["acc"][t] for h in last if t in h["acc"]) for t in MATH + ("dolly",)}
                drops = {t: round(100 * (base[t] - now[t]), 1) for t in base}
                why = []
                if p_math >= 0.08:
                    why.append(f"math interruptions {p_math:.3f} >= 0.08")
                nr_lim = max(0.05, hist[0]["math"]["no_reply"] + a.nr_margin)
                if nr_math > nr_lim:
                    why.append(f"math no-reply {nr_math:.3f} > {nr_lim:.3f}")
                why += [f"{t} accuracy -{d} points" for t, d in drops.items() if d > 5]
                row["check"] = dict(step=step + 1, p_math=round(p_math, 4), no_reply_math=round(nr_math, 4),
                                    no_reply_limit=round(nr_lim, 4),
                                    acc_base=base, acc_now=now, drops=drops, stop=bool(why), why=why)
                stop_why = why or None
        gate_stop = v6 and bool(stop_why)
        if (step in a.dump_at or stop_why or ts_bounds_stop) and not gate_stop:
            dump_rollouts(os.path.join(a.out, f"rollouts_{step}.jsonl.gz"), R_, tk, tok_ids["r"])
        log.write(json.dumps(row) + "\n")
        log.flush()
        if v6:
            print(json.dumps(p5_grpo.compact_step(row), separators=(",", ":")), flush=True)
        elif rl_b:
            print(json.dumps(row), flush=True)
        else:
            s_all = row["stats"]["all"]
            print(json.dumps(dict(step=step, r=s_all["r"], s1=s_all["s1"], interrupt=s_all["interrupt"],
                                  math_interrupt=row["math"]["interrupt"], math_no_reply=row["math"]["no_reply"],
                                  no_reply=s_all["no_reply"], t_ans_p50=s_all["t_ans_p50"], mu=row["mu"], kl=round(kl_sum, 5),
                                  zv=row["zero_var_groups"], t_step=round(row["t_step"], 1))), flush=True)
        if ts_bounds_stop:
            print(f"turn-state CE weight out of bounds: {w_ts} (ts_ce_bounds_stop.json)", flush=True)
            break
        if step + 1 in a.save_at or gate_stop:
            cd = os.path.join(a.out, f"ckpt_{step + 1}")
            resume_path = os.path.join(a.out, f"resume_{step + 1}.pt")
            if v6 and os.path.lexists(resume_path):
                raise FileExistsError(resume_path)
            policy_state = policy.state_dict()
            variant = None
            if gate_stop:
                optimizer_state = opt.state_dict()
                free_before = shutil.disk_usage(a.out).free
                variant = stop_checkpoint_variant(policy_state, optimizer_state, free_before, a.stop_ckpt_min_free_gb)
                if ts_stop and variant == "skipped":
                    variant = "weights_only"
            if variant != "skipped":
                if v6:
                    os.mkdir(cd)
                policy.save_pretrained(cd, safe_serialization=True,
                                       state_dict={k: v.to(torch.bfloat16) for k, v in policy_state.items()})
                tk.save_pretrained(cd)
            if gate_stop:
                free_gb = free_before / GIB
                full = variant == "full"
            else:
                # Scheduled saves follow the p4_plan §8 disk floor.
                free_gb = shutil.disk_usage(a.out).free / GIB
                full = a.resume_full and free_gb - 21 >= 30
            st = dict(mu=mu, step=step + 1, order=smp.order, rng=rng.getstate(), full=full)
            if ts_ids:
                st["w_ts"] = w_ts
            if v6 and (ts_ids or timing_policy):
                st["v6_history"] = hist
            if full:
                st.update(policy=policy_state, opt=optimizer_state if gate_stop else opt.state_dict())
            if gate_stop or timing_policy:
                st.update(torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
            if gate_stop:
                st.update(check=row["check"], v6_history=hist)
                if not full:
                    st["optimizer_state"] = DISK_OMITTED
            with open(resume_path, "xb" if v6 else "wb") as state_file:
                torch.save(st, state_file)
            print(f"resume state {'full' if full else 'light'} (free {free_gb:.0f} GB)", flush=True)
            if timing_policy and a.resume_full and not full and not gate_stop:
                raise OSError("Insufficient disk space for the full timing-policy segment checkpoint")
            if variant == "skipped":
                print("checkpoint skipped: disk", flush=True)
            else:
                open(os.path.join(cd, "DONE"), "w").write(str(step + 1))
                if gate_stop:
                    dump_rollouts(os.path.join(a.out, f"rollouts_{step}.jsonl.gz"), R_, tk, tok_ids["r"])
            if gate_stop:
                row["check"].update(checkpoint_variant=variant, free_gib_before=free_gb,
                                    free_gib_after=shutil.disk_usage(a.out).free / GIB)
        if stop_why:
            cd = os.path.join(a.out, f"ckpt_{step + 1}")
            if not gate_stop and not os.path.exists(cd):
                policy.save_pretrained(cd, safe_serialization=True,
                                       state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
                tk.save_pretrained(cd)
            with open(os.path.join(a.out, f"STOPPED_{step + 1}.json"), "x" if gate_stop else "w") as stopped_file:
                stopped = row["check"]
                if verdict is not None:
                    summary = stopped["verdict"]
                    stopped = dict(stopped, verdict=verdict, trigger_step=summary["step"],
                                   trigger_checkpoint=summary["checkpoint"])
                json.dump(stopped, stopped_file, indent=1)
            if ts_stop:
                with open(os.path.join(a.out, "stop_rule.json"), "x") as rule_file:
                    json.dump(dict(ts_stop, checkpoint=cd, checkpoint_variant=variant), rule_file, indent=2)
            print("stop check failed: " + "; ".join(stop_why), flush=True)
            break
    open(os.path.join(a.ctl, "STOP"), "w").write("done")
    if ts_bounds_stop or (stop_why and (ts_stop or timing_policy)):
        raise SystemExit(1)
    if not stop_why:                                     # a run stopped by the check has STOPPED_<k>.json instead
        json.dump(dict(done=True, steps=a.steps), open(os.path.join(a.out, f"done_{a.steps}.json"), "w"))


if __name__ == "__main__":
    main()
