"""P4 rollout worker (vLLM venv): streaming episodes for the GRPO trainer (rtstream.p4_grpo) through files, protocol
as smodel.rl.worker:
  trainer writes  CTL/req_<n>.json  {weights (HF dir or null), specs, n, temperature, tag}   (.tmp, then renamed)
  worker writes   CTL/res_<n>.json  {results, t_reload, t_rollout, n_model_tokens}
  CTL/STOP        the worker exits
Each spec becomes one episode plan (p2_build's arrival model, as threshold_eval.plans_for); the plan is run n times
with the tempered policy (steprule rule tsample): content tokens at T_c, and outside a reply the
[r]-vs-other split at T_r on the untempered P([r]); no opening rule. split lists the positions where the split applied
(the trainer computes the same tempered logprobs there). Each result carries the dump fields of threshold_eval, the policy-sampled mask (role
model), and the reward terms of rtstream.p4_reward (the trainer adds mu). New weights are loaded in place
(collective_rpc reload_weights) and the prefix cache is reset.
Usage: CUDA_VISIBLE_DEVICES=G PYTHONPATH=. python -m rtstream.p4_worker --model INIT --ctl "$RTSTREAM_TRANSPORT/RUN"
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import json
import os
from pathlib import Path
import time



def native_policy(control=False):
    """Call before engine startup. Ordinary readers never enter this path."""
    draw = os.environ.setdefault("RT_CONTENT_DRAW", "full")
    exact = os.environ.get("RT_EXACT_R") == "1"
    if draw not in ("full", "topk_redraw"):
        raise ValueError("Invalid RT_CONTENT_DRAW")
    if not control and (not exact or draw != "full" or os.environ.get("RL_SPLIT_FROM", "raw") != "raw"):
        raise ValueError("Native RL requires RT_EXACT_R=1, RT_CONTENT_DRAW=full and RL_SPLIT_FROM=raw")
    if os.environ.get("RT_DECISION_HEAD") or float(os.environ.get("RT_R_BIAS", "0")):
        raise ValueError("Native RL requires an unbiased native split")
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0", RT_STEP_TOPK="20")


def instrument(drv):
    from .rl_sampler import install

    drv.llm.collective_rpc(install, args=(drv.I.r,))
    drv.record_policy = True


def rollout_judgements(result, episode):
    from analysis.exp02.turnstate_export import judgement_labels

    records = list(zip(result.judgement_positions, result.machine.judgements,
                       result.rule_log.get("judgement_probs", ()), strict=True))
    labels = dict(judgement_labels(episode, {pos: (None, ck) for pos, (ck, _, _), _ in records}))
    out = []
    for pos, (clock, token, label), (_, _, pair_p_end) in records:
        expected, weight, _ = labels[pos]
        if label != expected:
            raise ValueError(f"Turn-state label mismatch at position {pos}: {label} != {expected}")
        out.append(dict(pos=pos, clock=clock, token=token, label=label, weight=weight, pair_p_end=pair_p_end))
    return out


def undelivered_events(machine):
    delivered = {a.utt for a in machine.arrivals[:machine.nxt] if a.turn_end}
    fired = {i for i, _, _ in machine.fired}
    return [dict(type=event.label, anchor=event.anchor,
                 reason="time_or_token_cap" if i in fired else f"no_{event.anchor}")
            for i, event in enumerate(machine.events) if i + 1 not in delivered]


def rollouts(req, k, drv, tok, I, stok, sc, p5_sc=None, timing_labels=None):
    from .eval.threshold_eval import plans_for
    from .p4_reward import label_steps

    specs = req["specs"]
    timing = req.get("reward") == "timing_policy"
    v6 = req.get("reward") == "v6" or timing
    native = req.get("reward") == "native_abc"
    prepared = [] if v6 or native or I.judgements else None
    cap = int(req.get("max_model_tokens", 0))
    plans = (plans_for(specs, tok, I, stok, prepared_specs=prepared, max_model_tokens=cap)
             if prepared is not None or cap else plans_for(specs, tok, I, stok))
    n = req["n"]
    # the tempered policy : content at T_c, the [r]-vs-other split outside replies at T_r
    os.environ["RT_CONTENT_T"] = str(req.get("T_c", 1.0))
    seed_options = {"content_seed": req["content_seed"]} if "content_seed" in req else {}
    if "rng_keys" in req:
        if (not native or req["tag"] != "null_seeds" or "content_seed" not in req
                or len(req["rng_keys"]) != len(plans) * n):
            raise ValueError("Invalid null resampling keys")
        seed_options["rng_keys"] = req["rng_keys"]
    if I.judgements:
        ts_policy = req.get("ts_policy")
        if ts_policy is None and os.environ.get("RT_TS_SAMPLE") == "1":
            ts_policy = "sample"
        seed_options["ts_policy"] = ts_policy
    if req.get("observe_c3"):
        seed_options["observe_c3"] = True
    if native:
        # The horizon starts after input. Include the whole listening period too.
        for plan in plans:
            plan.max_model_tokens = max(cap, plan.t_max)
    greedy = native and req["T_c"] == 0
    if greedy:
        drv.record_policy = False
    try:
        res = drv.run([p for p in plans for _ in range(n)], "tsample", float(req.get("T_r", 1.0)),
                      seed=int(req.get("seed", k)), **seed_options)
    finally:
        if greedy:
            drv.record_policy = True
    t2 = time.time()
    out = []
    for j, r in enumerate(res):
        sp = specs[j // n]
        m = r.machine
        d = dict(spec=sp, ids=list(m.tl.ids), roles=list(m.tl.roles), clock_at=list(m.tl.clock_at),
                 prompt_len=m.tl.prompt_len, input_end=m.input_end, done=m.done,
                 arrivals=[(x.step, x.utt, x.idx, len(x.ids), x.onset) for x in m.arrivals])
        if I.judgements:
            d["main_last"] = m.main_last
            # Use every scheduled main arrival for the SFT rule, even when the rollout hit its cap.
            d["judgements"] = rollout_judgements(r, dict(d, spec=prepared[j // n]))
        if native:
            from .rl_native_reward import score
            arrivals = d["arrivals"]
            d.update(spec=prepared[j // n], arrivals=arrivals[:m.nxt], episode_end=m.tl.clock,
                     main_last=m.main_last, horizon_hit=m.tl.clock >= plans[j // n].t_max, split=r.split)
            terms = score(d, tok, timing_labels, req["b_gsm8k_extractor"], arrivals[m.nxt:])
        elif req.get("reward") == "parity":
            terms = {}
        elif req.get("reward") == "rl_b":
            from .rl_scorer import correct
            terms = dict(s=float(correct(d, tok, boxed=req.get("boxed", False))))
        elif v6:
            open_now = timing and req.get("timing_open_now", False)
            pending_arrivals = d["arrivals"][m.nxt:] if open_now else ()
            d.update(spec=prepared[j // n], main_last=m.main_last, episode_end=m.tl.clock,
                     arrivals=d["arrivals"][:m.nxt], model_token_cap_hit=m.model_token_cap_hit)
            d["undelivered_events"] = undelivered_events(m)
            if timing:
                if timing_labels is None:
                    raise ValueError("timing_policy rollouts require the structural labels")
                d["split"] = r.split
                trace = dict(d, pending_arrivals=pending_arrivals) if pending_arrivals else d
                terms = p5_sc.score(trace, timing_labels=timing_labels, lam_l=req["lam_l"],
                                    post_end_mult=req.get("post_end_mult", 1.0), open_now=open_now,
                                    penalty_mult=req.get("timing_penalty_mult", 1.0))
            else:
                terms = p5_sc.score(d)
        else:
            terms = sc.score(dict(d))
            terms.pop("task", None)
            d.pop("kinds", None)
            lab_n, lab_y, lab_a = label_steps(d, I.r, I.t)
            d.update(lab_N=lab_n, lab_Y=lab_y, lab_A=lab_a)
        if cap and not v6:
            d["model_token_cap_hit"] = m.model_token_cap_hit
        if I.judgements:
            if v6:
                d["post_end_think_tokens"] = terms["think_tokens"] - terms["mid_input_think_tokens"]
            else:
                from analysis.exp02.p3_metrics import derive_kinds

                derive_kinds(d, tok)
                d["post_end_think_tokens"] = sum(kind == "think" and ck >= m.main_last
                                                for kind, ck in zip(d.pop("kinds"), d["clock_at"]))
            d.setdefault("model_token_cap_hit", m.model_token_cap_hit)
        d.update(gid=j // n, terms=terms, split=r.split, split_p=r.split_p,
                 opens=[o[0] for o in r.rule_log["opens"]])
        if hasattr(r, "policy_terms"):
            if len(r.policy_terms) != d["roles"].count("model"):
                raise RuntimeError("Incomplete native policy scores")
            d.update(policy_terms=r.policy_terms, blocked=r.blocked, pure_effect=r.pure_effect,
                     content_draw=os.environ["RT_CONTENT_DRAW"])
            if hasattr(r, "c3"):
                if len(r.c3) != len(r.split):
                    raise RuntimeError("Incomplete C3 diagnostics")
                d["c3"] = r.c3
        if r.rule_log.get("exact_r"):
            d["exact_r"] = True
        out.append(d)
    return out, t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", action="store_true", help="allow native parity negative controls")
    a = ap.parse_args()
    ctl = Path(a.ctl)
    ctl.mkdir(parents=True, exist_ok=True)
    if any(p.name in ("READY", "STOP") or p.name.startswith("res_") for p in ctl.iterdir()):
        ap.error(f"Refusing to reuse a rollout worker control directory: {ctl}")
    from .format import Ids, extend_tokenizer, extend_tokenizer_ts, has_turnstate_tokenizer
    turnstate = has_turnstate_tokenizer(a.model)
    if not turnstate:
        native_policy(a.control)
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from .drivers.steprule import StepRuleDriver
    from .p4_reward import Scorer
    from .stable_tok import StableTokenizer
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL") or rtpaths.runs("rt_base_markers")))
    if turnstate:
        extend_tokenizer_ts(tok)
    I = Ids.of(tok)
    stok = StableTokenizer(tok)
    os.environ.setdefault("RT_STEP_TOPK", "100")
    # StepRuleDriver reads the caller's RT_EXACT_R directly, including on weight reloads.
    from .rl_sampler import CONTROL_WIDTH
    drv = StepRuleDriver(a.model, tok, I, gpu_mem=a.gpu_mem, seed=a.seed,
                         max_logprobs=None if turnstate else CONTROL_WIDTH)
    if not turnstate and (os.environ.get("RT_EXACT_R") == "1" or os.environ["RT_CONTENT_DRAW"] == "full"):
        instrument(drv)
    sc = Scorer(tok)
    p5_sc = None
    timing_labels = None
    timing_label_path = None
    current = a.model
    with (ctl / "READY").open("x") as ready:
        ready.write(str(os.getpid()))
    print("worker ready", flush=True)
    k = 0
    while True:
        if os.path.exists(os.path.join(a.ctl, "STOP")):
            print("stop", flush=True)
            return
        req_p = os.path.join(a.ctl, f"req_{k}.json")
        if not os.path.exists(req_p):
            time.sleep(0.2)
            continue
        req = json.load(open(req_p))
        t0 = time.time()
        if req.get("weights") and req["weights"] != current:
            drv.llm.collective_rpc("reload_weights", kwargs=dict(weights_path=req["weights"]))
            drv.llm.reset_prefix_cache()
            current = req["weights"]
        t1 = time.time()
        if req.get("reward") in ("v6", "timing_policy") and p5_sc is None:
            from .p5_reward import Scorer as P5Scorer

            p5_sc = P5Scorer(tok)
        if req.get("reward") in ("timing_policy", "native_abc") and req["timing_labels"] != timing_label_path:
            from analysis.exp02.timing_prepare import label_cache

            timing_label_path = req["timing_labels"]
            timing_labels, _ = label_cache(None, [Path(timing_label_path)], threshold=.5)
        out, t2 = rollouts(req, k, drv, tok, I, stok, sc, p5_sc, timing_labels)
        t3 = time.time()
        msg = dict(results=out, t_reload=t1 - t0, t_rollout=t2 - t1, t_score=t3 - t2,
                   n_model_tokens=sum(sum(1 for x in d["roles"] if x == "model") for d in out))
        tmp = os.path.join(a.ctl, f"res_{k}.json.tmp")
        json.dump(msg, open(tmp, "w"))
        os.replace(tmp, os.path.join(a.ctl, f"res_{k}.json"))
        if not req.get("retain_request"):
            os.remove(req_p)
        print(f"request {k} ({req.get('tag')}): {len(out)} episodes, reload {t1 - t0:.1f}s, rollout {t2 - t1:.1f}s, "
              f"score {t3 - t2:.1f}s", flush=True)
        k += 1


if __name__ == "__main__":
    main()
