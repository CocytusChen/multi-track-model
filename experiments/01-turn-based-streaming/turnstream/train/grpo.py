"""GRPO / DAPO trainer for layout E (training venv; rollouts by turnstream.train.worker on another GPU). docs/method.md

Per step:
  1. `groups_per_step` CF groups are drawn; each gets one environment seed (turnstream.episodes.group_specs):
     mode cf     a branch drawn uniformly from real + Q samples (--srcs; CF-perturb adds perturb)
     mode replay the real continuation (prior-work RL condition)
     The G rollouts of a spec share the seed, hence the branch; the advantage is normalised within those G.
  2. The worker runs the episodes with the weights of the previous step (in-place reload from a dump in the control directory).
  3. Reward J = 1[answer == a_tgt] - lam * post-end tokens / L_ref [- mu * 1[retracted]] (--mu, default 0:
     retracted = an explicit answer statement before the question-completing round that differs from the final
     answer, episodes.retracted). Advantage (r - mean_G) / (std_G + 1e-4)
     (GRPO); --dapo drops zero-variance groups (dynamic sampling, without refill).
  4. One optimizer step (on-policy, one update per batch, so the PPO ratio is 1 and clipping is inactive):
     token-level loss  -sum(A * logp(token)) / n_tokens  over policy-sampled tokens, plus beta * KL(pi || ref) with
     the k3 estimator against the frozen initial model (--beta 0 disables the reference).
  5. The new weights are dumped (bf16 safetensors) to CTL/w_<step> for the worker; older dumps are removed.
Optimizer states are never saved. Logs: OUT/rl_log.jsonl (per step: reward, accuracy, latency, KL, timings).

Usage: CUDA_VISIBLE_DEVICES=T python -m turnstream.train.grpo --init SFT/final --groups GROUPS.jsonl --out RUN_DIR \
          --ctl CTL_DIR [--mode cf|replay] [--G 8] [--groups_per_step 64] [--steps 50] [--lam 0.0]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
import statistics
import time

import torch
import torch.nn.functional as F

from turnstream.episodes import group_specs, reward, same_answer
from turnstream.paths import hf_kw
from turnstream.prompts import SYS_NAMES, sys_prompt

EVENT_SRCS = ("real", "perturb", "null", "none")  # event groups (turnstream.data.cf.event_groups): all alternatives, uniform


def worker_alive(ctl: str) -> bool:
    """The worker writes its pid to CTL/READY; it is dead once the process is gone or a zombie (its parent, the
    scripts/grpo.sh shell, does not reap it while the trainer runs)."""
    try:
        pid = int(open(os.path.join(ctl, "READY")).read())
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError):
        return not os.path.exists(os.path.join(ctl, "READY"))  # not started yet: wait


def request(ctl: str, tag: str, req: dict) -> dict:
    """Send one request to the rollout worker and wait for its result (raises if the worker died, so a crashed worker
    does not leave the trainer waiting)."""
    tmp = os.path.join(ctl, f"req_{tag}.json.tmp")
    json.dump(req, open(tmp, "w"))
    os.replace(tmp, os.path.join(ctl, f"req_{tag}.json"))
    res_p = os.path.join(ctl, f"res_{tag}.json")
    k = 0
    while not os.path.exists(res_p):
        time.sleep(0.5)
        k += 1
        if k % 20 == 0 and not worker_alive(ctl) and not os.path.exists(res_p):
            raise RuntimeError(f"rollout worker died (request {tag}); see worker.log")
    time.sleep(0.2)
    res = json.load(open(res_p))
    os.remove(res_p)
    return res


def batch_logprobs(model, ids: torch.Tensor, att: torch.Tensor, gen: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Log-probs of the policy-sampled tokens of a right-padded batch (ids, att, gen: [B, T]); returns the flat
    [n_gen] vector in row-major order of the gen mask (token t+1 is predicted at position t)."""
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state  # [B, T, d]
    sel = gen[:, 1:].bool()
    hs = h[:, :-1][sel]
    tgt = ids[:, 1:][sel]
    out = []
    for i in range(0, hs.shape[0], chunk):
        lg = model.lm_head(hs[i:i + chunk]).float()
        out.append(torch.gather(F.log_softmax(lg, -1), 1, tgt[i:i + chunk, None]).squeeze(1))
    return torch.cat(out) if out else torch.zeros(0, device=ids.device)


def micro_batches(batch: list, max_tokens: int) -> list[list]:
    """Length-sorted batch -> micro-batches whose padded size (rows x longest row) stays within max_tokens."""
    out, cur, longest = [], [], 0
    for x in batch:
        n = len(x[0]["ids"])
        if cur and max(longest, n) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(x)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    return out


def pad(rows: list[list[int]], value: int, dev) -> torch.Tensor:
    T = max(len(r) for r in rows)
    return torch.tensor([r + [value] * (T - len(r)) for r in rows], device=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--mode", choices=["cf", "replay"], default="cf")
    ap.add_argument("--srcs", nargs="+", default=["real", "q"])
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--groups_per_step", type=int, default=64)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--mu", type=float, default=0.0, help="retraction cost (0: off, the original reward)")
    ap.add_argument("--dapo", action="store_true")
    ap.add_argument("--b3_math_false_end", type=float, default=0.15,
                    help="B3: share of math groups with a forced long pause before completion (b3.FALSE_END; "
                         "0 turns the forced false ends off)")
    ap.add_argument("--b3_uncapped", action="store_true",
                    help="Stage C: within-turn pauses in the B3 episodes uncapped (as in the eval probe)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_round", type=int, default=384)
    ap.add_argument("--max_final", type=int, default=1536)
    ap.add_argument("--share_prefix", action="store_true")
    ap.add_argument("--user_prefix", default="")
    ap.add_argument("--min_split", type=int, default=1, help="only groups with p >= this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro_tokens", type=int, default=16384, help="padded tokens per micro-batch")
    ap.add_argument("--save_final", action="store_true")
    ap.add_argument("--final_dir", default=None, help="where --save_final writes (default OUT/final)")
    ap.add_argument("--sys", default="default", choices=SYS_NAMES)
    ap.add_argument("--eval_at", type=int, nargs="*", default=[], help="steps after which the worker runs the CF evals")
    ap.add_argument("--eval_sets", nargs="*", default=[], help="NAME=GROUPS:N_ITEMS:MAX_SPLITS (turnstream.eval.cf_eval)")
    ap.add_argument("--b3", action="store_true", help="Stage B3: pause episodes, math / events / general groups, "
                    "the structural reward (turnstream.train.pause_env); --groups is ignored")
    ap.add_argument("--kappa", type=float, default=10.0, help="B3: answer tokens per tick of delay")
    ap.add_argument("--b3_reward", default="v1", choices=["v1", "v2", "v3"], help="B3 reward version (turnstream.train.pause_env.score)")
    ap.add_argument("--b3_one_round", type=float, default=0.0, help="B3: share of general groups as one round")
    ap.add_argument("--b3_mix", default=None, help="Stage C: groups per step math,events,general,qfirst (e.g. 20,16,20,8)")
    ap.add_argument("--b3_qfirst", default=None, help="Stage C: question-first RL items (jsonl)")
    ap.add_argument("--b3_general_false_end", type=float, default=0.0,
                    help="Stage C2: share of streamed general items with a long pause after sentence 1")
    ap.add_argument("--general_excl", default=None, help="B3: a stats JSON whose general_keys_used are left out")
    ap.add_argument("--save_at", type=int, nargs="*", default=[], help="steps after which OUT/ckpt_<step> is saved")
    ap.add_argument("--dump_at", type=int, nargs="*", default=[0], help="steps whose rollouts (turns, reward parts; no "
                    "token ids) go to OUT/rollouts_<step>.jsonl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ctl, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    if a.b3:
        from turnstream.train import pause_env as b3
        b3.UNCAPPED = a.b3_uncapped
        b3.FALSE_END = a.b3_math_false_end
        pools = b3.load_pools(a.general_excl, a.b3_qfirst)
        groups = pools["math"] + pools["events"]
    else:
        groups = [json.loads(l) for path in a.groups.split(",") for l in open(path)]
        groups = [g for g in groups if g["p"] >= a.min_split and
                  any(b["src"] == "real" and b.get("a_tgt") is not None for b in g["branches"])]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.init, **hf_kw(a.init))
    dev = "cuda"
    policy = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32, attn_implementation="sdpa",
                                                  **hf_kw(a.init)).to(dev)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False
    ref = None
    if a.beta > 0:
        ref = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                   **hf_kw(a.init)).to(dev).eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    json.dump(dict(args=vars(a), n_groups=len(groups)), open(os.path.join(a.out, "rl_info.json"), "w"), indent=1)
    gmap = {g["id"]: g for g in groups}
    log = open(os.path.join(a.out, "rl_log.jsonl"), "a")
    SP = sys_prompt(a.sys)
    NR = a.sys == "livemind_nr"  # L2s-nr(x): the format clause after the end mark, in rollouts and evals
    from turnstream.eval.cf_eval import select, specs_for
    from turnstream.eval.cf_metrics import score
    eval_sets = []
    for e in a.eval_sets:  # NAME=GROUPS:N_ITEMS:MAX_SPLITS, the selection of turnstream.eval.cf_eval
        name, rest = e.split("=", 1)
        path, ni, ms = rest.rsplit(":", 2)
        gs = select([json.loads(l) for l in open(path)], int(ni), int(ms))
        eval_sets.append((name, gs, [dict(x, nr=NR) for g in gs for x in specs_for(g, SP, a.user_prefix)]))
    n_req = [0]

    def ask(req):  # the worker numbers requests in arrival order; rollouts and evals share the counter
        r = request(a.ctl, str(n_req[0]), req)
        n_req[0] += 1
        return r
    while not os.path.exists(os.path.join(a.ctl, "READY")):
        time.sleep(1)
    weights = None
    for step in range(a.steps):
        t0 = time.time()
        if a.b3:
            specs, b3st = b3.step_specs(pools, a.groups_per_step, rng, SP, a.b3_one_round,
                                        tuple(map(int, a.b3_mix.split(","))) if a.b3_mix else None,
                                        a.b3_general_false_end)
        else:
            specs = [dict(s, nr=NR) for g in rng.sample(groups, a.groups_per_step)
                     for s in group_specs(g, a.mode, 1, rng, SP, a.user_prefix, EVENT_SRCS if "op" in g else tuple(a.srcs))]
        res = ask(dict(step=step, weights=weights, specs=specs, n=a.G, temperature=a.temperature,
                       max_round=a.max_round, max_final=a.max_final, share_prefix=a.share_prefix))
        t1 = time.time()
        R = res["results"]
        by = {}
        for r in R:
            if a.b3:
                r["b3"] = b3.score(r, a.lam, a.kappa, a.b3_reward)
                r["r"] = r["b3"]["r"]
            else:
                r["r"] = reward(r, a.lam, a.mu, gmap.get(r["group"]))
            by.setdefault(r["eid"], []).append(r)
        batch, n_zero = [], 0
        for eid, rs in by.items():
            v = [r["r"] for r in rs]
            mu, sd = statistics.mean(v), statistics.pstdev(v)
            if sd < 1e-6:
                n_zero += 1
                if a.dapo:
                    continue
            for r in rs:
                batch.append((r, (r["r"] - mu) / (sd + 1e-4)))
        n_tok = sum(sum(r["gen"][1:]) for r, _ in batch)
        policy.train()
        opt.zero_grad(set_to_none=True)
        kl_sum, pg_sum = 0.0, 0.0
        batch.sort(key=lambda x: len(x[0]["ids"]))
        for mb in micro_batches([x for x in batch if sum(x[0]["gen"][1:]) > 0], a.micro_tokens):
            ids = pad([r["ids"] for r, _ in mb], tk.pad_token_id, dev)
            att = pad([[1] * len(r["ids"]) for r, _ in mb], 0, dev)
            gen = pad([r["gen"] for r, _ in mb], 0, dev)
            adv = torch.cat([torch.full((sum(r["gen"][1:]),), float(v), device=dev) for r, v in mb])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = batch_logprobs(policy, ids, att, gen)
            loss = -(adv * lp).sum() / max(1, n_tok)
            pg_sum += float(loss)
            if ref is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lr_ = batch_logprobs(ref, ids, att, gen)
                d = lr_ - lp
                kl = (torch.exp(d) - d - 1).sum() / max(1, n_tok)
                loss = loss + a.beta * kl
                kl_sum += float(kl)
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
        opt.step()
        t2 = time.time()
        wdir = os.path.join(a.ctl, f"w_{step}")
        policy.save_pretrained(wdir, safe_serialization=True, state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
        tk.save_pretrained(wdir)
        if weights and os.path.isdir(weights):
            shutil.rmtree(weights)  # the previous dump (this run's own temp file); the worker has moved past it
        weights = wdir
        t3 = time.time()
        acc = [same_answer(r["answer"], r["a_tgt"]) for r in R]
        row = dict(step=step, reward=statistics.mean(r["r"] for r in R), acc_tgt=statistics.mean(acc),
                   acc_gold=statistics.mean(same_answer(r["answer"], r["gold"]) for r in R if r["gold"]) if any(r["gold"] for r in R) else None,
                   answer_pre_split=statistics.mean(r["answer_pre_split"] is not None for r in R),
                   n_post=statistics.mean(r["n_post"] for r in R), n_pre=statistics.mean(r["n_pre"] for r in R),
                   truncated=statistics.mean(r["truncated"] > 0 for r in R), zero_var_groups=n_zero / max(1, len(by)),
                   retracted=statistics.mean(r["retracted"] for r in R) if a.mu else None,
                   n_train_tokens=n_tok, kl=kl_sum, pg=pg_sum, grad_norm=gn, t_rollout=res["t_rollout"],
                   t_reload=res["t_reload"], t_wait=t1 - t0, t_train=t2 - t1, t_dump=t3 - t2, t_step=t3 - t0,
                   gen_tokens=res["n_gen_tokens"])
        if a.b3:  # per kind: reward, accuracy, preC, no reply, delay, n_post, truncated rounds from completion on
            for kd in ("math", "events", "general", "qfirst"):
                rs = [r for r in R if r["meta"]["kind"] == kd]
                if rs:
                    row[kd] = {k: round(statistics.mean(float(r["b3"][k]) for r in rs), 4)
                               for k in ("r", "acc", "pre_c", "no_reply", "delay", "n_post", "trunc_reply")}
            for tag, sel in (("general_one_round", True), ("general_streamed", False)):
                rs = [r for r in R if r["meta"]["kind"] == "general" and bool(r["meta"].get("one_round")) == sel]
                if rs:
                    row[tag] = {k: round(statistics.mean(float(r["b3"][k]) for r in rs), 4)
                                for k in ("r", "acc", "pre_c", "no_reply", "delay")}
            imm = [r for r in R if r["meta"]["endq_cont"]]
            row["endq_immediate"] = dict(groups=b3st["endq"], immediate=b3st["endq_immediate"],
                                         no_reply_immediate=statistics.mean(r["b3"]["no_reply"] for r in imm if r["meta"]["gap"] == 0) if any(r["meta"]["gap"] == 0 for r in imm) else None,
                                         no_reply_paused=statistics.mean(r["b3"]["no_reply"] for r in imm if r["meta"]["gap"]) if any(r["meta"]["gap"] for r in imm) else None)
            row["false_end_groups"] = sum(s["meta"]["false_end"] for s in specs)
            qf = [r["b3"] for r in R if r["meta"]["kind"] == "qfirst"]
            if qf:  # Stage C: the question-first answer delay as RL proceeds
                h = collections.Counter("none" if x["no_reply"] else str(min(int(x["delay"]), 25)) for x in qf)
                row["qfirst_delay_hist"] = dict(sorted(h.items(), key=lambda kv: (kv[0] == "none", int(kv[0]) if kv[0] != "none" else 0)))
        if step in a.dump_at:
            with open(os.path.join(a.out, f"rollouts_{step}.jsonl"), "w") as f:
                for r in R:
                    f.write(json.dumps({k: v for k, v in r.items() if k not in ("ids", "gen")}) + "\n")
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if step + 1 in a.save_at:  # B3: checkpoints for the pause-suite evals (run outside the trainer)
            cd = os.path.join(a.out, f"ckpt_{step + 1}")
            policy.save_pretrained(cd, safe_serialization=True,
                                   state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
            tk.save_pretrained(cd)
        if step + 1 in a.eval_at:  # greedy CF evals of the weights after this step, run by the worker
            for name, gs, especs in eval_sets:
                te = time.time()
                er = ask(dict(step=f"eval{step + 1}", weights=weights, specs=especs, n=1, temperature=0.0,
                              max_round=a.max_round, max_final=a.max_final))  # the rollout budget
                m = score(er["results"], {g["id"]: g for g in gs})
                json.dump(dict(step=step + 1, set=name, episodes=len(er["results"]), wall_seconds=time.time() - te,
                               metrics=m), open(os.path.join(a.out, f"eval_{step + 1}_{name}.json"), "w"), indent=1)
                main_m = m.get("events" if name == "t7" else "main", {})
                print(json.dumps(dict(eval=name, step=step + 1, acc_tgt=main_m.get("acc_tgt"),
                                      invariance=main_m.get("invariance"), n_post=main_m.get("n_post"))), flush=True)
    open(os.path.join(a.ctl, "STOP"), "w").write("done")
    if a.save_final:
        fd = a.final_dir or os.path.join(a.out, "final")
        policy.save_pretrained(fd, safe_serialization=True,
                               state_dict={k: v.to(torch.bfloat16) for k, v in policy.state_dict().items()})
        tk.save_pretrained(fd)
    json.dump(dict(done=True, steps=a.steps), open(os.path.join(a.out, "done.json"), "w"))


if __name__ == "__main__":
    main()
