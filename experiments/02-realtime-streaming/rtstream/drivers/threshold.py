"""Threshold decoding of the opening decision (for P3): at every decision point outside a reply, the
model opens ([r]) iff P([r] | prefix) >= tau; otherwise it takes the most likely other token. Decision points are the
model's first token after environment tokens were inserted (an input delivery, a wake, a <now> check point) and its
very first token. Everywhere else decoding is the event driver's (greedy at temperature 0). tau = None: plain
greedy decoding (the control).
Per decision point the driver logs (clock, P([r]), opened). P([r]) comes from one forward pass over prefix + [r]
(prompt_logprobs; the prefix is in the prefix cache), so it is the raw model probability (no logit bias).
After a decision token the episode waits for the next round, so environment tokens due at the new clock are
delivered first (causality is the machine's, as in the event driver).
"""

from __future__ import annotations

import math
import time

from .common import Result, reply_bans
from .event import EventDriver


class ThresholdDriver(EventDriver):
    def run(self, plans, temperature: float = 0.0, tau: float | None = None):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        I = self.I
        res = [Result(p.machine(I)) for p in plans]
        for r in res:
            r.decisions = []
        t0 = time.time()
        while True:
            active, decide = [], []
            for r in res:
                m = r.machine
                if m.done:
                    continue
                env = m.pending_env()
                if m.done:
                    continue
                first = not any(role == "model" for role in m.tl.roles)
                if tau is not None and (env or first) and m.seg != I.r:
                    decide.append(r)
                else:
                    active.append(r)
            if not active and not decide:
                break
            if decide:
                # P([r]) at each decision point
                lp_out = self.llm.generate([TokensPrompt(prompt_token_ids=list(r.machine.tl.ids) + [I.r]) for r in decide],
                                           SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)
                closed = []
                for r, o in zip(decide, lp_out):
                    p_r = math.exp(o.prompt_logprobs[-1][I.r].logprob)
                    r.decisions.append((r.machine.tl.clock, p_r, p_r >= tau))
                    if p_r >= tau:
                        r.machine.on_model(I.r)
                    else:
                        closed.append(r)
                if closed:
                    # the most likely token other than [r]
                    bias = dict(self.ban)
                    bias[I.r] = -100.0
                    outs = self.llm.generate(
                        [TokensPrompt(prompt_token_ids=list(r.machine.tl.ids)) for r in closed],
                        [SamplingParams(max_tokens=1, temperature=temperature, logit_bias=bias, logprobs=0,
                                        detokenize=False) for _ in closed], use_tqdm=False)
                    for r, o in zip(closed, outs):
                        tid = o.outputs[0].token_ids[0]
                        pos = len(r.machine.tl.ids)
                        r.machine.on_model(tid)
                        r.model_logprobs[pos] = o.outputs[0].logprobs[0][tid].logprob
                self.stats["rounds"] += 1
                self.stats["requests"] += len(decide) + len(closed)
            if active:
                prompts = [TokensPrompt(prompt_token_ids=list(r.machine.tl.ids)) for r in active]
                params = [self.params(r.machine.budget(), temperature, r.machine.stop_ids(), **reply_bans(r.machine))
                          for r in active]
                outs = self.llm.generate(prompts, params, use_tqdm=False)
                self.stats["rounds"] += 1
                self.stats["requests"] += len(active)
                for r, o in zip(active, outs):
                    m, c = r.machine, o.outputs[0]
                    for j, tid in enumerate(c.token_ids):
                        pos = len(m.tl.ids)
                        m.on_model(tid)
                        if c.logprobs is not None:
                            r.model_logprobs[pos] = c.logprobs[j][tid].logprob
                        self.stats["model_tokens"] += 1
                        if m.done or m.is_stop(tid):
                            break
        self.stats["wall"] += time.time() - t0
        return res
