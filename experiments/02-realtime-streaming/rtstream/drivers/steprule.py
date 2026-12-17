"""Opening rules checked at every model step outside a reply (P3 sweep report: the teacher opens mid-
thought at true end + delta, so the student spreads P([r]) over many thinking steps, which greedy decoding and the
decision-point threshold both miss). Everything else is greedy (the event driver at temperature 0).
Per step t outside a reply, p_t = P([r] | prefix) from the step's raw logprobs. By default a missing [r] in
the top-k plus sampled token (RT_STEP_TOPK, default 20; P3 full evals 100) counts as a miss and p_t = 0.
RT_EXACT_R=1 requests [r] explicitly. RT_CONTENT_DRAW=full excludes [r] from native listening content.
Without a draw override, reads keep their historical top-k redraw. Rules:
  anystep  open iff p_t >= tau
  sample   open iff u_t < p_t, u_t ~ U(0, 1) (seeded per episode): the [r]-vs-other decision sampled at T = 1
  hazard   H = 1 - prod(1 - p_t) over the model steps outside a reply since the last arriving input token (reset at
           each <in>; sleep steps count); open iff H >= tau_c
  window    H over the model steps outside a reply in the last 2 s of clock time; open iff H >= tau
  timenorm  p_t read as a per-step probability (rate -ln(1 - p_t) per 20 ms step), accumulated over the
           time each step covers (1 step for a token; the timer for a sleep decision); H = 1 - exp(-sum); open iff
           H >= tau
  hazard_act  hazard, plus (correction delay test) at steps with no thought or reply running (a decision
           after a wake / an input): Ha over P([t]) + P([r]) since the last input; at Ha >= tau_c the more likely of
           [t] / [r] is written
Opening at step j writes [r] there and discards the rest of that request (the distribution at j depends only on the
prefix, so this is exact). If greedy chose [r] but the rule does not open, the most likely other token from the
top-20 is written instead, and the rest of the request is discarded as well.
For tsample, RT_TS_SAMPLE=1 redraws a selected turn-state judgement from its raw pair probabilities at T = 1.
With judgement markers, the GRPO worker selects ts_policy="sample" for exact draws. Judgements can occur off boundary
outside a reply, including inside thoughts. Their existing zero-clock successor grammar applies at any such position.
Per episode the driver logs rule_log = dict(steps, misses, opens=[(clock, p_t, H)]).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time

from ..format import Ids, MODEL_MARKERS
from .. import rl_sampler
from .common import Result, after_judgement, format_bans
from .event import EventDriver

import os as _os
TRACE = _os.environ.get("RT_STEP_TRACE") == "1"


def head_turn_only(h1_enabled):
    enabled = _os.environ.get("RT_HEAD_TURN_ONLY") == "1"
    if enabled and not h1_enabled:
        raise ValueError("RT_HEAD_TURN_ONLY requires RT_DECISION_HEAD")
    return enabled


def native_restriction(tok, rule, *, h1_enabled=False):
    """Return the head-free causal split mask, or None for the ordinary driver."""
    if _os.environ.get("RT_NATIVE_RESTRICTED") != "1":
        return None
    if rule != "tsample":
        raise ValueError("RT_NATIVE_RESTRICTED requires tsample")
    if h1_enabled or _os.environ.get("RT_DECISION_HEAD") or _os.environ.get("RT_DECISION_POINTS_ONLY") == "1":
        raise ValueError("RT_NATIVE_RESTRICTED conflicts with RT_DECISION_HEAD or RT_DECISION_POINTS_ONLY")
    from ..decision_head_h1 import mid_thought_test

    return mid_thought_test(tok)


def native_split(mask, p, thinking, previous_model, last_id):
    """Apply the decoder mask after raw scoring. Smoke replays this same split on fixed prefixes."""
    blocked = mask(thinking, previous_model, last_id)
    return (0.0 if blocked else p), blocked


def tempered(p: float, T: float) -> float:
    """P([r]) of the binary split [r] vs other at temperature T"""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    a, b = p ** (1.0 / T), (1.0 - p) ** (1.0 / T)
    return a / (a + b)


def score_options(*, exact_ts=False, use_head=False):
    return dict(topk=int(_os.environ.get("RT_STEP_TOPK", "20")),
                exact_r=_os.environ.get("RT_EXACT_R") == "1" and not exact_ts and not use_head)


def content_temperature():
    return float(_os.environ.get("RT_CONTENT_T", "1.0"))


@dataclass(frozen=True)
class StepRequest:
    """Shared scoring contract for live steps and one-token, teacher-forced listening prefixes."""
    ids: Ids
    topk: int
    exact_r: bool
    ban: dict
    exact_ts: bool = False
    restricted_head: bool = False
    full: bool = False
    record: bool = False
    observe_c3: bool = False

    def params(self, machine=None, *, rule="tsample", use_head=False, seed=None):
        from vllm import SamplingParams

        I = self.ids
        masked = machine is not None and after_judgement(machine)
        stops = machine.stop_ids() if machine is not None else I.stop
        if use_head:
            from ..decision_head_h1 import REQUEST_KEY

            listening = machine.seg != I.r
            switch = I.r if listening else I.t
            if switch not in stops:
                stops.append(switch)
            flags = {REQUEST_KEY: listening}
            if self.restricted_head and listening:
                thinking = machine.seg == I.t
                if not thinking and I.t not in stops:
                    stops.append(I.t)
                flags.update(thinking=thinking, previous_model=machine.tl.roles[-1] == "model")
            scores = {"logprob_token_ids": [I.r, *I.judgements]} if listening else {"logprobs": self.topk}
            options = dict(stop_token_ids=stops, extra_args=flags, **scores)
        else:
            # Even a native reply request can cross [t] back into listening.
            scores = ({"logprob_token_ids": [I.r, *I.judgements]} if self.exact_ts or self.exact_r else
                      {"logprobs": (self.topk or 1) if masked else self.topk})
            options = dict(stop_token_ids=stops, **scores)
        if self.record:
            # One extra column for the processed sample score. Controls also
            # need raw top-k membership and the mass used by the legacy redraw.
            scores = (dict(logprob_token_ids=[I.r, 0]) if self.full and self.exact_r and not self.observe_c3 else
                      dict(logprobs=rl_sampler.CONTROL_WIDTH))
            options = dict(stop_token_ids=stops, **scores)
        if self.full:
            if machine is None or machine.seg != I.r:
                options["bad_words"] = [MODEL_MARKERS[1]]
            elif I.t not in stops:
                stops.append(I.t)  # refresh the content mask when leaving a reply
        return SamplingParams(max_tokens=1 if machine is None or masked else machine.budget(),
                              temperature=content_temperature() if rule == "tsample" else 0.,
                              ignore_eos=True, **options, seed=seed, logit_bias=self.ban,
                              detokenize=False, **(format_bans(machine) if machine is not None else {}))

    def probability(self, lps, *, use_head=False):
        raw = self.record and self.exact_r and (not self.full or self.observe_c3)
        lp = lps.get(rl_sampler.RAW_R if raw else self.ids.r)
        if lp is None:
            if use_head or self.exact_r:
                source = "H1" if use_head else "RT_EXACT_R"
                raise RuntimeError(f"{source} requires the raw [r] logprob at every listening step")
            return 0., True
        return math.exp(lp.logprob), False


class StepRuleDriver(EventDriver):
    def extra_llm_options(self):
        self.h1_enabled = bool(_os.environ.get("RT_DECISION_HEAD"))
        head_turn_only(self.h1_enabled)
        if self.h1_enabled:
            native_restriction(None, "tsample", h1_enabled=True)
            from ..vllm_decision_head_h1 import llm_options

            return llm_options()
        return {}

    def redraw_without_reply(self, prompt, sampling, *, seed=None, allowed=None):
        # The raw top-k can consist entirely of masked tokens and [r].
        params = self.params(1, sampling.temperature, bad_words=[*(getattr(sampling, "bad_words", None) or ()), MODEL_MARKERS[1]],
                             allowed_token_ids=allowed if allowed is not None else getattr(sampling, "allowed_token_ids", None),
                             seed=sampling.seed if seed is None else seed)
        output, = self.llm.generate([prompt], [params], use_tqdm=False)
        self.stats["rounds"] += 1
        self.stats["requests"] += 1
        completion = output.outputs[0]
        token = completion.token_ids[0]
        return token, completion.logprobs[0][token].logprob

    def judgement(self, sampled, logprobs, machine, result, greedy, sentence_final_units=(), *, ts_rng=None):
        """Log raw pair probabilities and apply the judgement policy, then any injection."""
        cont, end = self.I.judgements
        if cont not in logprobs or end not in logprobs:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            prompt = TokensPrompt(prompt_token_ids=list(machine.tl.ids))
            params = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False,
                                    logit_bias=self.ban, logprob_token_ids=[cont, end])
            output, = self.llm.generate([prompt], [params], use_tqdm=False)
            logprobs = output.outputs[0].logprobs[0]
            self.stats["rounds"] += 1
            self.stats["requests"] += 1
        lp_cont, lp_end = logprobs[cont].logprob, logprobs[end].logprob
        p_end = math.exp(lp_end)
        # Stable conditional score even if both vocabulary probabilities underflow.
        pair_p_end = 1 / (1 + math.exp(min(700, lp_cont - lp_end)))
        argmax = end if lp_end > lp_cont else cont
        chosen = argmax if greedy else sampled
        if ts_rng is not None:
            chosen = end if ts_rng.random() < pair_p_end else cont
            counts = result.rule_log["ts_sampled"]
            counts["count"] += 1
            # Compare the draw with argmax before a forced injection can replace it.
            counts["flips"] += chosen != argmax
        injection = result.rule_log.get("ts_inject")
        clock = machine.tl.clock
        if injection is not None and injection["clock"] is None:
            if injection["mode"] == "stuck_cont" and clock >= machine.main_last:
                chosen = cont
                injection["clock"] = clock
            elif injection["mode"] == "false_end" and clock < machine.main_last and sentence_final_units:
                last_main = next((a.idx for i in range(machine.nxt - 1, -1, -1)
                                  if (a := machine.arrivals[i]).utt == 0), None)
                if last_main in sentence_final_units:
                    chosen = end
                    injection["clock"] = clock
        result.rule_log.setdefault("judgement_probs", []).append((clock, p_end, pair_p_end))
        if hasattr(result, "judgement_positions"):
            result.judgement_positions.append(len(machine.tl.ids))
        return chosen, logprobs[chosen].logprob

    def run(self, plans, rule: str, param: float, seed: int = 0, seed_slots=None, *, content_seed=None,
            ts_policy=None, observe_c3=False, progress=None, rng_keys=None):
        import os
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        I = self.I
        # Wake-decision diagnostics (decode only, default off): RT_R_BIAS shifts the logit of the [r]
        # split by b; RT_DECISION_POINTS_ONLY=1 allows no opening right after the model's own (non-control) text.
        r_bias = float(os.environ.get("RT_R_BIAS", "0"))
        dp_only = os.environ.get("RT_DECISION_POINTS_ONLY") == "1"
        h1_enabled = getattr(self, "h1_enabled", False)
        turn_only = head_turn_only(h1_enabled)
        native_mask = native_restriction(getattr(self, "tok", None), rule, h1_enabled=h1_enabled)
        if h1_enabled:
            from ..decision_head_h1 import restricted_query

            restricted = restricted_query()
            if turn_only and (not restricted or dp_only or r_bias):
                raise ValueError("RT_HEAD_TURN_ONLY requires restricted queries and unbiased, unmasked native tsample")
        if h1_enabled and rule != "tsample":
            raise ValueError("RT_DECISION_HEAD requires tsample")
        ctrl = {I.t, I.r, I.sleep, I.end, *I.sleep_k.values(), *I.in_d.values(), *I.wake_k.values(),
                *I.now_s.values(), *I.judgements}
        if ts_policy is not None and (rule != "tsample" or ts_policy not in ("sample", "greedy")):
            raise ValueError(f"Invalid turn-state rollout policy {ts_policy!r} for {rule!r}")
        greedy_ts = rule == "tsample" and (ts_policy == "greedy" if ts_policy else os.environ.get("RT_TS_GREEDY") == "1")
        sample_ts = rule == "tsample" and (ts_policy == "sample" if ts_policy else os.environ.get("RT_TS_SAMPLE") == "1")
        exact_ts = ts_policy == "sample" and bool(I.judgements)
        draw = os.environ.get("RT_CONTENT_DRAW", "topk_redraw")
        if draw not in ("full", "topk_redraw"):
            raise ValueError("RT_CONTENT_DRAW must be full or topk_redraw")
        full = draw == "full"
        record = getattr(self, "record_policy", False)
        # A_rqb already requests the exact listening logprob from the folded
        # head. The full draw masks [r] only after that raw score is taken.
        exact_head = (h1_enabled and restricted and not turn_only and full and not record
                      and os.environ.get("RT_EXACT_R") == "1" and not dp_only and not r_bias)
        if (full or record) and (I.judgements or (h1_enabled and not exact_head) or rule != "tsample"):
            raise ValueError("Full content and policy recording require native tsample")
        if record and (r_bias or not .01 <= content_temperature() < math.inf or not 0 < param < math.inf):
            raise ValueError("RL requires unbiased splits, positive T_r and T_c >= .01")
        # A turn-only head can switch back to native decoding within an episode.
        request = StepRequest(I, ban=self.ban, exact_ts=exact_ts, full=full, record=record, observe_c3=observe_c3,
                              restricted_head=restricted if h1_enabled else False,
                              **score_options(exact_ts=exact_ts, use_head=h1_enabled and not turn_only))
        self.topk, exact_r = request.topk, request.exact_r
        if sample_ts and greedy_ts:
            raise ValueError("RT_TS_SAMPLE and RT_TS_GREEDY cannot both be enabled")
        inject = os.environ.get("RT_TS_INJECT") if rule == "tsample" else None
        if ts_policy and inject:
            raise ValueError("Turn-state GRPO rollouts cannot use judgement injection")
        if inject and (inject not in ("stuck_cont", "false_end") or not I.judgements):
            raise ValueError("RT_TS_INJECT requires turn-state tokens and mode stuck_cont or false_end")
        # Injection also runs under the content-greedy protocol (T_c = 0, judgements argmax); the
        # forced position is independent of T_c. [r] must stay at T_r 1.0.
        if inject and (greedy_ts or param != 1.0 or float(os.environ.get("RT_CONTENT_T", "1.0")) not in (0.0, 1.0)):
            raise ValueError("RT_TS_INJECT requires T_r = 1.0, T_c in {0, 1} and no RT_TS_GREEDY")
        in_ids = set(I.in_d.values())

        def raw_topk(machine, sampled):
            # vLLM 0.32 replaces top-k with explicit IDs. Recover the legacy sampled-token + raw top-k
            # dictionary only when needed. Force the original token so the probe adds no other candidate
            # and consumes no content or split RNG. The live prefix includes earlier tokens of this request.
            prompt = TokensPrompt(prompt_token_ids=list(machine.tl.ids))
            params = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False,
                                    allowed_token_ids=[sampled], logprobs=self.topk or int(after_judgement(machine)))
            output, = self.llm.generate([prompt], [params], use_tqdm=False)
            self.stats["rounds"] += 1
            self.stats["requests"] += 1
            return output.outputs[0].logprobs[0]

        res = [Result(p.machine(I)) for p in plans]
        st = []
        for k, r in enumerate(res):
            r.decisions = []
            r.rule_log = dict(steps=0, misses=0, opens=[])
            if exact_r or exact_head:
                r.rule_log["exact_r"] = True
            if full:
                r.rule_log["content_draw"] = "full"
            if record:
                r.policy_terms, r.blocked, r.pure_effect = [], [], []
                # Only the control response already carries raw top-20 membership.
                if exact_r and (not full or observe_c3):
                    r.c3 = []
            if native_mask is not None:
                r.rule_log["native_masked"] = 0
            if I.judgements:
                r.rule_log.update(ts_double_top=None if h1_enabled and not turn_only else 0, ts_off_boundary=0)
                r.judgement_positions = []
            if inject:
                r.rule_log.update(ts_inject=dict(mode=inject, clock=None), ts_boundaries=[])
            r.split = []                                  # tsample: positions where the [r]-vs-other split applied
            r.split_p = []                                # tsample: the untempered P([r]) at those positions
            slot = k if seed_slots is None else seed_slots[k]
            split_key, content_key = (rng_keys[k] if rng_keys is not None
                                      else (f"{seed}/{slot}", f"{content_seed}/{slot}"))
            st.append(dict(H=0.0, Ha=0.0, L=0.0, win=[], rng=random.Random(split_key), head=h1_enabled))
            if sample_ts and I.judgements:
                r.rule_log["ts_sampled"] = dict(count=0, flips=0)
                st[-1]["ts_rng"] = random.Random(f"{seed}/{slot}/ts")
            if content_seed is not None:
                st[-1]["content_rng"] = random.Random(content_key)
        t0 = time.time()
        while True:
            batch = []
            for k, r in enumerate(res):
                m = r.machine
                if m.done:
                    continue
                env = m.pending_env()
                if any(t in in_ids for t in env):
                    # Only actual input re-arms this episode. <now> and timer wakes do not.
                    st[k]["head"] = h1_enabled
                    st[k]["H"] = 0.0                      # an input arrived: the hazard restarts
                    st[k]["Ha"] = 0.0
                    st[k]["L"] = 0.0
                    st[k]["win"] = []
                if not m.done:
                    batch.append(k)
            if progress is not None:
                progress(len(res) - len(batch), self.stats["model_tokens"])
            if not batch:
                break
            prompts = [TokensPrompt(prompt_token_ids=list(res[k].machine.tl.ids)) for k in batch]
            masked = [after_judgement(res[k].machine) for k in batch]
            params = [request.params(res[k].machine, rule=rule, use_head=st[k]["head"],
                                     seed=st[k]["content_rng"].randrange(1 << 32) if content_seed is not None else None)
                      for k in batch]
            outs = self.llm.generate(prompts, params, use_tqdm=False)
            self.stats["rounds"] += 1
            self.stats["requests"] += len(batch)
            for k, prompt, sampling, o, mask in zip(batch, prompts, params, outs, masked):
                r, s = res[k], st[k]
                use_head = s["head"]
                m, c = r.machine, o.outputs[0]
                sentence_finals = plans[k].sentence_final_units if inject else ()
                masked_top = None
                if mask and not (exact_ts or use_head):
                    masked_top = raw_topk(m, c.token_ids[0]) if exact_r else c.logprobs[0]
                    self.count_double_top(r, masked_top)
                for j, tid in enumerate(c.token_ids):
                    lps = c.logprobs[j] if c.logprobs is not None else {}
                    decision = None
                    if m.seg != I.r:
                        r.rule_log["steps"] += 1
                        p, missed = request.probability(lps, use_head=use_head)
                        r.rule_log["misses"] += int(missed)
                        if TRACE:                       # P4 sharpness (RT_STEP_TRACE=1): p_t per step outside a reply
                            r.rule_log.setdefault("trace", []).append(
                                (m.tl.clock, round(p, 5), int(m.tl.roles[-1] != "model")))   # 1: right after env
                        s["H"] = 1.0 - (1.0 - s["H"]) * (1.0 - p)
                        if rule == "tsample":
                            # P4 tempered policy : outside a reply, P([r]) = tempered(pi0([r]), T_r) with
                            # pi0 the untempered model distribution (vLLM raw logprobs); any other token from
                            # softmax(z / T_c) renormalised without [r] (the content temperature T_c = RT_CONTENT_T)
                            pb = p
                            if r_bias:
                                eb = math.exp(r_bias)
                                pb = p * eb / (1.0 - p + p * eb)
                            blocked = dp_only and m.tl.roles[-1] == "model" and m.tl.ids[-1] not in ctrl
                            if blocked:
                                pb = 0.0
                            if native_mask is not None:
                                pb, blocked = native_split(native_mask, pb, m.seg == I.t,
                                                           m.tl.roles[-1] == "model", m.tl.ids[-1])
                                r.rule_log["native_masked"] += int(blocked)
                            pp = tempered(pb, param)
                            pos0 = len(m.tl.ids)
                            r.split.append(pos0)
                            r.split_p.append(round(p, 7))
                            if full and tid == I.r:
                                raise RuntimeError("Engine ignored the listening [r] exclusion")
                            opened = s["rng"].random() < pp
                            if record:
                                if blocked:
                                    r.blocked.append(pos0)
                                decision = math.log(pp) if opened else math.log1p(-pp)
                                if exact_r and (not full or observe_c3):
                                    # A sampled token can be present even outside top-k.
                                    outside = I.r not in lps or lps[I.r].rank > rl_sampler.TOP_K
                                    effect = ("inf" if opened else abs(decision)) if outside else 0.
                                    r.c3.append((outside, effect))
                                if not exact_r:
                                    # C3: isolate truncation using the same worker logits.
                                    raw = tempered(math.exp(lps[rl_sampler.RAW_R].logprob), param)
                                    ref = 0. if blocked else math.log(raw) if opened else math.log1p(-raw)
                                    r.pure_effect.append(abs(ref - decision))
                                if opened:
                                    r.policy_terms.append((decision, None))
                            if opened:
                                r.rule_log["opens"].append((m.tl.clock, round(p, 5), round(pp, 5)))
                                self.write_model(r, I.r)
                                if turn_only:
                                    s["head"] = False
                                self.stats["model_tokens"] += 1
                                break
                            invalid = (exact_ts or use_head) and mask and not self.judgement_successor(m, tid)
                            if (exact_ts or use_head) and (tid == I.r or invalid):
                                # An engine redraw preserves the full tempered content distribution.
                                # Unused embedding rows have no bad-word spelling. Restrict a retry to
                                # the exact successor support if one of those rows was drawn.
                                retry = TokensPrompt(prompt_token_ids=list(m.tl.ids))
                                rng = s.get("content_rng")
                                alt, alt_lp = self.redraw_without_reply(retry, sampling,
                                                                        seed=rng.randrange(1 << 32) if rng else None)
                                if mask and not self.judgement_successor(m, alt):
                                    allowed = [*range(I.t), *I.modes] if m.seg == I.t else I.modes
                                    alt, alt_lp = self.redraw_without_reply(
                                        retry, sampling, allowed=allowed, seed=rng.randrange(1 << 32) if rng else None)
                                if alt in I.judgements:
                                    alt, alt_lp = self.judgement(
                                        alt, lps, m, r, greedy_ts, sentence_finals if use_head else (),
                                        ts_rng=s.get("ts_rng"))
                                self.write_model(r, alt)
                                r.model_logprobs[pos0] = alt_lp
                                self.stats["model_tokens"] += 1
                                break
                            if tid == I.r:                # legacy top-k redraw
                                # weights relative to the best candidate (stable at T_c -> 0, where this is argmax)
                                top_lps = (masked_top or raw_topk(m, tid)) if exact_r and not record else lps
                                eligible = [(t, x.logprob) for t, x in top_lps.items()
                                            if t >= 0 and t != I.r and t not in self.ban
                                            and (not mask or self.judgement_successor(m, t))]
                                if not eligible and mask:
                                    alt, alt_lp = self.redraw_without_reply(prompt, sampling)
                                    self.write_model(r, alt)
                                    r.model_logprobs[pos0] = alt_lp
                                    self.stats["model_tokens"] += 1
                                    break
                                if not eligible:
                                    if record:
                                        raise RuntimeError("No eligible redraw support")
                                    break
                                top = max(lp for _, lp in eligible)
                                cands = [(t, math.exp((lp - top) / max(sampling.temperature, 1e-6))) for t, lp in eligible]
                                u, acc_, alt = s["rng"].random() * sum(w for _, w in cands), 0.0, cands[-1][0]
                                for t, w in cands:
                                    acc_ += w
                                    if acc_ >= u:
                                        alt = t
                                        break
                                if alt in I.judgements:
                                    alt, alt_lp = self.judgement(alt, lps, m, r, greedy_ts, sentence_finals,
                                                                 ts_rng=s.get("ts_rng"))
                                    r.model_logprobs[pos0] = alt_lp
                                if record:
                                    lp, ref = rl_sampler.redraw_logprob(lps, alt, I.r, self.ban, sampling.temperature, True)
                                    r.policy_terms.append((decision, lp))
                                    r.pure_effect.append(abs(lp - ref))
                                self.write_model(r, alt)
                                self.stats["model_tokens"] += 1
                                break
                            op = False
                        elif rule == "anystep":
                            op = p >= param
                        elif rule == "sample":
                            op = s["rng"].random() < p
                        elif rule == "window":
                            # hazard over the last 2 s only (100 steps of clock time)
                            s["win"] = [(ck, x) for ck, x in s["win"] if ck > m.tl.clock - 100] + [(m.tl.clock, p)]
                            hw = 1.0
                            for _, x in s["win"]:
                                hw *= 1.0 - x
                            op = 1.0 - hw >= param
                        elif rule == "timenorm":
                            # p_t read as a per-step (20 ms) probability, i.e. a rate
                            # lambda_t = -ln(1 - p_t) per step, accumulated over the time the step covers: one step
                            # for a token, the timer (ticks x 10 steps) for a sleep decision, K_MAX ticks for [sleep]
                            k_ = I.sleep_ticks(tid)
                            d_ = 1 if k_ is None else k_ * 10
                            s["L"] += -math.log(max(1e-9, 1.0 - p)) * d_
                            op = 1.0 - math.exp(-s["L"]) >= param
                        else:
                            op = s["H"] >= param
                        if exact_r and not op and (tid == I.r or (rule == "hazard_act" and m.seg is None)):
                            # Greedy alternatives and the [t] hazard still use the legacy support.
                            lps = masked_top or raw_topk(m, tid)
                        if rule == "hazard_act" and not op and m.seg is None:
                            # while asleep / at a decision point (no thought running), a hazard over the
                            # act tokens [t] + [r]; when it is reached, the more likely of the two is written
                            lt = lps.get(I.t)
                            pt = math.exp(lt.logprob) if lt is not None else 0.0
                            s["Ha"] = 1.0 - (1.0 - s["Ha"]) * (1.0 - min(1.0, p + pt))
                            if s["Ha"] >= param and tid not in (I.t, I.r):
                                act = I.r if p > pt else I.t
                                r.rule_log.setdefault("acts", []).append((m.tl.clock, round(pt, 5), round(p, 5), act == I.r))
                                s["Ha"] = 0.0
                                if act == I.r:
                                    r.rule_log["opens"].append((m.tl.clock, round(p, 5), round(s["H"], 5)))
                                    s["H"] = 0.0
                                self.write_model(r, act)
                                break
                        if op:
                            r.rule_log["opens"].append((m.tl.clock, round(p, 5), round(s["H"], 5)))
                            self.write_model(r, I.r)
                            s["H"] = 0.0
                            s["L"] = 0.0
                            s["win"] = []
                            break
                        if tid == I.r:                    # greedy opened but the rule does not: best other token
                            alt = max(((t, x.logprob) for t, x in lps.items() if t != I.r and t not in self.ban
                                       and (not mask or self.judgement_successor(m, t))),
                                      key=lambda z: z[1], default=None)
                            if alt is None and mask:
                                alt = self.redraw_without_reply(prompt, sampling)
                            if alt is None:
                                break
                            replacement = alt[0]
                            if replacement in I.judgements:
                                replacement, alt_lp = self.judgement(replacement, lps, m, r, greedy_ts)
                                r.model_logprobs[len(m.tl.ids)] = alt_lp
                            self.write_model(r, replacement)
                            self.stats["model_tokens"] += 1
                            break
                    pos = len(m.tl.ids)
                    if m.seg != I.r and tid in I.judgements:
                        picked, picked_lp = self.judgement(tid, lps, m, r, greedy_ts, sentence_finals,
                                                           ts_rng=s.get("ts_rng"))
                        r.model_logprobs[pos] = picked_lp
                        if picked != tid:
                            self.write_model(r, picked)
                            self.stats["model_tokens"] += 1
                            break
                    if record:
                        lp = lps[rl_sampler.SAMPLED].logprob
                        if not full and decision is not None:
                            lp, ref = rl_sampler.redraw_logprob(lps, tid, I.r, self.ban, sampling.temperature, False)
                            r.pure_effect.append(abs(lp - ref))
                        elif not full:
                            r.pure_effect.append(0.)  # C2 leaves reply content unchanged
                        r.policy_terms.append((decision, lp))
                    self.write_model(r, tid)
                    if lps and tid in lps:
                        r.model_logprobs[pos] = lps[tid].logprob
                    self.stats["model_tokens"] += 1
                    if m.done or m.is_stop(tid):
                        break
        self.stats["wall"] += time.time() - t0
        return res
