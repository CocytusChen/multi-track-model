"""Primary driver: vLLM, event-driven, with automatic prefix caching (plan 2.2; P0 design section 5).

Rounds over all active episodes: each episode first receives its owed environment tokens (machine.pending_env), then
becomes one request: prompt = its whole sequence, max_tokens = steps until its next arrival, stop on [/] and every
sleep (and on [r] while reply-anchored closed-loop events are untriggered, so their arrivals are scheduled before
the next request). One LLM.generate call per round; APC prefills only the new tail. Sleeping episodes advance without requests.
Logprobs are vLLM's raw logprobs (before the logit bias), so they compare with a one-shot forward.
"""

from __future__ import annotations

from rtstream.checkpoint import load_vllm

import time

from .common import Plan, Result, after_judgement, banned_ids, format_bans


LOGPROBS_MODE = "raw_logprobs"
DEFAULT_MAX_MODEL_LEN = 16384


def engine_options(I, *, gpu_mem, max_model_len=DEFAULT_MAX_MODEL_LEN, seed=0, enforce_eager=False,
                   max_logprobs=None):
    import os

    if max_logprobs is None:
        max_logprobs = int(os.environ.get("RT_STEP_TOPK", "20")) or int(bool(I.judgements))
    return dict(dtype="bfloat16", seed=seed, gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                enable_prefix_caching=True, disable_log_stats=False, enforce_eager=enforce_eager,
                max_logprobs=max_logprobs, logprobs_mode=LOGPROBS_MODE)


class EventDriver:
    def extra_llm_options(self):
        return {}

    def __init__(self, model_dir: str, tok, I, gpu_mem: float = 0.6, max_model_len: int = DEFAULT_MAX_MODEL_LEN, seed: int = 0,
                 enforce_eager: bool = False, bias: dict | None = None, max_logprobs=None):
        from vllm import LLM
        self.tok, self.I = tok, I
        options = engine_options(I, gpu_mem=gpu_mem, max_model_len=max_model_len, seed=seed,
                                 enforce_eager=enforce_eager, max_logprobs=max_logprobs)
        options.update(self.extra_llm_options())
        self.llm = load_vllm(LLM, model_dir, **options)
        self.ban = {t: -100.0 for t in banned_ids(tok)}
        self.ban.update(bias or {})  # optional logit bias on model markers (tests only; raw logprobs are unaffected)
        self.stats = dict(rounds=0, requests=0, model_tokens=0, wall=0.0)

    def params(self, max_tokens: int, temperature: float, stop=None, *, logprobs=0, **options):
        from vllm import SamplingParams
        return SamplingParams(max_tokens=max_tokens, temperature=temperature, stop_token_ids=stop or self.I.stop,
                              ignore_eos=True, logprobs=logprobs, logit_bias=self.ban, detokenize=False, **options)

    def count_double_top(self, result, logprobs):
        # vLLM supplies raw top logprobs from before the grammar mask.
        top = max(logprobs, key=lambda token: logprobs[token].logprob, default=None)
        if top in self.I.judgements:
            result.rule_log["ts_double_top"] += 1

    def judgement_successor(self, machine, token):
        return token in self.I.modes or (machine.seg == self.I.t and token < self.I.t)

    def write_model(self, result, token):
        m = result.machine
        if after_judgement(m):
            if not self.judgement_successor(m, token):
                raise ValueError(f"invalid model token {token} after a turn-state judgement")
            roles = m.tl.roles
            judgement = len(roles) - 1
            while roles[judgement] != "model":
                judgement -= 1
            prev = judgement - 1
            while prev >= 0 and roles[prev] != "model":
                prev -= 1
            thought_end = prev >= 0 and m.seg_of[prev] == self.I.t
            wake = prev >= 0 and judgement > prev + 1 and self.I.sleep_ticks(m.tl.ids[prev]) is not None
            if token not in self.I.modes or not (thought_end or wake):
                result.rule_log["ts_off_boundary"] += 1
            elif "ts_inject" in result.rule_log:
                result.rule_log["ts_boundaries"].append(m.tl.clock)
        m.on_model(token)

    def run(self, plans: list[Plan], temperature: float = 0.0) -> list[Result]:
        from vllm.inputs import TokensPrompt
        res = [Result(p.machine(self.I)) for p in plans]
        if self.I.judgements:
            for r in res:
                r.rule_log = dict(ts_double_top=0, ts_off_boundary=0)
        t0 = time.time()
        while True:
            batch = []
            for r in res:
                m = r.machine
                if m.done:
                    continue
                m.pending_env()
                if not m.done:
                    batch.append(r)
            if not batch:
                break
            prompts = [TokensPrompt(prompt_token_ids=list(r.machine.tl.ids)) for r in batch]
            masked = [after_judgement(r.machine) for r in batch]
            params = [self.params(1 if mask else r.machine.budget(), temperature, r.machine.stop_ids(),
                                  logprobs=int(mask), **format_bans(r.machine)) for r, mask in zip(batch, masked)]
            outs = self.llm.generate(prompts, params, use_tqdm=False)
            self.stats["rounds"] += 1
            self.stats["requests"] += len(batch)
            for r, o, mask in zip(batch, outs, masked):
                m, c = r.machine, o.outputs[0]
                if mask:
                    self.count_double_top(r, c.logprobs[0])
                for j, tid in enumerate(c.token_ids):
                    pos = len(m.tl.ids)
                    self.write_model(r, tid)
                    if c.logprobs is not None:
                        r.model_logprobs[pos] = c.logprobs[j][tid].logprob
                    self.stats["model_tokens"] += 1
                    if m.done or m.is_stop(tid):
                        break
        self.stats["wall"] += time.time() - t0
        return res

    def one_shot_logprobs(self, seqs: list[list[int]]) -> list[list]:
        """Logprob of every token of each sequence under one forward pass (prompt_logprobs)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                                 SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)
        res = []
        for s, o in zip(seqs, outs):
            pl = o.prompt_logprobs
            res.append([None] + [pl[i][s[i]].logprob for i in range(1, len(s))])
        return res

    def cache_stats(self) -> dict:
        """vLLM's prefix-cache counters (queries / hits in tokens)."""
        out = {}
        try:
            for mtr in self.llm.get_metrics():
                if "prefix_cache" in mtr.name:
                    out[mtr.name] = getattr(mtr, "value", None)
        except Exception as e:  # noqa: BLE001
            out["error"] = repr(e)
        return out
