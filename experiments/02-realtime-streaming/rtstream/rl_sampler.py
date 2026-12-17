"""One-request native GRPO scores for the installed vLLM 0.32 V1 sampler.

Detokenization is off. Reserve extra logprob columns for scalar scores, keyed
by negative IDs so they cannot collide with vocabulary IDs. Keep the usual
sampled-token raw score first. Only controls need a raw top-20 as well.
"""
SAMPLED, RAW_R, CONTENT_R, CONTENT_OTHER = -1, -2, -3, -4
TOP_K = 20
CONTROL_WIDTH = TOP_K + 4


def install(worker, r_id):
    """LLM.collective_rpc callback. Only replace this worker's sampler."""
    from vllm.v1.sample.sampler import Sampler

    runner = worker.model_runner
    if not isinstance(runner.sampler, Sampler):
        raise RuntimeError("Native policy scores require the vLLM V1 sampler")
    runner.sampler = PolicySampler(runner.sampler, r_id)


class PolicySampler:
    def __init__(self, base, r_id):
        self.base = base
        self.r = r_id
        self.control_fields = None

    def __call__(self, logits, sampling_metadata):
        import torch
        from vllm.v1.outputs import LogprobsTensors, SamplerOutput

        meta = sampling_metadata
        control = meta.max_num_logprobs == CONTROL_WIDTH
        if not control and (not meta.logprob_token_ids or meta.all_greedy):
            # Uninstrumented legacy throughput reference.
            return self.base(logits, meta)
        if not meta.all_random or meta.top_k is not None or meta.top_p is not None:
            raise ValueError("Native RL requires positive temperature and unfiltered sampling")
        # Follow Sampler.forward through the actual processors and random draw.
        raw = self.base.compute_logprobs(logits)
        biased = self.base.apply_logits_processors(logits.float(), meta, False)
        scaled = biased / meta.temperature[:, None]
        sampled, _ = self.base.sample(biased, meta)
        token = sampled.long()[:, None]
        processed = self.base.compute_logprobs(scaled)
        sampled_lp = processed.gather(1, token)
        if control:
            top, ids = raw.topk(TOP_K, dim=-1)
            # Save the two binary masses separately even when one rounds to 1.
            content_r = processed[:, self.r:self.r + 1].clone()
            processed[:, self.r] = -torch.inf
            other = processed.logsumexp(-1, keepdim=True)
            if self.control_fields is None:
                self.control_fields = token.new_tensor([SAMPLED, RAW_R, CONTENT_R, CONTENT_OTHER])
            fields = self.control_fields.expand(len(token), -1)
            scores = [top, sampled_lp, raw[:, self.r:self.r + 1], content_r, other]
        else:
            ids = torch.full_like(token, self.r)
            fields = torch.full_like(token, SAMPLED)
            scores = [raw[:, self.r:self.r + 1], sampled_lp]
        columns = torch.cat([token, ids, fields], 1).int()
        values = torch.cat([raw.gather(1, token), *scores], 1)
        # Ranks are not consumed by GRPO. For controls preserve membership
        # of the sampled token in the actual top-k, including ties.
        rank = torch.where((ids == token).any(1), 1, ids.size(1) + 1)
        return SamplerOutput(sampled_token_ids=token.int(),
                             logprobs_tensors=LogprobsTensors(columns, values, rank))


def redraw_logprob(scores, token, r_id, ban, temperature, redrawn):
    """C2 marginal C(y) + C(r) D(y), and the same-prefix full conditional."""
    import math

    r_lp = scores[CONTENT_R].logprob
    # If we redrew, y is from the eligible top-k and has no ban bias.
    direct = (r_lp + (scores[token].logprob - scores[RAW_R].logprob) / temperature
              if redrawn
              else scores[SAMPLED].logprob)
    eligible = {t: x.logprob / temperature for t, x in scores.items()
                if t >= 0 and t != r_id and t not in ban and x.rank <= TOP_K}
    if not eligible:
        raise ValueError("No eligible C2 redraw support")
    marginal = direct
    if token in eligible:
        peak = max(eligible.values())
        redraw = r_lp + eligible[token] - peak - math.log(sum(math.exp(x - peak) for x in eligible.values()))
        marginal = max(direct, redraw) + math.log1p(math.exp(-abs(direct - redraw)))
    log_other = math.log1p(-math.exp(r_lp)) if r_lp < -math.log(2) else scores[CONTENT_OTHER].logprob
    return marginal, direct - log_other
