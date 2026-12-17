"""Model loading and the loss used by our trainer.

The single-stream layout uses the stock HF Qwen3ForCausalLM.
"""

from __future__ import annotations

from rtstream.checkpoint import load_hf

import torch
import torch.nn.functional as F

def load_ms_model(path: str, dtype=torch.float32, tokenizer_path: str | None = None):
    raise RuntimeError(
        "Multi-stream layouts require the implementation from a separate checkout of "
        "https://github.com/seal-rg/streaming."
    )


def load_single_model(path: str, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    return load_hf(AutoModelForCausalLM, path, torch_dtype=dtype)


def init_wait_embedding(model, wait_id: int, n_real: int = 151643) -> None:
    """Initialise the <|wait|> row (an unused row of the padded embedding matrix) to the mean real embedding."""
    emb = model.get_input_embeddings().weight
    assert wait_id < emb.shape[0], "embedding matrix has no spare row for <|wait|>"
    with torch.no_grad():
        emb[wait_id] = emb[:n_real].float().mean(0).to(emb.dtype)
        out = model.get_output_embeddings().weight
        if out.data_ptr() != emb.data_ptr():
            out[wait_id] = out[:n_real].float().mean(0).to(out.dtype)


def hidden_states(model, batch: dict, ms: bool) -> torch.Tensor:
    if ms:
        return model.model(input_ids=batch["input_ids"], position_ids=batch["position_ids"],
                           attention_mask={"full_attention": batch["attention_mask"]}, use_cache=False,
                           return_dict=True).last_hidden_state
    return model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
                       return_dict=True).last_hidden_state


def _ce_chunk(head, h, tgt):
    return F.cross_entropy(head(h).float(), tgt, reduction="none")


def chunked_ce(head, h: torch.Tensor, tgt: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Per-token CE without materialising all [N, vocab] logits (each chunk is recomputed in backward)."""
    from torch.utils.checkpoint import checkpoint
    outs = []
    for i in range(0, h.shape[0], chunk):
        hc, tc = h[i: i + chunk], tgt[i: i + chunk]
        if torch.is_grad_enabled() and hc.requires_grad:
            outs.append(checkpoint(_ce_chunk, head, hc, tc, use_reentrant=False))
        else:
            outs.append(_ce_chunk(head, hc, tc))
    return torch.cat(outs) if outs else h.new_zeros(0)


def _ce_open_chunk(head, h, tgt, decision, open_id):
    logits = head(h).float()
    ce = F.cross_entropy(logits, tgt, reduction="none")
    decision_logits = logits[decision]
    opening = decision_logits[:, open_id].clone()
    decision_logits[:, open_id] = -torch.inf
    odds = opening - decision_logits.logsumexp(dim=-1)
    positive = tgt[decision] == open_id
    bce = F.softplus(torch.where(positive, -odds, odds)).sum()
    with torch.no_grad():
        p = odds.sigmoid()
        n_pos = positive.sum()
        stats = torch.stack((n_pos, p.numel() - n_pos, (p * positive).sum(), (p * ~positive).sum()))
    return ce, bce, stats


def chunked_open_ce(head, h, tgt, decision, open_id, chunk=1024):
    """Share the head logits for token CE and binary opening loss, with bounded vocabulary tensors."""
    from torch.utils.checkpoint import checkpoint

    ce, bce, stats = [], [], []
    for i in range(0, len(tgt), chunk):
        sl = slice(i, i + chunk)
        args = (head, h[sl], tgt[sl], decision[sl], open_id)
        if torch.is_grad_enabled() and h.requires_grad:
            c, b, s = checkpoint(_ce_open_chunk, *args, use_reentrant=False)
        else:
            c, b, s = _ce_open_chunk(*args)
        ce.append(c)
        bce.append(b)
        stats.append(s)
    if not ce:
        return h.new_zeros(0), h.new_zeros(()), h.new_zeros(4)
    return torch.cat(ce), torch.stack(bce).sum(), torch.stack(stats).sum(dim=0)


def token_loss(model, batch: dict, ms: bool, wait_id: int | None = None, wait_weight: float = 1.0,
               *, open_w: float = 0.0, open_id: int | None = None, decision: torch.Tensor | None = None,
               ts_w: float = 1.0, ts_ids=()):
    """CE of pre-shifted labels (label[i] is predicted at token i). Returns (mean loss, stats)."""
    h = hidden_states(model, batch, ms)
    return token_loss_from_hidden(model, h, batch, wait_id, wait_weight, open_w=open_w, open_id=open_id,
                                  decision=decision, ts_w=ts_w, ts_ids=ts_ids)


def token_loss_from_hidden(model, h, batch, wait_id=None, wait_weight=1.0, *,
                           open_w=0.0, open_id=None, decision=None, ts_w=1.0, ts_ids=()):
    """Apply the token objective to an already computed decoder forward."""
    labels = batch["labels"]
    sel = labels != -100
    tgt = labels[sel]
    if open_w:
        ce, bce, open_stats = chunked_open_ce(model.lm_head, h[sel], tgt, decision[sel], open_id)
    else:
        ce = chunked_ce(model.lm_head, h[sel], tgt)
    judgement = (tgt == ts_ids[0]) | (tgt == ts_ids[1]) if ts_ids else None
    w = None
    if "token_weights" in batch:
        weights = batch["token_weights"][sel].to(ce.dtype)
        if judgement is not None and ts_w != 1.0:
            weights = torch.where(judgement, weights * ts_w, weights)
        if torch.any(weights != 1):
            w = weights
    if wait_id is not None and wait_weight != 1.0:
        wait_weights = torch.where(tgt == wait_id, torch.full_like(ce, wait_weight), torch.ones_like(ce))
        w = wait_weights if w is None else w * wait_weights
    if w is not None:
        denom = w.sum().clamp_min(1.0)
        loss = (ce * w).sum() / denom
    else:
        loss = ce.mean() if ce.numel() else ce.sum()
        denom = max(1, ce.numel())
    stats = {"n_tok": int(sel.sum())}
    if wait_id is not None:
        is_w = tgt == wait_id
        stats["ce_wait"] = float(ce[is_w].mean()) if is_w.any() else None
        stats["ce_content"] = float(ce[~is_w].mean()) if (~is_w).any() else None
    if open_w:
        extra = (open_w / denom) * bce
        loss = loss + extra
        n_pos, n_neg, p_pos, p_neg, bce_sum, extra_loss, total_loss = torch.cat((
            open_stats, torch.stack((bce.detach(), extra.detach(), loss.detach())))).tolist()
        stats.update(open_bce=(bce_sum, n_pos + n_neg), open_p_pos=(p_pos, n_pos), open_p_neg=(p_neg, n_neg),
                     open_loss_share=(extra_loss, total_loss))
    if judgement is not None and judgement.any():
        tags = batch["ts_types"][sel][judgement] if "ts_types" in batch else None
        weighted_ce = ce[judgement] if w is None else ce[judgement] * w[judgement]
        stats.update(judgement_stats(model.lm_head, h[sel][judgement], tgt[judgement], ce[judgement],
                                     tags, ts_ids, weighted_ce / denom, loss))
    return loss, stats


@torch.no_grad()
def judgement_stats(head, h, tgt, ce, tags, ts_ids, contribution, loss):
    from rtstream.format import TS_TYPES

    def scores(hidden):
        logits = head(hidden).float()
        cont, end = ts_ids
        return logits[:, end] > logits[:, cont], (logits[:, end] - logits.logsumexp(dim=-1)).exp()

    predictions, p_end = map(torch.cat, zip(*(scores(chunk) for chunk in h.split(1024))))
    true_end = tgt == ts_ids[1]
    correct = predictions == true_end
    groups = {"": torch.ones_like(correct)}
    if tags is not None:
        groups.update({f"_{kind}": tags == i for i, kind in enumerate(TS_TYPES, 1)})
        groups.update(_wake=(tags == 1) | (tags == 2), _thought_end=(tags == 3) | (tags == 4),
                      _forced_before_r=(tags == 5) | (tags == 6),
                      _sentence_final=(tags > 0) & (tags % 2 == 0), _other=(tags % 2 == 1))
    rows = []
    for mask in groups.values():
        cont_mask, end_mask = mask & ~true_end, mask & true_end
        rows.append(torch.stack((
            (ce * mask).sum(), (correct & mask).sum(), mask.sum(), (p_end * cont_mask).sum(), cont_mask.sum(),
            (p_end * end_mask).sum(), end_mask.sum(), (contribution * mask).sum(), loss)))
    stats = {}
    for name, values in zip(groups, torch.stack(rows).tolist(), strict=True):
        ce_sum, n_correct, count, p_cont, n_cont, p_finished, n_end, partial_loss, total_loss = values
        stats.update({f"ts_ce{name}": (ce_sum, count), f"ts_accuracy{name}": (n_correct, count),
                      f"ts_loss_share{name}": (partial_loss, total_loss),
                      f"ts_p_end_given_cont{name}": (p_cont, n_cont), f"ts_p_end_given_end{name}": (p_finished, n_end)})
    return stats
