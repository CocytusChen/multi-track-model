"""Model loading and the loss used by the SFT trainer (layout E and the single-stream layout: the stock HF
Qwen3ForCausalLM). The multi-stream model class of Multi-Stream LLMs is not part of this release."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def load_single_model(path: str, dtype=torch.float32, revision: str | None = None):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, revision=revision)


def hidden_states(model, batch: dict) -> torch.Tensor:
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


def token_loss(model, batch: dict, wait_id: int | None = None, wait_weight: float = 1.0):
    """CE of pre-shifted labels (label[i] is predicted at token i). Returns (mean loss, stats)."""
    h = hidden_states(model, batch)
    labels = batch["labels"]
    sel = labels != -100
    ce = chunked_ce(model.lm_head, h[sel], labels[sel])
    tgt = labels[sel]
    if wait_id is not None and wait_weight != 1.0:
        w = torch.where(tgt == wait_id, torch.full_like(ce, wait_weight), torch.ones_like(ce))
        loss = (ce * w).sum() / w.sum().clamp_min(1.0)
    else:
        loss = ce.mean() if ce.numel() else ce.sum()
    stats = {"n_tok": int(sel.sum())}
    if wait_id is not None:
        is_w = tgt == wait_id
        stats["ce_wait"] = float(ce[is_w].mean()) if is_w.any() else None
        stats["ce_content"] = float(ce[~is_w].mean()) if (~is_w).any() else None
    return loss, stats
