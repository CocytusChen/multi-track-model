"""Batch collation for the SFT trainer: a plain causal LM batch (right padding) for layout E and the
single-stream layout."""

from __future__ import annotations

import torch


def single_collate(samples: list[dict], pad_id: int, pad_to_multiple: int = 8) -> dict:
    """Plain causal LM batch (right padding) for the single-stream layout."""
    S = max(len(s["input_ids"]) for s in samples)
    S = (S + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    B = len(samples)
    ids = torch.full((B, S), pad_id, dtype=torch.long)
    labels = torch.full((B, S), -100, dtype=torch.long)
    att = torch.zeros((B, S), dtype=torch.long)
    for b, s in enumerate(samples):
        n = len(s["input_ids"])
        ids[b, :n] = torch.tensor(s["input_ids"])
        labels[b, :n] = torch.tensor(s["labels"])
        att[b, :n] = 1
    return dict(input_ids=ids, attention_mask=att, labels=labels)
