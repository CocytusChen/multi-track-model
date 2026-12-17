"""Visibility rule shared by training (collator) and decoding, computed from (doc, stream, pos, tick).

    key k visible to query q  <=>  doc_k == doc_q  and  (tick_k < tick_q  or  (stream_k == stream_q and pos_k <= pos_q))

Padding has doc = -1 and sees only itself (avoids empty softmax rows).
"""

from __future__ import annotations

import torch


def visibility(q: dict, k: dict) -> torch.Tensor:
    """q, k: dicts of [B, Q] / [B, K] long tensors with keys doc, stream, pos, tick -> bool [B, Q, K]."""
    same_doc = q["doc"][:, :, None] == k["doc"][:, None, :]
    earlier = k["tick"][:, None, :] < q["tick"][:, :, None]
    own = (k["stream"][:, None, :] == q["stream"][:, :, None]) & (k["pos"][:, None, :] <= q["pos"][:, :, None])
    return same_doc & (earlier | own) & (k["doc"][:, None, :] >= 0)


def ms_collate(samples: list[dict], pad_id: int, pad_to_multiple: int = 8) -> dict:
    """samples: dicts with input_ids, stream, pos, tick, labels (lists). Returns padded tensors and a bool
    attention mask [B, 1, S, S]."""
    S = max(len(s["input_ids"]) for s in samples)
    S = (S + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    B = len(samples)

    def pad(key, val):
        t = torch.full((B, S), val, dtype=torch.long)
        for b, s in enumerate(samples):
            t[b, : len(s[key])] = torch.tensor(s[key], dtype=torch.long)
        return t

    ids, stream, pos, tick, labels = pad("input_ids", pad_id), pad("stream", -1), pad("pos", 0), pad("tick", 0), \
        pad("labels", -100)
    doc = torch.full((B, S), -1, dtype=torch.long)
    for b, s in enumerate(samples):
        doc[b, : len(s["input_ids"])] = 0
    meta = dict(doc=doc, stream=stream, pos=pos, tick=tick)
    vis = visibility(meta, meta)
    vis |= torch.eye(S, dtype=torch.bool)[None]
    position_ids = torch.stack([stream.clamp_min(0), pos], dim=-1)
    return dict(input_ids=ids, position_ids=position_ids, attention_mask=vis[:, None], labels=labels)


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
    batch = dict(input_ids=ids, attention_mask=att, labels=labels)
    for key, default, dtype in (("token_weights", 1.0, torch.float32), ("ts_types", 0, torch.long)):
        if any(key in sample for sample in samples):
            batch[key] = torch.full((B, S), default, dtype=dtype)
            for b, sample in enumerate(samples):
                if key in sample:
                    batch[key][b, :len(sample[key])] = torch.tensor(sample[key], dtype=dtype)
    return batch
