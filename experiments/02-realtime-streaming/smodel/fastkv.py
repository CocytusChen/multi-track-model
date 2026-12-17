"""Inference-only KV cache for the tick decoder: preallocated, grown geometrically, written in place.

The HF DynamicCache concatenates the whole cache at every step, and the vendor attention expands the GQA heads
(another full KV copy per layer and step). With dense layouts at low rho the cache holds thousands of entries per
row, so these copies dominate decode time. `GrowKV` avoids both: `update` writes the new keys into a buffer and
returns a prefix view, and the patched attention folds the query-head groups into the query axis instead of
expanding the KV heads (same dot products, no KV copy). The patch is active only when the cache is a GrowKV, so
training and the released `generate_stream` are untouched.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class GrowKV:
    def __init__(self, n_layers: int, min_cap: int = 512):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers
        self.n = [0] * n_layers
        self.min_cap = min_cap

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.n[layer_idx]

    def update(self, k, v, layer_idx, cache_kwargs=None):
        L, Q = self.n[layer_idx], k.shape[2]
        buf = self.k[layer_idx]
        if buf is None or L + Q > buf.shape[2]:
            cap = max(self.min_cap, int((L + Q) * 1.5))
            nk = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3])
            nv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
            if L:
                nk[:, :, :L] = self.k[layer_idx][:, :, :L]
                nv[:, :, :L] = self.v[layer_idx][:, :, :L]
            self.k[layer_idx], self.v[layer_idx] = nk, nv
        self.k[layer_idx][:, :, L: L + Q] = k
        self.v[layer_idx][:, :, L: L + Q] = v
        self.n[layer_idx] = L + Q
        return self.k[layer_idx][:, :, : L + Q], self.v[layer_idx][:, :, : L + Q]


def _patch(attn_cls):
    if getattr(attn_cls, "_growkv_patched", False):
        return
    orig = attn_cls.forward
    import sys
    rope = sys.modules[attn_cls.__module__].apply_rotary_pos_emb

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_value=None, cache_position=None,
                **kwargs):
        if not isinstance(past_key_value, GrowKV):
            return orig(self, hidden_states, position_embeddings, attention_mask, past_key_value=past_key_value,
                        cache_position=cache_position, **kwargs)
        B, S, _ = hidden_states.shape
        shp = (B, S, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(shp)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shp)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shp).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = rope(q, k, cos, sin)
        k, v = past_key_value.update(k, v, self.layer_idx)
        g = self.num_key_value_groups
        hk = k.shape[1]
        # query head h = kv_head * g + j (matches the vendor expand); fold j into the query axis
        qg = q.reshape(B, hk, g * S, self.head_dim)
        m = attention_mask
        if m is not None:
            m = m[:, :, :, : k.shape[-2]]
            if g > 1:
                m = m.repeat(1, 1, g, 1)
        o = F.scaled_dot_product_attention(qg, k, v, attn_mask=m, scale=self.scaling)
        o = o.reshape(B, hk * g, S, self.head_dim).transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(o), None

    attn_cls.forward = forward
    attn_cls._growkv_patched = True


def enable(model):
    """Patch the attention class of `model` (idempotent) and return a fresh GrowKV for it."""
    layer = model.model.layers[0] if hasattr(model, "model") else model.layers[0]
    _patch(type(layer.self_attn))
    return GrowKV(len(model.model.layers))
