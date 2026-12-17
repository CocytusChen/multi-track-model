"""Small H1 heads shared by the CPU fit and the opt-in inference hook."""

import os

import torch
from torch import nn

from analysis.exp02.timing_policy import RATE, R_ID

ENV = "RT_DECISION_HEAD"
REQUEST_KEY = "rt_h1_listening"


def restricted_query():
    default = "restricted" if os.environ.get("RT_HEAD_TURN_ONLY") == "1" else "unrestricted"
    mode = os.environ.get("RT_DECISION_QUERY", default)
    if mode not in ("unrestricted", "restricted"):
        raise ValueError(f"Unknown RT_DECISION_QUERY={mode!r}")
    return mode == "restricted"


def mid_thought_test(tok):
    """Causal H1 position_type. The token being predicted is never consulted."""
    from analysis.exp02.timing_boundary import boundary_test
    from rtstream.format import BASE_VOCAB

    special = set(tok.all_special_ids)
    boundary = boundary_test(tok)

    def masked(thinking, previous_model, previous):
        return (thinking and previous_model and previous < BASE_VOCAB and previous not in special
                and not boundary(previous))

    return masked


def listening_contexts(trace, markers):
    """Replay the same pre-action flags as the event driver for smoke and diagnostics."""
    from analysis.exp02.decision_head import model_steps

    model = [role == "model" for role in trace["roles"]]
    for i, mode, _ in model_steps(trace["ids"], model, trace["prompt_len"], markers):
        if mode != "reply":
            yield i, dict(thinking=mode == "think", previous_model=model[i - 1])


class DecisionMLP(nn.Sequential):
    def __init__(self, inputs, normalization=None):
        super().__init__(nn.Linear(inputs, 256, dtype=torch.float32), nn.SiLU(),
                         nn.Linear(256, 256, dtype=torch.float32), nn.SiLU(), nn.Linear(256, 1, dtype=torch.float32))
        mean = scale = None
        if normalization is not None:
            mean, scale = (torch.as_tensor(normalization[k], dtype=torch.float32) for k in ("mean", "scale"))
            if (mean.shape != (inputs,) or scale.shape != (inputs,) or not torch.isfinite(mean).all()
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError("Invalid H1 feature normalization")
        self.register_buffer("feature_mean", mean, persistent=False)
        self.register_buffer("feature_scale", scale, persistent=False)

    def forward(self, x):
        if self.feature_mean is not None:
            x = (x - self.feature_mean) / self.feature_scale
        return super().forward(x).squeeze(-1)


class CausalDecisionHead(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.project = nn.Linear(inputs, 128)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True)
                                    for _ in range(2))
        self.output = nn.Linear(128, 1)

    def forward(self, x, clocks):
        states = self.project(x.unsqueeze(0))
        elapsed = clocks[:, None] - clocks[None, :]
        future = torch.ones_like(elapsed, dtype=torch.bool).triu(diagonal=1)
        # Each layer looks back 1.5 s, for a combined receptive field of 3 s.
        mask = future | (elapsed > 3 * RATE // 2)
        for layer in self.layers:
            states = layer(states, src_mask=mask)
        return self.output(states[0]).squeeze(-1)


def load_head(path, *, deploy=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    arm, inputs = saved["arm"], saved["inputs"]
    if deploy and arm != "hidden":
        raise ValueError("RT_DECISION_HEAD requires the hidden-only H1 arm")
    tap = saved.get("tap", saved.get("layer", "last"))
    if deploy and tap != "last":
        raise ValueError(f"RT_DECISION_HEAD requires the last-layer final-norm tap, got {tap!r}")
    if arm not in ("hidden", "timing", "causal"):
        raise ValueError(f"Unknown H1 arm {arm!r}")
    head = CausalDecisionHead(inputs) if arm == "causal" else DecisionMLP(inputs, saved.get("normalization"))
    head.load_state_dict(saved["state_dict"])
    return head.eval(), saved


def replace_reply_logit(logits, head_log_odds, listening=None):
    """Preserve all other logits and set the raw [r] marginal to sigmoid(log odds)."""
    updated = logits.to(torch.float32, copy=True)
    original = updated[..., R_ID].clone() if listening is not None else None
    updated[..., R_ID] = -torch.inf
    reply = head_log_odds + updated.logsumexp(dim=-1)
    updated[..., R_ID] = torch.where(listening, reply, original) if listening is not None else reply
    return updated


def hidden_head_logits(head, hidden):
    # Match the FP16 features used by the CPU fit.
    return head(hidden.to(torch.float16).float())


def score_logits(model, ids, *, trace=None):
    """Teacher-forced raw logits for timing diagnostics, using the loaded H1 head if present."""
    head = getattr(model, "_rt_h1_head", None)
    if head is None:
        logits = model(ids).logits[0].float()
    else:
        hidden = model.model(ids, use_cache=False).last_hidden_state[0]
        logits = torch.cat([replace_reply_logit(model.lm_head(h), hidden_head_logits(head, h))
                            for h in hidden.split(128)])
    if hasattr(model, "_rt_h1_query"):
        markers, masked = model._rt_h1_query
        indices = [i - 1 for i, flags in listening_contexts(trace, markers)
                   if i <= len(logits) and masked(**flags, previous=trace["ids"][i - 1])]
        logits[indices, R_ID] = -torch.inf
    return logits


def attach_score_head(model):
    path = os.environ.get(ENV)
    native = os.environ.get("RT_NATIVE_RESTRICTED") == "1"
    if native and (path or os.environ.get("RT_DECISION_POINTS_ONLY") == "1"):
        raise ValueError("RT_NATIVE_RESTRICTED conflicts with a head or RT_DECISION_POINTS_ONLY")
    if path:
        head, saved = load_head(path, deploy=True)
        if saved["inputs"] != model.config.hidden_size:
            raise ValueError("H1 input width differs from the model hidden size")
        model._rt_h1_head = head.to(model.device)
    if native or (path and restricted_query()):
        from transformers import AutoTokenizer
        from rtstream.format import Ids

        tok = AutoTokenizer.from_pretrained(model.config.name_or_path, local_files_only=True)
        model._rt_h1_query = Ids.of(tok), mid_thought_test(tok)
    return model
