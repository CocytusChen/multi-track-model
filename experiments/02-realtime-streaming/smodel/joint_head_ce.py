"""B38 teacher target classes shared by the CE diagnostic, N1m and N2m."""

import torch

from analysis.exp02 import decision_head as h0
from smodel import joint_head_data as data
from smodel.model import chunked_ce, hidden_states

CLASSES = ("decision", "other_markers", "content")


def guard_batches(guard, micro_batch=8):
    return list(h0.chunks(sorted(guard, key=lambda row: len(row["input_ids"])), micro_batch))


def target_classes(labels, markers):
    """Yield (loss index, class) in the order selected by labels != -100.

    B35 labels already point one token ahead. The scored model actions alone
    determine reply state, including in recovery branches whose scored suffix
    starts at the delayed opening. Never advance on a masked prompt or input.
    """
    decisions = set(markers.modes)
    controls = {markers.end, *markers.judgements, *markers.in_d.values(),
                *markers.wake_k.values(), *markers.now_s.values()}
    scored = [token != -100 for token in labels]
    for i, mode, _ in h0.model_steps(labels, scored, 0, markers):
        token = labels[i]
        if token in decisions and mode != "reply":
            yield i, "decision"
        elif token in controls or token in decisions:
            yield i, "other_markers"
        else:
            yield i, "content"


def mask_decisions(batches, markers):
    """Replace teacher labels only, preserving the original rows and S targets."""
    masked = 0
    for batch in batches:
        for index, row in enumerate(batch):
            if row["kind"] == "rollout" or row.get("s_only"):
                continue
            labels = row["labels"].copy()
            for i, kind in target_classes(row["labels"], markers):
                if kind == "decision":
                    labels[i] = -100
                    masked += 1
            batch[index] = dict(row, labels=labels)
    return masked


def aggregate(classes, losses, weights):
    """Use guard weights for means, raw target counts for reporting."""
    if classes.shape != losses.shape or weights.shape != losses.shape:
        raise ValueError("Guard classes and token losses are misaligned")
    masks = {name: classes == i for i, name in enumerate(CLASSES)}
    masks.update(nondecision=~masks["decision"], total=classes >= 0)
    result = {}
    for name, keep in masks.items():
        weight = weights[keep].sum().item()
        mean = (losses[keep] * weights[keep]).sum().item() / weight if weight else None
        result[name] = dict(count=int(keep.sum()), weight=weight, mean_ce=mean)
    return result


@torch.no_grad()
def heldout_split(model, batches, pad, device, markers):
    """One decoder pass per guard batch, using the same chunked LM loss as training."""
    classes, losses, weights = [], [], []
    training = model.training
    model.eval()
    try:
        for examples in batches:
            batch = data.collate(examples, pad, survival=False)
            tokens = {name: value.to(device) for name, value in batch.tokens.items()}
            labels = tokens["labels"]
            sel = labels != -100
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden = hidden_states(model, tokens, ms=False)
                ce = chunked_ce(model.lm_head, hidden[sel], labels[sel])
                del hidden
            losses.append(ce.cpu().double())
            weights.append(tokens["token_weights"][sel].cpu().double() if "token_weights" in tokens
                           else torch.ones_like(losses[-1]))
            classes.extend(CLASSES.index(kind) for row in examples if not row.get("s_only")
                           for _, kind in target_classes(row["labels"], markers))
    finally:
        model.train(training)
    if not classes:
        raise ValueError("CE guard sample has no teacher targets")
    return aggregate(torch.tensor(classes), torch.cat(losses), torch.cat(weights))
