"""One on-policy optimizer step. Worker scores are diagnostics only."""
import time

import torch

from .drivers.common import banned_ids
from .p4_grpo import micro_batches, pad, split_mask, tempered_logprobs
from .rl_native_reward import masks


def coefficient(initial, step, keep):
    return initial if keep else initial * max(0., 1 - step / 10)


def training_weight(initial, step, args):
    # Update 5 used zero-based batch 4. Preserve the calibration in lambda_initial.
    if args.branch_from:
        return coefficient(initial, 4, False)
    return coefficient(initial, step, args.aux_s_keep)


def survival(policy, examples, pad_id, r_id):
    from smodel.joint_head_data import collate
    from smodel.joint_head_native import R_ID
    from smodel.train_joint_head import forward_losses

    if r_id != R_ID:
        raise ValueError("Start tokenizer does not match the survival mix's native reply ID")
    batch = collate(examples, pad_id)
    if batch.survival is None:
        raise ValueError("Empty survival batch")
    _, loss, _ = forward_losses(policy, None, batch, next(policy.parameters()).device, "last", ce=False)
    return loss


def k3(delta, clip):
    x = delta.clamp(-clip, clip)
    return torch.expm1(x) - x


def backward(policy, ref, tok, rows, args):
    """ref=None computes the pure PG gradient for calibration."""
    device = next(policy.parameters()).device
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    ban = banned_ids(tok)
    ordered = sorted(((r, masks(r, r_id)) for r in rows), key=lambda x: len(x[0]["ids"]))
    counts = {k: sum(len(m[k]) for _, m in ordered) for k in ("kl", "split", "content")}
    n = counts["kl"]
    pg_sum = joint = split_sum = content_sum = 0.
    if not n:
        raise ValueError("No model tokens")
    for mb in micro_batches(ordered, args.micro_tokens):
        ids = pad([r["ids"] for r, _ in mb], tok.pad_token_id, device)
        att = pad([[1] * len(r["ids"]) for r, _ in mb], 0, device)
        gen = pad([[int(x == "model") for x in r["roles"]] for r, _ in mb], 0, device)
        sp = pad([split_mask(r) for r, _ in mb], 0, device)
        def terms(model):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                return tempered_logprobs(model, ids, att, gen, sp, .3, 1., r_id, ban, chunk=512, with_terms=True)

        def advantages(key):
            return torch.tensor([a for r, _ in mb for a in r[key]], device=device)

        split, content = terms(policy)
        pg = -(advantages("split_adv") @ split + advantages("content_adv") @ content) / n
        pg_sum += pg.detach().item()
        loss = pg
        if ref is not None:
            with torch.no_grad():
                rs, rc = terms(ref)
                split_sum += k3(rs - split, args.kl_clip).sum().item()
                content_sum += k3(rc - content, args.kl_clip).sum().item()
            # A wait has two factors but is one action for the clipped KL.
            kl = k3((rs + rc) - (split + content), args.kl_clip).sum() / n
            joint += kl.detach().item()
            loss = pg + args.beta * kl
        loss.backward()
    return dict(pg=pg_sum, kl=joint, kl_split=split_sum / max(1, counts["split"]),
                kl_content=content_sum / max(1, counts["content"]), tokens=counts)


def gradients(policy, ref, tok, rows, aux, args, step, initial):
    policy.train()
    policy.zero_grad(set_to_none=True)
    stats = {}
    if step == 0:
        start = time.monotonic()
        # Measure actual full-batch PG without KL, clipping or optimizer preconditioning.
        backward(policy, None, tok, rows, args)
        pg_norm = norm(policy)
        policy.zero_grad(set_to_none=True)
        s = survival(policy, aux, tok.pad_token_id, tok.convert_tokens_to_ids("<|rt_r|>"))
        s.backward()
        s_norm = norm(policy)
        initial = .09999 * pg_norm / s_norm if s_norm else 0.
        for p in policy.parameters():
            if p.grad is not None:
                p.grad.mul_(initial)
        stats.update(pg_norm=pg_norm, survival_norm=s_norm, scaled_norm=norm(policy), survival=s.item())
        stats["calibration_s"] = time.monotonic() - start
    weight = training_weight(initial, step, args)
    if step and weight:
        s = survival(policy, aux, tok.pad_token_id, tok.convert_tokens_to_ids("<|rt_r|>"))
        (weight * s).backward()
        stats["survival"] = s.item()
    stats.update(backward(policy, ref, tok, rows, args))
    stats.update(lambda_initial=initial, lambda_s=weight, grad_norm=norm(policy, args.grad_clip))
    return stats


def norm(model, clip=float("inf")):
    return torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True).item()
