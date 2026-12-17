"""Our training entry point (replaces sec5 train_qwen3.py; docs/design_pipeline.md §7.3).

- Data: abstract traces rendered on the fly (smodel.render); the arrival process is re-sampled every epoch.
- Model: released Qwen3ForMultiStream for MS layouts, stock Qwen3ForCausalLM for `single` (Vanilla) and `event`
  (layout E, smodel.render_event).
- Defaults follow sec5 (paper Table 5 / train_qwen3_efficiency.sh): global batch 64, warmup 0.1,
  backbone lr 1e-5, channel-embedding lr 1e-4 ("head" group: channel_embedding, lm_head), wd 1e-4, betas
  (0.9, 0.95), clip 0.5, 3 epochs, bf16 autocast, gradient checkpointing.
- Deviations from sec5: LongCE off (it crashes as released);
  fp32 master weights with bf16 autocast under DDP instead of DeepSpeed ZeRO-2 + CPU offload; length-grouped
  batches; only the final model is saved, in bf16, without optimizer state; since 24 Oct the default schedule is
  cosine decay to 0 (both lr groups), not sec5's constant_with_warmup: ending at full lr cost 4-6 GSM8K points
  (recipe round 2). Runs up to R5a/R4c used --lr_scheduler constant_with_warmup.

Launch: CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m smodel.train --traces ... --layout ms_sec5 ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import transformers
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler, get_parameter_names

from .arrival import Arrival
from .masks import ms_collate, single_collate
from .model import init_wait_embedding, load_ms_model, load_single_model, token_loss
from .render import Layout, Placement, Tok, render
from .trace import read_traces
from .close import close_trace
from .wrap import wrap_trace
from .cutcheck import choose, group_cut_variants, stale_violations


class TraceDataset(Dataset):
    def __init__(self, traces, tok: Tok, layout: Layout, placement: Placement, arrival: Arrival,
                 rho_range: tuple[float, float] | None, seed: int, max_len: int,
                 rho_set: list[float] | None = None, process_set: list[str] | None = None, wrap_prob: float = 0.0,
                 wrap_variants: dict | None = None, cut_variants: dict | None = None, stale_strict: bool = False):
        self.tok, self.layout, self.placement, self.arrival = tok, layout, placement, arrival
        self.wrap_prob, self._wrapped = wrap_prob, {}  # wrap_prob: share of draws in the released eval prompt
        self.wrap_variants = wrap_variants or {}  # id -> trace whose output was generated under the wrapped prompt
        self.cut_variants = cut_variants or {}  # base id -> mid-answer cut traces of the row (smodel.cutcheck.choose)
        self.stale_strict = stale_strict  # raise on stale / idle renderings (smodel.cutcheck.stale_violations)
        self.n_stale_redraw = 0  # strict: draws re-drawn because they were stale / idle (main process only)
        self.rho_range, self.seed, self.epoch = rho_range, seed, 0
        self.rho_set, self.process_set = rho_set, process_set
        self.max_len, self.n_refit = max_len, 0
        self.traces = []
        self.lengths = []
        self.dropped = 0
        for t in traces:
            r = self._render(t, 0, 64.0 if (rho_set or rho_range) else 1.0, strict=False)  # re-sampled rho: drop only if
            #                                                                   it cannot fit even at fast input
            if len(r.input_ids) > max_len:
                self.dropped += 1
                continue
            self.traces.append(t)
            self.lengths.append(len(r.input_ids))

    def _render(self, t, idx, rho_scale: float = 1.0, fallback: bool = False, strict: bool | None = None):
        rng = random.Random(hash((self.seed, idx, self.epoch)) & 0xFFFFFFFF)
        arr = Arrival(**self.arrival.describe())
        arr.seed = rng.randrange(1 << 30)
        if self.rho_range:
            lo, hi = self.rho_range  # log-uniform
            arr.rho = float(lo * (hi / lo) ** rng.random())
        if self.rho_set:
            arr.rho = float(rng.choice(self.rho_set))
        arr.rho *= rho_scale
        if self.process_set:
            arr.kind = rng.choice(self.process_set)
            if arr.kind == "speech":  # pauses in units of the mean inter-token gap (after any speed-up)
                arr.pause_clause, arr.pause_sentence = 3.0 / arr.rho, 8.0 / arr.rho
        wrapped = bool(self.wrap_prob and rng.random() < self.wrap_prob)  # released eval-prompt wrapper (smodel.wrap)

        def prep(x):
            if not wrapped:
                return x
            if x.id not in self._wrapped:
                self._wrapped[x.id] = wrap_trace(self.wrap_variants.get(x.id, x))
            return self._wrapped[x.id]
        if fallback:  # constant arrival at the sped-up rate (fits by the constructor's length filter)
            arr.kind, arr.pause_clause, arr.pause_sentence = "constant", 0.0, 0.0
        pl = Placement(**self.placement.__dict__)
        pl.seed = rng.randrange(1 << 30)
        strict = self.stale_strict if strict is None else strict
        for attempt in range(6 if strict else 1):
            if attempt:  # strict: a stale / idle draw (e.g. an event fed while its anchor line is written) is re-drawn
                arr.seed, pl.seed = rng.randrange(1 << 30), rng.randrange(1 << 30)
                self.n_stale_redraw += 1
            if t.id in self.cut_variants:
                r, _, used = choose(t, self.cut_variants[t.id], rng,
                                    lambda x: render(x, self.tok, self.layout, pl, arr), prep, self.tok)
            else:
                used = prep(t)
                r = render(used, self.tok, self.layout, pl, arr)
            if not strict:
                return r
            v = stale_violations(r, used, self.tok)
            if not v:
                return r
        raise ValueError(f"stale/idle rendering in 6 draws (--stale_strict): {v[:2]}")

    def __len__(self):
        return len(self.traces)

    def __getitem__(self, i):
        r = self._render(self.traces[i], i)
        scale = 1.0
        while len(r.input_ids) > self.max_len and scale < 64:  # re-sampled rho can exceed the block: speed up input
            scale *= 2
            self.n_refit += 1
            r = self._render(self.traces[i], i, scale)
        if len(r.input_ids) > self.max_len:
            r = self._render(self.traces[i], i, 64.0, fallback=True)
        return dict(input_ids=r.input_ids, stream=r.stream, pos=r.pos, tick=r.tick, labels=r.labels)


def p2_item(ex):
    from rtstream.p3_data import labels

    if "label_ids" in ex:
        targets = ex["label_ids"]
        if len(targets) != len(ex["input_ids"]):
            raise ValueError(f"{ex.get('id', '?')}: unaligned label_ids")
        targets = targets[1:] + [-100] if targets else []
    else:
        targets = labels(ex["input_ids"], ex["model"])
    item = dict(input_ids=ex["input_ids"], labels=targets)
    for key, pad in (("token_weights", 1.0), ("ts_types", 0)):
        if key in ex:
            values = ex[key]
            if len(values) != len(item["input_ids"]):
                raise ValueError(f"{ex.get('id', '?')}: unaligned {key}")
            item[key] = values[1:] + [pad]
    return item


class P2Dataset(Dataset):
    """Load P2 episodes with pre-shifted targets derived from the model mask or explicit label_ids."""

    def __init__(self, path: str, max_len: int, limit: int | None = None):
        self.items, self.lengths, self.dropped = [], [], 0
        for l in open(path):
            ex = json.loads(l)
            if len(ex["input_ids"]) > max_len:
                self.dropped += 1
                continue
            self.items.append(p2_item(ex))
            self.lengths.append(len(ex["input_ids"]))
            if limit and len(self.items) >= limit:
                break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class EpochLengthSampler(torch.utils.data.Sampler):
    """Length-grouped sampling with the lengths of the current epoch's draws (rho/process re-sampled per epoch, so
    the lengths change; rendering all traces costs ~3 ms each, done in the main process at the start of the epoch)."""

    def __init__(self, ds, group: int):
        self.ds, self.group = ds, group

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        lengths = [len(self.ds._render(t, i, strict=False).input_ids) for i, t in enumerate(self.ds.traces)]
        over = sum(x > self.ds.max_len for x in lengths)
        print(f"[epoch_sampler] epoch {self.ds.epoch}: mean len {sum(lengths) / len(lengths):.0f}, "
              f"{over}/{len(lengths)} over max_len (input sped up)", flush=True)
        g = torch.Generator().manual_seed(self.ds.seed * 1000 + self.ds.epoch)
        return iter(LengthGroupedSampler(self.group, lengths=lengths, generator=g))


class EpochCallback(TrainerCallback):
    def __init__(self, ds):
        self.ds = ds

    def on_epoch_begin(self, args, state, control, **kw):
        self.ds.epoch = int(state.epoch or 0)


def opening_decisions(input_ids, labels, open_id, reset_ids):
    """Mask pre-shifted targets by reply state after consuming the token at each logit position."""
    pos = torch.arange(1, input_ids.shape[-1] + 1, device=input_ids.device)
    last_open = torch.where(input_ids == open_id, pos, 0).cummax(dim=-1).values
    # Machine.on_model leaves reply mode on [/], [t], or any sleep, including in interrupted replies.
    last_close = torch.where(torch.isin(input_ids, input_ids.new_tensor(reset_ids)), pos, 0).cummax(dim=-1).values
    return (labels != -100) & (last_open <= last_close)


class LossModel(torch.nn.Module):
    """Computes the loss inside forward(), so that DDP wraps the whole computation."""

    def __init__(self, inner, ms: bool, wait_id=None, wait_weight=1.0, autocast=False,
                 *, open_w=0.0, reply_markers=None, ts_w=1.0, ts_ids=()):
        super().__init__()
        self.inner, self.ms, self.wait_id, self.wait_weight = inner, ms, wait_id, wait_weight
        self.config = inner.config
        self.autocast = autocast    # FSDP path: the bf16 autocast the Trainer applies on one GPU, done here
        self.open_w, self.reply_markers = open_w, reply_markers
        self.ts_w, self.ts_ids = ts_w, ts_ids

    def forward(self, **batch):
        opts = dict(ts_w=self.ts_w, ts_ids=self.ts_ids)
        if self.open_w:
            open_id, reset_ids = self.reply_markers
            decision = opening_decisions(batch["input_ids"], batch["labels"], open_id, reset_ids)
            opts.update(open_w=self.open_w, open_id=open_id, decision=decision)
        if self.autocast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return token_loss(self.inner, batch, self.ms, self.wait_id, self.wait_weight, **opts)
        return token_loss(self.inner, batch, self.ms, self.wait_id, self.wait_weight, **opts)


def check_head_lr(names, tied: bool, head_lr: float, backbone_lr: float):
    """Review D1 (26 Nov): with tied embeddings, named_parameters() lists the shared matrix once, as
    model.embed_tokens.weight, so the "lm_head" match of the head group never fires and the head trains at backbone_lr.
    Harmless while both lrs are equal (every P3 run: 1e-5 / 1e-5); a different head_lr fails here instead of being
    silently ignored (whether the tied matrix should get it is a design question, not decided)."""
    if head_lr != backbone_lr and tied and not any("lm_head" in n for n in names):
        raise ValueError(f"--head_lr {head_lr} != --backbone_lr {backbone_lr}, but the model ties lm_head to "
                         f"embed_tokens, which named_parameters() lists only as embed_tokens: head_lr would not reach "
                         f"the output head. Use equal lrs or decide the tied-matrix lr explicitly.")


class DatasetFilterError(RuntimeError):
    pass


def check_dataset(kept: int, dropped: int, max_len: int, max_drop_frac: float = 0.01):
    """(after the B5 smoke ran with max_len 2048 on 12,288-token records and died in a ZeroDivisionError):
    print kept / dropped and fail by name, right after data loading, if nothing is left or more than max_drop_frac of
    the records were dropped for max_len (every P3 run so far dropped 0)."""
    total = kept + dropped
    print(f"dataset: {kept} kept, {dropped} dropped over max_len {max_len} (of {total})", flush=True)
    if kept == 0:
        raise DatasetFilterError(f"empty dataset after the max_len filter: 0 kept, {dropped} dropped over max_len "
                                 f"{max_len}; check --max_len against the data")
    if total and dropped / total > max_drop_frac:
        raise DatasetFilterError(f"{dropped}/{total} records ({100 * dropped / total:.1f}%) dropped over max_len "
                                 f"{max_len}, above --max_drop_frac {max_drop_frac}; check --max_len against the data")


def save_parity_logits(wrapped, model, tk, args, rank0: bool):
    """B5 smoke (RT_SAVE_PARITY=1): the in-memory FSDP model's logits on fixed probe texts, taken with the full
    parameters summoned on every rank; rank 0 writes them to OUT/parity_inmem.pt (bf16 autocast, as in training)."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    texts = ["The quick brown fox jumps over the lazy dog.", "Natalia sold clips to 48 of her friends in April.",
             "<|im_start|>user\nWhat is 2 + 3?<|im_end|>\n<|im_start|>assistant\n"]
    with FSDP.summon_full_params(wrapped, writeback=False, rank0_only=False):
        if rank0:
            out = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for t in texts:
                    ids = torch.tensor([tk(t, add_special_tokens=False)["input_ids"]], device="cuda")
                    out.append(model(input_ids=ids).logits.float().cpu())
            torch.save(dict(texts=texts, logits=out), os.path.join(args.out, "parity_inmem.pt"))


def bf16_hash(t) -> str:
    import hashlib
    return hashlib.sha256(t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy().tobytes()).hexdigest()


def save_parity_tensors(wrapped, model, full_sd, args, rank0: bool):
    """B5 tensor check (RT_SAVE_PARITY=1): with the full parameters summoned on every rank, rank 0
    compares each in-memory parameter cast to bf16 with the gathered state-dict tensor that is written to final/
    (bit equality, max abs diff) and records both hashes in OUT/parity_tensors.json; analysis/exp02/fsdp_save_parity.py
    then hashes the saved safetensors against them. Pass = bit-identical for every key."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    with FSDP.summon_full_params(wrapped, writeback=False, rank0_only=False):
        if rank0:
            rows = {}
            for n, p in model.named_parameters():
                k = n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
                g = full_sd.get(k)
                mem = p.detach().to(torch.bfloat16).cpu()
                rows[k] = dict(shape=list(p.shape), mem_hash=bf16_hash(mem),
                               gathered_hash=None if g is None else bf16_hash(g),
                               bit_identical=g is not None and tuple(g.shape) == tuple(mem.shape) and torch.equal(
                                   g.view(torch.int16), mem.view(torch.int16)),
                               max_abs_diff=None if g is None or tuple(g.shape) != tuple(mem.shape)
                               else float((g.float() - mem.float()).abs().max()))
            extra = {k: bf16_hash(v) for k, v in full_sd.items() if k not in rows}   # e.g. the tied lm_head.weight
            json.dump(dict(params=rows, gathered_only=extra,
                           all_bit_identical=all(r["bit_identical"] for r in rows.values())),
                      open(os.path.join(args.out, "parity_tensors.json"), "w"), indent=1)


class FileLogCallback(TrainerCallback):
    """Appends every log row (plus wall time) to OUT/train_log.jsonl, flushed immediately."""

    def __init__(self, path):
        self.path, self.t0 = path, time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if state.is_world_process_zero and logs:
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(step=state.global_step, wall=round(time.time() - self.t0, 1), **logs)) + "\n")


def bt_parameter_groups(model, backbone_lr, head_lr, weight_decay):
    decay_names = [n for n in get_parameter_names(model, [torch.nn.LayerNorm]) if not n.endswith("bias")]
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = any(k in name for k in ("channel_embedding", "lm_head"))
        decay = name in decay_names and "embedding" not in name.lower()
        groups.setdefault((head, decay), []).append(p)
    check_head_lr([n for n, p in model.named_parameters() if p.requires_grad],
                  bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)),
                  head_lr, backbone_lr)
    return [{"params": ps, "weight_decay": weight_decay if decay else 0.0,
             "lr": head_lr if head else backbone_lr} for (head, decay), ps in groups.items()]


class StreamTrainer(Trainer):
    def __init__(self, *a, backbone_lr=1e-5, head_lr=1e-4, lengths=None, **kw):
        super().__init__(*a, **kw)
        self.backbone_lr, self.head_lr = backbone_lr, head_lr
        self.lengths = lengths
        self.model_accepts_loss_kwargs = False  # plain per-micro-batch token mean, divided by grad-accum steps
        self._extra = {}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, st = model(**inputs)
        for k, v in st.items():
            if v is not None:
                # Opening statistics carry their denominators so each decision has equal weight in the log.
                self._extra.setdefault(k, []).append(v if isinstance(v, tuple) else (v, 1))
        return (loss, None) if return_outputs else loss

    def log(self, logs, *a, **kw):
        for k, v in self._extra.items():
            numerators, denominators = zip(*v)
            if denom := sum(denominators):
                logs[k] = sum(numerators) / denom
        self._extra = {}
        super().log(logs, *a, **kw)

    def _get_train_sampler(self, *a, **kw):
        if self.lengths is None:
            return super()._get_train_sampler(*a, **kw)
        if self.lengths == "per_epoch":
            return EpochLengthSampler(self.train_dataset, self.args.train_batch_size * self.args.gradient_accumulation_steps)
        return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                    lengths=self.lengths)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        param_groups = bt_parameter_groups(self.model.inner, self.backbone_lr, self.head_lr, self.args.weight_decay)
        self.optimizer = torch.optim.AdamW(param_groups, lr=self.backbone_lr, betas=(self.args.adam_beta1,
                                           self.args.adam_beta2), eps=self.args.adam_epsilon, fused=True)
        return self.optimizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=None)
    ap.add_argument("--p2_examples", default=None, help="Exp 02 P3: rtstream.p3_data examples (layout event, plain Qwen3)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_save", action="store_true", help="save no final model (smoke runs)")
    ap.add_argument("--layout", default="ms_sec5", choices=["ms_sec5", "ms_dense", "ms_event", "single", "event"])
    ap.add_argument("--placement", default="ms_naive")
    ap.add_argument("--slack_mean", type=float, default=0.0)
    ap.add_argument("--arrival", default="constant")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--rho_range", type=float, nargs=2, default=None)
    ap.add_argument("--rho_set", type=float, nargs="+", default=None, help="rho drawn uniformly per sample and epoch")
    ap.add_argument("--process_set", nargs="+", default=None, help="arrival kind drawn per sample and epoch")
    ap.add_argument("--wrap_traces", default=None,
                    help="traces (same ids) used for wrapped draws: outputs generated under the wrapped prompt (R6b)")
    ap.add_argument("--cut_variants", action="store_true",
                    help="traces selfdistill/<src>cut<j>/<row> are cut variants of the row's uncut trace; one is chosen per "
                         "draw if it fits the timing (smodel.cutcheck.choose), else the uncut trace (R6d)")
    ap.add_argument("--cut_deadline", choices=["start", "value"], default="start",
                    help="cut validity / stale deadline: the event's first token or its new value (smodel.cutcheck)")
    ap.add_argument("--cut_pick", choices=["uniform", "latest"], default="uniform",
                    help="cut variant choice for inline ops: uniform among valid ones or the latest valid one")
    ap.add_argument("--cut_idle_cue", action="store_true",
                    help="idle rule: the output must not stop before the second message is visible (smodel.cutcheck)")
    ap.add_argument("--stale_strict", action="store_true",
                    help="raise on a stale or idle rendering (smodel.cutcheck; on for R6d / R6e mixes)")
    ap.add_argument("--wrap_prob", type=float, default=0.0,
                    help="probability per sample and epoch of wrapping the input in the released eval prompt")
    ap.add_argument("--pause_clause", type=float, default=0.0)
    ap.add_argument("--pause_sentence", type=float, default=0.0)
    ap.add_argument("--input_idle", default="wait")
    ap.add_argument("--max_sleep", type=int, default=64)
    ap.add_argument("--event_msg", default="inline", choices=["inline", "second"],
                    help="anchored input events: in the same user message, or as a second message after it closed")
    ap.add_argument("--close", action="store_true",
                    help="conclusion waits for the end of the user message (smodel.close); needs --event_msg second")
    ap.add_argument("--wait_weight", type=float, default=1.0)
    ap.add_argument("--ts_w", type=float, default=1.0, help="multiplier on judgement-token weights")
    ap.add_argument("--open_w", type=float, default=0.0,
                    help="weight for opening-decision BCE per supervised token (P2 examples)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_drop_frac", type=float, default=0.01,
                    help="fail after data loading if more than this fraction of records is dropped for max_len")
    ap.add_argument("--max_len", type=int, default=8096)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--global_batch", type=int, default=64)
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--lr_scheduler", default="cosine", choices=["constant_with_warmup", "cosine", "linear"],
                    help="cosine / linear decay to 0 after warmup (HF schedulers)")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=0,
                    help="LoRA rank on all linear layers (q/k/v/o/gate/up/down); 0 = full fine-tuning. Embeddings and "
                         "lm_head stay frozen; the adapters train at --backbone_lr; the final is the merged model")
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--lora_save", default="merged", choices=["merged", "adapter"],
                    help="merged: OUT/final = the merged bf16 model (and OUT/adapter); adapter: OUT/final = the adapter "
                         "and tokenizer only (no merged weights) for vLLM-LoRA evals")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fsdp", default="", help="e.g. 'shard_grad_op auto_wrap' (ZeRO-2) under "
                    "torchrun; fp32 parameters, gradients and reductions, bf16 autocast in LossModel (the 1-GPU "
                    "recipe), gradients reduce-scattered every micro-step (sync_each_batch) so they stay sharded")
    args = ap.parse_args()
    if not math.isfinite(args.open_w) or args.open_w < 0:
        ap.error("--open_w must be finite and nonnegative")
    if not math.isfinite(args.ts_w) or args.ts_w < 0:
        ap.error("--ts_w must be finite and nonnegative")
    if args.open_w and not args.p2_examples:
        ap.error("--open_w requires --p2_examples with reply markers")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = args.global_batch // (args.micro_batch * world)
    assert accum * args.micro_batch * world == args.global_batch, "global batch not divisible"
    ms = args.layout not in ("single", "event")  # event = layout E: plain Qwen3, standard causal sequence
    use_wait = args.layout in ("ms_dense", "ms_event")

    tk = AutoTokenizer.from_pretrained(args.model)
    from rtstream.format import Ids, MODEL_MARKERS

    marker_ids = Ids.of(tk) if args.p2_examples else None
    reply_markers = None
    if args.open_w:
        added = tk.get_added_vocab()
        if not set(MODEL_MARKERS) <= added.keys():
            ap.error("--open_w requires the tokenizer's event model markers")
        ids = marker_ids
        reply_markers = ids.r, (ids.t, *ids.stop)
    tok = Tok(tk, add_wait=use_wait)
    if args.p2_examples:
        assert args.layout in ("single", "event"), "P2 examples are plain causal sequences"
        traces = []
    else:
        traces = list(read_traces(args.traces))
    if args.limit:
        traces = traces[: args.limit]
    wrap_variants = {t.id: t for t in read_traces(args.wrap_traces)} if args.wrap_traces else None
    if args.close:
        traces = [close_trace(t) for t in traces]
        wrap_variants = {k: close_trace(t) for k, t in wrap_variants.items()} if wrap_variants else None
    if wrap_variants:
        print(f"wrap variants: {sum(t.id in wrap_variants for t in traces)}/{len(traces)} traces", flush=True)
    cut_variants = None
    from .cutcheck import configure
    configure(args.cut_deadline, args.cut_pick, args.cut_idle_cue)
    os.environ["SM_CUT_DEADLINE"], os.environ["SM_CUT_PICK"] = args.cut_deadline, args.cut_pick  # dataloader workers
    os.environ["SM_CUT_IDLE_CUE"] = "1" if args.cut_idle_cue else "0"
    if args.cut_variants:
        traces, cut_variants, orphans = group_cut_variants(traces)
        print(f"cut variants: {sum(len(v) for v in cut_variants.values())} for {len(cut_variants)} rows; "
              f"{len(orphans)} rows without an uncut trace dropped", flush=True)
        for k in orphans:
            del cut_variants[k]
    if args.p2_examples:
        ds = P2Dataset(args.p2_examples, args.max_len, args.limit)
    else:
        ds = TraceDataset(traces, tok, Layout(args.layout, args.input_idle, args.max_sleep, args.event_msg),
                          Placement(args.placement, args.slack_mean, seed=args.seed),
                          Arrival(args.arrival, args.rho, args.pause_clause, args.pause_sentence),
                          tuple(args.rho_range) if args.rho_range else None, args.seed, args.max_len,
                          args.rho_set, args.process_set, args.wrap_prob, wrap_variants, cut_variants,
                          args.stale_strict)
    check_dataset(len(ds), ds.dropped, args.max_len, args.max_drop_frac)

    if ms:
        model = load_ms_model(args.model, dtype=torch.float32)
    else:
        model = load_single_model(args.model, dtype=torch.float32)
    if use_wait:
        init_wait_embedding(model, tok.wait)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = None
    if args.lora_r:  # Stage C LoRA bridge : peft injects the adapters into `model` in place, so the loss
        #               code keeps calling model.model / model.lm_head; only the adapter weights require grad
        assert not ms and not use_wait, "LoRA is wired for layout E (no new tokens) only"
        from peft import LoraConfig, get_peft_model
        peft_model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: {n_tr} trainable of {n_all} parameters", flush=True)
    lm = LossModel(model, ms, tok.wait if use_wait else None, args.wait_weight, autocast=bool(args.fsdp),
                   open_w=args.open_w, reply_markers=reply_markers,
                   ts_w=args.ts_w, ts_ids=marker_ids.judgements if marker_ids else ())
    fsdp_kw = {}
    if args.fsdp:
        layer = type(model.model.layers[0]).__name__
        fsdp_kw = dict(fsdp=args.fsdp, fsdp_config={"transformer_layer_cls_to_wrap": [layer], "use_orig_params": True},
                       accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": True}})

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.backbone_lr,
        lr_scheduler_type=args.lr_scheduler, warmup_ratio=args.warmup_ratio, weight_decay=args.weight_decay,
        adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=args.max_grad_norm, bf16=not args.cpu and not args.fsdp, use_cpu=args.cpu,
        gradient_checkpointing=False,  # enabled on the inner model above
        logging_steps=1, save_strategy="no", report_to=[], remove_unused_columns=False, seed=args.seed,
        dataloader_num_workers=args.workers, ddp_find_unused_parameters=False, disable_tqdm=True, **fsdp_kw,
    )
    pad = tk.pad_token_id
    collate = (lambda b: ms_collate(b, pad)) if ms else (lambda b: single_collate(b, pad))
    trainer = StreamTrainer(model=lm, args=targs, train_dataset=ds, data_collator=collate,
                            callbacks=[EpochCallback(ds), FileLogCallback(os.path.join(args.out, "train_log.jsonl"))], backbone_lr=args.backbone_lr, head_lr=args.head_lr,
                            lengths="per_epoch" if (args.rho_set or args.rho_range) else ds.lengths)
    if trainer.is_world_process_zero():
        os.makedirs(args.out, exist_ok=True)
        info = dict(args=vars(args), n_train=len(ds), dropped_over_max_len=ds.dropped, world=world, accum=accum,
                    mean_len=sum(ds.lengths) / len(ds.lengths), tokens_per_epoch=sum(ds.lengths),
                    transformers=transformers.__version__, torch=torch.__version__)
        json.dump(info, open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
        print(json.dumps(info))
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    if torch.cuda.is_available():
        print(f"rank {int(os.environ.get('RANK', '0'))} max_mem_gb "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f}", flush=True)
    full_sd = None
    if args.fsdp and not args.no_save:
        # B5 (review 26 Nov): under FSDP every rank holds only a shard, so rank 0 alone must not call state_dict();
        # all ranks take part in a FULL_STATE_DICT gather (offloaded to CPU, rank 0 only), and rank 0 writes it with
        # the HF key names (the LossModel wrapper's "inner." prefix stripped)
        if peft_model is not None:
            raise NotImplementedError("LoRA under FSDP: the merged save is not implemented")
        import torch.distributed as dist
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        wrapped = trainer.model_wrapped
        with FSDP.state_dict_type(wrapped, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            sd_all = wrapped.state_dict()
        if trainer.is_world_process_zero():
            full_sd = {k[len("inner."):]: v.to(torch.bfloat16) for k, v in sd_all.items() if k.startswith("inner.")}
            # parameter names only (no state_dict() call here: under FSDP that is a collective)
            want = {n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
                    for n, _ in model.named_parameters()}
            missing = want - set(full_sd)
            if missing:
                raise RuntimeError(f"FSDP full state dict lacks {len(missing)} keys, e.g. {sorted(missing)[:3]}")
        del sd_all
        if os.environ.get("RT_SAVE_PARITY") == "1":     # the save -> reload -> logit check (B5 smoke)
            save_parity_logits(wrapped, model, tk, args, trainer.is_world_process_zero())
            save_parity_tensors(wrapped, model, full_sd, args, trainer.is_world_process_zero())
        dist.barrier()
    if trainer.is_world_process_zero() and args.no_save:   # smoke runs (P4 4B memory check): no final on storage
        json.dump(dict(wall_seconds=wall, steps=trainer.state.global_step, final=None,
                       max_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None),
                  open(os.path.join(args.out, "done.json"), "w"))
        print(f"done (no save): {trainer.state.global_step} steps in {wall / 3600:.3f} h", flush=True)
        return
    if trainer.is_world_process_zero():
        final = os.path.join(args.out, "final")
        m = model
        if peft_model is not None and args.lora_save == "adapter":  # adapter only: no merged final on storage
            peft_model.save_pretrained(final)
            tk.save_pretrained(final)
            with open(os.path.join(args.out, "log_history.jsonl"), "w") as f:
                for row in trainer.state.log_history:
                    f.write(json.dumps(row) + "\n")
            json.dump(dict(wall_seconds=wall, steps=trainer.state.global_step, final="adapter"),
                      open(os.path.join(args.out, "done.json"), "w"))
            print(f"done: {trainer.state.global_step} steps in {wall / 3600:.2f} h -> {final} (adapter only)")
            return
        if peft_model is not None:  # keep the adapter, then merge it for vLLM
            peft_model.save_pretrained(os.path.join(args.out, "adapter"))
            m = peft_model.merge_and_unload()
        m.config.use_cache = True
        if ms:
            m.config.tokenizer_path = final
        sd = full_sd if full_sd is not None else {k: v.to(torch.bfloat16) for k, v in m.state_dict().items()}
        m.config.torch_dtype = torch.bfloat16
        m.save_pretrained(final, state_dict=sd, safe_serialization=True)
        tk.save_pretrained(final)
        with open(os.path.join(args.out, "log_history.jsonl"), "w") as f:
            for row in trainer.state.log_history:
                f.write(json.dumps(row) + "\n")
        json.dump(dict(wall_seconds=wall, steps=trainer.state.global_step), open(os.path.join(args.out, "done.json"), "w"))
        print(f"done: {trainer.state.global_step} steps in {wall / 3600:.2f} h -> {final}")


if __name__ == "__main__":
    main()
