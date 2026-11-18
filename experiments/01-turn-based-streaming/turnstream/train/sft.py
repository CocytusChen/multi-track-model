"""SFT entry point (docs/method.md).

- Data: abstract traces rendered on the fly (turnstream.render.core); the arrival process is re-sampled every epoch.
- Model: the stock Qwen3ForCausalLM for `event` (layout E, turnstream.render.event; the main line) and `single`.
  The multi-stream layouts of turnstream.render.core need the Multi-Stream LLMs model class, which is not part of this
  release, so they are not trainable here.
- Defaults follow the efficiency setting of Multi-Stream LLMs (Su et al., 2026, Table 5): global batch 64,
  warmup 0.1, backbone lr 1e-5, lr 1e-4 for the "head" group (lm_head), wd 1e-4, betas (0.9, 0.95), clip 0.5,
  3 epochs, bf16 autocast, gradient checkpointing.
- fp32 master weights with bf16 autocast under DDP; length-grouped batches; only the final model is saved, in bf16,
  without optimizer state; the default schedule is cosine decay to 0 (both lr groups).

Launch: CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 -m turnstream.train.sft --traces ... --layout event ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import transformers
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler, get_parameter_names

from turnstream.arrival import Arrival
from turnstream.train.collate import single_collate
from turnstream.train.model import load_single_model, token_loss
from turnstream.paths import revision
from turnstream.render.core import Layout, Placement, Tok, render
from turnstream.trace import read_traces


class TraceDataset(Dataset):
    def __init__(self, traces, tok: Tok, layout: Layout, placement: Placement, arrival: Arrival,
                 rho_range: tuple[float, float] | None, seed: int, max_len: int,
                 rho_set: list[float] | None = None, process_set: list[str] | None = None):
        self.tok, self.layout, self.placement, self.arrival = tok, layout, placement, arrival
        self.rho_range, self.seed, self.epoch = rho_range, seed, 0
        self.rho_set, self.process_set = rho_set, process_set
        self.max_len, self.n_refit = max_len, 0
        self.traces = []
        self.lengths = []
        self.dropped = 0
        for t in traces:
            r = self._render(t, 0, 64.0 if (rho_set or rho_range) else 1.0)  # re-sampled rho: drop only if it
            #                                                                   cannot fit even at fast input
            if len(r.input_ids) > max_len:
                self.dropped += 1
                continue
            self.traces.append(t)
            self.lengths.append(len(r.input_ids))

    def _render(self, t, idx, rho_scale: float = 1.0, fallback: bool = False):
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
        if fallback:  # constant arrival at the sped-up rate (fits by the constructor's length filter)
            arr.kind, arr.pause_clause, arr.pause_sentence = "constant", 0.0, 0.0
        pl = Placement(**self.placement.__dict__)
        pl.seed = rng.randrange(1 << 30)
        return render(t, self.tok, self.layout, pl, arr)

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


class EpochLengthSampler(torch.utils.data.Sampler):
    """Length-grouped sampling with the lengths of the current epoch's draws (rho/process re-sampled per epoch, so
    the lengths change; rendering all traces costs ~3 ms each, done in the main process at the start of the epoch)."""

    def __init__(self, ds, group: int):
        self.ds, self.group = ds, group

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        lengths = [len(self.ds._render(t, i).input_ids) for i, t in enumerate(self.ds.traces)]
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


class LossModel(torch.nn.Module):
    """Computes the loss inside forward(), so that DDP wraps the whole computation."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.config = inner.config

    def forward(self, **batch):
        return token_loss(self.inner, batch)


class FileLogCallback(TrainerCallback):
    """Appends every log row (plus wall time) to OUT/train_log.jsonl, flushed immediately."""

    def __init__(self, path):
        self.path, self.t0 = path, time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if state.is_world_process_zero and logs:
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(step=state.global_step, wall=round(time.time() - self.t0, 1), **logs)) + "\n")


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
                self._extra.setdefault(k, []).append(v)
        return (loss, None) if return_outputs else loss

    def log(self, logs, *a, **kw):
        for k, v in self._extra.items():
            logs[k] = sum(v) / len(v)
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
        model = self.model.inner
        decay_names = [n for n in get_parameter_names(model, [torch.nn.LayerNorm]) if not n.endswith("bias")]
        groups = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            head = "lm_head" in name
            decay = name in decay_names and "embedding" not in name.lower()
            key = (head, decay)
            groups.setdefault(key, []).append(p)
        wd = self.args.weight_decay
        param_groups = [{"params": ps, "weight_decay": wd if decay else 0.0,
                         "lr": self.head_lr if head else self.backbone_lr} for (head, decay), ps in groups.items()]
        self.optimizer = torch.optim.AdamW(param_groups, lr=self.backbone_lr, betas=(self.args.adam_beta1,
                                           self.args.adam_beta2), eps=self.args.adam_epsilon, fused=True)
        return self.optimizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_revision", default=None,
                    help="hub revision of --model (default: the pinned base revision when --model is the base model id)")
    ap.add_argument("--layout", default="event", choices=["event", "single"],
                    help="event = layout E (main line); the multi-stream layouts are not trainable in this release")
    ap.add_argument("--placement", default="ms_naive")
    ap.add_argument("--slack_mean", type=float, default=0.0)
    ap.add_argument("--arrival", default="constant")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--rho_range", type=float, nargs=2, default=None)
    ap.add_argument("--rho_set", type=float, nargs="+", default=None, help="rho drawn uniformly per sample and epoch")
    ap.add_argument("--process_set", nargs="+", default=None, help="arrival kind drawn per sample and epoch")
    ap.add_argument("--pause_clause", type=float, default=0.0)
    ap.add_argument("--pause_sentence", type=float, default=0.0)
    ap.add_argument("--input_idle", default="wait")
    ap.add_argument("--max_sleep", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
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
                         "and tokenizer only (no merged weights, to save storage) for vLLM-LoRA evals")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = args.global_batch // (args.micro_batch * world)
    assert accum * args.micro_batch * world == args.global_batch, "global batch not divisible"
    rev = args.model_revision or revision(args.model)
    tk = AutoTokenizer.from_pretrained(args.model, revision=rev)
    tok = Tok(tk, add_wait=False)
    traces = list(read_traces(args.traces))
    if args.limit:
        traces = traces[: args.limit]
    ds = TraceDataset(traces, tok, Layout(args.layout, args.input_idle, args.max_sleep),
                      Placement(args.placement, args.slack_mean, seed=args.seed),
                      Arrival(args.arrival, args.rho, args.pause_clause, args.pause_sentence),
                      tuple(args.rho_range) if args.rho_range else None, args.seed, args.max_len,
                      args.rho_set, args.process_set)

    model = load_single_model(args.model, dtype=torch.float32, revision=rev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = None
    if args.lora_r:  # Stage C LoRA variant: peft injects the adapters into `model` in place, so the loss code keeps
        #               calling model.model / model.lm_head; only the adapter weights require grad
        from peft import LoraConfig, get_peft_model
        peft_model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: {n_tr} trainable of {n_all} parameters", flush=True)
    lm = LossModel(model)

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.backbone_lr,
        lr_scheduler_type=args.lr_scheduler, warmup_ratio=args.warmup_ratio, weight_decay=args.weight_decay,
        adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=args.max_grad_norm, bf16=not args.cpu, use_cpu=args.cpu,
        gradient_checkpointing=False,  # enabled on the inner model above
        logging_steps=1, save_strategy="no", report_to=[], remove_unused_columns=False, seed=args.seed,
        dataloader_num_workers=args.workers, ddp_find_unused_parameters=False, disable_tqdm=True,
    )
    pad = tk.pad_token_id
    collate = lambda b: single_collate(b, pad)  # noqa: E731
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
    if trainer.is_world_process_zero():
        final = os.path.join(args.out, "final")
        m = model
        if peft_model is not None and args.lora_save == "adapter":  # adapter only: no merged final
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
        sd = {k: v.to(torch.bfloat16) for k, v in m.state_dict().items()}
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
