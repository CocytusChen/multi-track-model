"""Exp 02 sequence format (plan 2.1; P0 design sections 1 and 4, approved 19 Nov).

Markers are single tokens at the unused embedding rows of Qwen3 (ids 151669-151710; the tied embedding has 151,936
rows, the tokenizer 151,669 entries). Time values are floored to log-spaced tick buckets.
Model-written: [t] [r] [sleep] [sleep k] [/]        (each takes one decode step and is in the SFT loss)
Judgements:    [still speaking] [finished]        (model-written, in the SFT loss, zero format-clock steps)
Environment:   <in Δ> <wake k> <now s> + user tokens (prefill: no decode step, no loss)
Timeline is the single record shared by the training renderer, the drivers and the P0 tests: every token with its
role (model / env), the clock (decode step) at which it was written or inserted, and the arrival events.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

BUCKETS = (0, 1, 2, 3, 5, 8, 12, 16, 25, 40)   # ticks; 40 means >= 40
TIMERS = BUCKETS[1:]                            # [sleep k] / <wake k>
STEPS_PER_TICK = 10                             # 1 tick = 0.2 s = 10 decode steps at r = 50 tok/s
K_MAX = 40                                      # an unbounded [sleep] is woken after K_MAX ticks
BASE_VOCAB = 151669                             # len(Qwen3 tokenizer); the first unused embedding row
EMBED_ROWS = 151936

MODEL_MARKERS = ["<|rt_t|>", "<|rt_r|>", "<|rt_sleep|>"] + [f"<|rt_sleep_{k}|>" for k in TIMERS] + ["<|rt_end|>"]
ENV_MARKERS = ([f"<|rt_in_{d}|>" for d in BUCKETS] + [f"<|rt_wake_{k}|>" for k in TIMERS]
               + [f"<|rt_now_{s}|>" for s in BUCKETS])
MARKERS = MODEL_MARKERS + ENV_MARKERS           # 13 + 29 = 42
TS_MARKERS = ["<|rt_ts_cont|>", "<|rt_ts_end|>"]
TS_IDS = (151711, 151712)
TS_TYPES = ("wake_other", "wake_sentence_final", "thought_end_other", "thought_end_sentence_final",
            "forced_before_r_other", "forced_before_r_sentence_final")
SPELLING = {"<|rt_t|>": "[t]", "<|rt_r|>": "[r]", "<|rt_sleep|>": "[sleep]", "<|rt_end|>": "[/]",
            **dict(zip(TS_MARKERS, ("[still speaking]", "[finished]"))),
            **{f"<|rt_sleep_{k}|>": f"[sleep {k}]" for k in TIMERS},
            **{f"<|rt_in_{d}|>": f"<in {d}>" for d in BUCKETS},
            **{f"<|rt_wake_{k}|>": f"<wake {k}>" for k in TIMERS},
            **{f"<|rt_now_{s}|>": f"<now {s}>" for s in BUCKETS}}
MODEL, ENV = "model", "env"


def bucket(ticks: float) -> int:
    """The largest bucket <= ticks (negative -> 0; 40 means >= 40)."""
    return BUCKETS[max(0, bisect.bisect_right(BUCKETS, max(0.0, ticks)) - 1)]


def timer_bucket(ticks: float) -> int:
    """The timer bucket for a wake (>= 1)."""
    return max(1, bucket(ticks))


def extend_tokenizer(tok):
    """Register the 42 markers as special tokens at ids 151669-151710 (no new embedding rows). Idempotent."""
    if all(m in tok.get_vocab() for m in MARKERS):
        return tok
    if len(tok) != BASE_VOCAB:
        raise ValueError(f"unexpected tokenizer size {len(tok)} (expected {BASE_VOCAB})")
    tok.add_special_tokens({"additional_special_tokens": MARKERS}, replace_additional_special_tokens=False)
    ids = tok.convert_tokens_to_ids(MARKERS)
    if ids != list(range(BASE_VOCAB, BASE_VOCAB + len(MARKERS))):
        raise ValueError(f"marker ids not at the unused rows: {ids[:3]}...")
    return tok


def extend_tokenizer_ts(tok):
    """Register the two judgement markers after the original 42 event markers."""
    extend_tokenizer(tok)
    if tok.convert_tokens_to_ids(MARKERS) != list(range(BASE_VOCAB, TS_IDS[0])):
        raise ValueError("unexpected event marker ids")
    registered = [m in tok.get_added_vocab() for m in TS_MARKERS]
    if not any(registered) and len(tok) == TS_IDS[0]:
        try:
            tok.add_special_tokens({"additional_special_tokens": TS_MARKERS}, replace_additional_special_tokens=False)
        except TypeError:   # 5 Dec: the vLLM venv's transformers lacks the keyword; adding tokens is the same either way
            tok.add_tokens(TS_MARKERS, special_tokens=True)
    if tuple(tok.convert_tokens_to_ids(TS_MARKERS)) != TS_IDS:
        raise ValueError("unexpected turn-state marker ids")
    return tok


def has_turnstate_tokenizer(model):
    """Detect the saved registration even when the caller uses a shared base tokenizer."""
    import json
    from pathlib import Path

    config = Path(model) / "tokenizer_config.json"
    if not config.is_file():
        return False
    added = json.loads(config.read_text()).get("added_tokens_decoder", {})
    return set(TS_MARKERS) <= {entry["content"] for entry in added.values()}


@dataclass(frozen=True)
class Ids:
    """Marker token ids (after extend_tokenizer)."""
    t: int
    r: int
    sleep: int
    end: int
    sleep_k: dict
    in_d: dict
    wake_k: dict
    now_s: dict
    ts_cont: int | None = None
    ts_end: int | None = None

    @classmethod
    def of(cls, tok) -> "Ids":
        c = tok.convert_tokens_to_ids
        added = tok.get_added_vocab()
        return cls(t=c("<|rt_t|>"), r=c("<|rt_r|>"), sleep=c("<|rt_sleep|>"), end=c("<|rt_end|>"),
                   sleep_k={k: c(f"<|rt_sleep_{k}|>") for k in TIMERS}, in_d={d: c(f"<|rt_in_{d}|>") for d in BUCKETS},
                   wake_k={k: c(f"<|rt_wake_{k}|>") for k in TIMERS}, now_s={s: c(f"<|rt_now_{s}|>") for s in BUCKETS},
                   ts_cont=added.get(TS_MARKERS[0]), ts_end=added.get(TS_MARKERS[1]))

    @property
    def judgements(self) -> tuple[int, ...]:
        return () if self.ts_cont is None or self.ts_end is None else (self.ts_cont, self.ts_end)

    @property
    def stop(self) -> list[int]:
        """Model tokens that end a generation request: segment end and every sleep."""
        return [self.end, self.sleep, *self.sleep_k.values()]

    @property
    def modes(self) -> list[int]:
        return [self.t, self.r, self.sleep, *self.sleep_k.values()]

    def sleep_ticks(self, tid: int):
        """Timer of a sleep token in ticks (K_MAX for the unbounded [sleep]); None if not a sleep."""
        if tid == self.sleep:
            return K_MAX
        for k, v in self.sleep_k.items():
            if v == tid:
                return k
        return None


def init_marker_embeddings(model, tok, markers=MARKERS):
    """D2: each marker row = mean embedding of its plain-text spelling, rescaled to the median text-token norm.
    Embeddings are tied, so this also sets the initial output rows."""
    import torch
    E = model.get_input_embeddings().weight
    with torch.no_grad():
        target = E[:BASE_VOCAB - 26].float().norm(dim=1).median()
        for m in markers:
            tid = tok.convert_tokens_to_ids(m)
            sp = tok.encode(SPELLING[m], add_special_tokens=False)
            v = E[sp].float().mean(0)
            E[tid] = (v * (target / v.norm())).to(E.dtype)
    return model


@dataclass
class Timeline:
    """Tokens with role and clock. Ordinary model tokens take a step. Judgements and environment tokens take none.
    `events` records every input arrival (step, kind, payload) for the causality and timing tests."""
    ids: list = field(default_factory=list)
    roles: list = field(default_factory=list)
    clock_at: list = field(default_factory=list)   # the clock when the token was written (model) or inserted (env)
    events: list = field(default_factory=list)     # (arrival_step, delivered_step, n_tokens)
    clock: int = 0
    prompt_len: int = 0                             # leading prompt tokens (system / instruction), role env

    def add_prompt(self, ids):
        self.ids += list(ids)
        self.roles += [ENV] * len(ids)
        self.clock_at += [0] * len(ids)
        self.prompt_len += len(ids)

    def add_env(self, ids):
        self.ids += list(ids)
        self.roles += [ENV] * len(ids)
        self.clock_at += [self.clock] * len(ids)

    def add_model(self, ids, *, steps_per_token=1):
        for t in ids:
            self.ids.append(t)
            self.roles.append(MODEL)
            self.clock_at.append(self.clock)
            self.clock += steps_per_token

    def advance(self, steps: int):
        if steps < 0:
            raise ValueError("time does not run backwards")
        self.clock += steps

    def loss_mask(self) -> list[bool]:
        """SFT loss only on model-written tokens (plan 2.3)."""
        return [r == MODEL for r in self.roles]

    def check_timing(self, judgements=TS_IDS) -> None:
        """Test 4: successive model tokens respect the previous token's duration."""
        next_step, steps = 0, 0
        for i, (t, r, c) in enumerate(zip(self.ids, self.roles, self.clock_at, strict=True)):
            if r == MODEL:
                if c < next_step:
                    raise AssertionError(f"model token {i} at step {c}, before step {next_step}")
                duration = int(t not in judgements)
                next_step = c + duration
                steps += duration
        if steps > self.clock:
            raise AssertionError(f"{steps} model steps in {self.clock} clock steps")

    def check_causality(self) -> None:
        """Test 3 (static): every input was delivered at or after its arrival, and before any model token written
        after the delivery step."""
        for arrival, delivered, _ in self.events:
            if delivered < arrival:
                raise AssertionError(f"input delivered at step {delivered} before its arrival at {arrival}")
