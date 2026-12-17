"""Batched tick decoders.

MS (ms_sec5, ms_dense, ms_event): one user input stream + one assistant stream, the same clock as smodel.render:
  - prefill: system block, user head, assistant head (identical for all items, so no padding);
  - tick t (relative, content starts at t = H = head length): each item feeds the user token whose feed tick is t
    (ms_dense: <|wait|> while the user stream has not ended and nothing arrives) and the assistant token emitted
    at t (sampled at t-1); the assistant query row then gives the token emitted at t+1;
  - visibility is smodel.masks.visibility over (doc, stream, pos, tick); empty slots are dummy tokens that only
    see themselves.
  - ms_event: all input tokens fed at tick t share one step; an assistant that samples <|wait|> sleeps and feeds
    the <|wait|> at the tick after the next input feed (or after max_sleep ticks); ticks without any event are
    skipped, so cost scales with content, not with time.
For ms_sec5 at constant rho = 1 this is the released `generate_stream`, batched.

Every emitted assistant token is logged with its tick, so latency metrics can be computed offline.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from .arrival import Arrival, feed_ticks
from .masks import visibility
from .import_ms_sec5 import split_lines
from . import fastkv
from .render import Tok

SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class DecodeConfig:
    layout: str = "ms_sec5"  # ms_sec5 | ms_dense | ms_event
    max_new_tokens: int = 2048  # assistant content tokens (<|wait|> excluded); a stream also stops this many ticks
    #                             after its last input token
    batch_size: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    input_idle: str = "wait"  # ms_dense
    input_pos: str = "tick"  # ms_dense: "tick" (pos = tick) | "count" (per-stream counter, the ms_event input representation)
    max_sleep: int = 64  # ms_event
    wait_bias: float = 0.0  # added to the <|wait|> logit before selection
    max_ticks: int = 100000
    fast_kv: bool = True  # smodel.fastkv (in-place KV, no GQA expansion); False = HF DynamicCache + vendor attention
    progress: bool = False  # print one line per batch
    new_turn: str = ""  # ms_dense, an assistant that emits <|im_end|> while user input is still pending:
    #                     "" stops (default); "message": its stream idles until the user stream's last <|im_end|> is fed,
    #                     then a fresh assistant head is fed and it answers again (a new assistant message);
    #                     "continue": the <|im_end|> is fed back as <|wait|> until the input has ended (the same message
    #                     goes on, as after post-close events in R4c training)


def _select(logits: torch.Tensor, cfg: DecodeConfig, gen: torch.Generator | None) -> torch.Tensor:
    if cfg.temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / cfg.temperature
    if cfg.top_p < 1.0:
        sl, si = torch.sort(logits, descending=True, dim=-1)
        cp = torch.softmax(sl, -1).cumsum(-1)
        m = cp > cfg.top_p
        m[..., 0] = False
        sl = sl.masked_fill(m, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
    return torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]


@torch.no_grad()
def decode_ms(model, tok: Tok, items: list[dict], cfg: DecodeConfig, seed: int = 0) -> list[dict]:
    """items: dicts with "user_text" and optional "arrival" (Arrival), "system", "user_text2" + "t2_delta" (a second
    user message after the first closed; its first content token arrives t2_delta ticks after the first message's
    last content token, at the same constant rate). Returns per item the assistant
    tokens with emission ticks (relative clock; content starts at H), the user feed ticks, and the decoded text."""
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["user_text"]))
    results: list[dict | None] = [None] * len(items)
    for b0 in range(0, len(order), cfg.batch_size):
        idx = order[b0: b0 + cfg.batch_size]
        t0 = time.time()
        res = oom_backoff(lambda ix: _decode_batch(model, tok, [items[i] for i in ix], cfg, seed + b0), idx)
        if cfg.progress:
            print(f"[decode_ms] items {b0 + len(idx)}/{len(order)} steps {res[0]['batch_steps']} "
                  f"{time.time() - t0:.0f}s", flush=True)
        for i, r in zip(idx, res):
            results[i] = r
    return results


def oom_backoff(fn, idx: list[int]) -> list:
    """fn(idx) -> per-item results; on CUDA OOM, retry the two halves (greedy results do not depend on the split)."""
    try:
        return fn(idx)
    except torch.OutOfMemoryError:
        if len(idx) == 1:
            raise
    torch.cuda.empty_cache()
    h = len(idx) // 2
    print(f"[oom_backoff] batch {len(idx)} -> {h} + {len(idx) - h}", flush=True)
    return oom_backoff(fn, idx[:h]) + oom_backoff(fn, idx[h:])


def _decode_batch(model, tok: Tok, items: list[dict], cfg: DecodeConfig, seed: int) -> list[dict]:
    dev = next(model.parameters()).device
    B = len(items)
    gen = torch.Generator(device=dev).manual_seed(seed) if cfg.temperature > 0 else None
    sys_text = items[0].get("system", SYSTEM_PROMPT)
    assert all(it.get("system", SYSTEM_PROMPT) == sys_text for it in items)
    sys_ids = tok.system_block(sys_text)
    y0 = len(sys_ids)
    uh, ah = tok.head("user"), tok.head("assistant")
    assert len(uh) == len(ah)
    H = len(uh)
    lay = cfg.layout
    event = lay == "ms_event"
    WAIT = tok.wait

    # user feeds (relative ticks), <|im_end|> included
    feeds = []
    for it in items:
        ids, seg_of, pieces = tok.segmented(split_lines(it["user_text"]))  # line segments, as the importer
        arr = (it.get("arrival") or Arrival()).sample(pieces, seg_of)
        tk = feed_ticks(arr, start=H, capacity_one=not event)
        tk = tk + [tk[-1] + (0 if event else 1)]
        if lay == "ms_sec5":
            assert tk == list(range(H, H + len(tk))), "ms_sec5 decoding needs contiguous input (constant rho = 1)"
        ids = ids + [tok.im_end]
        if it.get("user_text2"):  # second user message (post-close event): its first content token is fed
            assert lay == "ms_dense"  # t2_delta ticks after message 1's last content token, its head just before
            ids2, seg2, pieces2 = tok.segmented(split_lines(it["user_text2"]))
            c0 = max(int(math.ceil(tk[-2] + it["t2_delta"])), tk[-1] + 1 + H)
            arr2 = Arrival("constant", (it.get("arrival") or Arrival()).rho).sample(pieces2, seg2)
            tk2 = feed_ticks(arr2, start=c0, capacity_one=True)
            ids = ids + uh + ids2 + [tok.im_end]
            tk = tk + list(range(c0 - H, c0)) + tk2 + [tk2[-1] + 1]
        feeds.append((ids, tk))

    # ---- prefill: system block, user head, assistant head ----
    pre_ids = sys_ids + uh + ah
    pre_stream = [0] * y0 + [1] * H + [2] * H
    pre_tick = list(range(y0)) + [y0 + j for j in range(H)] * 2
    L = len(pre_ids)

    def T(x):
        return torch.tensor(x, dtype=torch.long, device=dev)[None].expand(B, -1).contiguous()

    meta = dict(doc=torch.zeros(B, L, dtype=torch.long, device=dev), stream=T(pre_stream), pos=T(pre_tick),
                tick=T(pre_tick))
    vis = visibility(meta, meta)
    cache = fastkv.enable(model) if cfg.fast_kv else DynamicCache()
    out = model.model(input_ids=T(pre_ids), position_ids=torch.stack([meta["stream"], meta["pos"]], -1),
                      attention_mask={"full_attention": vis[:, None]}, past_key_values=cache, use_cache=True,
                      return_dict=True)
    cache = out.past_key_values
    def head(h):
        lg = model.lm_head(h)
        if cfg.wait_bias and WAIT is not None:
            lg[:, WAIT] += cfg.wait_bias
        return lg

    first = _select(head(out.last_hidden_state[:, -1]), cfg, gen).tolist()

    uptr = [0] * B
    ucnt = [H] * B  # fed user tokens incl. head (position counter)
    acnt = [H] * B
    pending = list(first)
    awake = [True] * B
    sleep_since = [H - 1] * B
    done = [False] * B
    park = [0] * B  # new_turn: 1 = its <|im_end|> is fed this tick, 2 = idle until the input ends
    forced = [[] for _ in range(B)]  # new_turn: assistant head tokens still to feed
    turn2 = [None] * B  # new_turn: index into log where the second assistant message starts
    n_gen = [int(x != WAIT) for x in first]
    log = [[] for _ in range(B)]
    for b in range(B):
        if event and pending[b] == WAIT:
            awake[b] = False
        else:
            log[b].append((pending[b], H))
        if pending[b] == tok.im_end:
            done[b] = True

    def woken(b, t):
        if t - sleep_since[b] >= cfg.max_sleep:
            return True
        ids, tk = feeds[b]
        # an input token fed at a tick in [sleep_since, t-1] wakes the stream at t
        import bisect
        i = bisect.bisect_left(tk, sleep_since[b])
        return i < len(tk) and tk[i] <= t - 1

    def next_event(t):
        nt = None
        for b in range(B):
            if done[b]:
                continue
            ids, tk = feeds[b]
            cands = []
            if uptr[b] < len(tk):
                cands.append(tk[uptr[b]])
            if not event or awake[b]:
                cands.append(t + 1)
            else:
                import bisect
                i = bisect.bisect_left(tk, sleep_since[b])
                w = sleep_since[b] + cfg.max_sleep
                if i < len(tk):
                    w = min(w, tk[i] + 1)
                cands.append(max(w, t + 1))
            c = min(x for x in cands if x > t) if any(x > t for x in cands) else t + 1
            nt = c if nt is None else min(nt, c)
        return nt

    t0 = time.perf_counter()
    n_steps = 0
    t = H
    while not all(done) and t < cfg.max_ticks:
        rows = []  # per item: list of (id, stream, pos) ; the output row (if any) is last
        has_out = [False] * B
        for b in range(B):
            r = []
            if done[b]:
                rows.append(r)
                continue
            ids, tk = feeds[b]
            if park[b] == 2 and uptr[b] >= len(tk):  # the input has ended: open the new assistant message
                park[b], forced[b] = 0, list(ah)
            got = False
            while uptr[b] < len(tk) and tk[uptr[b]] == t:
                p = y0 + (t if not event and cfg.input_pos == "tick" else ucnt[b])
                r.append((ids[uptr[b]], 1, p))
                uptr[b] += 1
                ucnt[b] += 1
                got = True
            if lay == "ms_dense" and cfg.input_idle == "wait" and not got and uptr[b] < len(tk) \
                    and not (uptr[b] > 0 and ids[uptr[b] - 1] == tok.im_end):  # no idle input between messages
                r.append((WAIT, 1, y0 + t))
                ucnt[b] += 1
            feed_out = None
            if park[b] == 2:
                pass
            elif forced[b]:
                feed_out = forced[b].pop(0)
            elif not event or awake[b]:
                feed_out = pending[b]
            elif woken(b, t):
                feed_out = WAIT
                log[b].append((WAIT, t))
            if feed_out is not None:
                p = y0 + (t if not event else acnt[b])
                r.append((feed_out, 2, p))
                acnt[b] += 1
                has_out[b] = True
            rows.append(r)
        Q = max(len(r) for r in rows)
        if Q == 0:
            t = next_event(t) if event else t + 1
            continue
        ids_t = torch.zeros(B, Q, dtype=torch.long)
        st_t = torch.zeros(B, Q, dtype=torch.long)
        pos_t = torch.zeros(B, Q, dtype=torch.long)
        doc_t = torch.full((B, Q), -1, dtype=torch.long)
        for b, r in enumerate(rows):
            for q, (i, s_, p) in enumerate(r):
                ids_t[b, q], st_t[b, q], pos_t[b, q], doc_t[b, q] = i, s_, p, 0
        new = dict(doc=doc_t.to(dev), stream=st_t.to(dev), pos=pos_t.to(dev),
                   tick=torch.full((B, Q), y0 + t, dtype=torch.long, device=dev))
        K0 = meta["doc"].shape[1]
        for k in meta:
            meta[k] = torch.cat([meta[k], new[k]], 1)
        vis = visibility(new, meta)
        ar = torch.arange(Q, device=dev)
        vis[:, ar, K0 + ar] = True  # every query sees itself (dummy slots only see themselves)
        out = model.model(input_ids=ids_t.to(dev), position_ids=torch.stack([new["stream"], new["pos"]], -1),
                          attention_mask={"full_attention": vis[:, None]}, past_key_values=cache, use_cache=True,
                          return_dict=True)
        cache = out.past_key_values
        n_steps += 1
        out_q = torch.tensor([max(len(r) - 1, 0) for r in rows], device=dev)
        hsel = out.last_hidden_state[torch.arange(B, device=dev), out_q]
        nxt = _select(head(hsel), cfg, gen).tolist()
        for b in range(B):
            if not has_out[b]:
                continue
            if park[b] == 1:  # its <|im_end|> was fed this tick: idle until the input ends
                park[b] = 2
                continue
            if forced[b]:  # head tokens still to feed: the prediction is not used
                continue
            if turn2[b] == -1:  # the last head token was fed: this is the new message's first token
                turn2[b] = len(log[b])
            x = nxt[b]
            if cfg.new_turn == "continue" and x == tok.im_end and uptr[b] < len(feeds[b][1]):
                x = WAIT
                if turn2[b] is None:
                    turn2[b] = -2 - len(log[b])  # the first suppressed <|im_end|>: log index -turn2 - 2
            n_gen[b] += x != WAIT
            if event and x == WAIT:
                awake[b], sleep_since[b] = False, t
            else:
                awake[b] = True
                log[b].append((x, t + 1))
            pending[b] = x
            if cfg.new_turn == "message" and x == tok.im_end and turn2[b] is None and uptr[b] < len(feeds[b][1]):
                park[b], turn2[b] = 1, -1
                continue
            if (x == tok.im_end or n_gen[b] >= cfg.max_new_tokens
                    or t + 1 - feeds[b][1][-1] >= cfg.max_new_tokens):
                done[b] = True
        t = next_event(t) if event else t + 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    res = []
    for b in range(B):
        toks = log[b]
        content = [i for i, _ in toks if i not in (tok.im_end, WAIT)]
        text = tok.tk.decode(content, skip_special_tokens=True).strip()
        if turn2[b] is not None and turn2[b] >= 0:  # two assistant messages, separated by a blank line
            c1 = [i for i, _ in toks[:turn2[b]] if i not in (tok.im_end, WAIT)]
            c2 = [i for i, _ in toks[turn2[b]:] if i not in (tok.im_end, WAIT)]
            text = (tok.tk.decode(c1, skip_special_tokens=True).strip() + "\n\n"
                    + tok.tk.decode(c2, skip_special_tokens=True).strip())
        j = None if turn2[b] is None else turn2[b] if turn2[b] >= 0 else -turn2[b] - 2 if turn2[b] <= -2 else None
        res.append(dict(
            tokens=toks, text=text, new_turn_at=toks[j][1] if j is not None and j < len(toks) else None,
            user_feed_ticks=feeds[b][1], H=H, y0=y0, n_generated=n_gen[b],
            truncated=not toks or toks[-1][0] != tok.im_end,
            batch_steps=n_steps, batch_seconds=dt, batch_size=B,
        ))
    return res


@torch.no_grad()
def generate_single(model, tokenizer, prompts: list[str], max_new_tokens: int = 2048, batch_size: int = 64,
                    system: str = SYSTEM_PROMPT, enable_thinking: bool = False) -> list[dict]:
    """Read-then-answer baseline: HF generate, greedy, left padding, Qwen3 chat template (as infer_qwen3.py)."""
    dev = next(model.parameters()).device
    tokenizer.padding_side = "left"
    texts = [tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
             for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out: list[dict | None] = [None] * len(texts)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    def run(idx):
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        t0 = time.perf_counter()
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tokenizer.pad_token_id, eos_token_id=[im_end, tokenizer.eos_token_id])
        dt = time.perf_counter() - t0
        P = enc["input_ids"].shape[1]
        res = []
        for j, i in enumerate(idx):
            ids = g[j, P:].tolist()
            n = len(ids)
            for k, x in enumerate(ids):
                if x in (im_end, tokenizer.eos_token_id, tokenizer.pad_token_id):
                    n = k
                    break
            res.append(dict(text=tokenizer.decode(ids[:n], skip_special_tokens=True).strip(), n_tokens=n, ids=ids[:n],
                            prompt_tokens=int(enc["attention_mask"][j].sum()), truncated=n >= max_new_tokens,
                            batch_seconds=dt, batch_size=len(idx)))
        return res

    for b0 in range(0, len(order), batch_size):
        idx = order[b0: b0 + batch_size]
        for i, r in zip(idx, oom_backoff(run, idx)):
            out[i] = r
    return out
