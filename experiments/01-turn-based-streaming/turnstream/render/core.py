"""Render an abstract trace into a training sample for one layout (docs/method.md).

All multi-stream layouts produce tokens with (stream, pos, tick) and share one visibility rule, applied by the
collator and the decoder (turnstream.train.collate):

    key k visible to query q  <=>  tick_k < tick_q  or  (stream_k == stream_q and pos_k <= pos_q)

  ms_sec5  : pos = tick = per-stream counter y from the common origin y0 (exact MS sec5; no idle possible)
  ms_dense : pos = tick = global tick; streams emit <|wait|> on idle ticks (sec7-style "-" idle)
  ms_event : pos = per-stream counter, tick = real tick; outputs emit <|wait|> and sleep until the next input
             event (or max_sleep ticks), idle ticks cost nothing
  single   : one stream, standard chat template (Vanilla collapse)

Clock: absolute tick = y0 + t, where y0 = length of the static system block. Every non-static stream starts
with its chat head (<|im_start|>role\n) at t = 0, 1, 2, as in sec5. An output token placed at tick T was
predicted at T-1 and has seen other streams' tokens fed at ticks <= T-2, so the reaction lag is LAM = 2.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from turnstream.arrival import Arrival, feed_ticks
from turnstream.trace import Trace

WAIT_TOKEN = "<|wait|>"
LAM = 2
NEG = -(10**9)
SEG_RULE = "content"  # token -> segment mapping (Tok.segmented_spans); "start" = the earlier rule


@dataclass
class Layout:
    name: str = "ms_sec5"  # ms_sec5 | ms_dense | ms_event | single | event (layout E, turnstream.render.event)
    input_idle: str = "wait"  # ms_dense: "wait" (fill input idle ticks with <|wait|>) | "skip"
    max_sleep: int = 64  # ms_event: wake-up timeout in ticks
    event_msg: str = "inline"  # anchored input events: "inline" (same user message, <|im_end|> after the event) |
    #                            "second" (the first message closes after the regular input; the event arrives as a
    #                            new <|im_start|>user ... <|im_end|> message on the same stream; no <|wait|> between
    #                            messages, so the closed input carries no hint of a later message)
    strict: bool = True  # raise on token-level causality violations (check_causal); False: report in meta only


@dataclass
class Placement:
    kind: str = "ms_naive"  # ms_naive | asap | asap_slack | waitk
    slack_mean: float = 0.0  # asap_slack: mean extra delay per segment (ticks, geometric)
    k: int = 3  # waitk
    seed: int = 0


@dataclass
class Rendered:
    input_ids: list[int] = field(default_factory=list)
    stream: list[int] = field(default_factory=list)
    pos: list[int] = field(default_factory=list)
    tick: list[int] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)  # target predicted AT this token (already shifted), -100 = none
    meta: dict = field(default_factory=dict)

    def append(self, i, s, p, t, lab=-100):
        self.input_ids.append(i)
        self.stream.append(s)
        self.pos.append(p)
        self.tick.append(t)
        self.labels.append(lab)


class Tok:
    """Tokenizer wrapper with the special ids the layouts need."""

    def __init__(self, tokenizer, add_wait: bool = True):
        if add_wait and WAIT_TOKEN not in tokenizer.get_vocab():
            tokenizer.add_special_tokens({"additional_special_tokens": [WAIT_TOKEN]}, replace_additional_special_tokens=False)
        self.tk = tokenizer
        self.im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.nl = tokenizer.encode("\n", add_special_tokens=False)[0]
        self.wait = tokenizer.convert_tokens_to_ids(WAIT_TOKEN) if add_wait else None

    def enc(self, s: str) -> list[int]:
        return self.tk.encode(s, add_special_tokens=False)

    def head(self, role: str) -> list[int]:
        return [self.im_start] + self.enc(role) + [self.nl]

    def system_block(self, text: str) -> list[int]:
        return self.head("system") + self.enc(text) + [self.im_end]

    def segmented(self, segments: list[str]) -> tuple[list[int], list[int], list[str]]:
        """Tokenize the concatenated text once (as the released inference does); map tokens to segments by offset."""
        ids, seg_of, pieces, _ = self.segmented_spans(segments)
        return ids, seg_of, pieces

    def segmented_spans(self, segments: list[str]):
        """As segmented, plus per token the sorted segments whose non-whitespace characters it contains (`touch`).

        SEG_RULE "content": a token belongs to the segment of its last non-whitespace character (whitespace-only
        tokens: of their first character). BPE merges a segment's trailing space into the next segment's first
        token (" Oops"); under the legacy rule "start" that token belonged to the earlier segment, so the earlier
        segment counted as arrived only with the next segment's first word, and an anchored event's first word was
        fed as part of the question."""
        import bisect
        text = "".join(segments)
        enc = self.tk(text, add_special_tokens=False, return_offsets_mapping=True)
        bounds, c = [], 0
        for s in segments:
            c += len(s)
            bounds.append(c)
        last = len(segments) - 1

        def seg_at(pos):
            return min(bisect.bisect_right(bounds, pos), last)

        seg_of, touch = [], []
        for (a, b) in enc["offset_mapping"]:
            piece = text[a:b]
            if SEG_RULE == "start" or not piece.strip():
                seg_of.append(seg_at(a))
            else:
                seg_of.append(seg_at(a + len(piece.rstrip()) - 1))
            touch.append(sorted({seg_at(p) for p in range(a, b) if not text[p].isspace()}))
        pieces = [text[a:b] for (a, b) in enc["offset_mapping"]]
        return list(enc["input_ids"]), seg_of, pieces, touch


def _geom(rng: random.Random, mean: float) -> int:
    if mean <= 0:
        return 0
    p = 1.0 / (1.0 + mean)
    return int(math.floor(math.log(1.0 - rng.random()) / math.log(1.0 - p)))


def render(trace: Trace, tok: Tok, layout: Layout, placement: Placement | None = None,
           arrival: Arrival | None = None) -> Rendered:
    if layout.name == "single":
        return render_single(trace, tok)
    if layout.name == "event":
        from turnstream.render.event import render_event
        return render_event(trace, tok, placement or Placement(kind="asap"), arrival)
    placement = placement or Placement()
    arrival = arrival or Arrival()
    out = Rendered()

    # static system block: stream 0, tick = pos = 0..y0-1
    statics = [s for s in trace.streams if s.role == "static"]
    sys_ids = tok.system_block(statics[0].text) if statics else []
    for i, t in enumerate(sys_ids):
        out.append(t, 0, i, i)
    y0 = len(sys_ids)

    inputs, outputs = trace.inputs, trace.outputs
    cid = {}
    for s in inputs + outputs:
        cid[s.name] = len(cid) + 1
    cap_one = layout.name in ("ms_sec5", "ms_dense")

    # ---- inputs: feed ticks (relative t) ----
    feeds = {}  # name -> (ids, ticks, seg_of)
    seg_avail = {}  # name -> list: tick at which segment k has fully arrived (fed)
    events = {}  # anchor output segment id -> pending input event (trailing segments with `at`)
    cspan = {}  # name -> (content ticks aligned with the content ids, touch): for check_causal
    msg_end = {}  # name -> [(number of segments up to the end of the message, <|im_end|> tick)]
    second = layout.event_msg == "second"

    def avail(s, tk, seg_of, touch, keep=None):
        last = keep or [NEG] * len(s.segments)
        for t, g, tc in zip(tk, seg_of, touch):  # a segment has arrived when every token holding its text has
            for x in set(tc) | {g}:
                if last[x] is not None:
                    last[x] = max(last[x], t)
        return last

    def set_feeds(s, head, ids, seg_of, touch, tk, n_reg=None, a0=None):
        """tk: content ticks. n_reg/a0 (event_msg "second"): the first n_reg tokens form message 1; message 2 (the
        events) starts with its head at a0."""
        end = (lambda t: t + 1) if cap_one else (lambda t: t)  # <|im_end|> follows the last content token
        if n_reg is None:
            feeds[s.name] = (head + ids + [tok.im_end], list(range(len(head))) + tk + [end(tk[-1])], seg_of)
            msg_end[s.name] = [(len(s.segments), end(tk[-1]))]
        else:
            e1 = end(tk[n_reg - 1])
            feeds[s.name] = (head + ids[:n_reg] + [tok.im_end] + head + ids[n_reg:] + [tok.im_end],
                             list(range(len(head))) + tk[:n_reg] + [e1] + list(range(a0, a0 + len(head)))
                             + tk[n_reg:] + [end(tk[-1])], seg_of)
            msg_end[s.name] = [(seg_of[n_reg], e1), (len(s.segments), end(tk[-1]))]
        cspan[s.name] = (tk, touch)
        seg_avail[s.name] = avail(s, tk, seg_of, touch)

    for s in inputs:
        head = tok.head("user")
        ids, seg_of, pieces, touch = tok.segmented_spans([g.text for g in s.segments])
        arr = arrival.sample(pieces, seg_of)
        ev = [k for k, g in enumerate(s.segments) if g.at]
        if ev:
            if layout.name != "ms_dense":
                raise ValueError(f"{trace.id}: anchored input events need ms_dense")
            n_reg = next(i for i, g in enumerate(seg_of) if g >= ev[0])
            tk = feed_ticks(arr[:n_reg], start=len(head), capacity_one=cap_one)
            events[s.segments[ev[0]].at["after"]] = dict(
                s=s, head=head, ids=ids, seg_of=seg_of, touch=touch, tk=tk, n_reg=n_reg,
                frac=s.segments[ev[0]].at.get("frac"), rel=[a - arr[n_reg] for a in arr[n_reg:]])
            keep = [NEG] * len(s.segments)  # event segments are filled when the anchor is placed
            for k in ev:
                keep[k] = None
            seg_avail[s.name] = avail(s, tk, seg_of[:n_reg], touch[:n_reg], keep)
            if second:  # message 1 closes right after the regular input
                msg_end[s.name] = [(ev[0], tk[-1] + 1 if cap_one else tk[-1])]
            continue
        tk = feed_ticks(arr, start=len(head), capacity_one=cap_one)
        set_feeds(s, head, ids, seg_of, touch, tk)
    input_feed_ticks = sorted({t for (_, tks, _) in feeds.values() for t in tks})

    def next_wake(s_tick: int) -> int:
        # the earliest input feed at tick >= s_tick is visible from s_tick+1 on
        import bisect
        i = bisect.bisect_left(input_feed_ticks, s_tick)
        w = input_feed_ticks[i] + 1 if i < len(input_feed_ticks) else s_tick + layout.max_sleep
        return min(w, s_tick + layout.max_sleep)

    # ---- outputs: placement ----
    rng = random.Random(placement.seed)
    placed = {}  # out name -> list of (id, tick, seg) for content + im_end
    waits = {}  # out name -> list of wait ticks (ms_event)
    seg_end = {}  # segment id -> tick of its last token
    toks = {}
    for s in outputs:
        ids, seg_of, _ = tok.segmented([g.text for g in s.segments])
        toks[s.name] = (ids + [tok.im_end], seg_of + [len(s.segments) - 1])
        placed[s.name], waits[s.name] = [], []
    nxt = {s.name: 0 for s in outputs}  # next segment index per output stream
    prev_tick = {s.name: len(tok.head("assistant")) - 1 for s in outputs}
    leak = content = 0
    lags = []
    user_name = inputs[0].name if inputs else None
    n_user_tok = len(feeds[user_name][0]) - len(tok.head("user")) - 1 if user_name in feeds else 0  # waitk only

    def dep_tick(g) -> int:
        t = NEG
        for src, k in g.dep.items():
            if k > 0:
                if seg_avail[src][k - 1] is None:
                    raise ValueError(f"{trace.id}: {g.id} depends on an input event whose anchor is not yet placed")
                t = max(t, seg_avail[src][k - 1])
        for a in g.after:
            t = max(t, seg_end[a])
        if g.close:  # end of input: the <|im_end|> of the message that holds the deps (message 1 without deps)
            for s in inputs:
                k = g.dep.get(s.name, 0)
                m = [e for n, e in msg_end.get(s.name, []) if n >= max(k, 1)]
                if not m:
                    raise ValueError(f"{trace.id}: {g.id} waits for the end of a user message that is not placed "
                                     f"(close needs event_msg='second' with anchored events)")
                t = max(t, m[0])
        return t

    remaining = sum(len(s.segments) for s in outputs)
    while remaining:
        progressed = False
        for s in outputs:
            j = nxt[s.name]
            if j >= len(s.segments):
                continue
            g = s.segments[j]
            if any(a not in seg_end for a in g.after):
                continue
            ids, seg_of = toks[s.name]
            tok_idx = [i for i, sg in enumerate(seg_of) if sg == j]
            need = dep_tick(g) + LAM
            for n_i, i in enumerate(tok_idx):
                p = prev_tick[s.name]
                if placement.kind == "ms_naive":
                    cand = p + 1
                elif placement.kind in ("asap", "asap_slack"):
                    cand = max(p + 1, need) if n_i == 0 else p + 1
                    if n_i == 0 and placement.kind == "asap_slack":
                        cand += _geom(rng, placement.slack_mean)
                elif placement.kind == "waitk":
                    m = i  # content token index within the stream
                    uf = feeds[user_name][1][len(tok.head("user")):]
                    cand = max(p + 1, uf[min(m + placement.k - 1, n_user_tok - 1)] + LAM)
                else:
                    raise ValueError(placement.kind)
                if cand > p + 1:
                    if layout.name == "ms_sec5":
                        raise ValueError(f"{trace.id}: ms_sec5 cannot represent idle output (placement {placement.kind})")
                    if layout.name == "ms_event":
                        w = next_wake(p)
                        chain = [w]
                        while w + 1 < cand:
                            w = next_wake(w)
                            chain.append(w)
                        waits[s.name].extend(chain)
                        cand = w + 1
                placed[s.name].append((ids[i], cand, j))
                prev_tick[s.name] = cand
                if i < len(ids) - 1:  # <|im_end|> not counted
                    content += 1
                    leak += int(cand < need)
            seg_end[g.id] = prev_tick[s.name]
            if g.id in events:  # input event: first token arrives inside this segment's span, so that the output
                e = events.pop(g.id)  # is never idle before the event is visible (slack-hazard principle)
                start = placed[s.name][-len(tok_idx)][1]
                frac = e["frac"] if e["frac"] is not None else rng.random()
                a0 = start + int(frac * max(0, seg_end[g.id] - LAM - start))
                if second:  # new user message after the first one's <|im_end|>: head at a0, then the event
                    a0 = max(a0, msg_end[e["s"].name][0][1] + 1)
                    set_feeds(e["s"], e["head"], e["ids"], e["seg_of"], e["touch"],
                              e["tk"] + feed_ticks(e["rel"], start=a0 + len(e["head"]), capacity_one=cap_one),
                              n_reg=e["n_reg"], a0=a0)
                else:
                    a0 = max(a0, e["tk"][-1] + 1 if e["tk"] else 0)
                    set_feeds(e["s"], e["head"], e["ids"], e["seg_of"], e["touch"],
                              e["tk"] + feed_ticks(e["rel"], start=a0, capacity_one=cap_one))
            if need > NEG + LAM:
                start = placed[s.name][-len(tok_idx)][1]
                lags.append(start - (need - LAM))
            nxt[s.name] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise ValueError(f"{trace.id}: cyclic 'after' dependencies")
    if events:
        raise ValueError(f"{trace.id}: input event anchors never placed: {sorted(events)}")
    viol = check_causal(trace, cspan, feeds, placed, tok)
    if viol and layout.strict and placement.kind in ("asap", "asap_slack"):  # ms_naive / waitk ignore deps by design
        raise ValueError(f"{trace.id}: causality violations: {viol[:3]} ({len(viol)} total)")

    # ---- realise streams ----
    n_wait = assemble(out, y0, layout, tok,
                      [(cid[s.name], feeds[s.name][0], feeds[s.name][1]) for s in inputs],
                      [(cid[s.name], tok.head("assistant"), [(i, t) for (i, t, _) in placed[s.name]], waits[s.name])
                       for s in outputs], trace.id)

    out.meta = {
        "id": trace.id, "layout": layout.name, "placement": placement.kind, "arrival": arrival.describe(),
        "n_tokens": len(out.input_ids), "n_ticks": max(out.tick) + 1 - y0, "n_wait": n_wait,
        "content_tokens": content, "leak_tokens": leak, "al_seg": (sum(lags) / len(lags)) if lags else None,
        "t_end_input": max(t for (_, tks, _) in feeds.values() for t in tks) if feeds else None,
        "causal_violations": viol,
    }
    return out


def check_causal(trace: Trace, content: dict, feeds: dict, placed: dict, tok: Tok) -> list[str]:
    """Token-level causality audit of a placement, recomputed from character spans and final feed ticks (independent
    of the token -> segment mapping used for placement):

    - dep: an output token at tick T of a segment with dep {src: k} needs every input token that holds a
      non-whitespace character of src's segments < k fed at a tick <= T - LAM (visible to the row that predicts it);
    - close: the first token of a `close` segment needs the <|im_end|> that follows those tokens fed by T - LAM;
    - events: every token holding a character of an anchored event segment is fed no earlier than the first token
      of its anchor output segment.
    Returns violation strings."""
    viol = []
    req, imends = {}, {}
    for s in trace.inputs:
        tk, touch = content[s.name]
        n = len(s.segments)
        m = [NEG] * n
        for t, tc in zip(tk, touch):
            for x in tc:
                m[x] = max(m[x], t)
        r, acc = [NEG] * (n + 1), NEG
        for k in range(1, n + 1):
            acc = max(acc, m[k - 1])
            r[k] = acc
        req[s.name] = r
        ids, ticks, _ = feeds[s.name]
        imends[s.name] = sorted(t for i, t in zip(ids, ticks) if i == tok.im_end)
    first = {}
    for o in trace.outputs:
        for n_i, (_i, T, j) in enumerate(placed[o.name][:-1]):  # the final <|im_end|> excluded
            g = o.segments[j]
            if g.id not in first:
                first[g.id] = T
                if g.close:
                    for s in trace.inputs:
                        k = g.dep.get(s.name, 0)
                        e = next((x for x in imends[s.name] if x > req[s.name][max(k, 1)]), None)
                        if e is None or e > T - LAM:
                            viol.append(f"close:{g.id}@{T}<im_end {e}")
            for src, k in g.dep.items():
                if k > 0 and req[src][k] > T - LAM:
                    viol.append(f"dep:{g.id}@{T}<{src}[{k}]@{req[src][k]}")
                    break
    for s in trace.inputs:
        tk, touch = content[s.name]
        for k, g in enumerate(s.segments):
            if g.at:
                a = first.get(g.at["after"])
                bad = [t for t, tc in zip(tk, touch) if k in tc and (a is None or t < a)]
                if bad:
                    viol.append(f"event:{g.id}@{bad[0]}<anchor {g.at['after']}@{a}")
    return viol


def assemble(out: Rendered, y0: int, layout: Layout, tok: Tok, inputs: list, outputs: list, name: str = "") -> int:
    """Append the non-static streams to `out` (block order: inputs, then outputs; time order within a stream).

    inputs:  (cid, ids, ticks) with head and <|im_end|> included, ticks relative
    outputs: (cid, head_ids, [(id, tick)] after the head, [wait ticks] (ms_event only))
    Returns the number of <|wait|> tokens inserted.
    """
    n_wait = 0

    def fill(seq, end):
        nonlocal n_wait
        have = dict((t, i) for i, t in seq)
        filled = []
        for t in range(end + 1):
            if t in have:
                filled.append((have[t], t))
            else:
                filled.append((tok.wait, t))
                n_wait += 1
        return filled

    for c, ids, ticks in inputs:
        if layout.name == "ms_sec5" and list(ticks) != list(range(len(ticks))):
            raise ValueError(f"{name}: ms_sec5 needs contiguous input (rho=1 constant)")
        seq = list(zip(ids, ticks))
        if layout.name == "ms_dense" and layout.input_idle == "wait":  # idle ticks inside a user message only:
            have, seq, closed = dict((t, i) for i, t in seq), [], False  # nothing between <|im_end|> and the
            for t in range(ticks[-1] + 1):  # next message's head
                if t in have:
                    seq.append((have[t], t))
                    closed = have[t] == tok.im_end
                elif not closed:
                    seq.append((tok.wait, t))
                    n_wait += 1
        for n, (i, t) in enumerate(seq):
            out.append(i, c, y0 + (t if layout.name != "ms_event" else n), y0 + t)

    for c, head, placed, waits in outputs:
        seq = [(i, t) for t, i in enumerate(head)] + list(placed)
        if layout.name == "ms_sec5" and [t for _, t in seq] != list(range(len(seq))):
            raise ValueError(f"{name}: ms_sec5 cannot represent idle output")
        if layout.name == "ms_dense":
            seq = fill(seq, seq[-1][1])
        elif layout.name == "ms_event":
            seq = sorted(seq + [(tok.wait, t) for t in waits], key=lambda x: x[1])
            n_wait += len(waits)
        h = len(head)
        for n, (i, t) in enumerate(seq):
            lab = seq[n + 1][0] if (h - 1 <= n < len(seq) - 1) else -100
            out.append(i, c, y0 + (t if layout.name != "ms_event" else n), y0 + t, lab)
    return n_wait


def render_single(trace: Trace, tok: Tok) -> Rendered:
    """Vanilla collapse: standard Qwen3 chat template (non-thinking), the full response as one assistant turn."""
    statics = [s for s in trace.streams if s.role == "static"]
    msgs = ([{"role": "system", "content": statics[0].text}] if statics else []) + \
        [{"role": "user", "content": trace.inputs[0].full_text}]
    prompt = tok.tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok.enc(prompt)
    assert len(trace.outputs) == 1, "single layout needs exactly one output stream"
    o_ids = tok.enc(trace.outputs[0].full_text) + [tok.im_end]
    ids = p_ids + o_ids
    out = Rendered()
    for n, i in enumerate(ids):
        lab = ids[n + 1] if len(p_ids) - 1 <= n < len(ids) - 1 else -100
        out.append(i, 0, n, n, lab)
    out.meta = {"id": trace.id, "layout": "single", "n_tokens": len(ids), "prompt_tokens": len(p_ids)}
    return out
