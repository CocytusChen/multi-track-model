"""Latency metrics from decode logs (docs/design_pipeline.md §4.2), all in ticks of the decoder clock.

  T_end    : tick at which the last input content token is fed
  T_commit : emission tick of the token after which the extracted answer no longer changes (None if no answer)
  T_done   : tick of the last emitted output token
  L_ans = T_commit - T_end ;  L_done = T_done - T_end ;  TNFT = first non-<|wait|> output tick - T_end
For single-stream read-then-answer baselines: T_end = 0 at the end of the input, prefill costs ceil(P / pi) ticks
(pi = prefill tokens per decode step; pi = inf for free prefill), then one token per tick.
"""

from __future__ import annotations

import math
import re

ANS_PATTERNS = [
    re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"),
    re.compile(r"answer is[:\s]*\**\s*([^\n*]+?)\s*\**\s*(?:\.|$)", re.I),
    re.compile(r"final answer[:\s]*\**\s*([^\n*]+?)\s*\**\s*(?:\.|$)", re.I),
]


def extract_answer(text: str):
    best = None
    for p in ANS_PATTERNS:
        for m in p.finditer(text):
            if best is None or m.start() > best[0]:
                best = (m.start(), m.group(1).strip())
    return best[1] if best else None


def commit_index(tokens: list[int], decode, skip: set[int]) -> int | None:
    """Index into `tokens` of the token after which the extracted answer is final (checked at line ends + end)."""
    ids = [t for t in tokens]
    checkpoints = []
    text_ids = []
    for i, t in enumerate(ids):
        if t in skip:
            continue
        text_ids.append(t)
        s = decode([t])
        if "\n" in s:
            checkpoints.append((i, list(text_ids)))
    last = max((i for i, t in enumerate(ids) if t not in skip), default=None)
    if last is not None and (not checkpoints or checkpoints[-1][0] != last):
        checkpoints.append((last, list(text_ids)))  # end of output (the final <|im_end|> is in skip)
    final = extract_answer(decode([t for t in ids if t not in skip]))
    if final is None:
        return None
    commit = None
    for i, pref in checkpoints:
        a = extract_answer(decode(pref))
        if a == final:
            if commit is None:
                commit = i
        else:
            commit = None
    return commit


def ms_latency(res: dict, decode, wait_id, im_end) -> dict:
    toks = res["tokens"]
    feeds = res["user_feed_ticks"]
    t_end = feeds[-2] if len(feeds) >= 2 else feeds[-1]  # last content token (the final feed is <|im_end|>)
    ids = [i for i, _ in toks]
    ticks = [t for _, t in toks]
    skip = {x for x in (wait_id, im_end) if x is not None}
    ci = commit_index(ids, decode, skip)
    first = next((t for i, t in toks if i not in skip), None)
    out = dict(T_end=t_end, T_done=ticks[-1] if ticks else None,
               T_commit=ticks[ci] if ci is not None else None,
               n_out=len(ids), n_content=sum(i not in skip for i in ids))
    out["L_done"] = out["T_done"] - t_end if out["T_done"] is not None else None
    out["L_ans"] = out["T_commit"] - t_end if out["T_commit"] is not None else None
    out["TNFT"] = first - t_end if first is not None else None
    return out


def single_latency(n_prompt: int, out_ids: list[int], decode, pi: float = math.inf) -> dict:
    pre = 0 if math.isinf(pi) else math.ceil(n_prompt / pi)
    ci = commit_index(out_ids, decode, set())
    return dict(T_end=0, prefill_ticks=pre, T_done=pre + len(out_ids), T_commit=(pre + ci + 1) if ci is not None
                else None, TNFT=pre + 1, L_done=pre + len(out_ids),
                L_ans=(pre + ci + 1) if ci is not None else None, n_out=len(out_ids))
