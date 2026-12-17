"""Stale-writing checks for rendered traces: the mirror image of leakage (R6c diagnosis in
 "R6c").

Leakage (render.check_causal): an output token placed before the input it depends on is visible.
Stale writing (here), for traces with an input event (the operator's correction or remark):
  pre-event segments = the leading output segments that do not depend on the event segment (user dep <= its index).
  superseded = pre-event segments that use the information the event replaces: all pre-event lines of a mid-answer
         cut trace (written by the base model without the event), otherwise those containing the replaced value
         (source N, e.g. Haiku's restatements "There are 20 cars").
  stale  the event contradicts (a correction: op o1_* / o3) and a superseded token is placed when the event is already
         visible (tick >= event feed tick + LAM). An anchored event is fed from the first token of its anchor segment
         on (render convention), so the anchor segment itself is exempt: it is the line during which the event
         arrives.
  idle   the event is anchored (a second user message) and the pre-event segments end before the first message's
         <|im_end|> is visible (last pre-event tick < its feed tick + LAM): the output idles across the closed input
         until a message arrives, which teaches waiting for a message that may never come (R6c stalls).
Known limitation: for uncut traces "superseded" is matched by the replaced value itself; lines that use only quantities
derived from it (e.g. a total built from the old count) are not flagged, so the rule under-flags (audit of 50 Haiku O1
renderings: every flag was a genuine old-value use "Stale rule audit").
Mid-answer cut traces (selfdistill --cut) failing either check fall back to the row's uncut trace in training
(train --cut_fallback); analysis.causal_audit reports both types for every mix.
render.check_causal is unchanged: Layout(strict=True) raises on its violations during training, and older mixes
(Haiku T8) contain stale / idle renderings by construction.
"""

from __future__ import annotations

import copy
import os
import re

from .render import LAM, Rendered, Tok
from .trace import Trace

CONTRADICTING = ("o1_mid", "o1_endq", "o1_end", "o3")
INLINE = ("o1_mid", "o1_endq", "null_mid", "null_endq")
# R6g : DEADLINE "value" = the event counts as visible once its new value (source N2) is fed + LAM (the
# point from which the replacement is determinable) instead of its first token ("start", R6c-R6f); PICK "latest" = for
# inline ops, the latest valid cut point (the smallest idle gap before visibility) instead of a uniform pick. Set by
# train --cut_deadline / --cut_pick, or SM_CUT_DEADLINE / SM_CUT_PICK for the analysis tools.
DEADLINE = os.environ.get("SM_CUT_DEADLINE", "start")
PICK = os.environ.get("SM_CUT_PICK", "uniform")
# R6h (27 Oct): IDLE_CUE = the idle rule also requires the output not to stop before the second message is visible,
# unless its pre-event part already contains the final answer
# (uncued idle: the model would learn to stop and wait without a visible reason; Haiku R4c has none, the self-distilled
# multi-cut mixes 0.4-0.7% of traces, the eval "conclusion stall" appears only with them).
IDLE_CUE = os.environ.get("SM_CUT_IDLE_CUE", "0") == "1"
# Number matching for the replaced / new value. "old" (R6d-R6i training): not followed by a digit or a period, which also
# misses sentence-final values ("now 42."); "fixed": not followed by a digit or a period + digit (audits, 27 Oct).
NUM = os.environ.get("SM_CUT_NUM", "old")


def num_re(v):
    tail = r"(?!\.?\d)" if NUM == "fixed" else r"(?![\d.])"
    return re.compile(rf"(?<![\d.]){re.escape(str(v))}" + tail)


def configure(deadline: str | None = None, pick: str | None = None, idle_cue: bool | None = None):
    global DEADLINE, PICK, IDLE_CUE
    DEADLINE = deadline or DEADLINE
    PICK = pick or PICK
    IDLE_CUE = IDLE_CUE if idle_cue is None else idle_cue


def _tick_reaching(pairs, tok: Tok, char_pos: int) -> int | None:
    """pairs: [(token id, tick)] of one stream, specials and <|wait|> removed; tick of the token whose decoded text
    first extends past char_pos."""
    text = ""
    for i, k in pairs:
        text += tok.tk.decode([i])
        if len(text) > char_pos:
            return k
    return None


def superseded_count(t: Trace, e: int, n_pre: int) -> int:
    """Number of leading output segments that count as superseded (see module doc); the anchor segment of an anchored
    event is exempt."""
    ans, ev = t.outputs[0], t.stream("user").segments[e]
    lim = n_pre
    if ev.at and ev.at.get("after"):
        k = next((j for j, g in enumerate(ans.segments) if g.id == ev.at["after"]), None)
        if k is not None:
            lim = min(lim, k)
    cl, N = t.source.get("cut_lines"), t.source.get("N")
    if cl:
        return min(cl[0], lim)
    pat = num_re(N) if N is not None else None
    return max((j + 1 for j in range(lim) if pat and pat.search(ans.segments[j].text)), default=0)


def uncut_superseded(t: Trace) -> bool:
    """An uncut trace with a contradicting inline event whose output restates the replaced value before depending on
    the event (stale whenever the correction arrives early); multi-cut mixes drop these (bare traces and wrapped
    twins)."""
    if t.source.get("cut_lines") or t.source.get("op") not in CONTRADICTING:
        return False
    user = t.stream("user")
    ev_text = (t.source.get("event") or "").strip()
    e = next((k for k, g in enumerate(user.segments) if g.at or (ev_text and g.text.strip() == ev_text)), None)
    if e is None or user.segments[e].at:  # anchored: every pre-event line precedes the anchor, never stale
        return False
    ans = t.outputs[0]
    n_pre = 0
    while n_pre < len(ans.segments) and ans.segments[n_pre].dep.get(user.name, 0) <= e:
        n_pre += 1
    return superseded_count(t, e, n_pre) > 0


def stale_violations(r: Rendered, t: Trace, tok: Tok) -> list[str]:
    user = t.stream("user") if any(s.name == "user" for s in t.inputs) else None
    if user is None or not t.outputs:
        return []
    ev_text = (t.source.get("event") or "").strip()
    e = next((k for k, g in enumerate(user.segments) if g.at or (ev_text and g.text.strip() == ev_text)), None)
    if e is None:
        return []
    ev = user.segments[e]
    ans = t.outputs[0]
    n_pre = 0
    while n_pre < len(ans.segments) and ans.segments[n_pre].dep.get(user.name, 0) <= e:
        n_pre += 1
    if n_pre == 0:
        return []
    skip = {tok.wait, tok.im_end, tok.im_start}
    head = len(tok.head("assistant"))
    a_tok = [(i, k) for i, s, k in zip(r.input_ids, r.stream, r.tick) if s == 2][head:]
    a_tok = [(i, k) for i, k in a_tok if i not in skip]
    pre = "".join(g.text for g in ans.segments[:n_pre]).rstrip()
    last_pre = _tick_reaching(a_tok, tok, len(pre) - 1)
    if last_pre is None:
        return []
    n_sup = superseded_count(t, e, n_pre)
    last_sup = _tick_reaching(a_tok, tok, len("".join(g.text for g in ans.segments[:n_sup]).rstrip()) - 1) \
        if n_sup else None
    u = [(i, k) for i, s, k in zip(r.input_ids, r.stream, r.tick) if s == 1]
    out = []
    if ev.at:
        close = next((k for i, k in u if i == tok.im_end), None)
        if close is not None and last_pre < close + LAM:
            out.append(f"idle:{t.id}:pre ends at {last_pre}, input closed at {close}")
        starts = [k for i, k in u if i == tok.im_start]
        from .import_ms_sec5 import FINAL_RE
        concluded = any(FINAL_RE.search(g.text) for g in ans.segments[:n_pre])  # stopping after the answer is cued
        if IDLE_CUE and not concluded and len(starts) > 1 and starts[1] + LAM > last_pre + 1:
            out.append(f"idle:{t.id}:uncued, pre ends at {last_pre}, second message visible at {starts[1] + LAM}")
    if t.source.get("op") in CONTRADICTING:
        text, ends = "", []
        for i, k in u:
            if i in (tok.wait, tok.im_start, tok.im_end):
                continue
            text += tok.tk.decode([i])
            ends.append((len(text), k))
        c = text.find(ev.text.strip())
        if c >= 0 and DEADLINE == "value" and t.source.get("N2") is not None:
            m = num_re(t.source["N2"]).search(ev.text.strip())
            c = c + m.start() if m else c
        if c >= 0:
            t_ev = next(k for x, k in ends if x > c)
            if last_sup is not None and last_sup >= t_ev + LAM:
                out.append(f"stale:{t.id}:superseded token at {last_sup}, event fed at {t_ev}")
    return out


def cut_valid(r: Rendered, t: Trace, tok: Tok) -> bool:
    """A mid-answer cut trace keeps its meaning in this rendering: its pre-event lines precede a visible event
    (inline, also for non-contradicting remarks) and go on past the closed first message (anchored)."""
    v = stale_violations(r, t, tok)
    if any(x.startswith("idle") for x in v):
        return False
    if t.source.get("op") not in CONTRADICTING and not t.stream("user").segments[-1].at:  # inline remark
        tt = copy.copy(t)
        tt.source = dict(t.source, op="o1_mid")  # same timing rule as an inline correction
        v = stale_violations(r, tt, tok)
    return not any(x.startswith("stale") for x in v)


CUT_ID = re.compile(r"^(selfdistill/[a-z0-9]+?)cut\d+/(\d+)$")


def group_cut_variants(traces: list[Trace]) -> tuple[list[Trace], dict[str, list[Trace]], list[str]]:
    """Multi-cut mixes (R6d): traces with ids selfdistill/<src>cut<j>/<row> become the cut variants of the row's uncut
    trace selfdistill/<src>/<row>. Returns (base traces, base id -> variants, ids of variant groups without a base)."""
    base, var = [], {}
    for t in traces:
        m = CUT_ID.match(t.id)
        if m:
            var.setdefault(f"{m.group(1)}/{m.group(2)}", []).append(t)
        else:
            base.append(t)
    ids = {t.id for t in base}
    return base, var, sorted(k for k in var if k not in ids)


def choose(base: Trace, cands: list[Trace], rng, render_fn, prep, tok: Tok, p_full: float = 0.25):
    """One training draw of a row with cut variants: o3 / null_o3 use the uncut trace (event after the answer) with
    probability p_full; otherwise the first valid cut variant in random order (cut_valid on its rendering); else the
    uncut trace. render_fn(trace) renders with the draw's fixed arrival and placement; prep(trace) applies the draw's
    wrapper. Returns (rendered, kind, trace): kind 'cut<j>' (j = the cut point's rank among the row's generated
    points, from its id), 'full' or
    'fallback'."""
    if not (base.source.get("op") in ("o3", "null_o3") and rng.random() < p_full):
        ranked = sorted(cands, key=lambda c: c.source["cut_lines"][0])
        order = list(range(len(ranked)))
        rng.shuffle(order)
        if PICK == "latest" and base.source.get("op") in INLINE:
            order = list(range(len(ranked)))[::-1]  # the latest valid cut first
        for j in order:
            c = prep(ranked[j])
            r = render_fn(c)
            if cut_valid(r, c, tok):
                return r, "cut" + re.search(r"cut(\d+)/", ranked[j].id).group(1), c
        kind = "fallback"
    else:
        kind = "full"
    b = prep(base)
    return render_fn(b), kind, b
