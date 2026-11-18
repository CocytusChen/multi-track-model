"""Layout E: event-driven rounds in one standard causal sequence (docs/method.md).

Plain Qwen3 (no MS architecture): standard positions, ordinary causal mask. One round per input segment (deltas,
not cumulative transcripts):

    <|im_start|>system\\n{sys}<|im_end|>\\n
    <|im_start|>user\\n{x_1}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n{think_1}\\n</think>\\n\\n{out_1}<|im_end|>\\n
    ...
    <|im_start|>user\\n{x_K}\\n[end of input]<|im_end|>\\n<|im_start|>assistant\\n<think>…</think>\\n\\n{final}<|im_end|>

An empty think block is Qwen3's non-thinking form ("<think>\\n\\n</think>\\n\\n"); an empty output means wait (the
assistant yields until the next input). The loss covers the assistant tokens after each "<|im_start|>assistant\\n"
up to and including its <|im_end|>. The sequence is built directly (not with the chat template, which would strip
earlier rounds' think blocks), so every round stays visible in later rounds.

Output segments go to rounds by the placement:
  asap      (deps): the round after the input segment its dep needs (running max; the first round at the earliest)
  ms_naive  (L1a, the leaky MS-style placement): by token counter, ignoring deps. Output content token n is emitted at
            tick n and the input arrives by the arrival process (ticks from feed_ticks, one token per tick at most);
            a segment goes to the last round whose input was visible (fed <= n - LAM) when its first token is emitted
Segments of kind in THINK_KINDS go to the round's think block, the rest to its output.
Anchored input events (`at`, O3): the event arrives as its own user round right after its anchor output segment;
the remaining output segments follow in the event's round.
"""

from __future__ import annotations

from turnstream.arrival import Arrival, feed_ticks
from turnstream.render.core import LAM, Placement, Rendered, Tok
from turnstream.trace import Trace

END_MARK = "\n[end of input]"
NR_CLAUSE = '\nEnd with "Final answer: \\boxed{...}".'  # L2s-nr: right after the end mark (traces of level l2s_nr)
THINK_KINDS = {"think", "prep", "discard"}


def assign_rounds(trace: Trace, tok: Tok, placement: Placement, arrival: Arrival) -> list[dict]:
    """Rounds [{user, think: [..], out: [..], event: bool}] for a trace (texts, not yet joined)."""
    user = trace.inputs[0]
    segs = user.segments
    R = next((k for k, g in enumerate(segs) if g.at), len(segs))  # regular segments before anchored events
    events = {g.at["after"]: g for g in segs[R:]}
    rounds = [dict(user=g.text.strip(), think=[], out=[], event=False) for g in segs[:R]]
    end = END_MARK + (NR_CLAUSE if (trace.source or {}).get("generator", {}).get("level") == "l2s_nr" else "")
    if R:
        rounds[-1]["user"] += end
    outs = trace.outputs[0].segments
    if placement.kind == "ms_naive":
        ids, seg_of, pieces, _ = tok.segmented_spans([g.text for g in segs[:R]])
        tk = feed_ticks(arrival.sample(pieces, seg_of), start=0, capacity_one=True)
        done = [max(t for t, s in zip(tk, seg_of) if s == k) for k in range(R)]
        starts, n = [], 0
        for g in outs:
            starts.append(n)
            n += len(tok.enc(g.text))
    has_think = any(g.kind in THINK_KINDS for g in outs)
    cur = 1  # 1-based round index
    for j, g in enumerate(outs):
        if not rounds[cur - 1]["event"]:
            if placement.kind == "ms_naive" and has_think and g.kind not in THINK_KINDS:
                r = R  # L1a-cot: the thinking is placed by arrival, the reply stays after the question completes
            elif placement.kind == "ms_naive":
                vis = [k + 1 for k in range(R) if done[k] <= starts[j] - LAM]
                r = max(vis) if vis else 1
            elif placement.kind == "asap":
                r = max(1, g.dep.get(user.name, 0))
            else:
                raise ValueError(f"layout event: placement {placement.kind}")
            cur = max(cur, min(r, R))
        rounds[cur - 1]["think" if g.kind in THINK_KINDS else "out"].append(g.text)
        if g.id in events:
            rounds.append(dict(user=events[g.id].text.strip() + end, think=[], out=[], event=True))
            cur = len(rounds)
    return rounds


def round_texts(r: dict) -> tuple[str, str]:
    """(prompt part, assistant part incl. <|im_end|>) of one round."""
    think = "".join(r["think"]).strip() if isinstance(r["think"], list) else r["think"].strip()
    out = "".join(r["out"]).strip() if isinstance(r["out"], list) else r["out"].strip()
    head = f"<|im_start|>user\n{r['user']}<|im_end|>\n<|im_start|>assistant\n"
    body = (f"<think>\n{think}\n</think>\n\n" if think else "<think>\n\n</think>\n\n") + out + "<|im_end|>"
    return head, body


def system_text(sys_prompt: str | None) -> str:
    return f"<|im_start|>system\n{sys_prompt}<|im_end|>\n" if sys_prompt else ""


_PM = None


def pause_layout(trace: Trace, rounds: list[dict], arrival: Arrival) -> list[dict]:
    """Stage B pause rendering (docs/method.md). trace.source["pause_render"] =
    {kstar, jitter, false_end}; pauses from the AMI model (turnstream.pauses), drawn per arrival seed (per epoch).
    - The end mark is removed. Every silent reply is [wait].
    - Between input sentences before the question is complete: k ~ AMI within-turn pause [pause] rounds ([wait]).
    - endq: an answer at the question-completing sentence is placed like an end round (k* ticks, then done ticks),
      then the correction arrives; without such an answer the correction follows with no pause (no
      complete-question false ends with long waits).
    - An end round (the trace's last regular round, or an anchored event round of O3) keeps its user text; its
      answer (think + reply) moves to tick k = kstar + U{-jitter..jitter} (>= 0); then m ~ AMI end-turn gap
      (truncated to kmax) [pause] / [wait] ticks: staying quiet after the answer ("done" state).
    - False ends (traces selected by id with probability false_end): at one boundary before the question
      completes, a long pause (AMI within-turn tail, >= 3 ticks, <= kmax), with [wait] throughout.
    - within_cap (optional): within-turn pauses capped at this many ticks (sa_e_b2pc: 2, i.e. below 3).
    - think_at_input (optional; sa_e_b2pt): the answer round's think stays in the last input round, and only the
      reply moves to tick k (with an empty think there).
    - late (optional; Stage C c1b / c12b): {share, lo, hi}: with probability share the answer tick is U{lo..hi}
      instead of kstar +- jitter (traces whose end is marked only by silence: question-first, C2).
    - within_text (optional; Stage C c1t): the within pauses before completion come from the text-like
      distribution (PauseModel.sample_text_within: P(>= 1) 0.2, at most 2 ticks) instead of AMI.
    - tick_hazard (optional; Stage C c12ds): a list q(0), q(1), ...: the answer tick is the first k with
      u_k < q(k) (u_k uniform, drawn per tick; the last value holds beyond the list); replaces kstar / jitter / late.
    - within_uncapped (optional; Stage C c12di option b): within pauses are not truncated at kmax (the eval probe
      draws them uncapped).
    - recover (optional; Stage C c12di): {share, lo, hi}: with probability share the answer moves from
      tick k to k + j, j ~ U{lo..hi}, and the [wait] ticks k .. k+j-1 are loss-masked ("nolos"), so after a missed
      tick only the late answer is supervised (no [wait] target at or after k).
    - An over-long render re-draws with arrival.rho > 1: inserted pause lengths are divided by rho."""
    global _PM
    from turnstream.pauses import PAUSE, WAIT, PauseModel
    import random
    if _PM is None:
        _PM = PauseModel()
    cfg = trace.source["pause_render"]
    rng = random.Random(f"{arrival.seed}/{trace.id}")
    shrink = max(1.0, float(getattr(arrival, "rho", 1.0) or 1.0))
    op = (trace.source or {}).get("op") or ""
    end_mark = END_MARK.strip()
    is_end = [end_mark in r["user"] for r in rounds]
    n_reg = sum(1 for r in rounds if not r["event"])
    c = n_reg - 2 if op.endswith("endq") else n_reg - 1  # index of the question-completing regular round
    fe = None
    if cfg.get("false_end") and c >= 1 and random.Random(f"fe/{trace.id}").random() < cfg["false_end"]:
        fe = random.Random(f"feb/{trace.id}").randrange(c)  # boundary after regular round fe (< c)

    def sh(k):
        return int(k / shrink)

    def silent(user, think=""):
        return dict(user=user, think=[think] if think else [], out=[WAIT], event=False, pause=True)
    out = []
    for i, r in enumerate(rounds):
        user = r["user"].replace(END_MARK, "").replace(end_mark, "").strip()
        has_out = bool("".join(r["out"]).strip())
        if (is_end[i] or (op.endswith("endq") and i == c)) and has_out:  # an answer round (endq: the answer at
            #                       completion, before the correction: answer at k*, revise after it)
            k = max(0, cfg.get("kstar", 1) + rng.randint(-cfg.get("jitter", 1), cfg.get("jitter", 1)))
            late = cfg.get("late")  # Stage C: traces whose end is marked only by silence also get
            if late and rng.random() < late.get("share", 0.5):  # late answers, k ~ U{lo..hi}, so that an answer
                k = rng.randint(late.get("lo", 3), late.get("hi", 8))  # after a longer silence is supervised
            th = cfg.get("tick_hazard")  # Stage C c12ds: the answer tick is sampled from a per-tick answer
            if th:  # probability q(k) at the true end (k = 0, 1, ...; the last value holds beyond the list)
                k = 0
                while rng.random() >= th[min(k, len(th) - 1)] and k < 200:
                    k += 1
            nmask = 0
            rec = cfg.get("recover")  # Stage C c12di: a missed tick, then the answer; the missed ticks carry no loss
            if rec and rng.random() < rec.get("share", 0.25):
                nmask = rng.randint(rec.get("lo", 1), rec.get("hi", 5))
                k += nmask

            def gap(n):  # the k - 1 silent ticks before the answer tick; the last nmask of them are loss-masked
                return [dict(silent(PAUSE), nolos=j >= n - nmask) for j in range(n)]
            if k == 0:
                out.append(dict(r, user=user))
            elif cfg.get("think_at_input"):  # sa_e_b2pt: think while listening, speak at the pause
                out.append(dict(user=user, think=r["think"], out=[WAIT], event=r["event"], nolos=nmask == k))
                out += gap(k - 1)
                out.append(dict(user=PAUSE, think=[], out=r["out"], event=False, pause=True))
            else:
                out.append(dict(user=user, think=[], out=[WAIT], event=r["event"], nolos=nmask == k))
                out += gap(k - 1)
                out.append(dict(user=PAUSE, think=r["think"], out=r["out"], event=False, pause=True))
            out += [silent(PAUSE) for _ in range(sh(_PM.sample_done(rng)))]
            continue
        out.append(dict(r, user=user, out=r["out"] if has_out else [WAIT]))
        if is_end[i] or i + 1 >= len(rounds) or rounds[i + 1]["event"] and end_mark in rounds[i + 1]["user"]:
            continue  # no inserted pause before an anchored event round or after the last round
        if i < c:
            k = _PM.sample_text_within(rng) if cfg.get("within_text") else _PM.sample_within(rng)
            if cfg.get("within_cap") is not None:  # sa_e_b2pc: no long incomplete-prefix pauses
                k = min(k, cfg["within_cap"])
            if fe == i:
                k = max(k, _PM.sample_long_within(rng, 3))
            # within_uncapped (Stage C c12di option b): AMI within pauses as drawn, as in the eval probe (no kmax cap)
            out += [silent(PAUSE) for _ in range(sh(k) if cfg.get("within_uncapped") else min(sh(k), _PM.kmax))]
    return out


def render_event(trace: Trace, tok: Tok, placement: Placement | None = None, arrival: Arrival | None = None,
                 sys_prompt: str | None = None) -> Rendered:
    placement = placement or Placement(kind="asap")
    arrival = arrival or Arrival()
    xr = (trace.source or {}).get("explicit_rounds")
    if xr:  # Stage B4 timing demonstrations: the rounds are given (user, think, reply per round; the B4 timing builders are not part of this release)
        rounds = [dict(user=r["user"], think=[r["think"]] if r.get("think") else [], out=[r["out"]] if r.get("out") else [],
                       event=False) for r in xr]
    else:
        rounds = assign_rounds(trace, tok, placement, arrival)
    if not xr and (trace.source or {}).get("pause_render"):
        rounds = pause_layout(trace, rounds, arrival)
    if (trace.source or {}).get("pause_index"):  # B4t2: "[pause k]", k = ticks since the last user text
        from turnstream.pauses import index_pauses
        for r, u in zip(rounds, index_pauses([r["user"] for r in rounds])):
            r["user"] = u
    # L2s-tx4w: a silent round whose input is still open replies with this text instead of nothing. Silent rounds
    # after the end mark (null events once the answer stands: 201 of 18,495 silent rounds in the tx4 traces) stay
    # empty: the input is complete there, and [wait] after the end mark is scored as a failure.
    wait_text = (trace.source or {}).get("wait_text")
    silent = [not "".join(r["out"]).strip() for r in rounds]
    if wait_text:
        for r, s in zip(rounds, silent):
            if s and END_MARK.strip() not in r["user"]:
                r["out"] = [wait_text]
    statics = [s for s in trace.streams if s.role == "static"]
    sys_p = sys_prompt if sys_prompt is not None else (statics[0].text if statics else None)
    ids = list(tok.enc(system_text(sys_p)))
    loss = [False] * len(ids)
    n_wait = n_pre = n_post = 0
    for i, r in enumerate(rounds):
        head, body = round_texts(r)
        sep = "\n" if i else ""
        h = tok.enc(sep + head)
        b = tok.enc(body)
        ids += h + b
        loss += [False] * len(h) + [not r.get("nolos")] * len(b)  # nolos: a loss-masked tick (pause_layout recover)
        n_wait += silent[i]
        if i < len(rounds) - 1:  # assistant tokens (incl. <|im_end|>) written before the last input round
            n_pre += len(b)
        else:
            n_post += len(b)
    out = Rendered()
    for n, x in enumerate(ids):
        lab = ids[n + 1] if n + 1 < len(ids) and loss[n + 1] else -100
        out.append(x, 0, n, n, lab)
    out.meta = {"id": trace.id, "layout": "event", "placement": placement.kind, "arrival": arrival.describe(),
                "n_tokens": len(ids), "n_rounds": len(rounds), "n_wait_rounds": n_wait,
                "assistant_tokens_before_last_round": n_pre, "assistant_tokens_last_round": n_post,
                "rounds": [dict(user=r["user"], think="".join(r["think"]), out="".join(r["out"]), event=r["event"],
                                nolos=bool(r.get("nolos")))
                           for r in rounds]}
    return out
