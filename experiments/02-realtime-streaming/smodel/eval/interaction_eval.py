"""T7: interaction-operator eval on GSM8K (O1 mid-stream correction, O3 interjection during thinking).

Items: data/t7/o1_items.jsonl (analysis.interaction.finalize_o1): question, N -> N2, gold_orig, gold_new,
new_only (numbers that appear only in the corrected solution), mid_after (sentence index after which a mid-input
correction is inserted). O-null test items (data/t7/null_items.jsonl, smodel.interact.items) carry an `event`
interjection that changes nothing (gold_new = gold_orig): acc = answer kept; 100 - acc vs plain = false revisions.

Conditions (--op):
  o1_mid   correction "Sorry, I meant N2 instead of N." inserted as a sentence after mid_after (the input continues)
  o1_end   correction appended as the last line of the user text (after the answer-format instructions)
  o1_endq  correction appended to the end of the question text, before the answer-format instructions
  o3       as o1_end, but the correction line arrives --delta ticks after the original input ended
  plain    single stream: the corrected problem as plain text (upper bound); --plain_text o1 instead gives the
           single-stream model the O1-end text (original problem + correction line) read in full
Metrics per item: ok w.r.t. gold_new; stale (answer = gold_orig); committed before the correction arrived;
reaction latency (ticks from the correction's first feed tick to the first output number that is N2 or in new_only);
mean generated tokens. ms models use smodel.decode.decode_ms; single uses generate_single.

Usage: python -m smodel.eval.interaction_eval --model RUN/final --kind ms --layout ms_dense --op o3 --delta 80 \
          --rho 1.0 --items data/t7/o1_items.jsonl --out OUT
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import json
import os
import re
import time

import torch

from ..arrival import Arrival
from ..decode import DecodeConfig, decode_ms, generate_single
from ..import_ms_sec5 import split_lines
from ..model import load_ms_model, load_single_model
from ..render import Tok
from .latency import ms_latency, single_latency
from .math_answers import math_prompt, verify_answer
from .math_eval import score

NUMRE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d])")


class DelayedTail(Arrival):
    """Constant rate rho; the tokens of the last line segment (the correction) arrive `delta` ticks after the
    arrival of the last token before it, then continue at rate rho."""

    def __init__(self, rho: float, delta: float):
        super().__init__("constant", rho)
        self.delta = delta

    def describe(self) -> dict:
        return dict(super().describe(), delta=self.delta)

    def sample(self, token_texts, segment_of=None):
        base = super().sample(token_texts, segment_of)
        last = max(segment_of)
        i0 = segment_of.index(last)
        if i0 == 0:
            return base
        shift = base[i0 - 1] + self.delta - base[i0]
        return [a + (shift if i >= i0 else 0.0) for i, a in enumerate(base)]


SECOND = False  # --o3_msg second (set in main)
BARE = False  # --bare: the question text only (as in training), without the released "Problem: … Output your final
#              answer as …" wrapper


def wrap(q: str) -> str:
    return q.strip() if BARE else math_prompt(q, think_mode="auto", gsm8k=True)


def user_text(it: dict, op: str) -> tuple[str, str]:
    """(prompt, correction sentence)."""
    corr = it.get("event") or f"Sorry, I meant {it['N2']} instead of {it['N']}."  # O-null items carry their own
    if op == "o1_mid":
        sents = [s for s in re.split(r"(?<=[.?!])\s+", it["question"].strip()) if s]
        k = it["mid_after"]
        q = " ".join(sents[: k + 1] + [corr] + sents[k + 1:])
        return wrap(q), corr
    if op == "none":  # no event (baseline on the same items)
        return wrap(it["question"]), None
    if op == "o1_endq":
        return wrap(it["question"].strip() + " " + corr), corr
    return wrap(it["question"]) + ("\n" if BARE else "") + corr + "\n", corr


def corr_token_index(tok: Tok, text: str, corr: str) -> int:
    """Index of the first user token whose text span reaches the start of the correction."""
    _, _, pieces = tok.segmented(split_lines(text))
    c0, c = text.index(corr), 0
    for i, p in enumerate(pieces):
        c += len(p)
        if c > c0:
            return i
    raise ValueError("correction not found in token pieces")


def reaction(r: dict, tok: Tok, t_corr: int, new_only: set[str]) -> int | None:
    toks = [(x, t) for x, t in r["tokens"] if x not in (tok.wait, tok.im_end) and t >= t_corr]
    text, ends = "", []
    for x, t in toks:
        text += tok.tk.decode([x], skip_special_tokens=True)
        ends.append((len(text), t))
    for m in NUMRE.finditer(text):
        if m.group(0) in new_only:
            return next(t for e, t in ends if e >= m.end()) - t_corr
    return None


FINAL_MARKS = ("Therefore, the answer is", "Final answer")  # first final-answer line; "Final answer" for
# self-distilled content (R6). R4c outputs on the T7 items never contain "Final answer" (checked 24 Oct).


def tick_of_final(r: dict, tok: Tok) -> int | None:
    ts = [t for t in (tick_of(r, tok, m) for m in FINAL_MARKS) if t is not None]
    return min(ts) if ts else None


def tick_of(r: dict, tok: Tok, pattern: str) -> int | None:
    """Tick of the output token that contains the first character of the first `pattern` occurrence."""
    text, spans = "", []
    for x, t in r["tokens"]:
        if x in (tok.wait, tok.im_end):
            continue
        a = len(text)
        text += tok.tk.decode([x], skip_special_tokens=True)
        spans.append((a, len(text), t))
    i = text.find(pattern)
    if i < 0:
        return None
    return next(t for a, b, t in spans if b > i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["ms", "single"], required=True)
    ap.add_argument("--layout", default="ms_dense")
    ap.add_argument("--op", choices=["o1_mid", "o1_end", "o1_endq", "o3", "plain", "none"], required=True)
    ap.add_argument("--plain_text", choices=["corrected", "o1"], default="corrected")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--o3_msg", choices=["inline", "second"], default="inline",
                    help="o3: correction in the same user message (before its <|im_end|>) or as a second user message "
                         "after the first closed (R4c, render event_msg='second')")
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--bare", action="store_true")
    ap.add_argument("--delta_from", default=None, help="O3-commit: records.jsonl of a no-event pass on the same items; "
                    "per item, the correction arrives --delta ticks after the start of its 'Therefore, the answer is' "
                    "line (items without that line are skipped)")
    ap.add_argument("--device", default="cuda", help="cpu for small tests")
    ap.add_argument("--save_tokens", action="store_true", help="ms: keep the emitted (token, tick) list and the user "
                    "feed ticks in each record (timeline analyses)")
    ap.add_argument("--new_turn", choices=["", "message", "continue"], default="",
                    help="ms: a model that emits <|im_end|> before the input ended: 'message' = a new assistant message "
                         "after the input ends; 'continue' = its <|im_end|> is fed back as <|wait|> (decode.DecodeConfig)")
    ap.add_argument("--only_finished", default=None, help="records.jsonl of a run without --new_turn: evaluate only its "
                    "items whose model finished before the event arrived (T_done < t_corr)")
    a = ap.parse_args()
    global BARE, SECOND
    BARE = a.bare
    SECOND = a.o3_msg == "second" and a.op == "o3"
    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(a.items) if l.strip()]
    items = items[: a.n] if a.n else items
    if a.only_finished:
        fin = set()
        for l in open(a.only_finished):
            r = json.loads(l)
            if r.get("t_corr") is not None and r["latency"].get("T_done") is not None and r["latency"]["T_done"] < r["t_corr"]:
                fin.add(r["id"])
        n_all = len(items)
        items = [it for it in items if it["id"] in fin]
        print(f"[only_finished] {len(items)}/{n_all} items finished before the event", flush=True)
    deltas = None
    if a.delta_from:
        assert a.op == "o3"
        p1 = {json.loads(l)["id"]: json.loads(l) for l in open(a.delta_from)}
        deltas = {k: v["t_therefore"] - v["t_last_input"] + a.delta for k, v in p1.items()
                  if v.get("t_therefore") is not None and v["t_therefore"] - v["t_last_input"] + a.delta > 0}
        n_all = len(items)
        items = [it for it in items if it["id"] in deltas]
        print(f"[o3-commit] {len(items)}/{n_all} items have a final line in the first pass", flush=True)
    dev = torch.device(a.device)
    dt = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    from transformers import AutoTokenizer
    t0 = time.time()
    if a.kind == "ms":
        assert a.op != "plain"
        model = load_ms_model(a.model, dtype=dt).to(dev).eval()
        tok = Tok(AutoTokenizer.from_pretrained(a.model, **rtpaths.hf_kwargs(a.model)), add_wait=True)
        texts = [user_text(it, a.op) for it in items]
        arrs = [DelayedTail(a.rho, deltas[it["id"]] if deltas else a.delta) if a.op == "o3"
                else Arrival("constant", a.rho, seed=i) for i, it in enumerate(items)]
        ditems = [dict(user_text=p, arrival=ar) for (p, _), ar in zip(texts, arrs)]
        if SECOND:  # o3: the correction is a second user message after the first one closed
            texts = [(wrap(it["question"]), c) for it, (_, c) in zip(items, texts)]
            ditems = [dict(user_text=p, user_text2=c, t2_delta=deltas[it["id"]] if deltas else a.delta,
                           arrival=Arrival("constant", a.rho)) for it, (p, c) in zip(items, texts)]
        res = decode_ms(model, tok, ditems,
                        DecodeConfig(layout=a.layout, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size,
                                     progress=True, new_turn=a.new_turn))
        dec = lambda ids: tok.tk.decode(ids, skip_special_tokens=True)  # noqa: E731
    else:
        model = load_single_model(a.model, dtype=dt).to(dev).eval()
        tk = AutoTokenizer.from_pretrained(a.model, **rtpaths.hf_kwargs(a.model))
        if a.op == "plain" and a.plain_text == "corrected":
            prompts = [math_prompt(it["question_corrected"], think_mode="auto", gsm8k=True) for it in items]
        else:  # the full O1 text (end or mid), read at once
            prompts = [user_text(it, a.op if a.op.startswith("o1") or a.op == "none" else "o1_end")[0]
                       for it in items]
        res = generate_single(model, tk, prompts, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
        dec = lambda ids: tk.decode(ids, skip_special_tokens=True)  # noqa: E731
    wall = time.time() - t0

    agg = dict(n=len(items), ok=0, stale=0, committed_before=0, reacted=0, react=[], gen=[], truncated=0)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for i, (it, r) in enumerate(zip(items, res)):
            s = score("gsm8k", r["text"], it["gold_new"])
            stale = verify_answer(r["text"], it["gold_orig"])[0] and not s["ok"]
            rec = dict(id=it["id"], ok=s["ok"], stale=stale, pred=s["pred"], truncated=bool(r["truncated"]))
            if a.kind == "ms":
                L = ms_latency(r, dec, tok.wait, tok.im_end)
                p, corr = texts[i]
                if corr is None:
                    t_corr = rt = None
                    committed_before = False
                elif SECOND:  # first content token of message 2 (after message 1, its <|im_end|> and the head)
                    n1 = len(tok.segmented(split_lines(p))[0])
                    t_corr = r["user_feed_ticks"][n1 + 1 + len(tok.head("user"))]
                    rt = reaction(r, tok, t_corr, set(it["new_only"]) | {str(it["N2"])})
                    committed_before = L.get("T_commit") is not None and L["T_commit"] < t_corr
                else:
                    t_corr = r["user_feed_ticks"][corr_token_index(tok, p, corr)]
                    rt = reaction(r, tok, t_corr, set(it["new_only"]) | {str(it["N2"])})  # first use of N2 / new value
                    committed_before = L.get("T_commit") is not None and L["T_commit"] < t_corr
                _, _, pieces = tok.segmented(split_lines(p))
                n_before = corr_token_index(tok, p, corr) if corr is not None and not SECOND else len(pieces)
                rec.update(t_therefore=tick_of_final(r, tok),
                           t_last_input=r["user_feed_ticks"][n_before - 1],
                           committed_final_before=(lambda tt: tt is not None and t_corr is not None and tt < t_corr)(
                               tick_of_final(r, tok)))
                rec.update(t_corr=t_corr, reaction=rt, committed_before=committed_before, latency=L,
                           new_turn_at=r.get("new_turn_at"),
                           **(dict(tokens=r["tokens"], user_feed_ticks=r["user_feed_ticks"]) if a.save_tokens else {}),
                           n_gen=len([x for x, _ in r["tokens"] if x not in (tok.wait, tok.im_end)]))
                agg["committed_before"] += committed_before
                if rt is not None:
                    agg["reacted"] += 1
                    agg["react"].append(rt)
            else:
                L = single_latency(r["prompt_tokens"], r["ids"], dec)
                rec.update(latency=L, n_gen=r["n_tokens"])
            agg["ok"] += s["ok"]
            agg["stale"] += stale
            agg["truncated"] += rec["truncated"]
            agg["gen"].append(rec["n_gen"])
            f.write(json.dumps(dict(rec, text=r["text"])) + "\n")
    n = agg["n"]
    rs = sorted(agg["react"])
    summ = dict(model=a.model, kind=a.kind, layout=a.layout if a.kind == "ms" else "single", op=a.op,
                plain_text=a.plain_text if a.kind == "single" else None, delta=a.delta, rho=a.rho, n=n,
                acc_new=100 * agg["ok"] / n, stale=100 * agg["stale"] / n, truncated=agg["truncated"],
                committed_before_correction=100 * agg["committed_before"] / n if a.kind == "ms" else None,
                reacted=100 * agg["reacted"] / n if a.kind == "ms" else None,
                reaction_median=rs[len(rs) // 2] if rs else None,
                reaction_mean=sum(rs) / len(rs) if rs else None,
                mean_gen_tokens=sum(agg["gen"]) / n, wall_seconds=wall, dtype=a.dtype)
    if a.kind == "single":  # restart baseline: tokens generated until the answer commit on this prompt
        cs = [json.loads(l)["latency"].get("T_commit") for l in open(os.path.join(a.out, "records.jsonl"))]
        cs = [c for c in cs if c is not None]
        summ["commit_tokens_mean"] = sum(cs) / len(cs) if cs else None
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
