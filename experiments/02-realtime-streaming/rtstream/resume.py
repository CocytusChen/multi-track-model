"""Resume-from-point regeneration: repair an episode causally instead of rerunning a
whole task. Keep a raw episode up to a cut step t, rebuild the teacher's state exactly as it was at t, and continue
with the normal event driver and the open teacher from t, with code / cue overrides active from t.

How the state is rebuilt: forced replay. The episode is rebuilt from its spec (same arrivals, same sample seed, same
completeness labels) and the normal driver (Teacher.advance / absorb / decide) runs from the start; until t every
generation request is answered from the raw stream instead of the model: the model tokens the raw episode wrote next
for that request (plus one token that the driver never writes when the raw segment was cut, so cuts, <now> checks and
the thinking cap act exactly as in the original), or the stop token when the raw stream closes the segment. The
driver is deterministic given these outputs, so its whole state at t (parts, pending text, flags, request counter
and hence the sampling seeds) is the original one. Checked: the rebuilt timeline must equal the raw prefix token by
token (ids, roles, steps, kinds); a mismatch fails the replay (replay_mismatch) and the episode is regenerated in full.

From the first request issued at or after t (resume_t: a request boundary at or after the requested cut, so raw
tokens between the cut and that boundary, which were generated from input delivered before the cut, are kept), the
real model generates. Overrides are switched on for the episode when its clock reaches the cut, before the driver
decides at that step (e.overrides, read by Teacher.ready / Teacher.prompt):
  corrval    the correction-value re-prompt
  earlycue   the restart cue after an early opening that the user stopped by finishing the request
  open_at_cut   open exactly at the cut and cue the reply after a user interruption
Resampling: a rejected resumed episode is resumed again from the same cut with a new sampling seed after the cut, up to
--resamples times; then the spec is regenerated in full with the overrides (fallback, counted).
Open-at-cut episodes are scored on the final reply and dropped after exhausting retries.
Each output episode records resume=dict(cut, t, overrides, attempt, kept_tokens, fallback).
Usage (vLLM venv, settings of the run being repaired, e.g. RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_ARM=A ...):
  python -m rtstream.resume --jobs JOBS.jsonl --out DIR [--teacher PATH] [--resamples 3] [--replay_only]
  JOBS.jsonl: one line per episode: {"raw": RAW_EPISODES.jsonl, "id": spec id, "round": r, "cut": step,
              "overrides": ["corrval"]}. --replay_only: no model; replay every job to the end (cut = infinity) and check
              that the raw episode is reproduced exactly (the state-reconstruction test).
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
from bisect import bisect_left
import collections
import json
import os
import time
from unittest.mock import patch
import zlib

from . import teacher as T_mod
from .format import Ids, extend_tokenizer
from .p2_build import BASE, dump, episode
from .stable_tok import StableTokenizer
from .jsonl_io import open_jsonl


def load_job_raws(jobs):
    wanted = collections.defaultdict(set)
    for j in jobs:
        key = j["id"], j.get("round", 0), j.get("cand")
        for path in {j["raw"], j.get("fallback_raw", j["raw"])}:
            wanted[path].add(key)
    raw = {}
    for path, keys in wanted.items():
        with open_jsonl(path) as stream:
            for d in map(json.loads, stream):
                sp = d["spec"]
                for key in {(sp["id"], sp.get("round", 0), sp.get("cand", 0)),
                            (sp["id"], sp.get("round", 0), None)} & keys:
                    raw[path, key] = d
    result = []
    for j in jobs:
        key = j["id"], j.get("round", 0), j.get("cand")
        selected = raw.get((j["raw"], key))
        fallback = raw.get((j.get("fallback_raw"), key))
        if fallback is not None and (selected is None or any(
                selected["spec"].get(k) != fallback["spec"].get(k)
                for k in ("text", "events", "kind", "seed", "asr_noise"))):
            selected = fallback
        if selected is None:
            raise ValueError(f"{j['raw']}: missing resume source {key}")
        result.append(selected)
    return result


class Source:
    """The raw stream as the model's output until the cut."""

    def __init__(self, raw, cut, I):
        self.raw, self.cut, self.I = raw, cut, I
        self.live = False
        self.mismatch = None

    def check_prefix(self, e) -> bool:
        tl, r = e.m.tl, self.raw
        n = len(tl.ids)
        e._pad()
        ok = (tl.ids == r["ids"][:n] and tl.roles == r["roles"][:n] and tl.clock_at == r["clock_at"][:n]
              and [k for k in e.kinds[:n]] == r["kinds"][:n])
        if not ok and self.mismatch is None:
            j = next((i for i in range(min(n, len(r["ids"]))) if tl.ids[i] != r["ids"][i] or tl.clock_at[i] != r["clock_at"][i]
                      or tl.roles[i] != r["roles"][i]), min(n, len(r["ids"])))
            self.mismatch = j
        return ok

    def output(self, e, mode):
        """(ids, stopped) the raw episode produced for the request the driver is about to issue."""
        I, r = self.I, self.raw
        ids, roles, kinds = r["ids"], r["roles"], r["kinds"]
        L = len(e.m.tl.ids)
        j = L
        if e.probe:
            if j < len(ids) and roles[j] == "model" and ids[j] == I.t:
                j += 1                                     # absorb writes [t] before the probe's content
            else:
                return [T_mod.THINK_CLOSE], True           # an empty probe: the rule picked the marker instead
        out = []
        while j < len(ids):
            if roles[j] == "model" and kinds[j] == mode:
                out.append(ids[j])
                j += 1
            elif roles[j] != "model" and ids[j] in I.now_s.values():
                j += 1                                     # a <now> check point inserted inside the thought
            else:
                break
        if j < len(ids) and roles[j] == "model" and ids[j] == I.end and kinds[j] == "marker":
            return out + [T_mod.THINK_CLOSE if mode == "think" else T_mod.IM_END], True
        # not closed in the raw stream: one more token, which the driver does not write (the room, a <now> check or the
        # thinking cap stops it first, exactly where the original stopped); a write of it shows up as a mismatch
        return out + [out[-1] if out else self.I.r], False


class ResumeTeacher(T_mod.Teacher):
    @staticmethod
    def think_to_cut(e):
        cut = getattr(e, "force_open_step", None)
        return (getattr(e, "timing_policy", None) == "think_until_open" and e.timing_fresh
                and cut is not None and e.m.tl.clock < cut and e.main_done and e.m.nxt == len(e.m.arrivals))

    def oracle_due(self, e):
        if getattr(e, "timing_fresh", False) and e.force_open_step is not None:
            return False
        return super().oracle_due(e)

    def fold(self, e):
        nonbc, bc = super().fold(e)
        if (nonbc and getattr(e, "timing_absorb", False) and e.m.reply_start is not None
                and getattr(e, "latecons_interrupt", None) is None):
            e.latecons_interrupt = e.m.tl.clock
            e.latecons_pending = e.reply_stopped = True
        return nonbc, bc

    def _activate(self, e, *, deciding=False):
        """Switch the episode to live generation (overrides on) once its clock reaches the cut. Called before every
        decision (decide), since advance() delivers arrivals and decides inside one call (a sleeping model meets the
        cut there), and before every request."""
        src = getattr(e, "src", None)
        if src is None or src.live or e.m.tl.clock < src.cut:
            return
        if getattr(e, "force_open_step", None) is not None and not deciding:
            return
        src.live = True
        e.replay_ok = src.check_prefix(e)
        if getattr(e, "force_open_step", None) is not None:
            e.replay_ok &= len(e.m.tl.ids) >= bisect_left(src.raw["clock_at"], src.cut)
        e.resume_t = e.m.tl.clock
        e.kept_tokens = len(e.m.tl.ids)
        e.overrides = set(e.want_overrides)
        if "corrcase" in e.overrides:
            e.corr_case = corr_case(e, self.tok, self.I)
        if getattr(self, "case_only", False):
            e.m.done = True                            # --case_only: stop at the cut
        if e.attempt:
            e.sample_seed = zlib.crc32(f"resume|{e.spec['id']}|{e.spec.get('round', 0)}|{e.attempt}".encode()) % (1 << 30)
        if not e.replay_ok:
            e.m.done = True                            # the state could not be rebuilt: regenerate in full

    def decide(self, e, nonbc, bc):
        self._activate(e, deciding=True)
        if e.m.done:
            return [], None, False                     # stopped at the cut (case_only, or a replay mismatch)
        cut = getattr(e, "force_open_step", None)
        if cut is not None and e.m.tl.clock >= cut:
            e.force_open_step = None
            timing = getattr(e, "timing_policy", None)
            if e.m.tl.clock != cut or e.m.reply_start is not None or (e.main_done and not timing):
                e.m.done = True
                return [], None, False
            e.m.wake_now()
            e.latecons_open = not timing or e.timing_absorb
            e.after_rule, e.cap = False, None
            if T_mod.V4:
                if timing and e.main_done:
                    e.open_at = cut
                    e.thinking_at_open = e.m.seg == self.I.t and e.cur is not None and not e.cur.think_closed
                return self.open_v4(e, "open_at_cut")
            if T_mod.V2:
                return self.open_v2(e, "open_at_cut")
            return [self.I.r], "reply", False
        markers, mode, probe = super().decide(e, nonbc, bc)
        if self.think_to_cut(e) and mode is None and markers and self.I.sleep_ticks(markers[0]) is not None:
            if e.cur is None or e.pending.strip():
                return [self.I.t], "think", True
            e.cur.think_closed = False
            return [self.I.t], "think", False
        return markers, mode, probe

    def run_resume(self, eps, think_params, reply_params, log_every=20):
        t0 = time.time()

        for e in eps:
            self._activate(e)
            self.advance(e)
        while True:
            act = []
            for e in eps:
                if e.m.done or e.gen is None:
                    continue
                room = self._room(e)
                if room <= 0:
                    e.gen, e.probe = None, False
                    self._activate(e)
                    self.advance(e)
                    continue
                e.room = room
                act.append(e)
            act = [e for e in act if not e.m.done and e.gen is not None and e.room > 0]
            if not act:
                if any(not e.m.done and e.gen is not None for e in eps):
                    continue
                break
            live, prompts, params = [], [], []
            replayed = []
            for e in act:
                self._activate(e)
                if e.m.done:
                    continue
                budget = e.room
                if T_mod.V2:
                    if e.bstage is not None:
                        e.gen = "think" if e.bstage in ("think", "fplan") else "reply"
                        cap = {"say": T_mod.B_SAY, "think": T_mod.B_CHUNK, "fseg": T_mod.FSEG_MAX,
                               "fplan": T_mod.FPLAN_TOK}.get(e.bstage)
                        cap = None if cap is None else cap - e.bwritten
                    elif e.after_rule:
                        cap = ((T_mod.THINK_AFTER or T_mod.A_THINK_AFTER_RULE) if T_mod.V4 else T_mod.A_THINK_AFTER_RULE) - e.bwritten
                    elif T_mod.THINK_SEG and e.gen == "think":
                        cap = max(1, T_mod.THINK_SEG - e.seg_written)
                    else:
                        cap = None
                    if cap is not None:
                        budget = max(1, min(budget, cap))
                e.n_req += 1
                if not e.src.live:
                    if not e.src.check_prefix(e):
                        e.replay_ok = False
                        e.m.done = True
                        continue
                    ids, stopped = e.src.output(e, e.gen)
                    content = [t for t in ids if t not in (T_mod.THINK_CLOSE, T_mod.IM_END)]
                    if not stopped:
                        content = content[:-1]                 # the placeholder
                    if len(content) >= budget:
                        ids, stopped = content[:budget], False # the original request ended at its token budget
                    replayed.append((e, ids, stopped))
                    e.cue_this, e.cue_pending = e.cue_pending, False
                    continue
                from vllm import SamplingParams

                # (ack5, ⑤): the first reply request after the remark is the constrained acknowledgement
                e.ack_this = ("ack5" in getattr(e, "overrides", ()) and e.gen == "reply" and not getattr(e, "ack_done", False)
                              and (e.event_turn or e.resume))
                if e.ack_this:
                    budget = min(budget, T_mod.ACK5_CAP)
                # (ack4, ④): the ack first (constrained), then the unfinished answer continued as a prefix
                e.ack4_this = None
                if "ack4" in getattr(e, "overrides", ()) and e.gen == "reply":
                    st = getattr(e, "ack4_stage", None)
                    if st is None and (e.event_turn or e.resume):
                        e.ack4_this = "ack"
                        budget = min(budget, T_mod.ACK5_CAP)
                    elif st == "cont":
                        e.ack4_this = "cont"
                kw = think_params if e.gen == "think" else reply_params
                stop = [T_mod.THINK_CLOSE] if e.gen == "think" else [T_mod.IM_END]
                seed = (e.sample_seed * 1_000_003 + e.n_req) % (1 << 31)
                hold = e.gen == "think" and self.think_to_cut(e)
                params.append(SamplingParams(max_tokens=budget, stop_token_ids=stop, detokenize=False,
                                             seed=seed, **({"min_tokens": budget} if hold else {}), **kw))
                if e.bstage == "fplan":
                    params[-1] = SamplingParams(max_tokens=budget, stop_token_ids=[T_mod.IM_END], detokenize=False,
                                                seed=seed, **kw)
                    prompts.append(self.prompt_plan(e))
                else:
                    prompts.append(self.prompt_ack5(e) if e.ack_this else self.prompt_ack4(e) if e.ack4_this == "ack"
                                   else self.prompt_cont4(e) if e.ack4_this == "cont" else self.prompt(e, e.gen))
                e.cue_this, e.cue_pending = e.cue_pending, False
                live.append(e)
            outs = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
            self.stats["rounds"] += 1
            self.stats["requests"] += len(live)
            results = [(e, list(o.outputs[0].token_ids), o.outputs[0].finish_reason == "stop") for e, o in zip(live, outs)]
            results += replayed
            for e, ids, stopped in results:
                self.stats["gen_tokens"] += len(ids) if e.src.live else 0
                mode, e.gen = e.gen, None
                n0 = sum(1 for k in e.kinds if k == "think")
                i0 = len(e.kinds)
                backlog = (e.m.tl.clock - e.pending_since) / T_mod.R_TOK if e.pending_since is not None else 0.0
                if T_mod.V2 and mode == "reply" and e.bstage in ("say", "final", "fseg") and e.cur is not None \
                        and e.cur.reply and not e.bwritten and ids and not self.tok.decode([ids[0]])[:1].isspace():
                    ids = self.space + ids
                if getattr(e, "ack_this", False) and e.src.live:
                    # ack5: cut at the first sentence end within the cap; none -> rejected (never cut mid-sentence); the
                    # reply closes there and the episode ends
                    e.ack_this, e.ack_done = False, True
                    e.ack_raw = self.tok.decode([t for t in ids if t not in (T_mod.THINK_CLOSE, T_mod.IM_END)])
                    n = ack_cut(self.tok, [t for t in ids if t not in (T_mod.THINK_CLOSE, T_mod.IM_END)])
                    e.ack_start = e.m.tl.clock
                    if n is None:
                        e.ack_fail = "no_sentence_end"
                        e.m.done = True
                        continue
                    self.absorb(e, mode, [t for t in ids if t not in (T_mod.THINK_CLOSE, T_mod.IM_END)][:n], True)
                    e._pad()
                    e.m.done = True
                    continue
                if getattr(e, "ack4_this", None) == "ack" and e.src.live:
                    e.ack4_this = None
                    body = [t for t in ids if t not in (T_mod.THINK_CLOSE, T_mod.IM_END)]
                    e.ack_raw = self.tok.decode(body)
                    e.ack_start = e.m.tl.clock
                    n = ack_cut(self.tok, body)
                    if n is None:
                        e.ack_fail = "no_sentence_end"
                        e.m.done = True
                        continue
                    ack = body[:n]
                    if ack and not self.tok.decode([ack[0]])[:1].isspace():
                        ack = self.space + ack
                    e.ack4_stage = "cont"
                    ids, stopped = ack, False                      # the reply goes on: the continuation follows
                elif getattr(e, "ack4_this", None) == "cont" and e.src.live:
                    e.ack4_this = None
                    if stopped:
                        e.ack4_stage = "done"
                self.absorb(e, mode, ids, stopped)
                if mode == "think":
                    e._pad()
                    new = [e.m.tl.ids[i] for i in range(i0, len(e.kinds)) if e.kinds[i] == "think"]
                    e.seg_log.append(dict(step=e.m.tl.clock, budget_words=e.cur_budget,
                                          written=sum(1 for k in e.kinds if k == "think") - n0, closed=stopped,
                                          backlog_s=backlog, **(dict(cue=getattr(e, "cue_this", False),
                                                                     head=self.tok.decode(new[:40])) if T_mod.V2 else {})))
                if not e.m.done and e.gen is None:
                    self._activate(e)
                    self.advance(e)
            if log_every and self.stats["rounds"] % log_every == 0:
                print(f"round {self.stats['rounds']}: {sum(e.m.done for e in eps)}/{len(eps)} done, {len(live)} live "
                      f"requests, {self.stats['gen_tokens']} tokens, {time.time() - t0:.0f} s", flush=True)
        self.stats["wall"] += time.time() - t0
        for e in eps:
            e._pad()
        return eps


def ack_cut(tok, ids):
    """ack5: the number of tokens up to and including the first sentence end (. ! ? and closing quotes / brackets), or
    None; a "." between digits (3.5) is not a sentence end."""
    import re
    for k in range(1, len(ids) + 1):
        t = tok.decode(ids[:k])
        if re.search(r"[.!?][\"')\]]*\s*$", t):
            nxt = tok.decode(ids[k:k + 1]) if k < len(ids) else ""
            if re.search(r"\d\.\s*$", t) and nxt[:1].isdigit():
                continue
            return k
    return None


def corr_case(e, tok, I) -> int:
    """The user, 21 Nov (graded transition): from the current thought up to the cut (thinking since the last thought
    boundary, i.e. the last closing [/] or reply token): 1 = the old value has not been written, 2 = it has been
    written but nothing derived from it, 3 = a result derived from it is there (the old answer gold_old, or an "="
    / an operation word in a sentence with the old value)."""
    import re
    ids, kinds = e.m.tl.ids, e.kinds
    j = len(ids) - 1
    while j >= 0 and not ((ids[j] == I.end and kinds[j] == "marker") or kinds[j] == "reply"):
        j -= 1
    th = tok.decode([t for t, k in zip(ids[j + 1:], kinds[j + 1:]) if k == "think"])
    def num(x):
        x = str(x)
        x = x[:-2] if x.endswith(".0") else x
        return r"(?<![\d.,])" + re.escape(x) + r"(?![\d])"
    old, gold_old = e.spec.get("N"), e.spec.get("gold_old")
    if old is None or not re.search(num(old), th):
        return 1
    if gold_old is not None and re.search(num(gold_old), th):
        return 3
    derive = re.compile(num(old) + r".{0,100}?(?:=|\b(?:leaving|left|remain\w*|total\w*|that'?s|which is|gives?|"
                        r"makes?|equals?|comes to|results? in|so (?:the|that|it|there)\b[^.?!]{0,40}?\bis)\b)\s*\$?(\d[\d,.]*)")
    for sent in re.split(r"(?<=[.!?])\s+", th):
        if not re.search(num(old), sent):
            continue
        if re.search(r"=|\b(?:times|divided by|plus|minus|multipl\w+|subtract\w*|add\w*)\b|[×÷*/+-]\s*\d", sent):
            return 3
        m = derive.search(sent)
        if m and m.group(1).rstrip(".,") != str(old).rstrip("0").rstrip(".") and m.group(1).rstrip(".,") != str(old):
            return 3                                       # a result derived in words ("$40, paid back $20, leaving $20")
    return 2


ACK_RE = None


def ack20(d, kept, tok) -> bool:
    """The first 20 model tokens (thinking or reply) after the kept prefix use the new value or acknowledge a change."""
    import re
    global ACK_RE
    if ACK_RE is None:
        ACK_RE = re.compile(r"\b(?:correct(?:ed|ion|ing)?|instead|chang(?:e|ed|es|ing)|updat(?:e|ed|ing)|meant|start over|"
                            r"re-?calculat\w*|re-?do|new (?:number|value|amount)|mistake|replac\w*|typo|adjust\w*)\b", re.I)
    n2 = str(d["spec"]["N2"])
    n2 = n2[:-2] if n2.endswith(".0") else n2
    toks = [t for t, r, k in zip(d["ids"][kept:], d["roles"][kept:], d["kinds"][kept:]) if r == "model" and k in ("think", "reply")][:20]
    txt = tok.decode(toks)
    return bool(re.search(r"(?<![\d.,])" + re.escape(n2) + r"(?![\d])", txt) or ACK_RE.search(txt))


def build(raw, cut, overrides, attempt, tok, I, stok, seed=13, *, timing=None, fresh=False):
    sp = dict(raw["spec"])
    e = episode(sp, tok, I, stok)
    e.spec = dict(e.spec, round=sp.get("round", 0), cand=sp.get("cand", 0))
    e.sample_seed = zlib.crc32(f"{sp['id']}|{seed}|{sp.get('round', 0)}|{sp.get('cand', 0)}".encode()) % (1 << 30)
    if T_mod.V3 and raw.get("sem") is not None:
        for j, lab in enumerate(raw["sem"]):
            e.sem[(0, j)] = tuple(lab)
    e.src = Source(raw, cut, I)
    e.want_overrides = tuple(overrides)
    if "open_at_cut" in e.want_overrides:
        e.force_open_step = cut
    e.timing_policy, e.timing_absorb, e.timing_fresh = timing, timing == "absorb", fresh
    if fresh:
        e.src.live = True
        e.resume_t, e.kept_tokens = cut, 0
        e.overrides = set(overrides)
        e.sample_seed = zlib.crc32(f"timing|{sp['id']}|{seed}|{attempt}".encode()) % (1 << 30)
    e.attempt = attempt
    e.replay_ok = True
    return e


def thinking_before_open(episode, marker, cut):
    return any(i > 0 and episode["kinds"][i - 1] == "think" and episode["roles"][i - 1] == "model"
               and episode["clock_at"][i - 1] == cut - 1
               for i, (token, role, clock) in enumerate(zip(episode["ids"], episode["roles"], episode["clock_at"],
                                                            strict=True))
               if token == marker and role == "model" and clock == cut)


def needs_full_render(job, raw, marker):
    treatment = job.get("timing_policy")
    old, cut = raw.get("reply_start"), job["cut"]
    return bool(treatment and old is not None and old < cut) or (
        treatment == "think_until_open" and not thinking_before_open(raw, marker, cut))


def timing_accept(raw, cleaned, tok, treatment):
    """Keep the forced opening and a clean, content-correct final response."""
    from . import p2_filter
    from analysis.exp02.p3v3_mix_export import mix_reject
    from analysis.exp02.timing_policy import opening_clocks

    marker = tok.convert_tokens_to_ids("<|rt_r|>")
    if not cleaned or not cleaned["done"] or cleaned["overlong"]:
        return "clean_dropped_or_unfinished", {}
    opens = opening_clocks(cleaned, marker)
    cut = raw["resume"]["cut"]
    if not opens or opens[0] != cut or raw.get("reply_start") != cut:
        return "missed_cut", {}
    if treatment == "think_until_open" and not all(thinking_before_open(ep, marker, cut) for ep in (raw, cleaned)):
        return "missing_thought_at_cut", {}
    sp = cleaned["spec"]
    if treatment == "absorb" and sp.get("constraints"):
        # B16 scores the closed reply after the final main delivery.
        return latecons_accept(raw, cleaned, tok)
    if not p2_filter.accept(cleaned, tok):
        return p2_filter.reject_reason(cleaned, tok) or "answer_or_constraints", {}
    if treatment == "absorb" and not any(o > cut for o in opens):
        return "no_absorbed_reply", {}
    return mix_reject(cleaned, tok, "arm_s", True), {}


def latecons_accept(raw, cleaned, tok):
    """Score only the closed final reply after all main input has arrived."""
    from . import p2_filter, sentsplit

    meta = raw["resume"]
    if raw.get("reply_start") != meta["cut"] or meta["t"] != meta["cut"]:
        return "missed_cut", {}
    if meta["interrupted_at"] is None:
        return "opening_not_interrupted", {}
    if cleaned is None:
        return "clean_dropped", {}
    if not cleaned["done"] or cleaned["overlong"]:
        return "unfinished_or_overlong", {}
    if cleaned.get("reply_start") != meta["cut"]:
        return "clean_moved_cut", {}
    sp = cleaned["spec"]
    if sp["task"] != "dolly" or not sp.get("constraints"):
        return "missing_constraints", {}

    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    end_id = tok.convert_tokens_to_ids("<|rt_end|>")
    end_input = cleaned.get("input_end")
    start = max((i for i, (t, role, clock) in enumerate(zip(cleaned["ids"], cleaned["roles"], cleaned["clock_at"]))
                 if t == r_id and role == "model" and end_input is not None and clock >= end_input), default=-1)
    if start < 0:
        return "no_final_reply", {}
    end = next((i for i in range(start + 1, len(cleaned["ids"]))
                if cleaned["ids"][i] == end_id and cleaned["roles"][i] == "model"), None)
    if end is None:
        return "no_final_reply", {}
    final = tok.decode([t for t, k in zip(cleaned["ids"][start + 1:end], cleaned["kinds"][start + 1:end])
                        if k == "reply"])
    if not final.strip():
        return "no_final_reply", {}

    from langdetect import DetectorFactory
    from smodel.sb_general import check

    with patch.object(DetectorFactory, "seed", 0):
        result = check(sp, final)
    details = dict(strict_each=result["each"])
    if not result["all"]:
        return "ifeval_strict", details
    if why := p2_filter.reject_reason(cleaned, tok):
        return why, details
    from analysis.exp02.p3v3_mix_export import mix_reject

    if why := mix_reject(cleaned, tok, "arm_s", True):
        return why, details

    segments = p2_filter.reply_segments(raw, tok)
    if not segments or not segments[0]:
        return "empty_opening", details
    sentences = sentsplit.split(tok.decode(segments[0]))
    first = sentences[0] if sentences and sentsplit.prefix_complete(sentences[0]) else None
    normalize = lambda s: " ".join(s.casefold().split())
    restarted = first is not None and any(normalize(first) == normalize(s) for s in sentsplit.split(final))
    details.update(response="restarted" if restarted else "continued", opening_sentence_complete=first is not None)
    return None, details


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=13, help="the build's --seed (sample seeds)")
    ap.add_argument("--resamples", type=int, default=3)
    ap.add_argument("--ack20", action="store_true", help="corrections: also resample from the cut unless "
                    "the first 20 model tokens after it use the new value or acknowledge the change")
    ap.add_argument("--nullack_check", action="store_true", help="d2 repair: a resumed null episode must "
                    "also pass reject_rules.nullack_check (no restart / re-answer; after a finished reply one short sentence)")
    ap.add_argument("--ack5_check", action="store_true", help="d2 repair v2 (override ack5): accept a resumed "
                    "episode by p2_filter.reject_reason plus reject_rules.ack5_check (the answer before the remark; one "
                    "sentence after it), not by accept's answer check on the whole reply")
    ap.add_argument("--ack4_check", action="store_true", help="d2 repair ④ (override ack4): accept = "
                    "p2_filter.accept (the continuation finishes the answer, the answer equals the reference) and an ack "
                    "was written, and d2 incl. the restart marker does not fire")
    ap.add_argument("--ack_check", action="store_true", help="d2 repair: per job, --ack5_check for an ack5 "
                    "override and --ack4_check for an ack4 override")
    ap.add_argument("--no_fallback", action="store_true", help="d2 repair: no full regeneration; an "
                    "episode still rejected after --resamples (or a replay mismatch) is counted unrepaired and cut")
    ap.add_argument("--replay_only", action="store_true")
    ap.add_argument("--case_only", action="store_true", help="no model: replay each job to its cut and report the "
                    "graded-transition case (corrcase) found there")
    ap.add_argument("--once", action="store_true", help="unit test: resume once per job (no cleaning, resampling or "
                    "fallback) and compare the continuation after the cut with the raw stream")
    ap.add_argument("--job-shard", type=int, default=0)
    ap.add_argument("--job-shards", type=int, default=1)
    a = ap.parse_args()
    S = rtpaths.root()
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL", f"{S}/runs/rt_base_markers")))
    I = Ids.of(tok)
    stok = StableTokenizer(tok)
    if not 0 <= a.job_shard < a.job_shards:
        ap.error("--job-shard must be in [0, --job-shards)")
    jobs = [json.loads(l) for l in open(a.jobs)][a.job_shard::a.job_shards]
    os.makedirs(a.out, exist_ok=True)
    raws = load_job_raws(jobs)
    if a.replay_only or a.case_only:
        # the state-reconstruction test: replay to the end, no model; the raw episode must be reproduced exactly
        Tc = ResumeTeacher.__new__(ResumeTeacher)
        Tc.tok, Tc.I = tok, I
        Tc.kc, Tc.kc_i = T_mod.kc_table(), T_mod.kc_interject_table()
        Tc.kc_form = {k: T_mod.kc_table(k) for k in ("speech", "typing", "paste")}
        Tc.space = tok.encode(" ", add_special_tokens=False)
        Tc.stats = dict(rounds=0, requests=0, gen_tokens=0, wall=0.0)
        Tc.llm = None
        Tc.case_only = a.case_only
        eps = [build(r, j["cut"] if a.case_only else float("inf"), j.get("overrides", []) if a.case_only else (), 0, tok, I,
                     stok, a.seed) for j, r in zip(jobs, raws)]
        for e in eps:
            if T_mod.V4:
                Tc.choose_early(e)
        Tc.run_resume(eps, {}, {})
        if a.case_only:
            rows = [dict(id=e.spec["id"], cut=j["cut"], t=getattr(e, "resume_t", None), case=getattr(e, "corr_case", None),
                         replay_ok=e.replay_ok) for j, e in zip(jobs, eps)]
            summ = dict(collections.Counter(str(x["case"]) for x in rows), replay_ok=sum(x["replay_ok"] for x in rows))
            if any(j.get("timing_policy") == "think_until_open" for j in jobs):
                for j, r, row in zip(jobs, raws, rows):
                    if j.get("timing_policy") != "think_until_open":
                        continue
                    old = r.get("reply_start")
                    row.update(export_id=j["export_id"], raw_open=old,
                               usable_replay=row["replay_ok"] and row["t"] == j["cut"]
                               and not needs_full_render(j, r, I.r))
                summ["usable_think_replay"] = sum(row.get("usable_replay", False) for row in rows)
            json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, "cases.json"), "w"), indent=1)
            print(json.dumps(summ))
            return
        c = collections.Counter()
        c["examples"] = []
        for e, r in zip(eps, raws):
            d = dump(e, tok)
            same = d["ids"] == r["ids"] and d["clock_at"] == r["clock_at"] and d["roles"] == r["roles"] and d["kinds"] == r["kinds"]
            c["episodes"] += 1
            c["identical"] += same
            if not same:
                c["first_mismatch_at_" + ("prefix" if e.src.mismatch is not None else "end")] += 1
                n = min(len(d["ids"]), len(r["ids"]))
                j = next((i for i in range(n) if d["ids"][i] != r["ids"][i] or d["clock_at"][i] != r["clock_at"][i]
                          or d["roles"][i] != r["roles"][i] or d["kinds"][i] != r["kinds"][i]), n)
                show = lambda x: [(x["clock_at"][i], x["roles"][i][0], (x["kinds"][i] or "-")[:2], tok.decode([x["ids"][i]]))
                                  for i in range(max(0, j - 4), min(len(x["ids"]), j + 4))]
                c["examples"].append(dict(id=r["spec"]["id"], round=r["spec"].get("round", 0), at=j,
                                                         len_raw=len(r["ids"]), len_replay=len(d["ids"]),
                                                         raw=show(r), replay=show(d)))
        json.dump(dict(c), open(os.path.join(a.out, "replay_test.json"), "w"), indent=1)
        print(json.dumps(dict(c)))
        return
    from .p2_clean import clean_one
    from .p2_filter import accept
    Tc = ResumeTeacher(a.teacher or BASE, tok, I, gpu_mem=a.gpu_mem, seed=a.seed)
    if a.once:
        eps = [build(r, j["cut"], j.get("overrides", []), 0, tok, I, stok, a.seed) for j, r in zip(jobs, raws)]
        for e in eps:
            if T_mod.V4:
                Tc.choose_early(e)
        Tc.run_resume(eps, dict(temperature=0.6, top_p=0.95, top_k=20), dict(temperature=0.7, top_p=0.8, top_k=20))
        c = collections.Counter()
        rows = []
        for j, r, e in zip(jobs, raws, eps):
            d = dump(e, tok)
            k = getattr(e, "kept_tokens", 0)
            n = min(len(d["ids"]), len(r["ids"]))
            div = next((i for i in range(n) if d["ids"][i] != r["ids"][i] or d["clock_at"][i] != r["clock_at"][i]), n)
            same = d["ids"] == r["ids"] and d["clock_at"] == r["clock_at"]
            c["jobs"] += 1
            c["replay_ok"] += e.replay_ok
            c["prefix_unchanged"] += d["ids"][:k] == r["ids"][:k] and d["clock_at"][:k] == r["clock_at"][:k]
            c["continuation_identical"] += same
            rows.append(dict(id=r["spec"]["id"], round=r["spec"].get("round", 0), cut=j["cut"], t=getattr(e, "resume_t", None),
                             kept=k, raw_len=len(r["ids"]), new_len=len(d["ids"]), first_divergence=div,
                             matched_after_cut=div - k, identical=same))
        json.dump(dict(summary=dict(c), rows=rows), open(os.path.join(a.out, "once_test.json"), "w"), indent=1)
        print(json.dumps(dict(c)))
        return
    f = open(os.path.join(a.out, "episodes.jsonl"), "w")
    n_latecons = sum("open_at_cut" in j.get("overrides", ()) for j in jobs)
    accepted_latecons = open(os.path.join(a.out, "accepted.jsonl"), "w") if n_latecons else None
    latecons_stats, latecons_rejections, latecons_retries = (collections.Counter() for _ in range(3))
    timing_jobs = {}
    todo = [(j, r, 0, needs_full_render(j, r, I.r)) for j, r in zip(jobs, raws)]
    stats = collections.Counter()
    while todo:
        eps = []
        for j, r, att, fb in todo:
            timing = j.get("timing_policy")
            e = build(r, 0 if fb and not timing else j["cut"], j.get("overrides", []),
                      att + (100 if fb else 0), tok, I, stok, a.seed, timing=timing, fresh=bool(timing and fb))
            eps.append(e)
        for e in eps:
            if T_mod.V4:
                Tc.choose_early(e)
        Tc.run_resume(eps, dict(temperature=0.6, top_p=0.95, top_k=20), dict(temperature=0.7, top_p=0.8, top_k=20))
        nxt = []
        for (j, r, att, fb), e in zip(todo, eps):
            latecons = "open_at_cut" in j.get("overrides", ())
            timing = j.get("timing_policy")
            d = dump(e, tok)
            kept = getattr(e, "kept_tokens", 0)
            d["resume"] = dict(case=getattr(e, "corr_case", None), cut=j["cut"] if not fb or timing else 0, t=getattr(e, "resume_t", None), overrides=list(j.get("overrides", [])),
                               attempt=att, kept_tokens=kept, fallback=fb, replay_ok=e.replay_ok,
                               prefix_unchanged=d["ids"][:kept] == r["ids"][:kept] and d["clock_at"][:kept] == r["clock_at"][:kept])
            if latecons:
                latecons_stats["attempts"] += 1
                latecons_stats["resamples"] += att > 0
                d["resume"]["raw"] = j["raw"]
                d["resume"]["interrupted_at"] = getattr(e, "latecons_interrupt", None)
            if timing:
                from langdetect import DetectorFactory

                meta = d["resume"]
                meta.update(timing_policy=timing, export_id=j["export_id"])
                with patch.object(DetectorFactory, "seed", 0):
                    d2 = clean_one(json.loads(json.dumps(d)), tok, I, stok, [])[0] if e.replay_ok else None
                    reject, details = (timing_accept(d, d2, tok, timing) if e.replay_ok
                                       else ("replay_mismatch", {}))
                meta["timing_verdict"] = dict(details, reject=reject)
                timing_jobs[j["export_id"]] = dict(treatment=timing, cut=j["cut"], reject=reject,
                                                   mode="full_forced" if fb else "replay")
                d["accepted_clean"] = reject is None
                f.write(json.dumps(d) + "\n")
                stats.update({"episodes": 1, "accepted" if reject is None else "rejected": 1})
                if reject is None:
                    accepted_latecons.write(json.dumps(dict(d2, resume=meta, accepted_clean=True)) + "\n")
                    latecons_stats["accepted"] += 1
                else:
                    latecons_rejections[reject] += 1
                    if not fb and (not e.replay_ok or reject in ("missed_cut", "missing_thought_at_cut")) and not a.no_fallback:
                        nxt.append((j, r, 0, True))
                    elif att < a.resamples and e.replay_ok:
                        nxt.append((j, r, att + 1, fb))
                    else:
                        stats["unrepaired"] += 1
                        latecons_stats["dropped"] += 1
                continue
            if not e.replay_ok:
                stats["replay_mismatch"] += 1
                if latecons:
                    d["resume"]["latecons"] = dict(reject="replay_mismatch")
                    d["accepted_clean"] = False
                    f.write(json.dumps(d) + "\n")
                    latecons_stats.update(rejected_attempts=1, dropped=1)
                    latecons_rejections["replay_mismatch"] += 1
                    latecons_retries[att] += 1
                    stats.update(episodes=1, rejected=1, unrepaired=1)
                elif not fb and not a.no_fallback:
                    nxt.append((j, r, 0, True))
                continue
            if latecons:
                from langdetect import DetectorFactory

                with patch.object(DetectorFactory, "seed", 0):
                    d2, why, _, _ = clean_one(json.loads(json.dumps(d)), tok, I, stok, [])
                reject, details = latecons_accept(d, d2, tok)
                if reject == "clean_dropped" and why:
                    details["clean_reason"] = why
                ok = reject is None
                d["resume"]["latecons"] = dict(details, reject=reject)
                d["accepted_clean"] = ok
                f.write(json.dumps(d) + "\n")
                stats.update({"episodes": 1, "accepted" if ok else "rejected": 1})
                if ok:
                    latecons_stats.update({"accepted": 1, details["response"]: 1})
                    latecons_stats["opening_sentence_incomplete"] += not details["opening_sentence_complete"]
                    accepted_latecons.write(json.dumps(dict(d2, resume=d["resume"], accepted_clean=True)) + "\n")
                else:
                    latecons_stats["rejected_attempts"] += 1
                    latecons_rejections[reject] += 1
                    if att < a.resamples:
                        nxt.append((j, r, att + 1, False))
                    else:
                        latecons_stats["dropped"] += 1
                        stats["unrepaired"] += 1
                if ok or att == a.resamples:
                    latecons_retries[att] += 1
                continue
            d2, why, _, _ = clean_one(json.loads(json.dumps(d)), tok, I, stok, [])
            ok = d2 is not None and accept(d2, tok)
            use4 = a.ack4_check or (a.ack_check and "ack4" in j.get("overrides", []))
            use5 = a.ack5_check or (a.ack_check and "ack5" in j.get("overrides", []))
            if use4:
                from .reject_rules import null_remark
                from .p2_filter import reject_reason
                d["resume"]["ack4"] = dict(fail=getattr(e, "ack_fail", None), raw=getattr(e, "ack_raw", None),
                                           start=getattr(e, "ack_start", None), stage=getattr(e, "ack4_stage", None))
                if getattr(e, "ack_fail", None) or d2 is None:
                    why = getattr(e, "ack_fail", None) or "clean_dropped"
                elif getattr(e, "ack4_stage", None) is None:
                    why = "no_ack_request"
                elif any(x[0].startswith("d2_") for x in null_remark(d2, tok)):
                    why = "d2"
                elif not ok:
                    why = reject_reason(d2, tok) or "answer_check"
                else:
                    from .reject_rules import after_markup
                    why = after_markup(d2, tok)
                d["resume"]["ack4_reject"] = why
                ok = why is None
                stats["reject_" + str(why)] += not ok
            elif use5:
                from .reject_rules import ack5_check
                from .p2_filter import reject_reason
                d["resume"]["ack5"] = dict(fail=getattr(e, "ack_fail", None), raw=getattr(e, "ack_raw", None),
                                           start=getattr(e, "ack_start", None))
                if getattr(e, "ack_fail", None) or d2 is None:
                    why = getattr(e, "ack_fail", None) or "clean_dropped"
                elif not d2["done"] or d2["overlong"]:
                    why = "not_done" if not d2["done"] else "overlong"
                else:
                    why = reject_reason(d2, tok) or ack5_check(d2, tok, raw=d)
                d["resume"]["ack5_reject"] = why
                ok = why is None
                stats["reject_" + str(why)] += not ok
            elif a.nullack_check:
                from .reject_rules import nullack_check
                d["resume"]["nullack_used"] = getattr(e, "nullack_used", [])
                d["resume"]["nullack_reject"] = nullack_check(d2, tok) if d2 is not None else "clean_dropped"
                if d2 is not None and not accept(d2, tok):
                    from .p2_filter import reject_reason
                    d["resume"]["filter_reject"] = reject_reason(d2, tok)
                ok = ok and d["resume"]["nullack_reject"] is None
                stats["reject_" + str(d["resume"]["nullack_reject"] or d["resume"].get("filter_reject") or "none")] += not ok
            if a.ack20 and d["spec"].get("task") == "corr":
                d["resume"]["ack20"] = ack20(d, kept, tok)
                ok = ok and d["resume"]["ack20"]
            d["accepted_clean"] = ok
            f.write(json.dumps(d) + "\n")
            stats["episodes"] += 1
            stats["accepted" if ok else "rejected"] += 1
            if not ok:
                if att < a.resamples:
                    nxt.append((j, r, att + 1, fb))
                elif a.no_fallback:
                    stats["unrepaired"] += 1
                elif not fb:
                    stats["fallback_full"] += 1
                    nxt.append((j, r, 0, True))
        todo = nxt
        print(f"pass done: {dict(stats)}; {len(todo)} to redo", flush=True)
    f.close()
    if accepted_latecons is not None:
        accepted_latecons.close()
        stats["latecons"] = dict(jobs=n_latecons, **{key: latecons_stats[key] for key in
                                 ("attempts", "accepted", "rejected_attempts", "dropped", "resamples",
                                  "continued", "restarted", "opening_sentence_incomplete")},
                                 rejections=dict(latecons_rejections), resamples_per_job=dict(latecons_retries))
    if timing_jobs:
        stats["timing_jobs"] = timing_jobs
    json.dump(dict(stats, **Tc.stats), open(os.path.join(a.out, "resume_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
