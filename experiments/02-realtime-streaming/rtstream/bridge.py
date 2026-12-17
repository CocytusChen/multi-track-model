"""Text bridge for a teacher with another vocabulary.
The P2 teacher writes the engine's generated token ids straight into the episode timeline (rtstream.teacher absorb),
and the simulated clock counts those tokens. A teacher such as Qwen3.8-27B (248k vocabulary) or gpt-oss does not
share the student's (Qwen3 + markers) ids. BridgedLLM wraps a vLLM engine with the vLLM.generate interface the
teacher code uses and converts at the text level:
  prompts      text, as now (the Qwen3 chat strings <|im_start|>, <|im_end|>, <think>, </think> are special tokens of
               the Qwen3.5+ tokenizers too)
  stop ids     student ids -> the teacher id of the same token string (e.g. </think>, <|im_end|>)
  budget       max_tokens is a student-token budget: the teacher generates up to that many of its own tokens (plus
               BRIDGE_SLACK), its text is re-encoded with the student tokenizer and cut at the budget; a cut output
               reports finish_reason "length" and loses its stop token. An incomplete UTF-8 tail is dropped
  outputs      token_ids in student ids (a stop token is appended as the student id when the teacher stopped on it),
               text (the decoded teacher text, without the stop token), finish_reason
  logprobs     per position, the teacher's top tokens mapped to student ids when the token string is exactly one
               student token (probabilities of duplicates summed); others are dropped
Seeds, temperature, top_p, top_k, min_p, n and logprobs pass through unchanged.
With the student's own model as teacher (the parity test), the conversion is a decode / re-encode round trip; the
only differences are non-canonical token sequences that re-encode differently.
"""
from __future__ import annotations

import math
import os
import types

SLACK = int(os.environ.get("BRIDGE_SLACK", "8"))
FIELDS = ("n", "temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty",
          "repetition_penalty", "logprobs")


class BridgedLLM:
    def __init__(self, llm, student_tok, teacher_tok=None):
        """llm: a vLLM LLM (or any object with generate(prompts, params, use_tqdm=...) returning vLLM-like outputs);
        student_tok: the student tokenizer (rt_base_markers); teacher_tok: the engine's tokenizer (default
        llm.get_tokenizer())."""
        self.llm, self.stok = llm, student_tok
        self.ttok = teacher_tok if teacher_tok is not None else llm.get_tokenizer()
        self.stats = dict(calls=0, outputs=0, cut=0, utf8_trim=0, stop_unmapped=0, lp_dropped=0, lp_kept=0)
        # RT_BRIDGE_DEBUG (26 Nov, the q38 empty replies): the raw teacher output of every output that comes back
        # with no student token, capped; dumped by p2_build as run_info bridge_diffs
        self.debug = os.environ.get("RT_BRIDGE_DEBUG") == "1"
        self.diffs = []
        self._single = {}

    # -- ids ----------------------------------------------------------------------------------------------------
    def s2t(self, sid: int):
        s = self.stok.convert_ids_to_tokens(int(sid))
        t = self.ttok.convert_tokens_to_ids(s)
        unk = getattr(self.ttok, "unk_token_id", None)
        if t is None or (unk is not None and t == unk and s != self.ttok.unk_token):
            return None
        return int(t)

    def t2s_single(self, tid: int):
        """The student id of a teacher token whose text is exactly one student token, else None (cached)."""
        if tid not in self._single:
            txt = self.ttok.decode([tid])
            ids = self.stok.encode(txt, add_special_tokens=False) if txt else []
            self._single[tid] = ids[0] if len(ids) == 1 else None
        return self._single[tid]

    def params(self, sp):
        from vllm import SamplingParams
        kw = {k: getattr(sp, k) for k in FIELDS if getattr(sp, k, None) is not None}
        stops = []
        for sid in (sp.stop_token_ids or []):
            t = self.s2t(sid)
            if t is None:
                self.stats["stop_unmapped"] += 1
            else:
                stops.append(t)
        return SamplingParams(max_tokens=sp.max_tokens + SLACK, stop_token_ids=stops or None, detokenize=False,
                              **kw), {self.s2t(s): s for s in (sp.stop_token_ids or []) if self.s2t(s) is not None}

    # -- one output ---------------------------------------------------------------------------------------------
    def convert(self, c, budget: int, stop_map: dict, prompt=None, sp=None):
        tids = list(c.token_ids)
        stopped_on = None
        if c.finish_reason == "stop" and tids and tids[-1] in stop_map:
            stopped_on = stop_map[tids[-1]]
            tids = tids[:-1]
        text = self.ttok.decode(tids, skip_special_tokens=False)
        sids = self.stok.encode(text, add_special_tokens=False) if text else []
        finish = c.finish_reason
        if len(sids) > budget or (finish == "length" and stopped_on is None):
            if len(sids) > budget:
                sids = sids[:budget]
                self.stats["cut"] += 1
            stopped_on, finish = None, "length"
            # never end on a broken character: back off student tokens whose text ends in U+FFFD
            k = 0
            # (26 Nov: the whole text, not the last token alone; the second half of a split character decodes to
            # U+FFFD by itself even when the pair completes it, which emptied " 😊" at budgets 1 and 2)
            while sids and self.stok.decode(sids).endswith("�") and k < 4:
                sids, k = sids[:-1], k + 1
            if k:
                self.stats["utf8_trim"] += 1
            text = self.stok.decode(sids)
        if stopped_on is not None:
            sids = sids + [stopped_on]
        lps = None
        if getattr(c, "logprobs", None):
            lps = []
            for pos in c.logprobs:
                d = {}
                for tid, v in pos.items():
                    s = self.t2s_single(tid)
                    if s is None:
                        self.stats["lp_dropped"] += 1
                        continue
                    self.stats["lp_kept"] += 1
                    p = math.exp(v.logprob) + (math.exp(d[s].logprob) if s in d else 0.0)
                    d[s] = types.SimpleNamespace(logprob=math.log(p), rank=getattr(v, "rank", None),
                                                 decoded_token=self.stok.decode([s]))
                lps.append(d)
        self.stats["outputs"] += 1
        if self.debug and not [t for t in sids if t != stopped_on] and len(self.diffs) < 200:
            raw = list(c.token_ids)
            self.diffs.append(dict(finish=c.finish_reason, n_teacher=len(raw), teacher_ids=raw[:30],
                                   teacher_text=self.ttok.decode(raw[:30], skip_special_tokens=False),
                                   stopped_on=stopped_on, budget=budget, student_ids=sids[:5], prompt=prompt,
                                   params={k: getattr(sp, k, None) for k in ("max_tokens", "seed", "temperature",
                                                                            "top_p", "top_k", "stop_token_ids")}
                                   if sp is not None else None))
        return types.SimpleNamespace(token_ids=sids, text=text, finish_reason=finish, logprobs=lps,
                                     teacher_token_ids=list(c.token_ids))

    # -- the vLLM interface -------------------------------------------------------------------------------------
    def generate(self, prompts, params, use_tqdm=False, **kw):
        single = not isinstance(params, (list, tuple))
        plist = [params] * len(prompts) if single else list(params)
        conv = [self.params(sp) for sp in plist]
        outs = self.llm.generate(prompts, [c[0] for c in conv], use_tqdm=use_tqdm, **kw)
        self.stats["calls"] += 1
        res = []
        for o, sp, (tsp, stop_map), pr in zip(outs, plist, conv, prompts):
            res.append(types.SimpleNamespace(outputs=[self.convert(c, sp.max_tokens, stop_map,
                                                                   prompt=pr if self.debug else None,
                                                                   sp=tsp if self.debug else None)
                                                      for c in o.outputs],
                                             prompt=getattr(o, "prompt", None)))
        return res

    def get_tokenizer(self):
        return self.stok


class ShadowLLM:
    """Parity test with the student's own model (Qwen3-8B, same vocabulary): the engine's outputs are returned
    unchanged, and each one is also passed through BridgedLLM.convert (budget = the request's max_tokens); stats
    counts exact token-id agreement, text agreement and length differences. Requests whose ids differ are logged
    (first 50) for reading."""

    def __init__(self, llm, student_tok):
        self.llm = llm
        self.b = BridgedLLM(llm, student_tok, llm.get_tokenizer())
        self.stats = dict(outputs=0, same_ids=0, same_text=0, len_diff=0, finish_diff=0)
        self.diffs = []

    def generate(self, prompts, params, use_tqdm=False, **kw):
        outs = self.llm.generate(prompts, params, use_tqdm=use_tqdm, **kw)
        plist = [params] * len(prompts) if not isinstance(params, (list, tuple)) else list(params)
        for o, sp in zip(outs, plist):
            stop_map = {self.b.s2t(x): x for x in (sp.stop_token_ids or []) if self.b.s2t(x) is not None}
            for c in o.outputs:
                b = self.b.convert(c, sp.max_tokens, stop_map)
                direct = list(c.token_ids)
                self.stats["outputs"] += 1
                same = b.token_ids == direct
                self.stats["same_ids"] += same
                self.stats["same_text"] += self.b.stok.decode(b.token_ids) == self.b.stok.decode(direct)
                self.stats["len_diff"] += len(b.token_ids) != len(direct)
                self.stats["finish_diff"] += b.finish_reason != c.finish_reason
                if not same and len(self.diffs) < 50:
                    self.diffs.append(dict(direct=direct[-12:], bridged=b.token_ids[-12:], fin=c.finish_reason,
                                           bfin=b.finish_reason, n=len(direct), bn=len(b.token_ids)))
        return outs

    def get_tokenizer(self):
        return self.llm.get_tokenizer()
