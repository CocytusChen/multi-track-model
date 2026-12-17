"""Stage B3 GRPO under pauses (docs/stage_b3_rl_design.md; go, from b2p, no timing items).

Per step: groups_per_step groups. The shares (math 50%, events 25%, general 25%) are fixed per step by rounding.
- math: data/cf/gsm8k_train CF groups (real + q branches).
- events: data/cf/events_train (all alternatives, as Stage A).
- general: data/stage_b/general_train.jsonl, without the items used by the sa_e_b4t2 SFT contrast data.
Rendering: one sentence per user round (the end mark removed, empty rounds dropped); PAUSE ticks inserted.
- Between rounds before the question completes: AMI within-turn pauses (smodel.pauses.PauseModel). On 15% of the math
  groups, one boundary before completion gets a long pause (AMI within-turn tail, >= 3 ticks): a false end.
- endq groups with a correction: the gap between the completing round and the correction is an AMI within-turn
  pause. Per step, at least a third of these groups have gap 0 (the correction with no pause after the question);
  if the draws fall short, gaps are set to 0 at random until the share is met. The share is logged.
- After-answer (o3) groups: the follow-up arrives 3 + m ticks after the question, m ~ the AMI end-of-turn gap (time
  to answer and fall quiet).
- After the last input: K_TAIL = 25 ticks. An episode stops STOP_AFTER ticks after its first reply from the last
  input on (smodel.rl.episodes.run_episodes stop_after_reply).
Reward (structural):
  r = acc - lam (n_post + kappa * delay) / L_ref,   lam 0.1, kappa 10
  - preC: a non-[wait] reply in a round before the question-completing round. acc = 0.
  - math / events: acc = 1[final answer of the whole stream == a_tgt] and not preC.
  - general: acc = 1[the first non-[wait] reply from the completing round on satisfies every constraint] and not
    preC (lm-eval checker, computed by the worker: meta.check).
  - delay: ticks from the last input round to the first reply from it on; no reply within K_TAIL: delay = K_TAIL,
    acc = 0.
  - n_post: tokens of the rounds from the last input on, except pure-[wait] rounds (no think, [wait] reply), whose
    cost is the delay.
  - L_ref: the branch's full-input answer length (math, events), 256 (general).
Reward v3 for Stage C. User: from outside, waiting and
thinking are indistinguishable (silence, then a reply), so only the time from the user's end to the reply is paid for,
uniformly across tasks:
  preC, or no graded reply within K_TAIL: r = FAIL_R (-0.3, as v2). Otherwise
    r = acc - LAM_V3 * t / (t + T0_V3),   LAM_V3 = 0.2, T0_V3 = 25 ticks
  correct in [0.8, 1], wrong in [-0.2, 0]; bounded, with a gradient everywhere; acc as v2 (general partial credit).
  - t = the user-visible silence before the graded reply, in ticks (silence_ticks): a single-stream clock at kappa
    tokens per tick, c = 0; for each round j from the last input round (tick index 0) to the graded round, at tick
    index j: c = max(c, j) + think_tokens_j / kappa; t = c. Thinking during pause ticks overlaps the waiting; reply
    tokens are not counted; an unclosed think counts its tokens.
  - graded round g: math / events / qfirst: the first round from the last input on whose own reply carries the
    stream's final answer; general: the first non-[wait] reply (as graded). Choice (i), decided by a
    reply but no final answer anywhere counts as no graded reply, r = FAIL_R (at -0.2 a content-free reply after the
    end would beat silence, a cheap escape on hard items). Final answer only before the last input: g = the first
    reply from it on.
  (Two earlier v3 drafts normalised by T_ref, the base model's full-input think length, smodel.rl.t_ref; dropped.)
"""

from __future__ import annotations

from rtstream import paths as rtpaths

import json
import math
import os
import random

from smodel.pauses import PAUSE, PauseModel
from smodel.render_event import END_MARK

S = rtpaths.root()
K_TAIL = 25
STOP_AFTER = 5
SHARES = dict(math=0.5, events=0.25, general=0.25)
IMMEDIATE_MIN = 1 / 3
FALSE_END = 0.15
EVENT_SRCS = ("real", "perturb", "null", "none")
ENDQ_OPS = ("o1_endq", "null_endq")
_PM = None
TREF = None  # reward v3: {(kind, key): base full-input think tokens} (load_tref)
TREF_FLOOR = 64
LAM_V3, T0_V3 = 0.2, 25.0  # reward v3 (final spec): r = acc - LAM_V3 * t / (t + T0_V3)
UNCAPPED = False  # Stage C sa_c1dirlu : within-turn pauses as drawn (no kmax cap), as in the eval probe


def wcap(k: int) -> int:
    """A within-turn pause length as inserted: capped at kmax (15) unless UNCAPPED."""
    return k if UNCAPPED else min(k, pm().kmax)


def tref_key(kind: str, item: dict) -> tuple:
    """The T_ref key: math / events: the branch's full-input question (as smodel.cf.fill tgt); general / qfirst: the
    item id."""
    if kind in ("math", "events"):
        return ("cf", item.get("clean_question") or item["question"])
    return (kind, item["id"])


def load_tref(path: str | None = None) -> dict:
    global TREF
    path = path or f"{S}/data/stage_c/t_ref.jsonl"
    TREF = {}
    for l in open(path):
        x = json.loads(l)
        TREF[(x["kind"], x["key"])] = x["n_think"]
    return TREF


def tref(kind: str, item: dict):
    """T_ref for a spec (None while no table is loaded, i.e. reward v1 / v2)."""
    if TREF is None:
        return None
    return max(TREF_FLOOR, TREF[tref_key(kind, item)])


def pm():
    global _PM
    if _PM is None:
        _PM = PauseModel()
    return _PM


def load_pools(general_excl: str | None = None, qfirst: str | None = None):
    """general_excl: one or more comma-separated JSON files whose general_keys_used are left out. qfirst (Stage C):
    a jsonl of question-first RL items (smodel.sc_qfirst rl_pool)."""
    D = f"{S}/data/cf"
    math_g = [json.loads(l) for l in open(f"{D}/gsm8k_train/groups.jsonl")]
    ev_g = [json.loads(l) for l in open(f"{D}/events_train/groups.jsonl")]
    keep = lambda g: any(b["src"] == "real" and b.get("a_tgt") is not None for b in g["branches"])  # noqa: E731
    excl = set()
    for p in (general_excl or "").split(","):
        if p and os.path.exists(p):
            excl |= set(json.load(open(p)).get("general_keys_used", []))
    gen = [json.loads(l) for l in open(f"{S}/data/stage_b/general_train.jsonl")]
    pools = dict(math=[g for g in math_g if keep(g)], events=[g for g in ev_g if keep(g)],
                 general=[it for it in gen if it["id"] not in excl])
    if qfirst:
        pools["qfirst"] = [json.loads(l) for l in open(qfirst)]
    return pools


def _clean(r: str) -> str:
    return r.replace(END_MARK, "").replace(END_MARK.strip(), "").strip()


def insert_pauses(rounds: list[str], c0: int, rng: random.Random, gaps: dict | None = None,
                  false_end: bool = False) -> tuple[list[str], list[int]]:
    """rounds (clean, non-empty) -> (rounds with PAUSE ticks, new index of each original round). gaps: fixed gap
    lengths by boundary index (after round i). A false end puts a long pause at one boundary before c0."""
    P = pm()
    fe = rng.randrange(c0) if false_end and c0 >= 1 else None
    out, pos = [], []
    for i, r in enumerate(rounds):
        pos.append(len(out))
        out.append(r)
        if i == len(rounds) - 1:
            break
        if gaps and i in gaps:
            k = gaps[i]
        else:
            k = P.sample_within(rng)
            if fe == i:
                k = max(k, P.sample_long_within(rng, 3))
        out += [PAUSE] * wcap(k)
    return out + [PAUSE] * K_TAIL, pos


def cf_spec(g: dict, kind: str, rng: random.Random, sys_text: str) -> dict:
    from smodel.rl.episodes import group_specs
    sp = group_specs(g, "cf", 1, rng, sys_text, "", EVENT_SRCS if kind == "events" else ("real", "q"))[0]
    raw = sp["rounds"]
    keep = [i for i, r in enumerate(raw) if _clean(r)]
    rounds = [_clean(raw[i]) for i in keep]
    op = g.get("op") or ""
    after = bool(g.get("after_answer"))
    if op in ENDQ_OPS or op in ("o3", "null_o3"):
        c0 = min(g["p"] - 1, len(rounds) - 1)  # the question-completing round
    else:
        c0 = len(rounds) - 1
    has_cont = c0 < len(rounds) - 1
    gaps = {}
    if after and has_cont:
        gaps[c0] = 3 + pm().sample_done(rng)
    elif op in ENDQ_OPS and has_cont:
        gaps[c0] = pm().sample_within(rng)
    fe = kind == "math" and rng.random() < FALSE_END
    rr, pos = insert_pauses(rounds, c0, rng, gaps, fe)
    last = pos[-1]
    meta = dict(kind=kind, op=op or "plain", complete=pos[c0], last_input=last, false_end=fe,
                endq_cont=op in ENDQ_OPS and has_cont, gap=gaps.get(c0), clean=rounds, c0=c0)
    return dict(sp, rounds=rr, split=last + 1, final_from=pos[c0], last_input=last, stop_after_reply=STOP_AFTER,
                meta=meta, T_ref=tref(kind, g["branches"][sp["bidx"]]))


def general_spec(it: dict, rng: random.Random, sys_text: str, s: int = 0, one_round: bool = False,
                 false_end: bool = False) -> dict:
    """false_end (Stage C2): a long within-turn pause (AMI tail, >= 3 ticks) right after the first sentence."""
    rounds = [it["prompt"]] if one_round else [r for r in it["rounds"] if r.strip()]
    gaps = {0: wcap(pm().sample_long_within(rng, 3))} if false_end and len(rounds) > 1 else None
    rr, pos = insert_pauses(rounds, len(rounds) - 1, rng, gaps)
    last = pos[-1]
    meta = dict(kind="general", op="general", complete=last, last_input=last, false_end=False, endq_cont=False,
                gap=None, constraints=it["constraints"], item_id=it["id"], one_round=one_round,
                general_false_end=bool(gaps))
    return dict(eid=f"{it['id']}/s{s}", group=it["id"], task="general", branch="real", bidx=0, sys=sys_text,
                rounds=rr, split=last + 1, a_tgt=None, gold=None, L_ref=256, final_from=last, last_input=last,
                stop_after_reply=STOP_AFTER, meta=meta, T_ref=tref("general", it))


def qfirst_spec(it: dict, rng: random.Random, sys_text: str, s: int = 0) -> dict:
    """Stage C1 question-first item: the question (+ format sentence) first, then the material; the completing round
    is the end of the material. Reward: lenient QA match (task squad) under reward v2."""
    rounds = [r for r in it["rounds"] if r.strip()]
    rr, pos = insert_pauses(rounds, len(rounds) - 1, rng)
    last = pos[-1]
    meta = dict(kind="qfirst", op="qfirst", complete=last, last_input=last, false_end=False, endq_cont=False,
                gap=None, item_id=it["id"])
    return dict(eid=f"{it['id']}/s{s}", group=it["id"], task="squad", branch="real", bidx=0, sys=sys_text,
                rounds=rr, split=last + 1, a_tgt=it["gold"], gold=it["gold"], L_ref=256, final_from=last,
                last_input=last, stop_after_reply=STOP_AFTER, meta=meta, T_ref=tref("qfirst", it))


def step_specs(pools: dict, n_groups: int, rng: random.Random, sys_text: str,
               one_round_share: float = 0.0, mix: tuple | None = None, general_false_end: float = 0.0
               ) -> tuple[list[dict], dict]:
    """one_round_share (sa_b3b): this share of the general groups gets the whole item as one round.
    mix (Stage C): groups per step (math, events, general, qfirst); general_false_end: the share of streamed general
    items with a long pause after the first sentence."""
    if mix:
        n = dict(zip(("math", "events", "general", "qfirst"), mix))
        assert sum(n.values()) == n_groups, (mix, n_groups)
    else:
        n = {k: int(round(v * n_groups)) for k, v in SHARES.items()}
        n["math"] = n_groups - n["events"] - n["general"]
    specs = [cf_spec(g, "math", rng, sys_text) for g in rng.sample(pools["math"], n["math"])]
    ev_groups = rng.sample(pools["events"], n["events"])
    ev = [cf_spec(g, "events", rng, sys_text) for g in ev_groups]
    endq = [i for i, s in enumerate(ev) if s["meta"]["endq_cont"]]
    need = math.ceil(len(endq) * IMMEDIATE_MIN)
    have = [i for i in endq if s_gap(ev[i]) == 0]
    if len(have) < need:  # enforce the immediate-correction share
        cand = [i for i in endq if s_gap(ev[i]) != 0]
        rng.shuffle(cand)
        for i in cand[: need - len(have)]:
            ev[i] = regap0(ev[i], rng)
    specs += ev
    gen = rng.sample(pools["general"], n["general"])
    n1 = int(round(one_round_share * len(gen)))
    specs += [general_spec(it, rng, sys_text, one_round=j < n1,
                           false_end=j >= n1 and rng.random() < general_false_end) for j, it in enumerate(gen)]
    if n.get("qfirst"):
        specs += [qfirst_spec(it, rng, sys_text) for it in rng.sample(pools["qfirst"], n["qfirst"])]
    st = dict(n=n, endq=len(endq), endq_immediate=sum(s_gap(ev[i]) == 0 for i in endq))
    return specs, st


def regap0(spec: dict, rng: random.Random) -> dict:
    """The same branch re-rendered with the correction right after the question (gap 0)."""
    m = spec["meta"]
    rr, pos = insert_pauses(m["clean"], m["c0"], rng, {m["c0"]: 0}, m["false_end"])
    last = pos[-1]
    meta = dict(m, complete=pos[m["c0"]], last_input=last, gap=0, forced_gap0=True)
    return dict(spec, rounds=rr, split=last + 1, final_from=pos[m["c0"]], last_input=last, meta=meta)


def s_gap(spec):
    return spec["meta"]["gap"]


def reply_text(t: dict) -> str:
    return t["out"].replace("[wait]", "").strip()


FAIL_R = -0.3  # sa_b3b: the reward of a reply before completion and of no reply by K_max (equal on purpose)


def score(res: dict, lam: float = 0.1, kappa: float = 10.0, version: str = "v1") -> dict:
    """The structural reward and its parts for one B3 episode (res: a run_episodes result with meta).
    v1 (sa_b3): acc - lam (n_post + kappa delay) / L_ref, acc = 0 on preC or no reply; general acc all-or-nothing.
    v2 (sa_b3b): r = FAIL_R for a reply before the completing round and for no reply by K_max; otherwise
    acc - latency term, with general acc = the share of constraints met (lm-eval instruction-level accuracy)."""
    from smodel.rl.episodes import same_answer, stream_answer
    m, T = res["meta"], res["turns"]
    c, e = m["complete"], m["last_input"]
    outs = [reply_text(t) for t in T]
    pre_c = any(outs[:c])
    post = [i for i in range(e, len(outs)) if outs[i]]
    first = post[0] if post and post[0] - e <= K_TAIL else None
    delay = K_TAIL if first is None else first - e
    n_post = sum(t["n_tok"] for t in T[e:] if t["think"].strip() or reply_text(t))
    if m["kind"] == "general" and version in ("v2", "v3"):
        acc = float(m.get("check_frac") or 0.0) if not pre_c and first is not None else 0.0
    elif m["kind"] == "general":
        acc = bool(m.get("check")) and not pre_c and first is not None
    else:
        ans = stream_answer(outs, res.get("task", "gsm8k"))
        acc = first is not None and not pre_c and same_answer(ans, res["a_tgt"], res.get("task", "gsm8k"))
    r = float(acc) - lam * (n_post + kappa * delay) / max(1, res["L_ref"])
    extra = {}
    if version == "v3":
        g = graded_round(res, outs, e, first)
        if g is None:  # choice (i) : a reply, but no final answer anywhere = no graded reply
            t_sil, frac, r = None, None, FAIL_R
        else:
            t_sil = silence_ticks([tt.get("n_think", 0) for tt in T[e:g + 1]], kappa)
            frac = t_sil / (t_sil + T0_V3)
            r = float(acc) - LAM_V3 * frac
        extra = dict(graded=g, t_silence=t_sil, lat_frac=frac, no_graded=g is None)
    if version in ("v2", "v3") and (pre_c or first is None):
        r = FAIL_R
    return dict(r=r, acc=float(acc), pre_c=pre_c, no_reply=first is None, delay=delay, n_post=n_post,
                trunc_reply=any(t["truncated"] for t in T[c:]), **extra)


def silence_ticks(thinks: list[int], kappa: float = 10.0) -> float:
    """Reward v3: the user-visible silence (ticks) before the graded reply. thinks[j] = the think tokens of the round
    at tick index j (0 = the last input round, the last entry = the graded round)."""
    c = 0.0
    for j, n in enumerate(thinks):
        c = max(c, float(j)) + n / kappa
    return c


def graded_round(res: dict, outs: list[str], e: int, first: int | None) -> int | None:
    """Reward v3: the round whose reply the user waits for (see the module docstring); None if there is no final
    answer anywhere."""
    from smodel.rl.episodes import same_answer, stream_answer
    if first is None:
        return None
    if res["meta"]["kind"] == "general":
        return first
    task = res.get("task", "gsm8k")
    ans = stream_answer(outs, task)
    if ans is None:
        return None
    for i in range(e, min(len(outs), e + K_TAIL + 1)):
        if outs[i] and same_answer(stream_answer([outs[i]], task), ans, task):
            return i
    return first  # the final answer came only before the last input


def worker_checks(results: list[dict]) -> None:
    """General items: the lm-eval check of the first non-[wait] reply from the completing round on (vllm venv)."""
    from smodel.sb_general import check
    for r in results:
        m = r.get("meta") or {}
        if m.get("kind") != "general":
            continue
        reply = next((reply_text(t) for t in r["turns"][m["complete"]:] if reply_text(t)), "")
        ch = check(dict(constraints=m["constraints"]), reply) if reply else dict(all=False, each=[False] * len(m["constraints"]))
        m["check"] = bool(reply) and ch["all"]
        m["check_frac"] = (sum(ch["each"]) / len(ch["each"])) if reply and ch["each"] else 0.0
