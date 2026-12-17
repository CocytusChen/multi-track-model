"""Shared pieces of the drivers: episode plans (picklable), marker id lists, results."""

from __future__ import annotations

import os

from dataclasses import dataclass, field

from ..format import ENV_MARKERS, MODEL_MARKERS, TS_IDS, TS_MARKERS, Ids
from ..machine import Arrival, EpisodeMachine, Event


@dataclass
class Plan:
    """Everything an episode needs, as plain data (it travels to the vLLM engine process for the forced driver)."""
    prompt: list           # leading prompt token ids (environment, clock 0)
    arrivals: list         # [(step, ids, turn_end[, onset_step[, unit_index]])]
    t_max: int
    events: list = field(default_factory=list)   # closed-loop events as dicts (Event fields)
    r: float = 50.0
    perturb_after: int | None = None
    max_model_tokens: int = 0
    sentence_final_units: tuple[int, ...] = ()

    def machine(self, I: Ids) -> EpisodeMachine:
        arr = [Arrival(a[0], list(a[1]), a[2], a[3] if len(a) > 3 else a[0], 0, a[4] if len(a) > 4 else j)
               for j, a in enumerate(self.arrivals)]
        evs = [Event(**{**e, "units": [tuple(u) for u in e["units"]]}) for e in self.events]
        m = EpisodeMachine(I, arr, self.t_max, events=evs, r=self.r, perturb_after=self.perturb_after,
                           max_model_tokens=self.max_model_tokens)
        m.now_think = os.environ.get("RT_NOW_THINK", "0") == "1"   # P3: the P2 teacher's <now> points in thoughts
        m.tl.add_prompt(self.prompt)
        return m


def plan_arrivals(arrivals) -> list:
    return [(a.step, list(a.ids), a.turn_end, a.onset) for a in arrivals]


def plan_event(ev: Event) -> dict:
    return dict(kind=ev.kind, label=ev.label, anchor=ev.anchor, offset_s=ev.offset_s,
                units=[(t, list(ids), te, on) for t, ids, te, on in ev.units], distinguish=ev.distinguish,
                alt_ids=ev.alt_ids, **({"response_needed": True} if ev.response_needed else {}))


@dataclass
class Result:
    machine: EpisodeMachine
    model_logprobs: dict = field(default_factory=dict)   # position in tl.ids -> logprob of the written token


def banned_ids(tok) -> list[int]:
    """Tokens the model may never write: environment markers, end-of-text and chat end."""
    return tok.convert_tokens_to_ids(ENV_MARKERS) + [tok.convert_tokens_to_ids("<|endoftext|>"),
                                                     tok.convert_tokens_to_ids("<|im_end|>")]


def reply_bans(machine):
    """Single-token bans for a request which stays inside a reply."""
    return {"bad_words": TS_MARKERS} if machine.ids.judgements and machine.seg == machine.ids.r else {}


def after_judgement(machine):
    """A judgement at the current clock still awaits its clock-consuming successor."""
    return bool(machine.judgements and machine.judgements[-1][0] == machine.tl.clock)


def format_bans(machine):
    if after_judgement(machine):
        options = {"bad_words": [*TS_MARKERS, MODEL_MARKERS[-1], *ENV_MARKERS, "<|endoftext|>", "<|im_end|>"]}
        if machine.seg != machine.ids.t:
            options["allowed_token_ids"] = machine.ids.modes
        return options
    return reply_bans(machine)


def marker_leak(tokens, roles, tok, banned):
    """Detect globally banned markers or turn-state markers written inside a reply."""
    ids = Ids.of(tok)
    closes = {ids.t, *ids.stop}
    in_reply = False
    for token, role in zip(tokens, roles):
        if role != "model":
            continue
        if token in banned or in_reply and token in TS_IDS:
            return True
        if token == ids.r:
            in_reply = True
        elif token in closes:
            in_reply = False
    return False
