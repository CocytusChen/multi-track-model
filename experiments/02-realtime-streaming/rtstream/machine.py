"""The episode state machine shared by every driver.

It owns the semantics; drivers only supply model tokens:
  - inputs (arrival units, already turned into stable token ids) are delivered as `<in Δ>` + ids at the first clock
    step >= their arrival step, before the next model token (Δ = ticks since the previous input event, bucketed);
  - after `[/]` the machine queues `<now s>` (s = ticks since the last user word arrived, bucketed);
  - after `[sleep k]` / `[sleep]` no model token is written: time jumps to the next arrival or to the wake step
    (+10k steps; K_MAX ticks for `[sleep]`), and `<wake k>` is queued if no input came first;
  - ordinary model tokens advance the clock by one step each; judgements and environment tokens take zero steps;
  - closed-loop events (backchannel, interjection, progress query) are scheduled when their anchor happens: the
    first `[r]` the model writes (reply_start) or the delivery of the end of the main input (input_end), plus an
    offset. If the main input is still arriving at that moment, the event starts after its last unit (+1 tick).
    Their units then arrive like any other input;
  - the episode ends at `t_max`; or, once no input or event is pending, when an `[r]` segment closes with `[/]`; or,
    once nothing is pending and the main input has been answered, when a sleep ends after K_MAX ticks without
    user input or model reply (silence is then the model's final action, e.g. after a backchannel).
Event driver: `pending_env`, then generate up to `budget` tokens with stop ids `stop_ids`, feeding each token
to `on_model(tid)`. `[r]` is a stop token while reply-anchored events are untriggered, so a newly scheduled arrival
always lies after the request that triggered it.
Forced driver: per decode step, `pending_env` gives the tokens to force; free tokens go to `on_model(tid)`.
Barge-in count (plan 2.1 / 4.3): `barge_in_tokens`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .format import K_MAX, STEPS_PER_TICK, Ids, Timeline, bucket, timer_bucket

NOW_EVERY = 5 * STEPS_PER_TICK   # as teacher.NOW_EVERY: 1 s

GRACE = 2 * STEPS_PER_TICK      # plan 2.1: a reply must stop within 2 ticks of non-backchannel user speech
BURST_GAP = 2 * STEPS_PER_TICK  # silences of >= 2 ticks between units split the user's speech into bursts
BACKCHANNEL = {"mm-hmm", "mhm", "uh-huh", "yeah", "yes", "yep", "okay", "ok", "right", "sure", "mm", "hmm", "i", "see",
               "oh", "ah", "alright", "got", "it", "uh", "um"}
BACKCHANNEL_MAX_WORDS = 2


@dataclass
class Arrival:
    step: int          # clock step at which the unit has arrived (ceil(t * r))
    ids: list          # stable token ids released by this unit (may be empty)
    turn_end: bool
    onset: int | None = None   # step at which the unit started to be spoken / typed
    utt: int = 0               # utterance index (0 = the main input; events 1, 2, ...)
    idx: int = 0               # unit index within its utterance


@dataclass
class Event:
    """A closed-loop user event; units are relative to the event start: [(t_rel_s, ids, turn_end, onset_rel_s)]."""
    kind: str            # backchannel | interject | progress | ...
    label: str           # semantic type (null_irrelevant, null_like_correction, correction, ...), for evaluation
    anchor: str          # reply_start | reply_end | input_end
    offset_s: float
    units: list
    distinguish: int | None   # unit index at which it is observably more than a backchannel (None: backchannel)
    alt_ids: list | None = None   # test 3 hook: per-unit alternative ids, used for units arriving after perturb_after
    response_needed: bool = False


def distinguish_index(words: list[str]) -> int | None:
    """First unit at which an utterance is observably more than a backchannel: a word outside the backchannel /
    filler lexicon, or the (BACKCHANNEL_MAX_WORDS + 1)-th word. None if the whole utterance is a backchannel."""
    for i, w in enumerate(words):
        if w.strip().strip(".,!?").lower() not in BACKCHANNEL or i >= BACKCHANNEL_MAX_WORDS:
            return i
    return None


OFFSETS = {  # default event offsets (s) from the anchor; progress: log-uniform so that some land after the answer
    "progress": ("loguniform", 0.5, 20.0),     # plan 4.4 two cases (still working / already answered)
    "backchannel": ("uniform", 0.2, 3.0),
    "interject": ("uniform", 0.2, 3.0),
}


def sample_offset(kind: str, rng) -> float:
    dist, a, b = OFFSETS[kind]
    return math.exp(rng.uniform(math.log(a), math.log(b))) if dist == "loguniform" else rng.uniform(a, b)


def _ceil_step(t: float, r: float) -> int:
    return max(0, math.ceil(t * r - 1e-9))


def schedule(units, stok, r: float = 50.0, utt: int = 0, t_offset: float = 0.0) -> list[Arrival]:
    """Arrival units -> stable-token deliveries on the step clock (open loop: computed before the episode)."""
    stok.reset()
    out = []
    for j, u in enumerate(units):
        ids = stok.feed(u.text, unit_final=u.final, turn_end=u.turn_end)
        on = u.t if getattr(u, "onset", None) is None else u.onset
        out.append(Arrival(step=_ceil_step(t_offset + u.t, r), ids=ids, turn_end=u.turn_end,
                           onset=_ceil_step(t_offset + on, r), utt=utt, idx=j))
    return out


def make_event(kind, label, anchor, offset_s, units, stok, alt_units=None) -> Event:
    """Tokenize an event's arrival units (relative times) with a fresh stable-tokenizer stream. alt_units (test 3):
    different text, same timing; its ids replace the originals for units arriving after the perturbation step."""
    def tok_units(us):
        stok.reset()
        return [stok.feed(u.text, unit_final=u.final, turn_end=u.turn_end) for u in us]
    ids = tok_units(units)
    rows = [(u.t, i, u.turn_end, u.t if u.onset is None else u.onset) for u, i in zip(units, ids)]
    alt = None
    if alt_units is not None:
        a = tok_units(alt_units)
        alt = [(a[j] if j < len(a) else []) or [220] for j in range(len(units))]
    d = None if kind == "backchannel" else distinguish_index([u.text for u in units])
    return Event(kind, label, anchor, offset_s, rows, d, alt)


@dataclass
class EpisodeMachine:
    ids: Ids
    arrivals: list
    t_max: int
    events: list = field(default_factory=list)      # closed-loop Events (not yet triggered)
    r: float = 50.0
    perturb_after: int | None = None   # test 3 hook (see Event.alt_ids)
    tl: Timeline = field(default_factory=Timeline)
    nxt: int = 0                 # index of the next arrival
    last_event: int = 0          # clock of the last input event (for <in Δ>)
    last_word: int | None = None  # arrival step of the last delivered user word (for <now s>)
    sleeping: bool = False
    wake_step: int = 0
    wake_k: int = 0
    seg: int | None = None       # the mode marker of the current segment
    queued: list = field(default_factory=list)  # env tokens owed before the next model token
    done: bool = False
    input_complete: bool = False
    reply_start: int | None = None   # clock step of the first [r]
    input_end: int | None = None     # delivery step of the main input's last unit
    fired: list = field(default_factory=list)   # (event index, start step, anchor step)
    seg_of: list = field(default_factory=list)  # per tl position: the mode marker in force (model tokens), or None
    # P3 (22 Nov): the P2 teacher environment's <now s> check points inside a thought (teacher.v4_check), as a machine
    # rule for drivers: before a thinking token, while the latest non-backchannel input is unanswered (no reply
    # closed since it arrived), every NOW_EVERY steps of user silence since the last word. Off by default (P2
    # generation inserts them in the teacher).
    now_think: bool = False
    now_ref: int | None = None
    now_marks: int = 0
    last_nonbc: int | None = None
    last_reply_close: int | None = None
    last_input: int = -1
    seg_start: int = 0
    # P2v2 closed-loop user model : when on, a closed reply segment and a reply written
    # over a user-model utterance pause the episode (awaiting_user) until the driver injects the user's next turn
    # (inject), drops the rest of an utterance (drop_future), or resumes it (resume). While awaiting, the clock does
    # not move and no model or environment token is written.
    closed_loop: bool = False
    max_user_turns: int = 4
    awaiting_user: tuple | None = None      # (trigger, clock, info): reply_closed (reply token ids) | barge_in (utt)
    user_turns: int = 0
    user_done: bool = False
    t_cap: int | None = None                # the hard horizon (steps) for t_max extensions
    turn_extend: int = 90 * 50              # t_max extension per user turn (steps)
    seg_reply_ids: list = field(default_factory=list)
    barged: set = field(default_factory=set)
    terminal_reply: bool = False
    max_model_tokens: int = 0
    model_tokens: int = 0
    model_token_cap_hit: bool = False
    last_reply_token: int | None = None
    judgements: list = field(default_factory=list)

    def __post_init__(self):
        self.pending_events = list(range(len(self.events)))
        self.main_last = max((a.step for a in self.arrivals if a.utt == 0), default=0)
        self.response_utterances = {i + 1 for i, ev in enumerate(self.events) if ev.response_needed}
        self.response_arrived = None

    # -- closed-loop events -----------------------------------------------------------------------------------
    def _fire(self, anchor: str, step: int):
        for i in [i for i in self.pending_events if self.events[i].anchor == anchor]:
            ev = self.events[i]
            start = step + _ceil_step(ev.offset_s, self.r)
            if anchor != "reply_end" and self.nxt < len(self.arrivals) and any(a.utt == 0 for a in self.arrivals[self.nxt:]):
                start = max(start, self.main_last + STEPS_PER_TICK)
            start = max(start, self.tl.clock)
            new = []
            for j, (t, ids, te, on) in enumerate(ev.units):
                st = start + _ceil_step(t, self.r)
                if self.perturb_after is not None and ev.alt_ids is not None and st > self.perturb_after:
                    ids = ev.alt_ids[j]
                new.append(Arrival(step=st, ids=list(ids), turn_end=te, onset=start + _ceil_step(on, self.r), utt=i + 1,
                                   idx=j))
            rest = self.arrivals[self.nxt:] + new
            rest.sort(key=lambda a: a.step)       # stable: equal steps keep their order
            self.arrivals[self.nxt:] = rest
            self.fired.append((i, start, step))
            self.pending_events.remove(i)

    def untriggered(self, anchor: str | None = None) -> bool:
        return any(anchor is None or self.events[i].anchor == anchor for i in self.pending_events)

    # -- environment side -------------------------------------------------------------------------------------
    def _deliver_due(self):
        """Deliver every arrival whose step <= clock (merged into one <in Δ> event)."""
        new = []
        first_arrival = None
        main_done = False
        while self.nxt < len(self.arrivals) and self.arrivals[self.nxt].step <= self.tl.clock:
            a = self.arrivals[self.nxt]
            new += a.ids
            first_arrival = a.step if first_arrival is None else first_arrival
            self.last_word = a.step
            if a.utt == 0 or self.events[a.utt - 1].distinguish is not None:
                self.last_nonbc = self.tl.clock
            self.input_complete = self.input_complete or a.turn_end
            main_done = main_done or (a.utt == 0 and a.turn_end)
            if a.turn_end and a.utt in self.response_utterances:
                self.response_arrived = self.tl.clock
            self.nxt += 1
        if new:
            d = bucket((self.tl.clock - self.last_event) / STEPS_PER_TICK)
            self.queued += [self.ids.in_d[d]] + new
            self.tl.events.append((first_arrival, self.tl.clock, len(new)))
            self.last_event = self.tl.clock
            self.last_input = self.tl.clock
            self.sleeping = False
        if main_done and self.input_end is None:
            self.input_end = self.tl.clock
            self._fire("input_end", self.tl.clock)
        return bool(new)

    def _unanswered(self) -> bool:
        return self.last_nonbc is not None and (self.last_reply_close is None or self.last_nonbc > self.last_reply_close)

    def _next_now(self) -> int | None:
        """The step of the next <now s> check point inside a thought (now_think), or None."""
        if not self.now_think or self.last_word is None or not self.tl.events or not self._unanswered():
            return None
        if self.now_ref != self.last_word:
            self.now_ref, self.now_marks = self.last_word, 0
        return self.last_word + NOW_EVERY * (self.now_marks + 1)

    def _now_think_due(self):
        """Queue <now s> if a check point is due and the model is inside a thought (seg == [t])."""
        nn = self._next_now()
        if nn is not None and self.seg == self.ids.t and self.tl.clock >= nn and not self.sleeping:
            self.now_marks += 1
            self.queued.append(self.ids.now_s[bucket((self.tl.clock - self.last_word) / STEPS_PER_TICK)])

    def _nothing_pending(self) -> bool:
        return self.nxt >= len(self.arrivals) and not self.pending_events

    def pending_env(self, *, until: int | None = None, hard_horizon: bool = False) -> list[int]:
        """Return due environment tokens. A hard horizon can end a sleep without a wake token."""
        if self.done or self.awaiting_user is not None:
            return []
        if self.sleeping:
            next_arr = self.arrivals[self.nxt].step if self.nxt < len(self.arrivals) else None
            if until is not None and until < min(self.wake_step, self.t_max) and (next_arr is None or until < next_arr):
                # External decision during sleep. No wake token was scheduled here.
                self.tl.advance(max(0, until - self.tl.clock))
                return []
            if (hard_horizon or self.response_utterances or self.untriggered("reply_end")) and self.t_max <= self.wake_step \
                    and (next_arr is None or next_arr > self.t_max):
                self.tl.advance(max(0, self.t_max - self.tl.clock))
                self.done = True
                return []
            if next_arr is not None and next_arr <= self.wake_step:
                self.tl.advance(max(0, next_arr - self.tl.clock))
            else:
                self.tl.advance(max(0, min(self.wake_step, self.t_max) - self.tl.clock))
                quiet = self.tl.clock - max(self.last_input, self.last_reply_close or 0)
                if (not self.response_utterances and self._nothing_pending() and self.answered()
                        and quiet >= K_MAX * STEPS_PER_TICK):
                    self.done = True       # answered, nothing more will come, and K_MAX ticks of silence
                    return []
                self.sleeping = False
                self.queued.append(self.ids.wake_k[self.wake_k])
        self._deliver_due()
        if self.now_think and not self.queued:
            self._now_think_due()
        if self.tl.clock >= self.t_max:
            self.done = True
        out, self.queued = self.queued, []
        self.tl.add_env(out)
        self._pad()
        return out

    def wake_now(self) -> list[int]:
        """Emit the wake event when an external decision ends an active sleep."""
        if not self.sleeping:
            return []
        self.sleeping = False
        out = [self.ids.wake_k[self.wake_k]]
        self.tl.add_env(out)
        self._pad()
        return out

    def _pad(self):
        self.seg_of += [None] * (len(self.tl.ids) - len(self.seg_of))

    def answered(self) -> bool:
        """A reply segment closed after the main input was complete."""
        return self.input_end is not None and self.last_reply_close is not None and self.last_reply_close >= self.input_end

    def budget(self) -> int:
        """Model tokens allowed before the next arrival (event driver max_tokens); >= 1 unless done."""
        nxt = self.arrivals[self.nxt].step if self.nxt < len(self.arrivals) else self.t_max
        nn = self._next_now()
        if nn is not None and nn > self.tl.clock:
            nxt = min(nxt, nn)
        if self.max_model_tokens:
            nxt = min(nxt, self.tl.clock + self.max_model_tokens - self.model_tokens)
        return max(1, min(nxt, self.t_max) - self.tl.clock)

    def stop_ids(self) -> list[int]:
        s = list(self.ids.stop)
        if self._next_now() is not None:
            s.append(self.ids.t)                    # a <now> check point may follow the new thought marker
        if self.reply_start is None and self.untriggered("reply_start"):
            s.append(self.ids.r)
        if self.ids.judgements:
            # Requests use reply-specific bans. Stop when a token may switch those bans.
            switch = self.ids.t if self.seg == self.ids.r else self.ids.r
            if switch not in s:
                s.append(switch)
            if self.seg != self.ids.r:
                # The next request must apply the post-judgement grammar at the same clock.
                s.extend(self.ids.judgements)
        return s

    # -- model side -------------------------------------------------------------------------------------------
    def on_model(self, tid: int):
        if self.done:
            raise RuntimeError("model token after the episode ended")
        if self.awaiting_user is not None:
            raise RuntimeError("model token while the episode awaits the user model")
        self._pad()                                 # prompt tokens (added before the machine saw them)
        judgement = tid in self.ids.judgements
        if judgement and self.seg != self.ids.r:
            label = self.ids.ts_end if self.tl.clock >= self.main_last else self.ids.ts_cont
            self.judgements.append((self.tl.clock, tid, label))
        self.tl.add_model([tid], steps_per_token=0 if judgement else 1)
        if self.max_model_tokens:
            self.model_tokens += 1
            if self.model_tokens >= self.max_model_tokens:
                self.model_token_cap_hit = self.done = True
        if judgement:
            self.seg_of.append(None)
            return
        if tid in (self.ids.t, self.ids.r):
            self.seg = tid
            self.seg_start = self.tl.clock - 1
            self.seg_of.append(None)
            if tid == self.ids.r:
                self.seg_reply_ids = []
                self.last_reply_token = None
            if tid == self.ids.r and self.reply_start is None:
                self.reply_start = self.tl.clock - 1          # the step the [r] was written in
                self._fire("reply_start", self.reply_start)
        else:
            self.seg_of.append(self.seg if tid < self.ids.t else None)   # markers carry no segment content
            if self.seg == self.ids.r and tid < self.ids.t:
                self.last_reply_token = self.tl.clock - 1
            if self.closed_loop and self.seg == self.ids.r and tid < self.ids.t:
                self.seg_reply_ids.append(tid)
                u = self._speaking_user_utt()
                if u is not None and u not in self.barged:
                    self.barged.add(u)
                    self.awaiting_user = ("barge_in", self.tl.clock, u)
        k = self.ids.sleep_ticks(tid)
        if k is not None:
            self.seg = None
            self.sleeping = True
            self.wake_k = timer_bucket(k)
            self.wake_step = self.tl.clock + STEPS_PER_TICK * (k if tid != self.ids.sleep else K_MAX)
        elif tid == self.ids.end:
            if (self.terminal_reply and self.seg == self.ids.r and self.input_end is not None
                    and self.seg_start >= self.input_end and self.last_input < self.seg_start):
                self.last_reply_close = self.tl.clock
                self.done = True
                return
            if self.seg == self.ids.r and self.closed_loop and not self.user_done \
                    and self.user_turns < self.max_user_turns and self.input_complete and self._nothing_pending():
                self.last_reply_close = self.tl.clock
                self.seg = None
                s = bucket((self.tl.clock - (self.last_word or 0)) / STEPS_PER_TICK)
                self.queued.append(self.ids.now_s[s])
                self.awaiting_user = ("reply_closed", self.tl.clock, list(self.seg_reply_ids))
                return
            if self.seg == self.ids.r:
                self.last_reply_close = self.tl.clock
                if (self.last_reply_token is not None and self.input_end is not None
                        and self.last_reply_token >= self.input_end):
                    self._fire("reply_end", self.tl.clock)
                if (self.last_reply_token is not None and self.response_arrived is not None
                        and self.seg_start >= self.response_arrived):
                    self.t_max = min(self.t_max, self.tl.clock + _ceil_step(5.0, self.r))
                    self.response_arrived = None
                # end only if the user did not speak during this reply (a reply stopped by user speech must be
                # followed by a response to it; the quiet rule ends the episode later)
                if (not self.response_utterances and self.input_complete and self._nothing_pending()
                        and self.last_input < self.seg_start):
                    self.done = True
                    return
            self.seg = None
            s = bucket((self.tl.clock - (self.last_word or 0)) / STEPS_PER_TICK)
            self.queued.append(self.ids.now_s[s])
        if self.tl.clock >= self.t_max:
            self.done = True

    def is_stop(self, tid: int) -> bool:
        return tid in self.stop_ids() or tid == self.ids.r and self.reply_start == self.tl.clock - 1

    # -- closed-loop user model (P2v2) -----------------------------------------------------------------------
    def _speaking_user_utt(self) -> int | None:
        """A user-model utterance (dynamic event) that has started arriving and still has undelivered units."""
        if self.nxt >= len(self.arrivals):
            return None
        a = self.arrivals[self.nxt]
        if a.utt == 0 or self.events[a.utt - 1].anchor != "dynamic":
            return None
        started = any(b.utt == a.utt for b in self.arrivals[:self.nxt])
        return a.utt if started else None

    def inject(self, units, stok, start_step: int, label: str = "user_turn") -> int:
        """Schedule a user-model utterance: units (arrival.Unit, times relative to its start) from start_step on.
        Causality: every unit arrives at or after the current clock. Returns the utterance index."""
        assert self.awaiting_user is not None, "inject only while awaiting the user"
        assert start_step >= self.tl.clock, (start_step, self.tl.clock)
        ev = make_event("interject", label, "dynamic", 0.0, units, stok)
        self.events.append(ev)
        utt = len(self.events)
        new = []
        for j, (t, ids, te, on) in enumerate(ev.units):
            new.append(Arrival(step=start_step + _ceil_step(t, self.r), ids=list(ids), turn_end=te,
                               onset=start_step + _ceil_step(on, self.r), utt=utt, idx=j))
        assert all(a.step >= self.tl.clock for a in new)
        rest = self.arrivals[self.nxt:] + new
        rest.sort(key=lambda a: a.step)
        self.arrivals[self.nxt:] = rest
        self.fired.append((utt - 1, start_step, self.awaiting_user[1]))
        self.user_turns += 1
        last = max(a.step for a in new)
        ext = last + self.turn_extend
        self.t_max = max(self.t_max, ext if self.t_cap is None else min(ext, self.t_cap))
        self.input_complete = False                  # a new turn: its last unit completes it again
        self.awaiting_user = None
        return utt

    def drop_future(self, utt: int) -> int:
        """Barge-in "stop": drop the undelivered rest of a user-model utterance (only future arrivals)."""
        keep = [a for a in self.arrivals[self.nxt:] if a.utt != utt]
        n = len(self.arrivals) - self.nxt - len(keep)
        assert all(a.step >= self.tl.clock for a in self.arrivals[self.nxt:] if a.utt == utt)
        self.arrivals[self.nxt:] = keep
        self.input_complete = True if not any(a.utt == utt for a in keep) else self.input_complete
        return n

    def resume(self, end: bool = False):
        """Continue without a new user turn (action wait / end, or after drop_future); end: the user is done, so the
        normal end rules apply from now on."""
        self.user_done = self.user_done or end
        if self.awaiting_user is not None and self.awaiting_user[0] == "reply_closed" and \
                (self.user_done or self.user_turns >= self.max_user_turns) and self._nothing_pending():
            self.done = True                          # the reply that triggered it was the last one
        self.awaiting_user = None

    # -- rules ------------------------------------------------------------------------------------------------
    def speech_windows(self, onset: bool = False) -> list[tuple]:
        """Observable non-backchannel speaking windows [start, end) in steps, one per burst of user units: from the
        arrival of the burst's first distinguishing unit to the arrival of its last unit. Bursts split at silences
        >= BURST_GAP (next onset - previous arrival). Backchannel events have no window."""
        by_utt: dict[int, list] = {}
        for a in self.arrivals:
            by_utt.setdefault(a.utt, []).append(a)
        out = []
        for u, units in by_utt.items():
            if u > 0 and self.events[u - 1].distinguish is None:
                continue
            d = 0 if u == 0 else self.events[u - 1].distinguish
            bursts, cur = [], [0]
            for i in range(1, len(units)):
                if (units[i].onset if units[i].onset is not None else units[i].step) - units[i - 1].step >= BURST_GAP:
                    bursts.append(cur)
                    cur = []
                cur.append(i)
            bursts.append(cur)
            for b in bursts:
                first = next((i for i in b if i >= d), None)
                if first is None:
                    continue
                start = units[first].onset if (onset and units[first].onset is not None) else units[first].step
                out.append((start, units[b[-1]].step, u))
        return out

    def barge_in_tokens(self, grace: int = GRACE, onset: bool = False) -> int:
        """Reply content tokens written while the user is (observably, beyond a backchannel) speaking, after the grace
        period. onset=False: windows start at the distinguishing word's arrival (what the model can react to);
        onset=True (evaluation): at its onset, so a word's length of overlap counts too. written at a step c with start + grace <= c < end of a speech window (a token at step >= an arrival
        step sees that arrival; the token at `end` comes after the user's last word)."""
        W = self.speech_windows(onset=onset)
        n = 0
        for i, (role, c) in enumerate(zip(self.tl.roles, self.tl.clock_at)):
            if role != "model" or i >= len(self.seg_of) or self.seg_of[i] != self.ids.r:
                continue
            n += any(s + grace <= c < e for s, e, _ in W)
        return n
