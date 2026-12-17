"""Arrival processes (docs/design_pipeline.md §3.3).

Each process maps the N content tokens of an input stream to arrival times a_i (float, in ticks, relative to
the start of the stream's content), non-decreasing, a_0 >= 0. Parameterised in tokens/tick and seeded.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Arrival:
    kind: str = "constant"  # constant | poisson | speech | bursty
    rho: float = 1.0  # mean input tokens per tick
    pause_clause: float = 0.0  # speech: extra pause after , ; : (in ticks, mean of an exponential)
    pause_sentence: float = 0.0  # speech: extra pause after . ? ! and newlines
    seed: int = 0

    def describe(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def sample(self, token_texts: list[str], segment_of: list[int] | None = None) -> list[float]:
        n = len(token_texts)
        if n == 0:
            return []
        rng = random.Random(self.seed)
        gap = 1.0 / self.rho
        if self.kind == "constant":
            return [i * gap for i in range(n)]
        if self.kind == "poisson":
            out, t = [], 0.0
            for i in range(n):
                if i:
                    t += rng.expovariate(self.rho)
                out.append(t)
            return out
        if self.kind == "speech":
            # constant rate within clauses, exponential pauses at punctuation; the base rate is raised so that the
            # mean rate over the stream stays rho
            pauses = []
            for tt in token_texts:
                s = tt.rstrip(" ")
                if s.endswith(("\n", ".", "?", "!")):
                    pauses.append(rng.expovariate(1 / self.pause_sentence) if self.pause_sentence > 0 else 0.0)
                elif s.endswith((",", ";", ":")):
                    pauses.append(rng.expovariate(1 / self.pause_clause) if self.pause_clause > 0 else 0.0)
                else:
                    pauses.append(0.0)
            total = n * gap
            base = max(total - sum(pauses[:-1]), 0.25 * total) / n
            out, t = [], 0.0
            for i in range(n):
                if i:
                    t += base + pauses[i - 1]
                out.append(t)
            return out
        if self.kind == "bursty":
            # whole segments arrive at once, at the time their last token would arrive at rate rho
            assert segment_of is not None, "bursty arrival needs segment ids"
            last = {}
            for i, s in enumerate(segment_of):
                last[s] = i
            return [last[s] * gap for s in segment_of]
        raise ValueError(self.kind)


def feed_ticks(arrivals: list[float], start: int, capacity_one: bool) -> list[int]:
    """Tick at which each input token is fed to the model.

    A token arriving at real time a (relative to `start`) is available from tick start + ceil(a). With
    capacity_one (MS-sec5, MS-dense) at most one token of a stream is fed per tick, so a backlog forms when
    rho > 1; otherwise (MS-event) all tokens available in a tick are fed together.
    """
    out, prev = [], None
    for a in arrivals:
        t = start + int(math.ceil(a - 1e-9))
        if prev is not None:
            t = max(t, prev + 1) if capacity_one else max(t, prev)
        out.append(t)
        prev = t
    return out
