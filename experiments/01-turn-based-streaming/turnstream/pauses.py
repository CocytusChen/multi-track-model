"""Stage B pause model (docs/method.md; AMI distributions from turnstream/data/ami/pauses.py).

A tick is TAU = 200 ms. Pauses between input sentences are drawn from AMI's sentence-boundary pause pmf inside a
speaker's turn (within_sent, in ticks). The silence after the true end has no end (the user waits for the reply),
so the hazard at a sentence boundary that has been silent for k ticks is
    h(k) = pi / (pi + (1 - pi) S_within(k)),   S_within(k) = P(within-turn pause >= k ticks),
non-decreasing in k. pi is the per-boundary end rate of the input (1 / mean sentences per message; tx4wx traces:
1 / 3.3 = 0.303). The default policy answers at k* = the first k with h(k) >= THETA.
(AMI's human-human end-of-turn hazard falls with silence length, because turn changes are fast and long silences
are within a turn. The assistant setting censors the end silence instead; THETA is a design parameter.)
"""

from __future__ import annotations

import json
import os
import random

from turnstream.paths import tree_data

TAU = 0.2
PAUSE = "[pause]"
WAIT = "[wait]"
AMI_JSON_ALIGNED = tree_data("ami_pauses", "ami_pauses.json")  # shipped in the source tree (data/ami_pauses/)
AMI_JSON_VAD2 = tree_data("ami_pauses", "ami_pauses_vad2.json")
# TURNSTREAM_PAUSE_PMF: "vad2" = the headset-VAD pmf (Stage C vad2 and the main line), "aligned" or unset = the
# aligned-word pmf (Stages B and C before vad2), or a path to a pmf JSON (e.g. one re-measured with
# turnstream.data.ami.vad2_report).
_PMF = os.environ.get("TURNSTREAM_PAUSE_PMF", "")
AMI_JSON = AMI_JSON_VAD2 if _PMF == "vad2" else (AMI_JSON_ALIGNED if _PMF in ("", "aligned") else _PMF)
PMF_NAME = "vad2" if _PMF == "vad2" else ("aligned" if _PMF in ("", "aligned") else os.path.basename(_PMF))


def index_pauses(users: list[str]) -> list[str]:
    """Stage B4t2 tick index: every PAUSE round becomes "[pause k]", k = ticks since the last user text
    (1 for the first pause after it). Other rounds are unchanged."""
    out, k = [], 0
    for u in users:
        if u == PAUSE:
            k += 1
            out.append(f"[pause {k}]")
        else:
            k = 0
            out.append(u)
    return out


def pause_index_env() -> bool:
    """Evals of the tick-index cells: TURNSTREAM_PAUSE_INDEX=1 renders the episode rounds through index_pauses."""
    return os.environ.get("TURNSTREAM_PAUSE_INDEX", "") == "1"


TEXT_WITHIN = (0.8, 0.15, 0.05)  # P(k = 0, 1, 2) for text-like within-material pauses (sample_text_within)


class PauseModel:
    def __init__(self, path: str = AMI_JSON, pi: float = 0.303, theta: float = 0.5, kmax: int = 15):
        a = json.load(open(path))
        assert abs(a["tau"] - TAU) < 1e-9
        self.within = a["pmf"]["within_sent"]
        self.end_turn = a["pmf"]["end_turn"]
        self.pi, self.theta, self.kmax = pi, theta, kmax
        self._cum = []
        c = 0.0
        for p in self.within:
            c += p
            self._cum.append(c)

    def survival(self, k: int) -> float:
        return sum(self.within[k:]) if k < len(self.within) else 0.0

    def hazard(self, k: int) -> float:
        return self.pi / (self.pi + (1 - self.pi) * self.survival(k))

    def kstar(self) -> int:
        return next(k for k in range(len(self.within) + 1) if k >= len(self.within) or self.hazard(k) >= self.theta)

    def sample_within(self, rng: random.Random) -> int:
        u = rng.random()
        for k, c in enumerate(self._cum):
            if u <= c:
                return k
        return len(self._cum) - 1

    def sample_text_within(self, rng: random.Random) -> int:
        """Text-like within-material pause (Stage C c1t: pasted or typed material): P(>= 1 tick) = 0.2,
        at most 2 ticks (TEXT_WITHIN). One rng draw, like sample_within."""
        u = rng.random()
        c = 0.0
        for k, q in enumerate(TEXT_WITHIN):
            c += q
            if u <= c:
                return k
        return len(TEXT_WITHIN) - 1

    def sample_long_within(self, rng: random.Random, kmin: int) -> int:
        """A within-turn pause conditioned on lasting >= kmin ticks (false-end samples)."""
        tail = [(k, p) for k, p in enumerate(self.within) if k >= kmin and p > 0]
        z = sum(p for _, p in tail)
        u, c = rng.random() * z, 0.0
        for k, p in tail:
            c += p
            if u <= c:
                return k
        return tail[-1][0]

    def sample_done(self, rng: random.Random) -> int:
        """Ticks of staying quiet after an answer (m ~ p_end truncated to kmax)."""
        p = self.end_turn[: self.kmax + 1]
        z = sum(p)
        u, c = rng.random() * z, 0.0
        for k, x in enumerate(p):
            c += x
            if u <= c:
                return k
        return self.kmax


def text_survival(k: int) -> float:
    """P(text-like within pause >= k ticks) (TEXT_WITHIN)."""
    return sum(TEXT_WITHIN[k:]) if k < len(TEXT_WITHIN) else 0.0


def rendered_ami_survival(pm: "PauseModel", k: int) -> float:
    """P(rendered AMI within pause >= k ticks): pause_layout truncates inserted pauses at pm.kmax."""
    return pm.survival(k) if k <= pm.kmax else 0.0


def end_hazard(pi: float, surv: float) -> float:
    """h = P(done | silent for k ticks) = pi / (pi + (1 - pi) S(k)) (Stage B; the end silence is censored)."""
    return pi / (pi + (1 - pi) * surv)


def k_threshold(pi: float, theta: float, surv, kmax: int = 60) -> int:
    """Stage C c12di answer tick: the first k with end_hazard(pi, surv(k)) >= theta."""
    return next(k for k in range(kmax + 1) if k == kmax or end_hazard(pi, surv(k)) >= theta)

