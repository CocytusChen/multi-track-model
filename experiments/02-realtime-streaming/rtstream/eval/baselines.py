"""Plan 5 baselines on the clock (skeleton; P1 runs them). All are "read, then act" policies, so they need no
streaming model: generate offline with the full input, then convert to time at r tokens/s from the input end.

  answer_now          read fully, answer without thinking: t_ans = tokens until the answer statement / r
  think_budget(N)     read fully, think at most N tokens, then answer: t_ans = (min(N, thought) + answer tokens) / r
  think_unlimited     read fully, think as long as wanted, then answer
  oracle_untimed      the accuracy ceiling (full text, no time limit); same as think_unlimited without T_max
The frontier is accuracy vs t_ans (median / p90) over the think_budget points; P3's pass condition compares the
streaming model to the frontier interpolated at matched accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BaselineRun:
    name: str
    think_tokens: int        # thinking tokens actually used (after the budget cut)
    answer_tokens: int       # reply tokens up to and including the answer statement
    correct: bool


def t_ans(run: BaselineRun, r: float = 50.0) -> float:
    return (run.think_tokens + run.answer_tokens) / r


def no_answer(run: BaselineRun, t_max_s: float, r: float = 50.0) -> bool:
    return t_ans(run, r) > t_max_s


def frontier(points: dict[str, list[BaselineRun]], r: float = 50.0) -> list[dict]:
    """One row per baseline: accuracy and t_ans median / p90 (s)."""
    out = []
    for name, runs in points.items():
        ts = sorted(t_ans(x, r) for x in runs)
        q = lambda p: ts[min(len(ts) - 1, int(p * (len(ts) - 1)))] if ts else None
        out.append(dict(name=name, n=len(runs), acc=sum(x.correct for x in runs) / max(1, len(runs)),
                        t_ans_median=q(0.5), t_ans_p90=q(0.9)))
    return out


BUDGETS = (0, 64, 128, 256, 512, 1024)   # think_budget points (tokens); 0 = answer_now
