"""Applied counters for opt-in features (three silent no-ops of feature flags in one week: RT_STRIP_BOX
never set by the pilot runner, the strip gate testing a field no spec has, a decide ordering that made status-first
unreachable). Every opt-in feature of the teacher, p2_clean and p2_filter calls hit where it actually acts on an
episode or segment; the counters go into the run's stats (run_info.json "features", clean_report.json "features",
feature_stats_filter.json) and analysis/exp02/pilot_features.py prints them per cell and fails when a feature the cell
is expected to use is off, or on with 0 applications over >= 20 episodes.

  hit(feature, ep, key="applied", n=1)   ep: an episode key (ep_key(spec)) or None; key: "applied" is the count the
                                         check uses; other keys (e.g. "checked", "fired") are reported only
  snapshot(n_episodes)                   {"enabled": {feature: env value}, "counts": {feature: {key: n, "episodes": k}}}

Per process; the teacher (p2_build), p2_clean and the filter (clean_eval) each write their own snapshot.
"""
from __future__ import annotations

import collections
import os

# feature -> (env variable, value that enables it, stage). "stage" names the process whose snapshot holds its counts.
FEATURES = {
    # teacher (p2_build)
    "prompt_merged": ("RT_TEACHER_PROMPT", "merged", "build"),
    "listen2": ("RT_LISTEN2", "1", "build"),
    "lmath_spoken_cue": ("RT_LMATH_SPOKEN", "1", "build"),
    "shortmath_spoken_cue": ("RT_SHORTMATH_SPOKEN", "1", "build"),
    "lmath_v2": ("RT_LMATH_V2", "1", "build"),
    "lmath_v2_shift": ("RT_LMATH_V2_SHIFT", "1", "build"),
    "say_resample": ("RT_SAY_RESAMPLE", "1", "build"),
    "say_noskip": ("RT_SAY_NOSKIP", "1", "build"),
    "say_brackets": ("RT_SAY_BRACKETS", "1", "build"),
    "say_unimath": ("RT_SAY_UNIMATH", "1", "build"),
    "nullack4": ("RT_NULLACK", None, "build"),      # resume override nullack, ④ cue (no env flag)
    "nullack5": ("RT_NULLACK", None, "build"),      # resume override nullack, ⑤ cue (no env flag)
    "ack5_cue": ("RT_NULLACK", None, "build"),      # resume override ack5, the constrained ⑤ request
    "ack4_cue": ("RT_NULLACK", None, "build"),      # resume override ack4, the constrained ④ ack
    "cont4": ("RT_NULLACK", None, "build"),         # resume override ack4, the prefix continuation
    "bchunk_req": ("RT_BCHUNK_REQ", "1", "build"),
    "cl_policy": ("RT_CL_POLICY", "1", "build"),
    "context_guard": ("RT_CTX_GUARD", None, "build"),      # always on: episodes ended before a request overflowed
    "request_isolated": ("RT_REQ_ISOLATE", None, "build"),  # always on: episodes whose request vLLM rejected
    "corr_direct_cue": ("RT_CORR_DIRECT", "1", "build"),
    "corr_direct_cue2": ("RT_CORR_DIRECT", "2", "build"),
    "corr_direct_cue3": ("RT_CORR_DIRECT", "3", "build"),
    # p2_clean
    "strip_box": ("RT_STRIP_BOX", "1", "clean"),
    "clean5": ("RT_CLEAN5", "1", "clean"),
    "relayout2": ("RT_RELAYOUT2", "1", "clean"),
    "clean_utt": ("RT_CLEAN_UTT", "1", "clean"),
    "halfsent": ("RT_HALFSENT", "1", "clean"),
    # p2_filter (clean_eval)
    "latex_gate_lmath_v2": ("RT_LMATH_V2_GATE", None, "filter"),   # always on for lmath_v2 specs (no env flag)
    "spoken_tail": ("RT_SPOKEN_TAIL", "1", "filter"),
    "slot_rule": ("RT_SLOT_RULE", None, "filter"),                  # always on for math tasks (no env flag)
    "answer_ref_offline2": ("RT_ANSWER_REF", "offline2", "filter"),   # the offline-reference answer rule (full run)
    "unimath_gate": ("RT_UNIMATH_GATE", "1", "filter"),             # the adopted unicode-math rule (a3)
}

_counts: dict = collections.defaultdict(collections.Counter)
_eps: dict = collections.defaultdict(set)


def ep_key(spec: dict | None):
    if not spec:
        return None
    return (spec.get("id"), spec.get("round", 0), spec.get("cand", 0), spec.get("attempt"))


def hit(feature: str, ep=None, key: str = "applied", n: int = 1):
    assert feature in FEATURES, feature
    _counts[feature][key] += n
    if ep is not None and key == "applied":
        _eps[feature].add(ep)


def enabled(feature: str) -> bool:
    var, val, _ = FEATURES[feature]
    return True if val is None else os.environ.get(var, "") == val


def snapshot(stage: str | None = None, n_episodes: int | None = None) -> dict:
    feats = [f for f, (_, _, st) in FEATURES.items() if stage is None or st == stage]
    return dict(stage=stage, n_episodes=n_episodes,
                enabled={f: enabled(f) for f in feats},
                counts={f: dict(_counts[f], episodes=len(_eps[f])) for f in feats if _counts[f] or _eps[f]})


def reset():
    _counts.clear()
    _eps.clear()
