"""End-of-input dependency for the conclusion (R4c).

Marks output segments `close`: they wait for the <|im_end|> of the user message that holds their deps (render.py).
- The conclusion block opens with "Based on the step-by-step reasoning above" (the first such segment; else the
  first final-answer line).
- Every final-answer line ("Therefore, the answer is"): after a post-close event (second user message) the new
  final line waits for that message's <|im_end|> too.
- Fallback for output streams with neither marker (self-distilled content, which ends "Final answer: \boxed{X}"):
  every segment of kind "final" (import_ms_sec5.FINAL_RE or the last line of a part) is closed; the first one opens
  the conclusion, a later one after a post-close event waits for that message. In the R4c trace file this changes
  1 of 32,909 traces. (R6, c0e3ddb, closed only the first final segment; its traces have no post-close events.)
Then the answer is committed only after the input has closed. Training also contains the state "input closed,
output idle -> resume" that asap placement never produced: the last lines used to be predicted one tick before the
user <|im_end|> became visible.
Anchored events must be rendered with Layout(event_msg="second").
"""

from __future__ import annotations

import copy

from .trace import Trace

OPEN = "Based on the step-by-step reasoning above"
FINAL = "Therefore, the answer is"


def close_trace(trace: Trace) -> Trace:
    t = copy.deepcopy(trace)
    for o in t.outputs:
        segs = o.segments
        i = next((k for k, g in enumerate(segs) if g.text.lstrip().startswith(OPEN)), None)
        if i is None:
            i = next((k for k, g in enumerate(segs) if FINAL in g.text), None)
        marked = i is not None
        if i is None:
            i = next((k for k, g in enumerate(segs) if g.kind == "final"), None)
        if i is not None:
            segs[i].close = True
        for g in segs:
            if FINAL in g.text or (not marked and g.kind == "final"):
                g.close = True
    return t
