"""Wrap a trace's user input in the released eval prompt.

  "Problem: " + question ... + "\\n\\nOutput your final answer as:\\nFinal answer: \\boxed{<VALUE>}\\n\\n<VALUE> must be …\\n"

The "Problem: " prefix joins the first input segment. The format block is a new input segment, inserted after the
last ordinary segment and before any trailing output-anchored events (render.py `at`), as in the T7 conditions:
- o1_endq keeps its correction before the block;
- o1_mid keeps it inside the question;
- o3 events still come last.
Output deps count input segments, so a dep k that reaches past the insertion point is shifted by one. Deps that
stop at the question do not wait for the block. Output content is unchanged: the target behaviour is to ignore the
wrapper.
"""

from __future__ import annotations

import copy
import re

from .trace import Segment, Trace

FMT_GSM8K = ("Output your final answer as:\nFinal answer: \\boxed{<VALUE>}\n\n"
             "<VALUE> must be a single integer or decimal number.\n")
FMT_MATH = ("Output your final answer as:\nFinal answer: \\boxed{<VALUE>}\n\n"
            "<VALUE> must be the final simplified answer (may be an expression).\n")
NUM_ANSWER = re.compile(r"answer is \*\*\s*\$?-?[\d,]*\.?\d+\s*(?:[a-zA-Z%]+[a-zA-Z ]*)?\*\*")


def wrap_kind(trace: Trace) -> str:
    """Format block from metadata: the prompt a self-distilled output was generated under (source.generator.prompt),
    else GSM8K for GSM8K problems (T8), MATH for self-distilled openmath; released openmath (no metadata) keeps the
    old answer-string rule (gsm8k-style block for numeric final answers). Until 24 Oct the answer-string rule was used
    for every trace, which gave self-distilled T8 traces ("Final answer: \\boxed{N}") the MATH block (R6)."""
    g = trace.source.get("generator") or {}
    if g.get("prompt") in ("gsm8k", "math500"):
        return "gsm8k" if g["prompt"] == "gsm8k" else "math"
    if trace.source.get("dataset") == "openai/gsm8k":
        return "gsm8k"
    if g.get("model") == "Qwen3-1.7B":
        return "math"
    last = trace.outputs[0].segments[-1].text if trace.outputs else ""
    return "gsm8k" if NUM_ANSWER.search(last) else "math"


def wrap_trace(trace: Trace, kind: str | None = None) -> Trace:
    t = copy.deepcopy(trace)
    kind = kind or wrap_kind(trace)
    user = t.inputs[0]
    segs = user.segments
    ins = next((i for i, g in enumerate(segs) if g.at), len(segs))  # before trailing anchored events
    segs[0].text = "Problem: " + segs[0].text
    prev = segs[ins - 1]
    prev.text = prev.text.rstrip() + "\n\n"
    segs.insert(ins, Segment(id=f"{user.name[0]}fmt", text=FMT_GSM8K if kind == "gsm8k" else FMT_MATH))
    for o in t.outputs:
        for g in o.segments:
            k = g.dep.get(user.name, 0)
            if k > ins:
                g.dep[user.name] = k + 1
    t.source = dict(t.source, wrapped=kind)
    return t
