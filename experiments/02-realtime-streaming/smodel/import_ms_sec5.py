"""Released MS sec5 HF text (guinansu/stream-*) -> abstract traces with lexical-v0 dependency labels.

Segments are lines (a line keeps its trailing newlines), as in the released sentence-aligned data.

lexical-v0 (docs/design_pipeline.md §2.1, review decision Q2: conservative):
  dep(output line) = max of
    - 1 + index of the input line it restates: the input line with the highest Jaccard similarity of content
      words (ties -> later line), if it shares >= RESTATE of that input line's words,
    - 1 + index of the first input line containing each informative word of the output line
      (content words of >= 3 chars, or numbers).
  A line with neither kind of evidence, and every "final" line (answer statements and the last line),
  depends on the full input. Deps are made monotone along each output stream (running max).

Usage: python -m smodel.import_ms_sec5 --data_root $RTSTREAM_ROOT/data/ms_sec5 --task openmath --out traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import re

from .trace import Segment, Stream, Trace, write_traces

SYSTEM_PROMPT = "You are a helpful assistant."
RESTATE = 0.5
TASKS = {
    "openmath": ("stream-2-openmath", ["output"]),
    "squad": ("stream-2-squad", ["output"]),
    "proofwriter": ("stream-2-proofwriter", ["output"]),
    "pubmedqa": ("stream-2-pubmedqa", ["output"]),
    "logicnli": ("stream-3-logicnli", ["output_solve", "output_reflect"]),
}
STOP = set("""a an the of to in on at for and or but is are was were be been being it its this that these those
with as by from into than then so if not no does do did has have had he she they them his her their there
which who whom what when where why how can will would should could may might must also only just""".split())
FINAL_RE = re.compile(r"answer is|\\boxed|final answer|final label", re.I)


def split_lines(text: str) -> list[str]:
    """Lines with their trailing newlines attached; concatenation == text."""
    parts = re.findall(r"[^\n]*\n+|[^\n]+$", text)
    if parts and parts[0].strip() == "" and len(parts) > 1:  # leading blank lines join the first real line
        parts[1] = parts[0] + parts[1]
        parts = parts[1:]
    assert "".join(parts) == text
    return parts


def _stem(w: str) -> str:
    if w.isdigit() or len(w) <= 4:
        return w
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def words(s: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()):
        if w in STOP:
            continue
        if any(c.isdigit() for c in w) or len(w) >= 3:
            out.add(_stem(w))
    return out


def lexical_v0(in_lines: list[str], out_lines: list[str]) -> tuple[list[int], dict]:
    n_in = len(in_lines)
    in_words = [words(x) for x in in_lines]
    first_occ: dict[str, int] = {}
    for i, ws in enumerate(in_words):
        for w in ws:
            first_occ.setdefault(w, i)
    deps, stats = [], {"restate": 0, "word": 0, "fallback": 0, "final": 0}
    for j, line in enumerate(out_lines):
        ow = words(line)
        final = bool(FINAL_RE.search(line)) or j == len(out_lines) - 1
        if final:
            deps.append(n_in)
            stats["final"] += 1
            continue
        d = None
        best, bi = 0.0, None
        for i, iw in enumerate(in_words):
            if len(iw) < 2:
                continue
            jac = len(iw & ow) / len(iw | ow)
            if jac >= best and jac > 0:
                best, bi = jac, i
        if bi is not None and len(in_words[bi] & ow) / len(in_words[bi]) >= RESTATE:
            d = bi + 1
            stats["restate"] += 1
        occ = [first_occ[w] + 1 for w in ow if w in first_occ]
        if occ:
            d = max(d or 0, max(occ))
            stats["word"] += 1
        if d is None:
            d = n_in
            stats["fallback"] += 1
        deps.append(d)
    mono, run = [], 0
    for d in deps:
        run = max(run, d)
        mono.append(run)
    return mono, stats


def row_to_trace(task: str, row: dict, idx: int) -> Trace:
    ds, out_keys = TASKS[task]
    in_lines = split_lines(row["input"])
    user = Stream("user", "input", segments=[Segment(id=f"u{i}", text=t) for i, t in enumerate(in_lines)])
    streams = [Stream("system", "static", text=SYSTEM_PROMPT), user]
    stats_all = {}
    for k in out_keys:
        name = "answer" if k == "output" else k.replace("output_", "")
        prefix = name[0]
        out_lines = split_lines(row[k])
        deps, stats = lexical_v0(in_lines, out_lines)
        segs = []
        for j, (t, d) in enumerate(zip(out_lines, deps)):
            final = bool(FINAL_RE.search(t)) or j == len(out_lines) - 1
            segs.append(Segment(id=f"{prefix}{j}", text=t, dep={"user": d}, kind="final" if final else None))
        streams.append(Stream(name, "output", segments=segs))
        stats_all[name] = stats
    answer = {}
    if "gold" in row:
        answer["gold"] = row["gold"]
    return Trace(id=f"ms_sec5/{task}/{idx:06d}", task=task, streams=streams,
                 source={"dataset": f"guinansu/{ds}", "row": idx},
                 dep_meta={"method": "lexical-v0", "unit": "segment", "version": 1, "stats": stats_all},
                 answer=answer)


def iter_rows(data_root: str, task: str, limit: int | None = None):
    ds, _ = TASKS[task]
    with open(f"{data_root}/{ds}/data.jsonl") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            yield i, json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    agg = {}
    n_warn = 0

    def gen():
        nonlocal n_warn
        for i, row in iter_rows(args.data_root, args.task, args.limit):
            t = row_to_trace(args.task, row, i)
            n_warn += len(t.validate())
            for s, st in t.dep_meta["stats"].items():
                for k, v in st.items():
                    agg.setdefault(s, {}).setdefault(k, 0)
                    agg[s][k] += v
            yield t

    n = write_traces(args.out, gen())
    print(json.dumps({"task": args.task, "traces": n, "warnings": n_warn, "line_evidence": agg}))


if __name__ == "__main__":
    main()
