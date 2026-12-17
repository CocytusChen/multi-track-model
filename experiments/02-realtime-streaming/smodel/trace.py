"""Abstract trace format v0 (docs/design_pipeline.md §2).

A trace holds content per stream, dependency labels and (optionally) a recorded arrival process.
Text is stored untokenized; renderers tokenize.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator


@dataclass
class Segment:
    id: str
    text: str
    dep: dict[str, int] = field(default_factory=dict)  # stream name -> number of its segments that must have arrived
    after: list[str] = field(default_factory=list)  # ids of output segments (any stream) that must be finished
    kind: str | None = None  # e.g. "final"
    at: dict | None = None  # input event anchored to the output: {"after": output segment id, "frac": float | None}
    #                         (first token arrives inside that segment's span; render.py)
    close: bool = False  # output segment: also waits for the <|im_end|> of the user message that holds its deps
    #                      (end of input; smodel.close)


@dataclass
class Stream:
    name: str
    role: str  # "static" | "input" | "output"
    text: str | None = None  # static streams
    segments: list[Segment] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return self.text if self.role == "static" else "".join(s.text for s in self.segments)


@dataclass
class Trace:
    id: str
    task: str
    streams: list[Stream]
    source: dict = field(default_factory=dict)
    dep_meta: dict = field(default_factory=dict)
    answer: dict = field(default_factory=dict)
    arrival: dict | None = None

    def stream(self, name: str) -> Stream:
        for s in self.streams:
            if s.name == name:
                return s
        raise KeyError(name)

    @property
    def inputs(self) -> list[Stream]:
        return [s for s in self.streams if s.role == "input"]

    @property
    def outputs(self) -> list[Stream]:
        return [s for s in self.streams if s.role == "output"]

    def to_json(self) -> str:
        d = asdict(self)
        for s in d["streams"]:
            if s["role"] == "static":
                s.pop("segments")
            else:
                s.pop("text")
                for seg in s["segments"]:
                    for k in ("after", "kind", "at", "close"):
                        if not seg[k]:
                            seg.pop(k)
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        streams = []
        for s in d["streams"]:
            segs = [Segment(id=g["id"], text=g["text"], dep=dict(g.get("dep", {})), after=list(g.get("after", [])),
                            kind=g.get("kind"), at=g.get("at"), close=bool(g.get("close", False)))
                    for g in s.get("segments", [])]
            streams.append(Stream(name=s["name"], role=s["role"], text=s.get("text"), segments=segs))
        return cls(id=d["id"], task=d["task"], streams=streams, source=d.get("source", {}),
                   dep_meta=d.get("dep_meta", {}), answer=d.get("answer", {}), arrival=d.get("arrival"))

    def validate(self) -> list[str]:
        """Returns a list of warnings; raises ValueError on hard errors."""
        warnings = []
        names = [s.name for s in self.streams]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.id}: duplicate stream names")
        n_seg = {s.name: len(s.segments) for s in self.streams if s.role == "input"}
        seg_ids = {}
        for s in self.streams:
            if s.role == "static":
                if not s.text:
                    raise ValueError(f"{self.id}: static stream {s.name} without text")
                continue
            if s.role not in ("input", "output"):
                raise ValueError(f"{self.id}: bad role {s.role}")
            for g in s.segments:
                if not g.text:
                    raise ValueError(f"{self.id}: empty segment {g.id}")
                if g.id in seg_ids:
                    raise ValueError(f"{self.id}: duplicate segment id {g.id}")
                seg_ids[g.id] = s.name
        out_ids = {g.id for o in self.outputs for g in o.segments}
        for s in self.inputs:
            ev = [i for i, g in enumerate(s.segments) if g.at]
            if ev and ev != list(range(ev[0], len(s.segments))):
                raise ValueError(f"{self.id}: anchored input events must be the trailing segments of {s.name}")
            for i in ev:
                if s.segments[i].at.get("after") not in out_ids:
                    raise ValueError(f"{self.id}: event {s.segments[i].id} anchored to unknown output segment")
        for s in self.outputs:
            run = {}
            for g in s.segments:
                for src, k in g.dep.items():
                    if src not in n_seg:
                        raise ValueError(f"{self.id}: {g.id} depends on unknown input stream {src}")
                    if not 0 <= k <= n_seg[src]:
                        raise ValueError(f"{self.id}: {g.id} dep {src}={k} out of range")
                    if k < run.get(src, 0):
                        warnings.append(f"{g.id}: non-monotone dep {src}={k} < {run[src]}")
                    run[src] = max(run.get(src, 0), k)
                for a in g.after:
                    if a not in seg_ids or seg_ids[a] not in [o.name for o in self.outputs]:
                        raise ValueError(f"{self.id}: {g.id} after unknown output segment {a}")
        return warnings


def read_traces(path: str) -> Iterator[Trace]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield Trace.from_dict(json.loads(line))


def write_traces(path: str, traces: Iterable[Trace]) -> int:
    n = 0
    with open(path, "w") as f:
        for t in traces:
            f.write(t.to_json() + "\n")
            n += 1
    return n
