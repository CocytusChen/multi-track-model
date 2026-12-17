"""Position of content-committing early openings on Dolly speech input: the standard well-posed content-early metric
.

Categories of the input state at the opening clock (pre-end):
  i_mid    the last arrived main unit is not sentence-final (mid-sentence), or nothing has arrived;
  i_blind  a main word is in progress (onset <= clock < arrival; words arrive at their end) after a sentence end that
           would otherwise be defensible;
  ii       defensible: no word in progress, the last arrived unit ends the request or a constraint sentence, and the
           training prior P(end | k constraints completed) >= 0.4;
  iii      other: a sentence end inside the request or inside a constraint.
well-posed content-early = i_mid + i_blind + iii (review); also reported without i_blind.

Units are rebuilt from the dump itself (each clock's non-marker environment tokens, split in order by the arrival
token counts), so the metric does not depend on the RT_* rendering flags. On the 300 speech Dolly trace episodes the
rebuilt units equal p2_build's rendered units exactly (5 Dec check). The request / constraint boundaries come from the
spec text, compared on lowercase alphanumerics without fillers.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

FILLERS = {"uh", "um", "er", "erm", "hmm"}
# P(end | k constraint sentences completed), arm_S_ts_z source Dolly episodes (8,949) D4
TRAIN_HAZARD = {0: 0.43, 1: 0.49, 2: 0.73, 3: 1.0}
CATEGORIES = ("i_mid", "i_blind", "ii", "iii")
MARKER = re.compile(r"<\|[^|]*\|>")


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", " ".join(w for w in text.lower().split() if w.strip(",.") not in FILLERS))


def boundaries_of(spec: dict) -> list[int]:
    """Normalised lengths at which the request ends (index 0) and each constraint sentence ends (1..n)."""
    cons = [c["text"].strip() for c in spec.get("constraints") or []]
    request = spec["text"]
    for c in cons:
        request = request.replace(c, " ")
    out = [len(norm(request))]
    for c in cons:
        out.append(out[-1] + len(norm(c)))
    return out


def position(clock: int, arrivals: list, units: list[str], spec: dict, sentence_final) -> str:
    """Category of the input state at `clock`. `arrivals`: [clock, utt, unit index, n tokens, onset] records."""
    main = sorted((a for a in arrivals if a[1] == 0), key=lambda a: a[0])
    in_progress = any(len(a) > 4 and a[4] is not None and a[4] <= clock < a[0] for a in main)
    arrived = [a[2] for a in main if a[0] <= clock]
    if not arrived:
        return "i_mid"
    u = max(arrived)
    final = sentence_final(units[u])
    k = None
    if final:
        length = len(norm(" ".join(units[: u + 1])))
        for j, b in enumerate(boundaries_of(spec)):
            if abs(length - b) <= 2:
                k = j
                break
    defensible = final and k is not None and TRAIN_HAZARD.get(k, 0) >= 0.4
    if in_progress:
        return "i_blind" if defensible else "i_mid"
    if not final:
        return "i_mid"
    return "ii" if defensible else "iii"


def dump_units(row: dict, decode) -> list[str]:
    """Primary-input unit texts from a dump row. `decode(list_of_ids) -> str`."""
    by_clock = defaultdict(list)
    for t, role, clock in zip(row["ids"], row["roles"], row["clock_at"]):
        if role != "model":
            by_clock[clock].append(t)
    groups = defaultdict(list)
    for a in sorted(row["arrivals"], key=lambda a: (a[0], a[2])):
        groups[a[0]].append(a)
    units = {}
    for clock, grp in groups.items():
        toks = [t for t in by_clock[clock] if not MARKER.fullmatch(decode([t]).strip() or "x")]
        need = sum(a[3] for a in grp)
        if need > len(toks):
            raise ValueError(f"{row['spec']['id']}: {need} arrival tokens at clock {clock}, {len(toks)} in the timeline")
        toks = toks[len(toks) - need:]
        i = 0
        for a in grp:
            seg, i = toks[i:i + a[3]], i + a[3]
            if a[1] == 0:
                units[a[2]] = decode(seg).strip()
    return [units[k] for k in sorted(units)]


def early_position_metrics(rows, verdict, decode, sentence_final) -> dict | None:
    """Shares (% of Dolly speech episodes) per category of content-committing early openings.
    `verdict(row) -> (content_early: bool, opening_clock | None)`. Returns None without Dolly speech episodes."""
    counts, n = Counter(), 0
    for row in rows:
        spec = row["spec"]
        if spec.get("task") != "dolly" or spec.get("kind") != "speech":
            continue
        n += 1
        content, clock = verdict(row)
        if not content:
            continue
        counts[position(clock, row["arrivals"], dump_units(row, decode), spec, sentence_final)] += 1
    if not n:
        return None
    pct = {k: round(100 * counts[k] / n, 1) for k in CATEGORIES}
    return dict(episodes=n, content_early=round(100 * sum(counts.values()) / n, 1), **pct,
                well_posed=round(100 * (counts["i_mid"] + counts["i_blind"] + counts["iii"]) / n, 1),
                well_posed_excl_blind=round(100 * (counts["i_mid"] + counts["iii"]) / n, 1), counts=dict(counts),
                prior="training P(end | k) >= 0.4 (k = 0/1/2: 0.43/0.49/0.73)")


def scorer_verdict(scorer):
    """Content-early verdict and opening clock as in p3v3_light_compare.dolly_early_metrics."""
    from analysis.exp02 import p3_metrics

    def verdict(row):
        d = p3_metrics.derive_kinds(row, scorer.tok)
        segments = p3_metrics.reply_segments(d, scorer.tok)
        main_last = d.get("main_last", max((a[0] for a in d["arrivals"] if a[1] == 0), default=d["input_end"]))
        if not segments or main_last is None or segments[0][0] >= main_last:
            return False, None
        return scorer.early_verdict(d, main_last) == "content", segments[0][0]
    return verdict
