"""Audit of the AMI within_sent pause pmf for an alignment artefact (analysis only, nothing changed).

Uses turnstream/data/ami/pauses.py's own loading and turn building (same backchannel rule, same sentence-end marks), and
reports for within-turn sentence boundaries (sentence-final word -> next word of the same turn):
  (2) the raw gap histogram (next word start - previous word end), 50 ms bins up to 3 s, plus the tick binning
      round(gap / 0.2) used for the pmf;
  (3) gaps exactly 0, negative (overlaps; clipped to 0 ticks in the pmf), and the share in (0, 0.1) s;
  and, as an absorption check: the duration of the sentence-final word at a 0 gap vs at a > 0.1 s gap, and vs the
      same word types inside sentences (if the aligner puts the silence into the word, final words at 0 gaps are long);
  also the same histogram for within_word boundaries, for comparison.
Usage: python -I -m turnstream.data.ami.gap_audit AMI_DIR [segments]   (AMI_DIR = $TURNSTREAM_ROOT/data/ami/x; -I: the data is
       untrusted; "segments": the same-segment vs cross-segment split and the manual segment gaps)
"""

import collections
import glob
import os
import statistics
import sys

from turnstream.data.ami import pauses as ap


def main():
    src = sys.argv[1]
    by = collections.defaultdict(list)
    for f in glob.glob(os.path.join(src, "*.words.xml")) + glob.glob(os.path.join(src, "words", "*.words.xml")):
        by[os.path.basename(f).split(".")[0]].append(f)
    gaps = {"within_sent": [], "within_word": []}
    fin = []  # (gap, final word duration, word text)
    dur_inside = collections.defaultdict(list)
    for m, files in sorted(by.items()):
        words = ap.load_meeting(files)
        for tr in ap.turns_of(words):
            for a, b in zip(tr, tr[1:]):
                g = b["s"] - a["t"]
                k = "within_sent" if a["sent_end"] else "within_word"
                gaps[k].append(g)
                if a["sent_end"]:
                    fin.append((g, a["t"] - a["s"], a["txt"].lower()))
                else:
                    dur_inside[a["txt"].lower()].append(a["t"] - a["s"])
    print(f"meetings {len(by)}")
    for k, G in gaps.items():
        n = len(G)
        zero = sum(g == 0 for g in G)
        neg = sum(g < 0 for g in G)
        small = sum(0 < g < 0.1 for g in G)
        print(f"\n== {k}: n {n}; exactly 0: {zero} ({100 * zero / n:.1f}%); negative (overlap): {neg} "
              f"({100 * neg / n:.1f}%); (0, 0.1) s: {small} ({100 * small / n:.1f}%); tick 0 (< 0.1 s incl. <= 0): "
              f"{100 * sum(g < 0.1 for g in G) / n:.1f}%")
        h = collections.Counter(min(60, int(max(0.0, g) / 0.05)) for g in G if g > 0)
        print("  raw gap histogram, 50 ms bins, gaps > 0 only (bin start in ms: % of all boundaries):")
        row = []
        for b in range(60):
            row.append(f"{b * 50}:{100 * h[b] / n:.2f}")
        print("   " + "  ".join(row[:20]))
        print("   " + "  ".join(row[20:40]))
        print("   " + "  ".join(row[40:60]) + f"  >=3000:{100 * h[60] / n:.2f}")
        tk = collections.Counter(ap.ticks(g) for g in G)
        print("  ticks (round(gap/0.2), <= 0 -> 0): " + " ".join(f"{t}:{100 * tk[t] / n:.1f}" for t in range(13)))
    # absorption check
    z = [d for g, d, w in fin if g == 0]
    p = [d for g, d, w in fin if g > 0.1]
    print(f"\nsentence-final word duration: at a 0 gap median {statistics.median(z):.3f} s (n {len(z)}); at a > 0.1 s "
          f"gap median {statistics.median(p):.3f} s (n {len(p)})")
    ratio_z, ratio_p = [], []
    for g, d, w in fin:
        if len(dur_inside[w]) >= 20:
            r = d / statistics.median(dur_inside[w])
            (ratio_z if g == 0 else ratio_p if g > 0.1 else []).append(r)
    print(f"  ratio to the same word's median duration inside sentences: at a 0 gap median {statistics.median(ratio_z):.2f}"
          f" (n {len(ratio_z)}); at a > 0.1 s gap median {statistics.median(ratio_p):.2f} (n {len(ratio_p)})")
    for thr in (1.5, 2.0, 3.0):
        print(f"  share with the final word >= {thr}x its inside-sentence median: 0 gap "
              f"{100 * sum(r >= thr for r in ratio_z) / len(ratio_z):.0f}%, > 0.1 s gap "
              f"{100 * sum(r >= thr for r in ratio_p) / len(ratio_p):.0f}%")


if __name__ == "__main__" and not (len(sys.argv) > 2 and sys.argv[2] == "segments"):
    main()


def load_with_segments(files, segdir):
    """As ami_pauses.load_meeting, plus each word's segment (the segments layer; transcriber_start / _end are the
    manual segment times)."""
    import re
    import xml.etree.ElementTree as ET
    ws = []
    for f in files:
        spk = os.path.basename(f).split(".")[1]
        base = os.path.basename(f).replace(".words.xml", "")
        idx = {}
        for e in ET.parse(f).getroot():
            if not e.tag.endswith("w"):
                continue
            wid = e.get("{http://nite.sourceforge.net/}id")
            try:
                s, t = float(e.get("starttime")), float(e.get("endtime"))
            except (TypeError, ValueError):
                continue
            idx[wid] = len(ws)
            ws.append(dict(s=s, t=t, spk=spk, txt=(e.text or "").strip(), punc=e.get("punc") == "true", seg=None))
        sf = os.path.join(segdir, base + ".segments.xml")
        if os.path.exists(sf):
            for k, sg in enumerate(ET.parse(sf).getroot()):
                ts, te = sg.get("transcriber_start"), sg.get("transcriber_end")
                for ch in sg:
                    m = re.search(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?", ch.get("href", ""))
                    if not m:
                        continue
                    a, b = m.group(1), m.group(2) or m.group(1)
                    if a in idx and b in idx:
                        for i in range(idx[a], idx[b] + 1):
                            ws[i]["seg"] = (base, k, float(ts), float(te))
    ws.sort(key=lambda w: (w["s"], w["t"]))
    words, last = [], {}
    for w in ws:
        if w["punc"]:
            if w["spk"] in last and w["txt"] in ap.SENT_END:
                last[w["spk"]]["sent_end"] = True
            continue
        w["sent_end"] = False
        words.append(w)
        last[w["spk"]] = w
    return words


def segment_split(src):
    by = collections.defaultdict(list)
    for f in glob.glob(os.path.join(src, "words", "*.words.xml")):
        by[os.path.basename(f).split(".")[0]].append(f)
    same, cross, tgap = [], [], []
    for m, files in sorted(by.items()):
        for tr in ap.turns_of(load_with_segments(files, os.path.join(src, "segments"))):
            for a, b in zip(tr, tr[1:]):
                if not a["sent_end"] or a["seg"] is None or b["seg"] is None:
                    continue
                g = b["s"] - a["t"]
                if a["seg"][:2] == b["seg"][:2]:
                    same.append(g)
                else:
                    cross.append(g)
                    tgap.append(b["seg"][2] - a["seg"][3])
    n = len(same) + len(cross)
    print(f"\n(segments) within-turn sentence boundaries with both words in a segment: {n}")
    print(f"  same segment: {len(same)} ({100 * len(same) / n:.1f}%); aligned gap exactly 0 in "
          f"{100 * sum(g == 0 for g in same) / max(1, len(same)):.1f}%, > 0.1 s in {100 * sum(g > 0.1 for g in same) / max(1, len(same)):.1f}%")
    print(f"  cross segment: {len(cross)} ({100 * len(cross) / n:.1f}%); aligned gap exactly 0 in "
          f"{100 * sum(g == 0 for g in cross) / max(1, len(cross)):.1f}%, > 0.1 s in {100 * sum(g > 0.1 for g in cross) / max(1, len(cross)):.1f}%")
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]  # noqa: E731
    print(f"  cross-segment manual gap (next transcriber_start - transcriber_end): median {q(tgap, .5):.3f} s, "
          f"q10 {q(tgap, .1):.3f}, q25 {q(tgap, .25):.3f}, q75 {q(tgap, .75):.3f}, q90 {q(tgap, .9):.3f}; "
          f"< 0 (overlapping segments) {100 * sum(x < 0 for x in tgap) / len(tgap):.1f}%")
    h = collections.Counter(min(60, int(max(0.0, x) / 0.05)) for x in tgap)
    print("  manual cross-segment gap, 50 ms bins (% of cross-segment boundaries; <= 0 in bin 0): "
          + " ".join(f"{b * 50}:{100 * h[b] / len(tgap):.1f}" for b in range(0, 40)) + f" >=2000: {100 * sum(h[b] for b in range(40, 61)) / len(tgap):.1f}")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "segments":
    segment_split(sys.argv[1].rstrip("/").rsplit("/words", 1)[0])
