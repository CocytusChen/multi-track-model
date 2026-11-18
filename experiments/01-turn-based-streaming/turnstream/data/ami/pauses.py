"""Pause distributions from the AMI Meeting Corpus manual annotations (Stage B; docs/method.md
section 1). Reads the NXT word layer (words/<meeting>.<speaker>.words.xml; forced-aligned start / end times;
punctuation tokens with punc="true") and writes the within-turn and end-of-turn gap distributions in ticks.

Turns: all speakers' words of a meeting in start-time order form runs of one speaker. A run of at most BC_WORDS
words and at most BC_SEC seconds between two runs of the same other speaker is a backchannel ("yeah", "mm-hmm") and
does not take the floor. After dropping backchannels, adjacent runs of one speaker merge into a turn.
Gaps (seconds, then ticks of TAU = round(gap / TAU), negative gaps / overlaps = 0):
  within_word   between consecutive words inside a sentence of one turn
  within_sent   between a sentence-final word (followed by . ? !) and the next word of the same turn
  end_turn      from the last word of a turn to the first word of the next turn (another speaker)
Hazard at a sentence boundary that has been silent for k ticks:
  h(k) = pi S_end(k) / (pi S_end(k) + (1 - pi) S_sent(k)), S(k) = P(gap >= k ticks), pi = share of sentence
  boundaries that end a turn; k* = the first k with h(k) >= 0.5. An isotonic (non-decreasing) fit of h is reported
  too, in case the raw h is not monotone.
Usage: python -I -m turnstream.data.ami.pauses AMI_DIR OUT.json   (AMI_DIR: the unpacked annotations; run with -I, the
       data dir is untrusted)
"""

import collections
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

TAU = 0.2
BC_WORDS, BC_SEC = 2, 1.0
KMAX = 50          # pmfs up to 50 ticks (10 s); longer gaps go to the last bin
SENT_END = {".", "?", "!"}


def load_meeting(files):
    ws = []
    for f in files:
        spk = os.path.basename(f).split(".")[1]
        for e in ET.parse(f).getroot():
            if not e.tag.endswith("w"):
                continue
            try:
                s, t = float(e.get("starttime")), float(e.get("endtime"))
            except (TypeError, ValueError):
                continue
            ws.append(dict(s=s, t=t, spk=spk, txt=(e.text or "").strip(), punc=e.get("punc") == "true"))
    ws.sort(key=lambda w: (w["s"], w["t"]))
    words = []  # punctuation attaches to the previous word of the same speaker
    last = {}
    for w in ws:
        if w["punc"]:
            if w["spk"] in last and w["txt"] in SENT_END:
                last[w["spk"]]["sent_end"] = True
            continue
        w["sent_end"] = False
        words.append(w)
        last[w["spk"]] = w
    return words


def turns_of(words):
    runs = []
    for w in words:
        if runs and runs[-1][0]["spk"] == w["spk"]:
            runs[-1].append(w)
        else:
            runs.append([w])
    keep = []
    for i, r in enumerate(runs):
        bc = (len(r) <= BC_WORDS and r[-1]["t"] - r[0]["s"] <= BC_SEC and 0 < i < len(runs) - 1
              and runs[i - 1][0]["spk"] == runs[i + 1][0]["spk"] != r[0]["spk"])
        if not bc:
            keep.append(r)
    turns = []
    for r in keep:
        if turns and turns[-1][0]["spk"] == r[0]["spk"]:
            turns[-1].extend(r)
        else:
            turns.append(list(r))
    return turns


def ticks(g):
    return min(KMAX, max(0, int(round(g / TAU))))


def main():
    src, out = sys.argv[1], sys.argv[2]
    by = collections.defaultdict(list)
    for f in glob.glob(os.path.join(src, "words", "*.words.xml")):
        by[os.path.basename(f).split(".")[0]].append(f)
    C = {k: collections.Counter() for k in ("within_word", "within_sent", "end_turn")}
    secs = {k: [] for k in C}
    n_turns = n_words = 0
    for m, files in sorted(by.items()):
        words = load_meeting(files)
        n_words += len(words)
        ts = turns_of(words)
        n_turns += len(ts)
        for j, tr in enumerate(ts):
            for a, b in zip(tr, tr[1:]):
                g = b["s"] - a["t"]
                k = "within_sent" if a["sent_end"] else "within_word"
                C[k][ticks(g)] += 1
                secs[k].append(max(0.0, g))
            if j + 1 < len(ts):
                g = ts[j + 1][0]["s"] - tr[-1]["t"]
                C["end_turn"][ticks(g)] += 1
                secs["end_turn"].append(max(0.0, g))
    pmf = {k: [C[k][i] / max(1, sum(C[k].values())) for i in range(KMAX + 1)] for k in C}
    surv = {k: [sum(p[i:]) for i in range(KMAX + 1)] for k, p in pmf.items()}
    n_sent, n_end = sum(C["within_sent"].values()), sum(C["end_turn"].values())
    pi = n_end / (n_end + n_sent)
    h = [pi * surv["end_turn"][k] / (pi * surv["end_turn"][k] + (1 - pi) * surv["within_sent"][k])
         if (surv["end_turn"][k] + surv["within_sent"][k]) > 0 else 1.0 for k in range(KMAX + 1)]
    iso, run = [], 0.0  # non-decreasing envelope (pool-adjacent-violators would be equal here for a max-envelope check)
    for x in h:
        run = max(run, x)
        iso.append(run)
    kstar = next((k for k, x in enumerate(iso) if x >= 0.5), None)
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))] if xs else None  # noqa: E731
    res = dict(source="AMI Meeting Corpus manual annotations (release 1.7 / download v1.6.2), words layer; CC BY 4.0, "
                      "AMI project; gaps derived by turnstream/data/ami/pauses.py",
               tau=TAU, bc_words=BC_WORDS, bc_sec=BC_SEC, kmax=KMAX, meetings=len(by), words=n_words, turns=n_turns,
               counts={k: sum(c.values()) for k, c in C.items()}, pi_end=round(pi, 4),
               seconds={k: dict(median=q(v, 0.5), p75=q(v, 0.75), p90=q(v, 0.9), p99=q(v, 0.99)) for k, v in secs.items()},
               pmf=pmf, hazard=[round(x, 4) for x in h], hazard_iso=[round(x, 4) for x in iso],
               hazard_monotone=all(b >= a - 1e-9 for a, b in zip(h, h[1:])), kstar=kstar)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("pmf",)}, indent=None)[:3000])


if __name__ == "__main__":
    main()
