"""The AMI meetings whose individual-headset audio is downloaded for the pause re-measurement (option A;
docs/data.md).

Rule: 40 of the 171 meetings in the pause set (words layer), stratified by the meeting-ID prefix, which encodes type
and site: scenario ES (Edinburgh), IS (IDIAP), TS (TNO); non-scenario EN (Edinburgh), IB, IN (IDIAP). Per prefix
round(40 * share): ES 14, IS 9, TS 9, EN 4, IB 2, IN 2 (sum 40). Within a prefix: random.Random(0).sample over the
sorted meeting IDs, after excluding the meetings the AMI README lists with incomplete / incorrect timings (TS3009c,
EN2002a, EN2002c, EN2003a). Files: every Headset-<n>.wav of the meeting (n = the segment channel of each speaker).
Usage: python -m turnstream.data.ami.audio_sample MEETINGS.txt SIZES.tsv OUT.json
       (MEETINGS.txt: the pause-set meeting IDs; SIZES.tsv: meeting, signal, "status bytes" from HTTP HEAD)
"""

import collections
import json
import random
import sys

ALLOC = {"ES": 14, "IS": 9, "TS": 9, "EN": 4, "IB": 2, "IN": 2}
BAD = {"TS3009c", "EN2002a", "EN2002c", "EN2003a"}
URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror//amicorpus/{m}/audio/{m}.{f}.wav"


def main():
    meetings = sorted({l.strip() for l in open(sys.argv[1]) if l.strip()})
    sizes = collections.defaultdict(dict)
    for l in open(sys.argv[2]):
        m, f, st = l.rstrip("\n").split("\t")
        code, *n = st.split()
        if code == "200" and f.startswith("Headset"):
            sizes[m][f] = int(n[0])
    by = collections.defaultdict(list)
    for m in meetings:
        if m not in BAD:
            by[m[:2]].append(m)
    rng = random.Random(0)
    pick = []
    for p in sorted(ALLOC):
        pick += sorted(rng.sample(by[p], ALLOC[p]))
    files = [dict(meeting=m, signal=f, bytes=sizes[m][f], url=URL.format(m=m, f=f)) for m in pick for f in sorted(sizes[m])]
    out = dict(rule=__doc__.split("Usage:")[0].strip(), seed=0, alloc=ALLOC, excluded=sorted(BAD), meetings=pick,
               files=files, total_bytes=sum(x["bytes"] for x in files))
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(f"{len(pick)} meetings, {len(files)} files, {out['total_bytes'] / 1e9:.2f} GB")
    print(" ".join(pick))


if __name__ == "__main__":
    main()
