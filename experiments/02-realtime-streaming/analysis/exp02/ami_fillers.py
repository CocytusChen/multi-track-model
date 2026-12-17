"""Filler statistics from the AMI manual word transcripts (Exp 02 P0, fillers as input tokens).

Per speaker stream (words.xml, time order), sentences are split at. ? ! punctuation tokens. A filler is a word whose
lower-cased text is in FILLERS. Counted per speaker-meeting:
  - word boundaries by position: sentence start (before the first word), interior (between words of a sentence);
  - fillers at each position (a run of consecutive fillers counts once as an insertion; run lengths recorded);
  - standalone sentences consisting only of fillers (excluded from the insertion rates; counted separately);
  - filler type, duration (end - start), the gap to the previous and next word, and whether a comma follows.
Sentences with fewer than 3 non-filler words are skipped (backchannels, fragments). Output: rtstream/data/ami_fillers.json
Usage: python -I analysis/exp02/ami_fillers.py WORDS_DIR OUT_JSON      (AMI files are untrusted input: run with -I)
"""
import collections, glob, json, os, statistics, sys
import xml.etree.ElementTree as ET

FILLERS = {"um", "uh", "er", "erm", "uhm", "eh", "ah", "mm", "hmm"}
END = {".", "?", "!"}


def stream(path):
    out = []
    for el in ET.parse(path).getroot():
        tag = el.tag.split("}")[-1]
        if tag != "w":
            continue
        try:
            s, e = float(el.get("starttime")), float(el.get("endtime"))
        except (TypeError, ValueError):
            continue
        out.append((s, e, (el.text or "").strip(), el.get("punc") == "true"))
    return out


def sentences(ws):
    cur = []
    for w in ws:
        cur.append(w)
        if w[3] and w[2] in END:
            yield cur
            cur = []
    if cur:
        yield cur


def main(words_dir, out):
    per_spk = []
    types, durs, gap_prev, gap_next, runs = collections.Counter(), [], [], [], collections.Counter()
    comma_after = [0, 0]
    tot = collections.Counter()
    for f in sorted(glob.glob(os.path.join(words_dir, "*.words.xml"))):
        ws = stream(f)
        c = collections.Counter()
        for sent in sentences(ws):
            toks = [w for w in sent if not w[3]]
            lex = [w for w in toks if w[2].lower() not in FILLERS]
            if not toks:
                continue
            if not lex:
                c["standalone"] += 1
                continue
            if len(lex) < 3:
                continue
            c["sentences"] += 1
            # walk word boundaries: before word i (i = 0 start, i > 0 interior), over non-filler words
            i_lex, k = 0, 0
            while k < len(sent):
                w = sent[k]
                if w[3]:
                    k += 1
                    continue
                if w[2].lower() in FILLERS:
                    j, run = k, []
                    while j < len(sent) and (sent[j][3] or sent[j][2].lower() in FILLERS):
                        if not sent[j][3]:
                            run.append(sent[j])
                        j += 1
                    if j >= len(sent):  # fillers at the very end of a sentence: count as interior before the end
                        pos = "final"
                    else:
                        pos = "start" if i_lex == 0 else "interior"
                    c["fill_" + pos] += 1
                    runs[len(run)] += 1
                    for x in run:
                        types[x[2].lower()] += 1
                        durs.append(round(x[1] - x[0], 3))
                    # gaps around the run (to adjacent non-punctuation words in the stream)
                    prev = [x for x in sent[:k] if not x[3]]
                    nxt = [x for x in sent[j:] if not x[3]]
                    if prev:
                        gap_prev.append(round(run[0][0] - prev[-1][1], 3))
                    if nxt:
                        gap_next.append(round(nxt[0][0] - run[-1][1], 3))
                    after = sent[k + 1] if k + 1 < len(sent) else None
                    comma_after[0] += 1
                    comma_after[1] += bool(after is not None and after[3] and after[2] == ",")
                    k = j
                    continue
                c["bound_start" if i_lex == 0 else "bound_interior"] += 1
                i_lex += 1
                k += 1
        if c["sentences"] >= 20:
            per_spk.append(dict(file=os.path.basename(f), sentences=c["sentences"],
                                rate_start=c["fill_start"] / c["sentences"],
                                rate_interior=c["fill_interior"] / max(1, c["bound_interior"])))
        tot.update(c)
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
    rs = [s["rate_start"] for s in per_spk]
    ri = [s["rate_interior"] for s in per_spk]
    res = dict(
        source="AMI manual annotations 1.7 (CC BY 4.0), words layer; analysis/exp02/ami_fillers.py",
        fillers=sorted(FILLERS), streams=len(per_spk), totals=dict(tot),
        rate_start=tot["fill_start"] / tot["sentences"], rate_interior=tot["fill_interior"] / tot["bound_interior"],
        rate_final=tot["fill_final"] / tot["sentences"],
        per_speaker=dict(start=[round(x, 4) for x in rs], interior=[round(x, 5) for x in ri],
                         start_q=[round(q(rs, p), 4) for p in (.1, .5, .9)],
                         interior_q=[round(q(ri, p), 5) for p in (.1, .5, .9)]),
        types=dict(types.most_common()), run_lengths=dict(sorted(runs.items())),
        comma_after=comma_after[1] / max(1, comma_after[0]),
        duration_s=dict(q=[q(durs, p) for p in (.1, .25, .5, .75, .9)], values=durs[::max(1, len(durs) // 3000)]),
        gap_prev_s=dict(q=[q(gap_prev, p) for p in (.1, .25, .5, .75, .9)], values=gap_prev[::max(1, len(gap_prev) // 3000)]),
        gap_next_s=dict(q=[q(gap_next, p) for p in (.1, .25, .5, .75, .9)], values=gap_next[::max(1, len(gap_next) // 3000)]),
    )
    json.dump(res, open(out, "w"))
    show = {k: v for k, v in res.items() if k not in ("per_speaker", "duration_s", "gap_prev_s", "gap_next_s")}
    show.update(per_speaker_q=dict(start=res["per_speaker"]["start_q"], interior=res["per_speaker"]["interior_q"]),
                duration_q=res["duration_s"]["q"], gap_prev_q=res["gap_prev_s"]["q"], gap_next_q=res["gap_next_s"]["q"])
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
