"""Dolly 100% follow-up checks, on the kept 8B Dolly episodes (all 16 shards, shards 0-7 with the
early-opening repair merged; the kept list written by the checkpoint run, $RTSTREAM_ROOT/tmp/dolly100_kept.json):
  (i)   filler inside a multi-word span (arrival._inside_span: a name, a quoted span, after a number); for name spans a
        simple misreading check: the reply has the first part as a word not followed by the second part, and never the
        whole name
  (ii)  spoken self-talk in the reply ("let's see", "let me check", "that should do it", "okay, so", "alright," ...)
        at the reply start or a sentence start; variants: any hit / hit inside a reply segment that goes on with more
        sentences (a status sentence followed by thinking is allowed) / >= 2 hits
  (iii) a reply segment (<|rt_r|> ... <|rt_end|>) that repeats the previous one: token multiset overlap over the longer
        segment >= 0.8, both >= 6 tokens
  (iv)  placeholder brackets (detectable_content:number_placeholders) around a question or around words that are not a
        generic slot (rate only)
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1 RT_ARM=A
    PYTHONPATH=. python analysis/exp02/dolly_checks.py OUT.json
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
PUNCT_END = ",.;:!?)]}\"'”"
SELF_RE = re.compile(r"(?:^|(?<=[.!?])\s+|\n)\s*(okay,? so\b|ok,? so\b|alright,|all right,|let'?s see\b|let me (?:check|see|"
                     r"make sure|verify|double-check|think|confirm)\b|hmm+\b|wait,)", re.I)
DONE_RE = re.compile(r"\bthat should do it\b|\bthat (?:works|covers it|should work)\b\.?\s*$", re.I)
SLOT_RE = re.compile(r"^(?:your |the |insert |enter |add )?(?:[a-z]+ )?(?:name|date|time|address|location|city|country|"
                     r"state|number|phone|email|company|product|person|title|item|amount|price|place|destination|event|"
                     r"day|month|year|age|job|role|position|school|team|brand|website|link|url|topic|subject|activity|"
                     r"food|dish|type|organization|occupation|quantity|value|x|y|z|\.\.\.|blank)s?$", re.I)


def words_from_units(units):
    """Rebuild (word, sentence_end, filler_before) from arrival units: punctuation-only units join the previous
    word."""
    ws, pend = [], False
    for t, text, fil in units:
        if fil:
            pend = True
            continue
        s = text.strip()
        if ws and (not s or all(not c.isalnum() for c in s)) and not text.startswith(" "):
            w, _, f = ws[-1]
            ws[-1] = (w + text, bool(re.search(r"[.!?]['\"”)]?$", (w + text).strip())), f)
            continue
        if ws and s and all(not c.isalnum() for c in s):
            w, _, f = ws[-1]
            ws[-1] = (w + text, bool(re.search(r"[.!?]['\"”)]?$", (w + text).strip())), f)
            continue
        ws.append((text, bool(re.search(r"[.!?]['\"”)]?$", s)), pend))
        pend = False
    return ws


def span_kind(ws, i):
    from rtstream.arrival import _inside_span
    if not _inside_span([(w, se) for w, se, _ in ws], i):
        return None
    prev = ws[i - 1][0].strip()
    quotes = sum(w.count('"') + w.count("“") + w.count("”") for w, _, _ in ws[:i])
    if quotes % 2 == 1:
        return "quote"
    if prev and prev[-1].isdigit():
        return "number"
    return "name"


def segments(d, tok):
    r_id, end_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    segs, cur, start = [], None, None
    for i, (t, r, k, ck) in enumerate(zip(d["ids"], d["roles"], d["kinds"], d["clock_at"])):
        if r != "model":
            continue
        if t == r_id:
            cur, start = [], ck
        elif t == end_id and cur is not None:
            segs.append((start, ck, cur))
            cur = None
        elif cur is not None and k == "reply":
            cur.append(t)
    if cur:
        segs.append((start, d["clock_at"][-1], cur))
    return segs


def overlap(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    return sum((ca & cb).values()) / max(len(a), len(b))


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from rtstream.p2_filter import accept
    out_path = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    kl = json.load(open(f"{S}/tmp/dolly100_kept.json"))
    want = collections.defaultdict(dict)
    for x in kl:
        path = (f"{F}/repair_dolly_s00_07_early_clean/episodes.jsonl" if x["repaired"]
                else f"{F}/8b_s{x['shard']:02d}_dolly_clean/episodes.jsonl")
        want[path][x["id"]] = x
    c = collections.Counter()
    ex = collections.defaultdict(list)
    flagged = collections.defaultdict(set)
    for path, ids in want.items():
        seen = set()
        for l in open(path):
            d = json.loads(l)
            sid = d["spec"]["id"]
            x = ids.get(sid)
            if x is None or sid in seen or d["spec"].get("round", 0) != x["round"] \
                    or (d.get("resume") or {}).get("attempt") != x["attempt"] or not accept(d, tok):
                continue
            seen.add(sid)
            c["kept"] += 1
            segs = segments(d, tok)
            reply = " ".join(tok.decode(s) for _, _, s in segs)
            # (i)
            if d["spec"]["kind"] == "speech":
                ws = words_from_units(d["spec"]["units"])
                kinds = [(span_kind(ws, i), i) for i in range(1, len(ws)) if ws[i][2]]
                kinds = [(k, i) for k, i in kinds if k]
                if kinds:
                    c["fill_span"] += 1
                    for k in {k for k, _ in kinds}:
                        c[f"fill_span_{k}"] += 1
                    for k, i in kinds:
                        if k != "name":
                            continue
                        w1 = re.sub(r"[^\w'-]", "", ws[i - 1][0])
                        w2 = re.sub(r"[^\w'-]", "", ws[i][0])
                        if not w1 or not w2:
                            continue
                        whole = re.search(rf"\b{re.escape(w1)}\s+{re.escape(w2)}\b", reply, re.I)
                        part = re.search(rf"\b{re.escape(w1)}\b(?!\s+{re.escape(w2)})", reply)
                        if part and not whole:
                            c["fill_misread"] += 1
                            flagged["fill_misread"].add(sid)
                            ex["fill_misread"].append(dict(id=sid, span=f"{w1} uh {w2}", reply=reply[:300]))
                            break
            # (ii)
            hits = []
            for j, (_, _, s) in enumerate(segs):
                txt = tok.decode(s)
                for m in SELF_RE.finditer(txt):
                    rest = txt[m.end():]
                    goes_on = bool(re.search(r"[.!?]\s+\S", rest))
                    hits.append((m.group(1), goes_on, txt))
                if DONE_RE.search(txt):
                    hits.append(("that should do it", True, txt))
            if hits:
                c["self_any"] += 1
                if any(g for _, g, _ in hits):
                    c["self_goes_on"] += 1
                    flagged["self_goes_on"].add(sid)
                    ex["self_goes_on"].append(dict(id=sid, phrases=[h for h, _, _ in hits], reply=hits[0][2][:300]))
                else:
                    ex["self_status_only"].append(dict(id=sid, phrases=[h for h, _, _ in hits], reply=hits[0][2][:300]))
                if len(hits) >= 2:
                    c["self_2plus"] += 1
            # (iii)
            for (s0, e0, a), (s1, e1, b) in zip(segs, segs[1:]):
                if len(a) >= 6 and len(b) >= 6 and overlap(a, b) >= 0.8:
                    early = d["input_end"] is not None and e0 < d["input_end"]
                    c["repeat"] += 1
                    c["repeat_after_early" if early else "repeat_other"] += 1
                    flagged["repeat"].add(sid)
                    ex["repeat"].append(dict(id=sid, early=early, ov=round(overlap(a, b), 2), a=tok.decode(a)[:200],
                                             b=tok.decode(b)[:200]))
                    break
            # (iv)
            if any(k["id"] == "detectable_content:number_placeholders" for k in d["spec"]["constraints"]):
                c["ph_items"] += 1
                br = re.findall(r"\[([^\[\]]{1,80})\]", reply)
                bad = [b for b in br if "?" in b or not SLOT_RE.match(b.strip())]
                q = [b for b in br if "?" in b]
                if q:
                    c["ph_question"] += 1
                if bad:
                    c["ph_not_slot"] += 1
                    ex["ph_not_slot"].append(dict(id=sid, brackets=br[:6]))
    union = set().union(*flagged.values()) if flagged else set()
    res = dict(counts=dict(c), filter_union=len(union), filter_union_pct=round(100 * len(union) / max(1, c["kept"]), 2),
               per_rule={k: len(v) for k, v in flagged.items()}, examples={k: v[:25] for k, v in ex.items()})
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(dict(counts=res["counts"], union=res["filter_union"], union_pct=res["filter_union_pct"],
                          per_rule=res["per_rule"]), indent=1))


if __name__ == "__main__":
    main()
