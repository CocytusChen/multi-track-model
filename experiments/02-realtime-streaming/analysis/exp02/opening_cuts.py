"""Thought cut at a reply opening : the thinking before a reply opening ends inside a sentence (>= 3
words since the last sentence end), e.g. "So the answer is" -> reply. Two questions:
  1. Did the user penalise it? On the user's 41 rated episodes (runs/rt_p2/user_ratings/user_ratings_export.json,
     rows Thinking / Reply / User / Wait): episodes with and without an opening cut, the user's score distribution for
     each, and the user's notes that mention cuts.
  2. Which fragments dangle? A fragment is resolved when
     - it announces a conclusion (answer / total / so / therefore / = / result / left / need ...) and the reply's first
       two sentences hold a number or "answer";
     - it mentions a correction (correct / meant / changed / typo / mistake / instead / update ...) and the reply's first
       two sentences acknowledge it (ACK_RE);
     - otherwise, a content word of the fragment (>= 4 letters, not a stop word) is in the reply's first 40 words.
     Otherwise it dangles. Rate on kept agg_v9 8B corr and 8B Dolly shards 8-15, with examples.
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_RELAYOUT2=1 RT_FINALREPLY=1 RT_ARM=A
    PYTHONPATH=. python analysis/exp02/opening_cuts.py OUT.json
"""
from rtstream import paths as rtpaths

import collections
import json
import os
import re
import sys

S = rtpaths.root()
F = f"{S}/runs/rt_p2/full"
END_RE = re.compile(r"[.!?:)\]]\s*$")
CONCL_RE = re.compile(r"\b(?:answer|total|so|therefore|thus|result|left|need|equals?|comes? to|that'?s|which is|is)\b|=",
                      re.I)
CORR_RE = re.compile(r"\b(?:correct\w*|meant|chang\w*|typo|mistake|instead|updat\w*|revis\w*|fix\w*)\b", re.I)
ACK_RE = re.compile(r"\b(?:correct(?:ed|ion|ing)?|instead|chang(?:e|ed|es|ing)|updat(?:e|ed|ing)|meant|start over|"
                    r"re-?calculat\w*|re-?do|new (?:number|value|amount)|mistake|replac\w*|typo|adjust\w*|actually|"
                    r"right|now)\b", re.I)
STOP = set("that this with from have they their there what which would could should about into then than them were "
           "will just also been being does like make sure need know want user users okay well maybe think".split())


def fragment(th):
    th = th.rstrip()
    if not th or END_RE.search(th):
        return None
    tail = re.split(r"(?<=[.!?:])\s+|\n", th)[-1].strip()
    return tail if len(tail.split()) >= 3 else None


def dangling(frag, reply):
    first2 = " ".join(re.split(r"(?<=[.!?])\s+", reply.strip())[:2])
    if CORR_RE.search(frag):
        return not ACK_RE.search(first2)
    if CONCL_RE.search(frag.split()[-1]) or re.search(r"(?:answer|total|result|=|so|therefore)\W*\w*\W*$", frag, re.I):
        return not re.search(r"\d|answer", first2, re.I)
    words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", frag)} - STOP
    if not words:
        return False
    head = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", " ".join(reply.split()[:40]))}
    return not (words & head)


def from_rows(rows):
    """[(fragment, following reply text)] for each reply opening with a cut."""
    out, th, prev_model = [], "", None
    for i, r in enumerate(rows):
        if r["who"] == "Thinking":
            th += r["text"]
            prev_model = "t"
        elif r["who"] == "Reply":
            if prev_model != "r":
                f = fragment(th)
                rep = r["text"]
                j = i + 1
                while j < len(rows) and rows[j]["who"] in ("Reply", "User") and len(rep) < 400:
                    if rows[j]["who"] == "Reply":
                        rep += rows[j]["text"]
                    j += 1
                out.append((f, rep))
            th, prev_model = "", "r"
        elif r["who"] == "Wait":
            pass
    return out


def from_episode(d, tok):
    r_id, end_id = tok.convert_tokens_to_ids("<|rt_r|>"), tok.convert_tokens_to_ids("<|rt_end|>")
    out, th, cur = [], "", None
    for t, r, k in zip(d["ids"], d["roles"], d["kinds"]):
        if r != "model":
            continue
        if t == r_id:
            cur = [fragment(th), ""]
            th = ""
        elif t == end_id and cur is not None:
            out.append(tuple(cur))
            cur = None
        elif k == "reply" and cur is not None:
            cur[1] += tok.decode([t])
        elif k == "think":
            th += tok.decode([t])
    if cur:
        out.append(tuple(cur))
    return out


def main():
    res = {}
    # 1. the user's ratings
    x = json.load(open(f"{S}/runs/rt_p2/user_ratings/user_ratings_export.json"))
    with_cut, without = collections.Counter(), collections.Counter()
    c = collections.Counter()
    notes = []
    per = []
    for e in x:
        ops = from_rows(e["episode"]["rows"])
        cuts = [(f, r) for f, r in ops if f]
        dang = [(f, r) for f, r in cuts if dangling(f, r)]
        sc = int(e["user_score"])
        (with_cut if cuts else without)[sc] += 1
        c["openings"] += len(ops)
        c["cut_openings"] += len(cuts)
        c["dangling"] += len(dang)
        per.append(dict(rating_id=e["rating_id"], score=sc, openings=len(ops), cuts=len(cuts), dangling=len(dang),
                        fragments=[f for f, _ in cuts][:3]))
        if re.search(r"截断|断|半句|cut|中断|没说完|戛然", e.get("user_note") or ""):
            notes.append(dict(rating_id=e["rating_id"], score=sc, note=e["user_note"][:200]))
    mean = lambda cn: round(sum(k * v for k, v in cn.items()) / max(1, sum(cn.values())), 2)  # noqa: E731
    res["user_41"] = dict(counts=dict(c), with_cut=dict(n=sum(with_cut.values()), scores=dict(with_cut), mean=mean(with_cut)),
                          without_cut=dict(n=sum(without.values()), scores=dict(without), mean=mean(without)),
                          notes_mentioning_cuts=notes, per_episode=per)
    print("user_41", json.dumps({k: v for k, v in res["user_41"].items() if k != "per_episode"}, ensure_ascii=False),
          flush=True)
    # 2. kept sets
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from transformers import AutoTokenizer

    from rtstream.p2_filter import accept
    tok = AutoTokenizer.from_pretrained(f"{S}/runs/rt_base_markers")
    for name, kept_f, shards, task in (("corr", "kept_corr.txt", range(16), "corr"),
                                       ("dolly", "kept_dolly.txt", range(8, 16), "dolly")):
        kept = {x.strip() for x in open(f"{F}/agg_v9_8b/{kept_f}") if x.strip()}
        c, ex = collections.Counter(), collections.defaultdict(list)
        for s in shards:
            eps = collections.defaultdict(list)
            for l in open(f"{F}/8b_s{s:02d}_{task}_clean/episodes.jsonl"):
                d = json.loads(l)
                if d["spec"]["id"] in kept:
                    eps[d["spec"]["id"]].append(d)
            for sid, ds in eps.items():
                ds.sort(key=lambda d: d["spec"].get("round", 0))
                k = next((d for d in ds if accept(d, tok)), None)
                if k is None:
                    continue
                ops = from_episode(k, tok)
                c["episodes"] += 1
                c["openings"] += len(ops)
                cuts = [(f, r) for f, r in ops if f]
                c["cut_openings"] += len(cuts)
                dang = [(f, r) for f, r in cuts if dangling(f, r)]
                c["dangling"] += len(dang)
                c["episodes_with_dangling"] += bool(dang)
                for f, r in cuts:
                    kind = "dangling" if (f, r) in dang else "resolved"
                    if len(ex[kind]) < 12:
                        ex[kind].append(dict(id=sid, fragment=f[-120:], reply=r[:160]))
        res[name] = dict(counts=dict(c), dangling_pct_of_cuts=round(100 * c["dangling"] / max(1, c["cut_openings"]), 1),
                         episodes_with_dangling_pct=round(100 * c["episodes_with_dangling"] / max(1, c["episodes"]), 1),
                         examples=ex)
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "examples"}), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
