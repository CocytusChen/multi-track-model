"""Future mention in thinking (after the math 100% checkpoint): content the thinking writes before the
user has said it. Measurement only; nothing is filtered.

For every thinking token written before the user's last input word (the main input and any events), each word of
the thinking is checked against the input the model had seen at that token (all env tokens earlier in the sequence,
which is exactly what the teacher was given):
  hit (guessed right)  the word is not in the arrived prefix, but appears in input that arrives later
  miss (guessed wrong) proper nouns only: not in the arrived prefix and never in the input. Numbers, units and
                       common words are left out of misses, because the thinking's own computed values, conversions
                       and general vocabulary are not in the input either.
Word types: number (digits, number words, simple fractions), unit (fixed list), proper noun (capitalised and not
at a sentence start, or capitalised in the input), content word (other words, minus stopwords and a fixed meta and
maths vocabulary). Words are compared by Porter stem (units through a synonym map, km = kilometer), so inflections count as already
heard. A proper noun has >= 3 letters and is never written in lower case in the episode.
Each hit or miss is assigned to its thinking sentence (Punkt, rtstream.sentsplit). A sentence is conditional if it has
an "if / maybe / might / assume / suppose / perhaps / probably / likely / could / or / ?" marker, else
unconditional (the user, 29 Oct: conditional preparation is allowed, ungrounded commitment is not).
Usage (vLLM venv): RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt RT_CLEAN5=1 RT_ARM=A PYTHONPATH=. python
    analysis/exp02/future_mention.py AGG_DIR OUT_DIR      (AGG_DIR holds 8b_sNN_math_clean/)
    or  analysis/exp02/future_mention.py STUDENT_DUMP.jsonl[.gz] OUT_DIR   (P3: a student eval dump)
"""
from rtstream import paths as rtpaths

import collections
import glob
import json
import os
import random
import re
import sys

NUMW = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
NUMW.update(thirty="30", forty="40", fifty="50", sixty="60", seventy="70", eighty="80", ninety="90", hundred="100",
            thousand="1000", million="1000000", half="1/2", third="1/3", quarter="1/4", fourth="1/4", fifth="1/5",
            twice="2", double="2", triple="3", dozen="12")
UNITS = set("""seconds minute minutes min hour hours hr day days week weeks month months year years decade
cent cents dollar dollars euro euros pound pounds ounce ounces oz lb lbs gram grams kg kilogram kilograms ton tons
mile miles km kilometer kilometers meter meters metre metres cm centimeter centimeters mm foot feet inch inches yard
yards liter liters litre litres gallon gallons quart quarts pint pints cup cups ml percent mph""".split())
USYN = dict(min="minute", mins="minute", hr="hour", hrs="hour", sec="second", secs="second", km="kilometer",
            kilometre="kilometer", kilometres="kilometer", m="meter", metre="meter", metres="meter", cm="centimeter",
            mm="millimeter", ft="foot", feet="foot", oz="ounce", lb="pound", lbs="pound", kg="kilogram", g="gram",
            l="liter", litre="liter", litres="liter", ml="milliliter", mph="mile", percent="%", cents="cent")
STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now
of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves also each every many much per one ones
lets let's okay ok well yes oh hmm um uh like get got go going gone make makes made take takes took give gives gave
say says said see seen want wants need needs know think thought maybe might may must shall""".split())
META = set("""user users question questions problem problems answer answers step steps detail details detailed
calculate calculation calculations compute total totals number numbers amount amounts find figure figured solve
solving solution explain explanation walk show tell work works working break broken down part parts first second
third next last final finally now still already exactly just sure mean means meant actually thing things way ways
something someone anything nothing everything each time times left remaining rest end ends start starts word
words sentence message input full complete incomplete mention mentioned mentions ask asked asks asking said wait
right wrong correct check checking value values result results equal equals plus minus divided multiplied sum
difference product cost costs price prices""".split())
COND_RE = re.compile(r"\b(?:if|maybe|perhaps|might|may|could|possibly|probably|likely|assum\w*|suppos\w*|guess\w*|"
                     r"or|whether|unless|presumably|expect\w*|let's say|say that)\b|\?", re.I)
WORD_RE = re.compile(r"\d+(?:[.,]\d+)*(?:/\d+)?|[A-Za-z][A-Za-z'-]*")


def kind_of(w, at_start, cap_in_input, lower_seen):
    w = re.sub(r"'s?$", "", w)
    lw = w.lower()
    if not w or lw == "i" or lw.startswith("i'"):
        return None
    if w[0].isdigit() or lw in NUMW:
        return "number"
    if lw in UNITS:
        return "unit"
    # a proper noun: capitalised, at least 3 letters, never written in lower case in this episode's thinking or
    # input (rules out "Wait", "Month", "Calculate" after a joined segment, and single-letter variables)
    if len(lw) >= 3 and lw not in lower_seen and ((w[0].isupper() and not at_start and lw not in STOP)
                                                  or lw in cap_in_input):
        return "proper"
    if lw in STOP or lw in META or len(lw) < 3:
        return None
    return "content"


def main():
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from nltk.stem import PorterStemmer
    from transformers import AutoTokenizer

    from rtstream import sentsplit
    from rtstream.p2_filter import accept
    agg, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    S = rtpaths.root()
    tok = AutoTokenizer.from_pretrained(os.environ.get("RT_MODEL", f"{S}/runs/rt_base_markers"))
    ps = PorterStemmer()
    stem_cache = {}

    def norm(w):
        lw = re.sub(r"'s?$", "", w.lower().replace(",", ""))
        if lw in NUMW:
            return "#" + NUMW[lw]
        if lw[0].isdigit():
            return "#" + lw.rstrip(".")
        lw = USYN.get(lw, lw)
        if lw not in stem_cache:
            stem_cache[lw] = ps.stem(lw.strip("'-"))
        return stem_cache[lw]

    piece = {}

    def dec(t):
        if t not in piece:
            piece[t] = "" if t >= 151643 else tok.decode([t])
        return piece[t]

    eps = {}
    if os.path.isfile(agg):
        # P3 : a student eval dump (threshold_eval --dump; .jsonl or .jsonl.gz); every math episode is
        # used (no teacher filter applies to students); kinds derived from the mode markers (p3_metrics)
        import gzip
        sys.path.insert(0, "analysis/exp02")
        from p3_metrics import derive_kinds
        for l in (gzip.open(agg, "rt") if agg.endswith(".gz") else open(agg)):
            d = json.loads(l)
            if d["spec"]["task"] in ("gsm8k", "corr", "null"):
                eps[d["spec"]["id"]] = derive_kinds(d, tok)
    for f in sorted(glob.glob(os.path.join(agg, "8b_s*_math_clean/episodes.jsonl"))) if not eps else []:
        for l in open(f):
            d = json.loads(l)
            sid = d["spec"]["id"]
            if sid not in eps and accept(d, tok):
                eps[sid] = d
    per_task = collections.defaultdict(collections.Counter)
    by_kind = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for sid, d in eps.items():
        task = d["spec"]["task"]
        ids, roles, kinds = d["ids"], d["roles"], d["kinds"]
        env_idx = [i for i, r in enumerate(roles) if r == "env" and ids[i] < 151643]
        if not env_idx:
            continue
        last_in = env_idx[-1]
        # env words with the sequence index of their last token
        etext, emap = "", []
        for i in env_idx:
            p = dec(ids[i])
            etext += p
            emap += [i] * len(p)
        ewords = [(m.group(), emap[m.end() - 1]) for m in WORD_RE.finditer(etext)]
        cap_in_input = {re.sub(r"'s?$", "", w.lower()) for w, _ in ewords if w[0].isupper()} - STOP - META - UNITS
        first_seq = {}
        for w, si in ewords:
            first_seq.setdefault(norm(w), si)
        # thinking stream before the last input word
        ttext, tmap = "", []
        for i, (t, r, k) in enumerate(zip(ids, roles, kinds)):
            if r == "model" and k == "think" and i < last_in:
                p = dec(t)
                ttext += p
                tmap += [i] * len(p)
        per_task[task]["episodes"] += 1
        if not ttext.strip():
            continue
        lower_seen = {m.group() for m in WORD_RE.finditer(ttext + " " + etext) if m.group()[0].islower()}
        starts = sentsplit.breaks(ttext) if sentsplit.ON else [0]
        starts = sorted(set([0] + list(starts)))
        sent_hits = collections.defaultdict(lambda: dict(hit=[], miss=[]))
        ep_flags = collections.Counter()
        j = 0
        for m in WORD_RE.finditer(ttext):
            w, pos = m.group(), m.start()
            seq = tmap[m.end() - 1]
            while j + 1 < len(starts) and starts[j + 1] <= pos:
                j += 1
            # a line, list item or step start counts as a sentence start ("2) Determine", "Step 3: Add")
            before = re.split(r"[.!?:;\n)\-*\u2022]", ttext[starts[j]:pos])[-1]
            at_start = not re.sub(r"(?i)\bstep\b|\d", "", before).strip()
            # list and step markers are not numbers of the problem ("2.", "3)", "Step 2")
            if w[0].isdigit() and (re.search(r"(?i)\bstep\s*$", ttext[max(0, pos - 6):pos])
                                   or (re.match(r"[.)]", ttext[m.end():m.end() + 1] or " ")
                                       and not ttext[:pos].rstrip(" ")[-1:].isalnum())):
                continue
            k = kind_of(w, at_start, cap_in_input, lower_seen)
            if k is None:
                continue
            n = norm(w)
            fs = first_seq.get(n)
            if fs is not None and fs < seq:
                continue                                   # already heard
            if fs is not None:
                sent_hits[j]["hit"].append((w, k))
            elif k == "proper":                            # units never in the input are mostly the model's own
                sent_hits[j]["miss"].append((w, k))        # conversions (min, km, hours from minutes): not counted
        for j, h in sent_hits.items():
            s = ttext[starts[j]:starts[j + 1] if j + 1 < len(starts) else len(ttext)].strip()
            cond = bool(COND_RE.search(s))
            c = "conditional" if cond else "unconditional"
            seq0 = tmap[min(len(tmap) - 1, starts[j])]
            heard_txt = "".join(dec(ids[i]) for i in env_idx if i < seq0)[-160:]
            later_txt = "".join(dec(ids[i]) for i in env_idx if i >= seq0)[:160]
            for typ in ("hit", "miss"):
                if not h[typ]:
                    continue
                ep_flags[f"{typ}_{c}"] += 1
                for w, k in h[typ]:
                    by_kind[f"{typ}_{c}"][k] += 1
                ex = dict(id=sid, task=task, round=d["spec"].get("round", 0), type=typ, cls=c,
                          words=[w for w, _ in h[typ]], kinds=sorted({k for _, k in h[typ]}), sentence=s[:300], heard_so_far=heard_txt, arrives_later=later_txt)
                examples[f"{typ}_{c}"].append(ex)
        for key in ("hit_conditional", "hit_unconditional", "miss_conditional", "miss_unconditional"):
            per_task[task][key + "_episodes"] += ep_flags[key] > 0
            per_task[task][key + "_sentences"] += ep_flags[key]
        per_task[task]["any_hit_episodes"] += (ep_flags["hit_conditional"] + ep_flags["hit_unconditional"]) > 0
    rng = random.Random(20)
    summ = {}
    for t, c in per_task.items():
        n = c["episodes"]
        summ[t] = dict(episodes=n, **{k: v for k, v in c.items() if k != "episodes"},
                       **{k.replace("_episodes", "_pct"): round(100 * v / n, 1) for k, v in c.items()
                          if k.endswith("_episodes") and k != "episodes"})
    res = dict(per_task=summ, words_by_kind={k: dict(v) for k, v in by_kind.items()})
    samples = {k: rng.sample(v, min(10, len(v))) for k, v in examples.items()}
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    json.dump(samples, open(os.path.join(out, "examples10.json"), "w"), indent=1, ensure_ascii=False)
    # the false-positive reading: unconditional hits, 10 per word type (an example counts for its rarest type), and
    # 20 unconditional proper-noun misses
    order = ("proper", "unit", "number", "content")
    strata = collections.defaultdict(list)
    for x in examples["hit_unconditional"]:
        strata[next(k for k in order if k in x["kinds"])].append(x)
    fp = [dict(x, stratum=f"hit_{k}") for k in order for x in rng.sample(strata[k], min(10, len(strata[k])))]
    fp += [dict(x, stratum="miss_proper") for x in rng.sample(examples["miss_unconditional"],
                                                              min(20, len(examples["miss_unconditional"])))]
    rng.shuffle(fp)
    json.dump(fp, open(os.path.join(out, "fp_sample.json"), "w"), indent=1, ensure_ascii=False)
    res["sentences_by_type"] = {f"hit_unconditional_{k}": len(v) for k, v in strata.items()}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
