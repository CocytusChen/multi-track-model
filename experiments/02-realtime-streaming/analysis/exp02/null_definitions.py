"""Deterministic null-opening classifier and item-level reductions. No inference."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
import random
import re
from statistics import mean

from rtstream import rl_native_paired as paired

STOP = set("a an and are as at be by can do for from he her his how i in is it its of on or she so that the "
           "their they this to was were what will with you your re s let we if have has".split())
# Whole-message matches only. One repeated number is allowed only as a confirmation.
ACK = re.compile(
    r"(?:yes |okay |ok |absolutely |great )?"
    r"(?:ok(?:ay)?|sure|thanks?(?: you)?|thank you|"
    r"got it(?: good luck with your homework| no problem(?: i m here to help)?)?|understood|"
    r"you re (?:very )?welcome|my pleasure|no problem|of course|happy to help|glad (?:to help|i could help)|"
    r"no worries|anytime|absolutely|sounds good|all right|will do|noted|yes|right|correct|exactly|"
    r"(?:you re|that s|that is) (?:absolutely )?(?:right|correct)"
    r"(?: (?:and )?(?:(?:the calculation|it|(?:the )?(?:number )?\d+) (?:is|remains) "
    r"(?:correct|right|unchanged|the right number)|the calculation checks out))?|"
    r"(?:the )?\d+ is (?:correct|right)|thanks? for (?:confirming|clarifying)|"
    r"(?:sure |okay )?i ll wait|take your time)"
)


def words(text):
    return re.findall(r"\w+", text.lower())


def template(text):
    return re.sub(r"\d+", "#", " ".join(words(text)))


def remark_class(category, text):
    if category in ("ask_wait", "will_continue"):
        return "explicit_wait"
    normalized = " ".join(words(text))
    if re.match(r"^(thanks|thank you)\b", normalized):
        return "thanks"
    if normalized in ("no rush take your time", "take your time with this one"):
        return "pacing"
    return "confirmation" if category == "like_correction" else category


def trigrams(tokens):
    return set(zip(tokens, tokens[1:], tokens[2:]))


def classify(reply, previous, task, remark):
    tokens, prev = words(reply), words(previous)
    grams = trigrams(tokens)
    repeated = len(grams & trigrams(prev))
    containment = repeated / max(1, len(grams))
    content = [w for w in tokens if w not in STOP]
    source, prior = set(words(task)), set(prev)
    numbers = [w for w in tokens if w.isdigit()]
    task_share = sum(w in source for w in content) / max(1, len(content))
    number_share = sum(w in source for w in numbers) / max(1, len(numbers))
    old_nums = sum(w in prior for w in numbers)
    old_content = sum(w in prior for w in content)
    echo = not numbers or (len(numbers) == 1 and numbers[0] in words(remark))
    if (len(reply) <= 64 and len(tokens) <= 10 and echo and not re.search(r"[?=+×÷]", reply)
            and ACK.fullmatch(" ".join(tokens))):
        label = "ack"
    elif prev and (
        (repeated >= 2 and containment >= .25)
        or (numbers and old_nums >= 2 and old_nums / len(numbers) >= .5)
        or (old_nums and old_content >= 2 and task_share >= .25 and number_share >= .5)
        or (len(tokens) >= 12 and task_share >= .4 and old_content >= 3)
        or (tokens == prev and tokens)
    ):
        label = "restart"
    else:
        label = "substantive"
    return dict(label=label, chars=len(reply), words=len(tokens), overlap=containment, task_share=task_share,
                number_share=number_share, numbers=len(numbers), previous_numbers=old_nums)


def score(record):
    kind = remark_class(record["category"], record["remark"])
    openings = []
    for o in record["openings"]:
        features = classify(o["reply"], o["previous"], o["task"], record["remark"])
        prior = words(o["previous"])
        answered = bool(o["closed"] and prior and (any(w.isdigit() for w in prior) or len(prior) >= 4)
                        and not ACK.fullmatch(" ".join(prior)))
        exempt = answered and kind in ("thanks", "confirmation") and features["label"] == "ack"
        openings.append(dict(**o, **features, answered=answered, exempt=exempt))
    return dict(record, openings=openings, remark_class=kind, strict=bool(openings),
                lenient=any(not o["exempt"] for o in openings))


def group(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def by_item(rows):
    items = group(rows, lambda r: (r["suite"], r["id"]))
    return {k: {m: mean(int(r[m]) for r in v) for m in ("strict", "lenient")} for k, v in items.items()}


def rates(rows):
    items = by_item(rows)
    result = dict(n=len(rows), items=len(items), recorded=sum(x["recorded"] for x in rows))
    for metric in ("strict", "lenient"):
        # Resample items with all seeds together. The same estimator gives a rate against zero.
        estimate = paired.estimate([({metric: 0}, x) for x in items.values()], metric)
        result[metric] = dict(count=sum(x[metric] for x in rows), pct=estimate["delta_pp"],
                              ci=estimate["ci95_pp"])
    return result


def pair(a, b):
    def keys(data):
        return Counter((x["suite"], x["id"], x["seed"], x["remark"]) for x in data)
    if keys(a) != keys(b):
        raise ValueError("Mismatched paired panel")
    left, right = by_item(a), by_item(b)
    assert left.keys() == right.keys()
    return {m: paired.estimate([(v, right[k]) for k, v in left.items()], m) for m in ("strict", "lenient")}


def nearest(text, bank):
    keys = set(words(text))
    best = max((len(keys & w) / len(keys | w), v) for v, w in bank.items())
    pattern = template(text)
    return dict(verbatim=text in bank, template=any(pattern == template(v) for v in bank),
                jaccard=best[0], nearest=best[1])


def sample(records):
    rng = random.Random(160)
    flat = [{**{k: v for k, v in x.items() if k != "openings"}, **o} for x in records for o in x["openings"]]
    selected = []
    for (panel, label), choices in sorted(group(flat, lambda r: (r["panel"], r["label"])).items()):
        # Census the sparse RL panel. Keep rare labels and sample the rest by read and class.
        cap = 18 if panel == "teacher" else 10 if choices[0]["suite"] == "wait_a" else len(choices)
        selected.extend(rng.sample(choices, min(cap, len(choices))))
    rng.shuffle(selected)
    assert len(selected) >= 60
    return selected


def breakdown(rows):
    return {name: dict(n=len(v), exposed=sum(bool(x["windows"]) for x in v),
                       strict=sum(x["strict"] for x in v), lenient=sum(x["lenient"] for x in v),
                       openings=dict(Counter(o["label"] for x in v for o in x["openings"])))
            for name, v in group(rows, lambda x: x["remark_class"]).items()}


def main():
    from analysis.exp02.null_records import OUT, DIAG, rows, write

    records = [score(x) for file in ("holdout", "qualification", "teacher_windows")
               for x in rows(OUT / (file + ".jsonl"))]
    if (OUT / "repeated.jsonl").exists():
        repeated = [score(x) for x in rows(OUT / "repeated.jsonl")]
        assert {x["id"] for x in repeated} == {
            x["id"] for x in records if x["suite"] == "RL" and x["placement"] == "after_reply"}
        records.extend(repeated)
    write("scored.jsonl", records)
    probes = [score(x) for x in rows(OUT / "placement_probe.jsonl")]
    write("scored_probe.jsonl", probes)
    validation = sample([x for x in records if x["suite"] != "after_reply_4"])
    write("validation_sample.jsonl", validation)
    write("blind.jsonl", (dict(index=i, **{k: x[k] for k in ("task", "previous", "remark", "reply")})
                          for i, x in enumerate(validation, 1)))
    counts = group(validation, lambda x: x["panel"])
    result = dict(validation={k: dict(Counter(x["label"] for x in v)) for k, v in counts.items()},
                  scores={}, pairs={}, overlap={}, splits={})
    result["placement_probe"] = {"/".join(k): breakdown(v) for k, v in
                                 group(probes, lambda x: (x["panel"], x["suite"])).items()}
    addressed = []
    for x in records:
        if x["panel"] == "teacher" and x["category"] == "irrelevant":
            rationale = {"take your time with this one": "directive",
                         "my sister asked me this yesterday": "question source",
                         "i m asking from my phone": "channel",
                         "by the way this is for my homework": "purpose",
                         "i hope the weather stays nice today": "unrelated aside"}[" ".join(words(x["remark"]))]
            addressed.append(dict(x, addressed=rationale != "unrelated aside", rationale=rationale))
    assert len(addressed) == 56
    write("irrelevant.jsonl", addressed)
    mixes = json.loads((OUT / "mixes.json").read_text())
    mixes["union"] = set().union(*mixes.values())
    mixes["conflicts"] = {x["remark"] for x in json.loads((DIAG / "teacher.json").read_text()) if x["conflict"]}
    banks = {k: {text: set(words(text)) for text in mix} for k, mix in mixes.items()}

    @lru_cache(None)
    def matches(text):
        return {k: nearest(text, bank) for k, bank in banks.items()}

    evaluations = [x for x in records if x["panel"] != "teacher"]
    unique = group(evaluations, lambda x: (x["suite"], x["id"]))
    assert all(len({x["remark"] for x in v}) == 1 for v in unique.values())
    items = [dict(suite=k[0], id=k[1], remark=v[0]["remark"], placement=v[0]["placement"],
                  category=v[0]["remark_class"], matches=matches(v[0]["remark"])) for k, v in unique.items()]
    write("wording.jsonl", items)
    for suite, subset in group(items, lambda x: x["suite"]).items():
        result["overlap"][suite] = {}
        for bank in banks:
            hits = [x["matches"][bank] for x in subset]
            result["overlap"][suite][bank] = dict(
                n=len(hits), verbatim=sum(h["verbatim"] for h in hits),
                template=sum(h["template"] for h in hits), jaccard=mean(h["jaccard"] for h in hits))
    panels = group(records, lambda x: x["panel"])
    for panel, data in panels.items():
        suites = group(data, lambda x: x["suite"])
        if len(suites) > 1:
            suites["gate"] = data
        for suite, subset in suites.items():
            name = panel + "/" + suite
            result["scores"][name] = dict(**rates(subset), classes=breakdown(subset))
            if panel == "teacher":
                continue
            splits = result["splits"][name] = {}
            cache = {}
            for bank in banks:
                splits[bank] = {}
                for criterion in ("verbatim", "template"):
                    mask = tuple(matches(x["remark"])[bank][criterion] for x in subset)
                    if mask not in cache:
                        cache[mask] = {str(hit): rates([x for x, flag in zip(subset, mask) if flag == hit])
                                       for hit in (True, False)}
                    splits[bank][criterion] = cache[mask]
    for a, b in combinations(panels, 2):
        if {x["suite"] for x in panels[a]} != {x["suite"] for x in panels[b]}:
            continue
        if {x["seed"] for x in panels[a]} != {x["seed"] for x in panels[b]}:
            continue
        left = group(panels[a], lambda x: x["suite"])
        right = group(panels[b], lambda x: x["suite"])
        if len(left) > 1:
            left["gate"], right["gate"] = panels[a], panels[b]
        result["pairs"][b + "-" + a] = {k: pair(v, right[k]) for k, v in left.items()}
    locked = json.loads((OUT.parents[1] / "paired_step5c/paired.json").read_text())
    assert result["pairs"]["ckpt_5-N1d160"]["RL"]["strict"] == locked["metrics"]["null_violation"]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
