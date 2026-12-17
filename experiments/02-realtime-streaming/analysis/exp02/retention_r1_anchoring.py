"""CPU answer anchoring diagnosis for R1 streaming MATH500 and B30 lmath."""
import json
import random

from analysis.exp02 import retention_r1_structure as structure
from analysis.exp02.p3_retention import marker_pattern, proportion
from analysis.exp02.retention_r1_candidates import KINDS, equivalent, extract_candidate

READER_MODELS = ("A_rqb", "BT")  # Keep the annotated R1d2 draw fixed.
NEW_MODELS = ("N1d160", "N1c", "B3_final")
MODELS = (*READER_MODELS, *NEW_MODELS)
READER_FIELDS = ("id", "source", "problem", "gold", "first_reply", "final_reply")
SEED = "r1d2/reader"


def decode(tok, tokens):
    return marker_pattern().sub("", tok.decode(tokens)).strip() if tokens else ""


def segments(parser, tok, ids, roles):
    _, replies, thoughts = parser.split(ids, roles)
    texts = [decode(tok, tokens) for tokens in replies]
    final = next((i for i in reversed(range(len(texts))) if texts[i]), None)
    return dict(first_reply=texts[0] if texts else "",
                post_thinking="\n".join(filter(None, (decode(tok, tokens) for tokens in thoughts))),
                final_reply=texts[final] if final is not None else "",
                thought_after=any(thoughts), later_reply=final is not None and final > 0,
                trailing_empty=final is not None and final < len(texts) - 1)


def long_replies(run, parser, tok):
    """Use R1d's opening count for inclusion, then coalesce gaps across empty replies."""
    for row, _ in structure.model_rows(run):
        _, replies, thoughts = parser.split(row["ids"], row["roles"])
        if len(replies) < 4:
            continue
        texts, gaps = [], []
        gap = 0
        for reply, thought in zip(replies, thoughts, strict=True):
            text = decode(tok, reply)
            if text:
                if texts:
                    gaps.append(gap)
                texts.append(text if len(text) <= 600 else text[:300] + "…" + text[-299:])
                gap = 0
            gap += len(thought)
        spec = row["spec"]
        yield dict(id=spec["id"], problem=spec["text"], gold=spec["gold"],
                   segments=texts, thinking_tokens_between=gaps)


def analyze(item):
    candidates = {}
    for key, field in (("early", "first_reply"), ("post", "post_thinking"), ("final", "final_reply")):
        kind, value = extract_candidate(item[field], post=key == "post")
        candidates[key] = dict(kind=kind, value=value)
    values = {k: v["value"] for k, v in candidates.items()}
    values["gold"] = item["gold"]
    pairs = ("early_gold", "final_early", "post_early", "final_post")
    eq = {pair: equivalent(*(values[k] for k in pair.split("_"))) for pair in pairs}
    post = item["post_thinking"]
    if len(post) > 1200:
        post = post[:600] + f"\n[… {len(post) - 1200} chars omitted …]\n" + post[-600:]
    return dict(item, post_thinking=post, candidates=candidates, equivalent=eq)


def teacher_items(export, parser, tok):
    rows = structure.teacher_rows(export, tasks=("lmath",))
    specs = {sid: ep["spec"] for sid, ep in structure.source_episodes(export, rows)}
    for row in rows.values():
        spec = specs[structure.source_key(row)]
        roles = ["model" if b else "env" for b in row["model"]]
        yield analyze(dict(id=row["id"], source="teacher", problem=spec["text"], gold=spec.get("gold"),
                           branch="branch" in row, judge_verdict=None,
                           **segments(parser, tok, row["input_ids"], roles)))


def model_items(out, model, parser, tok):
    for row, verdict in structure.model_rows(out / model):
        spec = row["spec"]
        yield analyze(dict(id=spec["id"], source=model, problem=spec["text"], gold=spec["gold"],
                           judge_verdict=verdict, **segments(parser, tok, row["ids"], row["roles"])))


def reader_sample(sources):
    rng = random.Random(SEED)
    sample = []
    for model in (*READER_MODELS, "teacher"):
        items = sorted(sources[model], key=lambda x: x["id"])
        if model in READER_MODELS:
            for correct in (True, False):
                pool = [x for x in items if (x["judge_verdict"] == "CORRECT") == correct]
                sample.extend(rng.sample(pool, 5))
        else:
            sample.extend(rng.sample(items, 10))
    rng.shuffle(sample)
    return [{k: item[k] for k in READER_FIELDS} for item in sample]


def rate(count, n):
    return dict(proportion(count, n), wilson95_pct=structure.wilson(count, n))


def comparison(items, pair):
    a, b = pair.split("_")

    def present(item, key):
        return (item["gold"] if key == "gold" else item["candidates"][key]["value"]) is not None

    values = [item["equivalent"][pair] for item in items if present(item, a) and present(item, b)]
    unknown = values.count(None)
    hits = values.count(True)
    return dict(match=rate(hits, len(values) - unknown), confirmed=rate(hits, len(values)),
                unparseable=rate(unknown, len(values)))


def outcome(item):
    eq = item["equivalent"]
    if item["candidates"]["final"]["value"] is None:
        return "none"
    if eq["final_early"]:
        return "early"
    if eq["final_post"]:
        return "post"
    if eq["final_early"] is False and eq["final_post"] is False:
        return "other"
    return "undecidable"


def choices(items):
    results = [outcome(x) for x in items]
    return {k: rate(results.count(k), len(results)) for k in ("early", "post", "other", "none", "undecidable")}


def summarize(items, *, teacher=False):
    n = len(items)
    kinds = [x["candidates"]["early"]["kind"] for x in items]
    later = [x for x in items if x["later_reply"]]
    anchors = dict(all=comparison(items, "final_early"), later=comparison(later, "final_early"))
    if not teacher:
        for correct, key in ((True, "correct"), (False, "incorrect")):
            group = [x for x in items if (x["judge_verdict"] == "CORRECT") == correct]
            anchors[key] = comparison(group, "final_early")
    switches = [x for x in items if x["equivalent"]["post_early"] is False]
    return dict(n=n, early=rate(n - kinds.count("none"), n),
                by_kind={k: rate(kinds.count(k), n) for k in KINDS},
                early_gold=comparison(items, "early_gold"), anchoring=anchors,
                post_early=comparison(items, "post_early"), final_post=comparison(switches, "final_post"),
                switch=choices(switches), later_switch=choices(x for x in switches if x["later_reply"]),
                trailing_empty=sum(x["trailing_empty"] for x in items))


def voicing(items):
    correct = [x for x in items if equivalent(x["candidates"]["post"]["value"], x["gold"]) is True]
    switches = [x for x in correct if x["equivalent"]["post_early"] is False]
    return {key: dict(final_matches=rate(sum(x["equivalent"]["final_post"] is True for x in rows), len(rows)),
                      no_later_reply=sum(not x["later_reply"] for x in rows))
            for key, rows in (("switch", switches), ("all", correct))}


def anchoring(export, out, tok, output=None):
    parser = structure.Segments(tok)
    sources = {m: list(model_items(out, m, parser, tok)) for m in MODELS
               if m in READER_MODELS or (out / m / structure.DUMP).exists()}
    sources["teacher"] = list(teacher_items(export, parser, tok))
    dest = (output or out) / "anchoring"
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        with (dest / f"{name}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)

    models = {}
    for name, items in sources.items():
        save("items_" + name, items)
        models[name] = {key: summarize([x for x in items if flag is None or x["thought_after"] == flag],
                                       teacher=name == "teacher")
                        for key, flag in (("all", None), ("yes", True), ("no", False))}
    save("reader_sample", reader_sample(sources))
    if "N1d160" in sources:
        save("segments4_N1d160", long_replies(out / "N1d160", parser, tok))
    teacher = sources["teacher"]
    selection = dict(task="lmath", gold="spec.gold", with_gold=sum(x["gold"] is not None for x in teacher),
                     streaming=sum(not x["branch"] for x in teacher), branches=sum(x["branch"] for x in teacher))
    result = dict(teacher_selection=selection, models=models)
    if any(m in sources for m in NEW_MODELS):
        result["voicing"] = {m: voicing(sources[m]) for m in NEW_MODELS if m in sources}
    return result, render(result)


def render(data):
    sel = data["teacher_selection"]
    lines = ["# Answer anchoring in streaming MATH500", "",
             f"R1 model dumps use `spec.gold` and the saved judge verdict. B30 arm S supplies "
             f"{sel['streaming']} streaming and {sel['branches']} branch rows from `train.jsonl` with "
             f"`task=lmath`. Source episode `spec.gold` is available for {sel['with_gold']} rows. "
             "Only model tokens count. Masked branch prefixes are excluded.", "",
             "After means at least one thinking token after the first reply opens. Cells show "
             "count/denominator and percent [Wilson 95% CI]. A dash means no denominator or no judge. "
             "Intervals treat rows as independent, although branches can share a problem.", ""]

    def table(title, header, cells):
        lines.extend([f"## {title}", "", f"| Source | After | {header} |",
                      "|---|---|" + "---:|" * (header.count("|") + 1)])
        for name, groups in data["models"].items():
            for flag, row in groups.items():
                values = []
                for v in cells(row):
                    if v is None or not v["n"]:
                        values.append("—")
                    else:
                        lo, hi = v["wilson95_pct"]
                        values.append(f"{v['count']}/{v['n']} · {v['pct']:.1f} [{lo:.1f}, {hi:.1f}]")
                lines.append(f"| {name} | {flag} | " + " | ".join(values) + " |")
        lines.append("")

    table("First reply", "Any candidate | Boxed | Answer phrase | Final number | None | Correct vs gold",
          lambda r: [r["early"], *r["by_kind"].values(), r["early_gold"]["match"]])
    lines.extend(["Priority runs from box to explicit answer phrase to a number or simple expression at the "
                  "end of the last sentence. The last category includes problem givens and intermediate results. "
                  "Accuracy uses decidable early–gold pairs.", ""])
    table("Confirmed matches among all early–final candidate pairs", "All | Judge correct | Judge incorrect",
          lambda r: [r["anchoring"].get(k, {}).get("confirmed") for k in ("all", "correct", "incorrect")])
    lines.extend(["These rates include unresolved pairs in the denominator, so they give lower bounds. "
                  "Judge incorrect includes missing answers and parse failures.", ""])
    table("Final matches early among decidable pairs", "All | Judge correct | Judge incorrect | Later reply only",
          lambda r: [r["anchoring"].get(k, {}).get("match") for k in ("all", "correct", "incorrect", "later")])
    fallback = ", ".join(f"{k} {v['all']['trailing_empty']}" for k, v in data["models"].items()
                         if k not in NEW_MODELS)
    lines.extend(["The overall rate includes cases where first and final are the same segment. "
                  "The last column requires a distinct later segment.", "",
                  f"The requested last non-empty reply precedes an empty last segment on these rows ({fallback}). "
                  "The judge used the last segment even if empty. Original verdicts are unchanged.", ""])
    table("Final choice when the last thought candidate differs from early",
          "Early | Post-thinking | Other | None | Undecidable",
          lambda r: r["switch"].values())
    lines.extend(["Thoughts are scanned backwards for the last candidate before truncation. "
                  "None means no final candidate. Other requires two decidable mismatches. "
                  "The switch set requires a decidable early–post mismatch.", ""])
    table("Unparseable comparisons", "Early–gold | Final–early | Post–early | Final–post in switch set",
          lambda r: [x["unparseable"] for x in (r["early_gold"], r["anchoring"]["all"],
                                                 r["post_early"], r["final_post"])])
    lines.extend(["Denominators require both values. Missing candidates are excluded. Normalization uses "
                  "spoken-number tables, LaTeX and plain math. Exact normalized matches count even when symbolic "
                  "parsing fails. Otherwise SymPy compares values with absolute tolerance 1e-6. "
                  "Unresolved comparisons are excluded from accuracy and agreement rates.", ""])
    if "voicing" in data:
        lines.extend(["## Does a correct thought reach the final reply?", "",
                      "Both subsets require a post-thinking candidate equivalent to gold. The R1d2 switch subset "
                      "also requires a decidably different early candidate. Missing final candidates count as misses.", "",
                      "| Source | Subset | Final matches thought | Percent [Wilson 95% CI] | No later reply |",
                      "|---|---|---:|---:|---:|"])
        for name, groups in data["voicing"].items():
            for subset, group in groups.items():
                v = group["final_matches"]
                pct = "—"
                if v["n"]:
                    lo, hi = v["wilson95_pct"]
                    pct = f"{v['pct']:.1f} [{lo:.1f}, {hi:.1f}]"
                lines.append(f"| {name} | {subset} | {v['count']}/{v['n']} | {pct} | {group['no_later_reply']} |")
        lines.append("")
        for name in data["voicing"]:
            count = data["models"][name]["all"]["trailing_empty"]
            lines.append(f"- {name} had {count} rows with an empty last segment after a non-empty reply.")
        lines.append("")
    return "\n".join(lines)
