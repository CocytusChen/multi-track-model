"""Build the P3v3 RL pool from local P2/P2v2 bases and approved B2 remarks."""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import random
import re

from analysis.exp02.mix_export_eval import normalize, question, source_ids
from analysis.exp02.ood_asr import Substitutions, corrupt, vocabulary
from analysis.exp02.ood_common import stable_seed
from smodel.rl.episodes import same_answer

from .p5_reward import AFTER_REPLY_TYPES, NO_REPLY_TYPES, RESPONSE_TYPES

CELL_SHARES = dict(gsm8k=15, correction=20, no_reply=20, response_needed=15, incomplete_correction=5, dolly=25)
REMARK_CELLS = dict(correction=("correction",), no_reply=NO_REPLY_TYPES, response_needed=RESPONSE_TYPES,
                    incomplete_correction=("incomplete_correction",))
FORM_SHARES = dict(speech=70, typing=15, paste=15)
NOISE_SHARES = {"clean": 60, "light": 20, "medium": 13, "heavy": 5, "cant_tell": 2}
WER = dict(light=.035, medium=.075, heavy=.125)
ITEM_SPECIFIC = {"correction", "repeat_request", "mid_reply_question", "follow_up"}
SEED, RESEED = 13, 1013
SFT_EXPORT = "runs/p2v2_sft_data/mix_20261128T112144Z/selection_ids.jsonl"
WORD_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
JACCARD = .8


@dataclass
class Item:
    id: str
    text: str
    source: str
    gold: str | None = None
    constraints: list = field(default_factory=list)
    aliases: set = field(default_factory=set)
    corrections: dict = field(default_factory=dict)
    filler_until_word: int | None = None
    annotated_answer: str | None = None


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def quotas(n, weights):
    total = sum(weights.values())
    counts = {k: n * w // total for k, w in weights.items()}
    order = sorted(weights, key=lambda k: -(n * weights[k] % total))
    for k in order[:n - sum(counts.values())]:
        counts[k] += 1
    return counts


def labels(counts):
    return [k for k, n in counts.items() for _ in range(n)]


class Heldout:
    def __init__(self, sources):
        self.ids, self.exact, self.postings = defaultdict(set), defaultdict(set), defaultdict(set)
        self.counts = {}
        for name, records in sources.items():
            ids, texts = set(), set()
            for row in records:
                ids.update(source_ids(row))
                for key in ("id", "item_id", "base_id"):
                    if row.get(key) is not None:
                        ids.add(str(row[key]))
                if row.get("text") or row.get("question") or row.get("prompt"):
                    texts.add(normalize(question(row)))
            self.counts[name] = len(ids)
            for sid in ids:
                self.ids[sid].add(name)
            for text in texts - {""}:
                self.exact[text].add(name)
        sets = [frozenset(text.split()) for text in self.exact]
        self.frequency = Counter(w for words in sets for w in words)
        self.texts = list(zip(sets, self.exact.values()))
        for i, words in enumerate(sets):
            for word in self.prefix(words):
                self.postings[word].add(i)

    def prefix(self, words):
        # A pair with Jaccard >= 4/5 must share a word in these ordered prefixes.
        n = len(words) - (4 * len(words) + 4) // 5 + 1
        return sorted(words, key=lambda w: (self.frequency[w], w))[:n]

    def matches(self, item):
        matched = set()
        for sid in item.aliases | {item.id}:
            matched.update(self.ids.get(sid, ()))
        text = normalize(item.text)
        matched.update(self.exact.get(text, ()))
        words = frozenset(text.split())
        for i in set().union(*(self.postings.get(w, ()) for w in self.prefix(words))):
            other, names = self.texts[i]
            if names <= matched or min(len(words), len(other)) < JACCARD * max(len(words), len(other)):
                continue
            if len(words & other) >= JACCARD * len(words | other):
                matched.update(names)
        return matched


def read_heldout(root, *, extra_paths=None):
    p3 = root / "runs/rt_p3"
    paths = {
        "gate": [p3 / "eval_specs/specs.jsonl"],
        "null_heldout": sorted(p3.glob("null_remarks*/specs_null_heldout.jsonl")),
        "retention": sorted((p3 / "final_tests").glob("specs_ret_*.jsonl")),
        "wait": sorted((p3 / "final_tests").glob("specs_wait*.jsonl")),
        "p1": sorted((p3 / "ood_probes").glob("p1*/specs*.jsonl")),
        "ood": sorted(p for p in (p3 / "ood_probes").rglob("specs*.jsonl*") if "p1" not in p.parent.name),
        "ami": sorted((root / "runs/p3v3/ami_heldout").rglob("specs*.jsonl*")),
        "general_eval": [root / "data/stage_b/general_eval.jsonl"],
    }
    for required in ("null_heldout", "retention", "p1", "ood"):
        if not paths[required]:
            raise FileNotFoundError(f"No {required} specs found under {p3}")
    paths.update(extra_paths or {})
    return Heldout({name: (row for path in files for row in rows(path))
                    for name, files in paths.items()})


def clean_spec_question(spec):
    text = question(spec)
    pre = spec.get("detail_text")
    if pre and text.startswith(pre):
        text = text[len(pre):]
    return " ".join(text.split())


def confirmed_sources(root, hf_home):
    """Read local source data and gold evidence without opening a dataset download session."""
    from pyarrow.ipc import open_stream

    gsm = sorted((hf_home / "datasets").glob("openai___gsm8k/main/*/*/gsm8k-train.arrow"))
    if not gsm:
        raise FileNotFoundError(f"Missing local GSM8K train Arrow file under {hf_home}")
    bases = {}
    with open_stream(gsm[-1]) as stream:
        for i, r in enumerate(stream.read_all().to_pylist()):
            sid = f"gsm8k_train/{i}"
            answer = r["answer"]
            bases[sid] = Item(sid, r["question"], "p2_gsm8k", answer.split("####")[-1].strip().replace(",", ""),
                              annotated_answer=answer)

    data = root / "data"
    runs = root / "runs"
    alloc = list(rows(runs / "rt_p2/full/alloc_v2.jsonl"))
    allocations = defaultdict(set)
    for r in alloc:
        allocations[r["src"]].add(r["id"])
        if r.get("gsm8k_idx") is not None:
            bases[f"gsm8k_train/{r['gsm8k_idx']}"].aliases.update((r["id"], r["src"]))
    audit = data / "p2v2/vote8_outcome_excluded.json"
    bad_specs = {r["spec_id"] for r in json.loads(audit.read_text())["episodes"]
                 if r.get("action") == "keep_excluded"} if audit.exists() else set()
    for file in ("groups.jsonl", "groups_new_corr.jsonl"):
        for r in rows(data / "cf/events_train" / file):
            if r["op"] not in ("o1_endq", "o1_mid") or allocations[r["id"]] & bad_specs:
                continue
            real = next(b for b in r["branches"] if b["src"] == "real")
            if real.get("gold_chain") is not None and r.get("N") is not None and r.get("N2") is not None:
                base = bases[f"gsm8k_train/{r['gsm8k_idx']}"]
                base.aliases.add(r["id"])
                base.corrections[str(r["N"]), str(r["N2"])] = str(real["gold_chain"])

    refuted = set()
    for run in ("p2v2_vote8", "p2v2_vote8_aqua"):
        path = runs / run / "decisions.json"
        if not path.exists():
            continue
        for sid, verdict in json.loads(path.read_text())["items"].items():
            if not sid.startswith("orig|"):
                continue
            sid = sid.split("|", 1)[1]
            if verdict["verdict"] == "confirmed" and verdict.get("ref") is not None:
                bases[sid] = Item(sid, "", "p2v2_vote8", str(verdict["ref"]), aliases={verdict["spec_id"]})
            elif verdict["verdict"] == "refuted":
                refuted.add(sid)
        for row in rows(runs / run / "items.jsonl"):
            if row.get("kind") == "orig" and row.get("base_id") in bases and not bases[row["base_id"]].text:
                bases[row["base_id"]].text = row["question"]
    p2v2 = [*sorted((data / "p2v2/pilot_v6").glob("pilot_*.jsonl")),
            *sorted((runs / "fullrun_specs").glob("fr_B_*/fr_*.jsonl"))]
    allowed = {"gsm8k", "null", "corr", "general", "formats", "wildchat"}
    for path in p2v2:
        cell = path.stem.split("_", 1)[1]
        if cell not in allowed:  # includes lmath and unverified pending variants
            continue
        for sp in rows(path):
            sid = sp.get("src_item", sp.get("src"))
            if not sid or sid in refuted:
                continue
            aliases = source_ids(sp, training=True) | {sp["id"]}
            if cell in ("general", "formats", "wildchat"):
                bases.setdefault(sid, Item(sid, sp["text"], f"p2v2_{cell}", constraints=sp["constraints"],
                                           filler_until_word=sp.get("filler_until_word"))).aliases.update(aliases)
                continue
            refs = [str(r) for r in sp.get("offline_ref", []) if r is not None]
            old_gold = sp.get("gold_old") if cell == "corr" else sp.get("gold")
            text = clean_spec_question(sp)
            if sid not in bases and cell != "corr" and old_gold is not None and sum(
                    same_answer(ref, str(old_gold)) for ref in refs) >= 2:
                bases[sid] = Item(sid, text, "p2v2_offline_agreed", str(old_gold))
            base = bases.get(sid)
            if base is None:
                continue
            base.aliases.update(aliases)
            # Corrected values are usable with a vote or agreement by both offline solves.
            new_gold = sp.get("gold")
            voted = sp.get("gold_source") in ("vote4", "vote8")
            if cell == "corr" and new_gold is not None and (voted or
                    len(refs) >= 2 and all(same_answer(ref, str(new_gold)) for ref in refs)):
                base.corrections[str(sp["N"]), str(sp["N2"])] = str(new_gold)

    for row in rows(data / "stage_b/general_train.jsonl"):
        sid = row["key"]
        text = " ".join(r.strip() for r in row["rounds"] if r.strip())
        # Keep this constraint recipe even when the same base has a free-form P2v2 version.
        bases[row["id"]] = Item(sid, text, "p2_dolly", constraints=row["constraints"],
                                aliases={row["id"]}, filler_until_word=len(row["rounds"][0].split()))
    return [base for base in bases.values() if base.id not in refuted and base.text]


def read_remarks(path):
    gold_path = path.with_name("follow_up_gold.jsonl")
    verification = {}
    if gold_path.exists():
        for row in rows(gold_path):
            rid = row.get("remark_id") or row.get("id")
            if rid:
                verification[rid] = {k: row[k] for k in ("gold", "verified") if k in row}
    return [dict(row, **verification[row["id"]]) if row["id"] in verification else row
            for row in rows(path) if row["split"] == "pool"]


def field_value(row, *keys):
    return next((str(row[k]) for k in keys if row.get(k) is not None), None)


def numbers(text):
    return [n.replace(",", "") for n in WORD_NUMBER.findall(text)]


def resolved_remark(item, row, rng):
    """Resolve slots and attach a grounded gold to item-specific response types."""
    kind = row["type"]
    raw = row.get("text") or row.get("template")
    if not raw:
        return None
    nums = numbers(item.text)
    binding = row.get("binding") or {}
    old = field_value(row, "N", "old_value") or field_value(binding, "N")
    new = field_value(row, "N2", "new_value") or field_value(binding, "N2")
    event_gold = field_value(row, "event_gold", "gold", "answer", "asked_number")
    grounded = old in nums
    if not grounded and old is not None and binding.get("quantity_span"):
        from .spoken_math import to_latex

        start, end = binding["quantity_span"]
        grounded = same_answer(to_latex(item.text[start:end]), old)
    if kind in ("follow_up", "correction"):
        options = [(n, n2, g) for (n, n2), g in item.corrections.items()
                   if (old is None or old == n) and (new is None or new == n2)]
        if "{" not in raw:
            mentioned = numbers(raw)
            options = [(n, n2, g) for n, n2, g in options if n2 in mentioned]
        if options:
            old, new, calculated = rng.choice(options)
            event_gold = (event_gold or calculated) if row.get("verified") else calculated
        elif old is not None and new is not None and item.annotated_answer and not row.get("verified"):
            from analysis.interaction.build_o1 import rerun

            if grounded and nums.count(old) <= 1 and re.fullmatch(r"-?\d+(?:\.\d+)?", new):
                rerun_result = rerun(item.annotated_answer, {float(old): float(new)})
                if rerun_result is not None:
                    mapping, used = rerun_result
                    changed = mapping.get(float(item.gold))
                    if used and changed is not None:
                        event_gold = f"{changed:g}"
                        row = dict(row, verified=True)
        if not options and (not row.get("verified") or event_gold is None):
            return None
        if kind == "correction" and (not (grounded or old in nums) or new is None):
            return None
    elif kind == "mid_reply_question":
        event_gold = event_gold or old
        if event_gold is None or not (grounded and same_answer(event_gold, old)
                                      or any(same_answer(event_gold, n) for n in nums)):
            return None
    elif kind in ("repeat_request", "short_needs_response"):
        event_gold = item.gold
    elif kind == "like_correction":
        if not set(numbers(raw)) <= set(nums):
            return None
        if "{N}" in raw and (old is None or not row.get("item_id")):
            old = rng.choice(nums) if nums else None
    try:
        text = raw.format(N=old, N2=new) if "{" in raw else raw
    except (KeyError, ValueError):
        return None
    if not text.strip() or "None" in text and "{" in raw:
        return None
    return dict(id=row["id"], type=kind, text=text.strip(), N=old, N2=new, event_gold=event_gold,
                expected_class=row.get("expected_class") or row.get("expected_response_class")
                or row.get("expected_response"))


def apply_remark(spec, remark, rng):
    from .arrival import split_sentences
    from .p2_build import loguniform

    kind, text = remark["type"], remark["text"]
    if kind in AFTER_REPLY_TYPES:
        pos, anchor, offset = "after_reply", "reply_end", rng.uniform(.5, 3.0)
    elif kind == "mid_reply_question":
        pos, anchor, offset = "in_reply", "reply_start", rng.uniform(.3, 2.5)
    elif kind in ("correction", "incomplete_correction"):
        x = rng.random()
        pos = "inside" if x < .25 else ("after" if x < .70 else "in_reply")
        anchor = "reply_start" if pos == "in_reply" else "input_end"
        offset = (rng.uniform(.3, 3.0) if pos == "in_reply" else
                  rng.uniform(0, .3) if x < .40 else loguniform(rng, .3, 20))
    else:
        positions = {"filler": ("inside", "after_input"), "backchannel": ("in_reply", "after_reply")}
        pos = rng.choice(positions.get(kind, ("inside", "after_input", "in_reply", "after_reply")))
        anchor, offset = {
            "inside": ("input_end", loguniform(rng, .3, 6)),
            "after_input": ("input_end", loguniform(rng, .3, 6)),
            "in_reply": ("reply_start", rng.uniform(.3, 2.5)),
            "after_reply": ("reply_start", loguniform(rng, 4, 15)),
        }[pos]
    spec.update(remark_type=kind, remark_id=remark["id"], event_text=text, event_sem=kind, event_pos=pos)
    if remark["event_gold"] is not None:
        spec["event_gold"] = remark["event_gold"]
    if remark["expected_class"] is not None:
        spec["expected_class"] = remark["expected_class"]
    if kind == "correction":
        spec.update(N=remark["N"], N2=remark["N2"], gold_old=spec["gold"], gold=remark["event_gold"])
    if pos == "inside":
        sentences = split_sentences(spec["text"])
        needed = [remark["N"]] if kind == "correction" else numbers(text)
        first = [i for i in range(1, len(sentences))
                 if set(needed) <= set(numbers(" ".join(sentences[:i])))]
        if first and spec["kind"] != "paste":
            i = first[0] if needed else first[-1]
            head = " ".join(sentences[:i]) + " "
            spec["text"] = head + text + " " + " ".join(sentences[i:])
            spec["event_char"] = len(head)
            return
        spec["event_pos"] = "after" if kind in ("correction", "incomplete_correction") else "after_input"
    ekind = kind if kind in ("backchannel", "correction") else "interject"
    ev = dict(kind=ekind, label=kind, anchor=anchor, offset_s=offset, text=text)
    if kind in RESPONSE_TYPES:
        ev["response_needed"] = True
    spec["events"].append(ev)


def apply_noise(spec, level, substitutions):
    spec["noise_level"] = level
    effective = "heavy" if level == "cant_tell" else level
    spec["noise_applied"] = effective
    if effective == "clean":
        return
    start = spec.get("event_char")
    text = spec["text"]
    if start is not None:
        end = start + len(spec["event_text"]) + 1
        text = text[:start] + text[end:]
    cutoff = spec.get("filler_until_word")
    cutoff_char = None
    if cutoff is not None:
        words = list(re.finditer(r"\S+", text))
        cutoff_char = words[cutoff].start() if cutoff < len(words) else len(text)
    anchors = {x for x in (start, cutoff_char) if x is not None}
    noisy, offsets, meta = corrupt(text, spec.get("constraints", []), (spec["id"], "p5_noise"),
                                  WER[effective], substitutions, anchors)
    if cutoff_char is not None:
        meta["filler_until_word"] = len(noisy[:offsets[cutoff_char]].split())
    if start is not None:
        pos = offsets[start]
        noisy = noisy[:pos] + spec["event_text"] + " " + noisy[pos:]
        spec["event_char"] = pos
    spec.update(text=noisy, asr_probe=meta)


def build_pool(items, remarks, heldout, sft_ids, substitutions, *, n=2000, seed=SEED, drop_follow_up=False):
    """Build the pool and return its rows and statistics without writing files."""
    rng = random.Random(seed)
    eligible, excluded = [], Counter()
    for item in items:
        matches = heldout.matches(item)
        if matches:
            excluded.update(matches)
        else:
            eligible.append(item)
    math = [item for item in eligible if item.gold is not None]
    general = [item for item in eligible if item.gold is None]
    by_item = defaultdict(list)
    generic = defaultdict(list)
    weighted_pool = False
    for row in remarks:
        if row.get("split") != "pool" or (drop_follow_up and row["type"] == "follow_up"):
            continue
        weighted_pool |= "weight" in row
        if row.get("item_id"):
            by_item[str(row["item_id"])].append(row)
        elif row["type"] not in ITEM_SPECIFIC:
            generic[row["type"]].append(row)
    typed = defaultdict(list)
    incompatible = Counter()
    for item in math:
        for key in sorted(item.aliases | {item.id}):
            for row in by_item[key]:
                remark = resolved_remark(item, row, rng)
                if remark is None:
                    incompatible[row["type"]] += 1
                else:
                    typed[row["type"]].append((item, remark))
    for group in (math, general, *typed.values(), *generic.values()):
        rng.shuffle(group)

    def available(kinds, form):
        return [k for k in kinds if (form == "speech" or k != "filler") and (typed[k] or generic[k])]

    def choose(kind, i):
        group = typed[kind]
        if group and (not generic[kind] or i % 2 == 0):
            return group[(i if not generic[kind] else i // 2) % len(group)]
        candidates = generic[kind]
        j = i if not group else i // 2
        if math and candidates and all(row.get("source") == "ami_A" and "weight" in row for row in candidates):
            row, = rng.choices(candidates, weights=[row["weight"] for row in candidates])
            item = math[i % len(math)]
            return item, resolved_remark(item, row, rng)
        for offset in range(len(candidates)):
            row = candidates[(j + offset) % len(candidates)]
            for k in range(len(math)):
                item = math[(i + k) % len(math)]
                remark = resolved_remark(item, row, rng)
                if remark is not None:
                    return item, remark
        if group:
            return group[i % len(group)]
        raise ValueError(f"No compatible pool item for generic remark type {kind}")

    shares = CELL_SHARES
    if weighted_pool:
        # Approval gates may leave whole cells empty. Redistribute their share
        # across the remaining cells in proportion to the existing shares.
        shares = {cell: weight for cell, weight in CELL_SHARES.items()
                  if cell not in REMARK_CELLS or available(REMARK_CELLS[cell], "speech")}
    specs, type_cursor = [], Counter()
    for cell, count in quotas(n, shares).items():
        if not count:
            continue
        kinds = REMARK_CELLS.get(cell, ())
        forms = labels(quotas(count, FORM_SHARES))
        if weighted_pool and kinds and not available(kinds, "typing"):
            forms = ["speech"] * count
        rng.shuffle(forms)
        selected, resampled_forms = [], []
        for i, form in enumerate(forms):
            remark = None
            if kinds:
                choices = available(kinds, form)
                if not choices:
                    raise ValueError(f"No eligible {cell} remark for {form}; supply B2 pool rows with grounded gold")
                kind = min(choices, key=lambda k: type_cursor[k])
                item, remark = choose(kind, type_cursor[kind])
                type_cursor[kind] += 1
                if remark is None:
                    raise ValueError(f"Invalid generic remark template for {kind}")
            else:
                group = general if cell == "dolly" else math
                if not group:
                    raise ValueError(f"No eligible items for {cell}")
                item = group[i % len(group)]
            sid = f"p5/{cell}/{i}"
            sft_item = bool((item.aliases | {item.id}) & sft_ids)
            srng = random.Random(stable_seed(sid, seed + RESEED - SEED if sft_item else seed))
            fixed_form = "speech" if remark and remark["type"] == "filler" else None
            if fixed_form is None:
                resampled_forms.append(form)
            selected.append((srng.random(), srng, sid, item, remark, sft_item, fixed_form))
        # Each available form has its requested quota. Ranking each draw under its
        # own seed re-samples the form itself for SFT items, including typing and paste.
        pending_forms = iter(resampled_forms)
        for _, srng, sid, item, remark, sft_item, fixed_form in sorted(selected, key=lambda row: row[0]):
            form = fixed_form or next(pending_forms)
            task = "corr" if cell == "correction" else "null" if kinds else cell
            sp = dict(id=sid, pool_id=sid, pool_cell=cell, task=task, src=item.id, base_source=item.source,
                      text=item.text, gold=item.gold, events=[], remark_type=None, sft_item=sft_item,
                      seed=srng.randrange(1 << 30), kind=form,
                      tier=srng.choice(("slow", "mid", "fast")) if form == "speech" else None,
                      case=srng.choices(("ontime", "delayed", "none"), (.5, .25, .25))[0]
                      if form == "speech" else "ontime")
            if task == "dolly":
                sp.update(constraints=item.constraints, filler_until_word=item.filler_until_word)
            if remark:
                apply_remark(sp, remark, random.Random(sp["seed"]))
            specs.append(sp)
    speech = [s for s in specs if s["kind"] == "speech"]
    rng.shuffle(speech)
    noise = quotas(len(speech), NOISE_SHARES)
    cant_tell = [s for s in speech if s["task"] != "dolly"][:noise.pop("cant_tell")]
    selected = {s["id"] for s in cant_tell}
    for sp in cant_tell:
        apply_noise(sp, "cant_tell", substitutions)
    for sp, level in zip((s for s in speech if s["id"] not in selected), labels(noise), strict=True):
        apply_noise(sp, level, substitutions)
    for sp in specs:
        if sp["kind"] != "speech":
            apply_noise(sp, "clean", substitutions)
    rng.shuffle(specs)
    info = dict(seed=seed, reseed=seed + RESEED - SEED, n_specs=len(specs), eligible_items=len(eligible),
                excluded_ids_by_source=heldout.counts,
                excluded_items_by_source={k: excluded[k] for k in heldout.counts},
                excluded_items=len(items) - len(eligible), incompatible_item_remarks=dict(incompatible),
                sft_reseeded=sum(s["sft_item"] for s in specs),
                counts=dict(cell=Counter(s["pool_cell"] for s in specs),
                            type=Counter(s["remark_type"] or "none" for s in specs),
                            form=Counter(s["kind"] for s in specs),
                            noise_speech=Counter(s["noise_level"] for s in speech),
                            noise_applied_speech=Counter(s["noise_applied"] for s in speech),
                            source=Counter(s["base_source"] for s in specs)),
                noise_fallback={"cant_tell": "heavy"})
    return specs, info


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(rtpaths.root())
    parser.add_argument("--out", type=Path, default=root / "runs/p3v3/rl_pool")
    parser.add_argument("--remarks", type=Path, default=root / "runs/p3v3/remarks/pool.jsonl")
    parser.add_argument("--sft_selection", type=Path, default=root / SFT_EXPORT)
    parser.add_argument("--items_out", type=Path, help="write eligible short-math items for B2 generation and exit")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--drop_follow_up", action="store_true")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.items_out is not None:
        items = confirmed_sources(root, Path(os.environ.get("HF_HOME", root / "cache/huggingface")))
        heldout = read_heldout(root)
        args.items_out.parent.mkdir(parents=True, exist_ok=True)
        n_written = 0
        with args.items_out.open("x") as out:
            for item in items:
                if item.gold is None or heldout.matches(item):
                    continue
                row = dict(id=item.id, question=item.text, gold=item.gold, source=item.source)
                if item.annotated_answer is not None:
                    row["annotations"] = item.annotated_answer
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_written += 1
        print(json.dumps(dict(items=n_written, path=str(args.items_out))))
        return
    if any((args.out / name).exists() for name in ("pool.jsonl", "pool_info.json")):
        parser.error(f"Pool outputs already exist in {args.out}")
    remarks = read_remarks(args.remarks)
    items = confirmed_sources(root, Path(os.environ.get("HF_HOME", root / "cache/huggingface")))
    heldout = read_heldout(root)
    sft_ids = {sid for row in rows(args.sft_selection) for sid in (row["id"], *row.get("source_ids", []))}
    specs, info = build_pool(items, remarks, heldout, sft_ids, Substitutions(vocabulary(root / "data")),
                             n=args.n, seed=args.seed, drop_follow_up=args.drop_follow_up)
    info.update(remarks=str(args.remarks), sft_selection=str(args.sft_selection))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "pool.jsonl").open("x") as out:
        for sp in specs:
            out.write(json.dumps(sp, ensure_ascii=False) + "\n")
    with (args.out / "pool_info.json").open("x") as out:
        json.dump(info, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
