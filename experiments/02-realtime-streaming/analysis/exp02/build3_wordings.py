"""Offline Qwen wording generation, blind sheets and verdict-only screening."""
from rtstream import paths as rtpaths

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import signal
import time

from analysis.exp02 import checkin_p2_gate as gate, collision_specs as collision
from analysis.exp02.mix_export_eval import normalize
from rtstream import p3_wait_pilot as pilot
from rtstream.checkpoint import load_vllm

CLASSES_SHA = "73171eb60984d3fa504fdea0d662d769619bc61663cfd5daaef07f6bf454eff0"
ANCHORS_SHA = "327c63e111ac8f5c7b7a676c7fac462ef143196f78bf65b2c4363ba4caf6ced6"
ANCHORS_V3_SHA = "a152adf598f90a8283c487b693304f3fa41470e7fc5f75438bfaff1770cc0172"
ANCHORS_V4Q_SHA = "6be1b94d11daee305b3174813a1c6198737cc37ea56cf98d19dcdc9320d9da94"
CASE6_SHA = "d3e3c1f151e90425fe96829c3b99013e7b39c3a31f490b88cbee0b39ad051a00"
V1_SHA = "20b5ffdee9242b7e42772f43b8363b921a6b99e6d6b5674ab6554e33b511a511"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Pin mismatch for {path}")
    return json.loads(raw)


GROUPS = pinned(collision.FORMS.with_name("classes.json"), CLASSES_SHA)
ANCHORS = pinned(collision.FORMS.with_name("class_anchors_v2.json"), ANCHORS_SHA)
ANCHORS_V3 = pinned(collision.FORMS.with_name("class_anchors_v3.json"), ANCHORS_V3_SHA)
ANCHORS_V4Q = pinned(collision.FORMS.with_name("class_anchors_v4q.json"), ANCHORS_V4Q_SHA)
ANCHOR_SETS = {"v2": (ANCHORS, ANCHORS_SHA), "v3": (ANCHORS_V3, ANCHORS_V3_SHA),
               "v4q": (ANCHORS_V4Q, ANCHORS_V4Q_SHA)}
ANCHOR_KEYS = {normalize(x) for anchors, _ in ANCHOR_SETS.values() for pool in anchors["anchors"].values()
               for forms in pool.values() for x in forms}
KINDS = {kind: group for group, definitions in GROUPS.items() for kind in definitions}
TARGETS = {"train": {"collision": 40, "wait": 120}, "heldout_eval": {"collision": 15, "wait": 40}}
SAMPLING = dict(temperature=1.0, top_p=0.95, max_tokens=1000)
ENGINE = dict(gpu_memory_utilization=0.5, max_model_len=4096, seed=1)
BUDGET = 2880


def references(timing):
    raw, sha = collision.load_exclusion(timing / "collision/fix/plan_v2b")
    if sha != collision.V2B_EXCLUSION_SHA:
        raise ValueError("Expected frozen v2b exclusions")
    phrases = set(json.loads(raw)["phrases"])
    bank = pinned(collision.FORMS, V1_SHA)
    root = timing / "checkin_p2"
    cues = pinned(root / "build/case6_cues.json", CASE6_SHA)
    rows = gate.load(root / "reads/final/gate_a2/gate.json")["case6"]["eval"]
    current = {normalize(row["raw"]) for row in rows}
    if len(current) != 44 or digest("\n".join(sorted(current)).encode()) != gate.EVAL_SHA256:
        raise ValueError("Unexpected current eval cues")
    blocked = current | set(cues["heldout"]) | {normalize(x) for x in phrases}
    blocked.update(normalize(x) for forms in bank["heldout"].values() for x in forms)
    old = dict(wait=set(cues["train"]), collision={normalize(x) for v in bank["train"].values() for x in v})
    return phrases, blocked, old


def valid_slots(kind, text):
    slots = re.findall(r"\{(?:old|new|value)\}", text)
    rest = text
    for slot in slots:
        rest = rest.replace(slot, "")
    if "{" in rest or "}" in rest or not normalize(rest):
        return False
    if kind == "correction":
        return sorted(slots) == ["{new}", "{old}"]
    return not slots or (kind == "confirm" and slots == ["{value}"])


def limit(kind):
    if kind == "new_question":
        return None
    return 15 if KINDS[kind] == "wait" else 12


def screen_candidates(raw, refs, prior=None):
    return screen(raw, refs[0], refs[1] | ANCHOR_KEYS, prior)


def screen(raw, phrases, blocked, prior=None):
    pools, counts = {}, {}
    train = set(prior["train"]) if prior else set()
    previous = set().union(*prior.values()) if prior else set()
    for pool in TARGETS:
        pools[pool], counts[pool] = {}, {}
        seen = set()
        for kind, texts in raw.get(pool, {}).items():
            kept = pools[pool][kind] = []
            stages = counts[pool][kind] = dict(parsed=len(texts), normalized=0, unique=0, length=0,
                                                slots=0, exclusions=0, cross_pool=0)
            if prior is not None:
                stages["prior"] = 0
            for text in texts:
                key = normalize(text)
                if not key:
                    continue
                stages["normalized"] += 1
                if key in seen:
                    continue
                seen.add(key)
                stages["unique"] += 1
                if limit(kind) and len(key.split()) > limit(kind):
                    continue
                stages["length"] += 1
                if not valid_slots(kind, text):
                    continue
                stages["slots"] += 1
                surface = collision.surface(text.format(value=8, old=8, new=9))
                if key in blocked or surface in phrases:
                    continue
                stages["exclusions"] += 1
                if pool != "train" and key in train:
                    continue
                stages["cross_pool"] += 1
                if prior is not None:
                    if key in previous:
                        continue
                    stages["prior"] += 1
                kept.append(text)
                if pool == "train":
                    train.add(key)
    return pools, counts


STYLES = {
    "train": "Use everyday informal speech, familiar verbs and contractions.",
    "heldout_eval": ("Phrase these differently from ordinary casual requests. Use other verbs, "
                     "less common openings and a more polite or measured spoken register."),
}
# v3: the v2 eval style produced archaic register for stop/dont_respond (probe 14 Dec: 16% and 3% natural).
STYLES_V3 = dict(STYLES, heldout_eval=(
    "Phrase these differently from the most common casual wordings: use other verbs and openings, in a "
    "polite but everyday spoken register. Avoid formal, archaic or theatrical words such as kindly, pray, "
    "cease, desist, halt, implore or refrain."))
# v4q (silence policy v4, 14 Dec): train pools had no question-form wait requests (ask_wait 0/210,
# dont_respond 3/133) while the held-out pools have 52/67 and 19/75. Train only.
STYLES_V4Q = dict(STYLES, train=(STYLES["train"] + " Phrase every line as a question to the assistant, "
                                 "ending with a question mark."))
VARIATIONS = ("Vary the first word.", "Try compact phrases.", "Use full sentences.",
              "Vary word order.", "Try soft openings.", "Try direct phrasing.")


def requests(kinds, seed, prompt="v1", count=None, pools=TARGETS):
    jobs = []
    for pool in pools:
        for kind in kinds:
            group = KINDS[kind]
            total = count if count is not None else 3 * TARGETS[pool][group]
            styles = {"v3": STYLES_V3, "v4q": STYLES_V4Q}.get(prompt, STYLES)
            if prompt != "v1":
                anchors = ANCHOR_SETS[prompt][0]
                if kind not in anchors["anchors"].get(pool, {}):
                    raise ValueError(f"No {prompt} anchors for {pool}/{kind}")
                examples = "; ".join(f'"{x}"' for x in anchors["anchors"][pool][kind])
            for i in range(math.ceil(total / 30)):
                n = min(30, total - i * 30)
                length = f"At most {limit(kind)} words each." if limit(kind) else "Keep each short."
                definition = GROUPS[group][kind]
                constraints = (f"{length} Use no task-specific context or extra slots. "
                               f"{styles[pool]} {VARIATIONS[i % len(VARIATIONS)]}")
                if prompt == "v1":
                    desc = (f"natural spoken English from a user mid-conversation. Class {kind}. "
                            f"{definition} {constraints}")
                    text = pilot.CUE_ASK.replace("30", str(n)).format(desc=desc)
                else:
                    text = (f"Write {n} different things a user might say out loud to a voice AI assistant "
                            "while the assistant is speaking or just about to answer, each of which clearly "
                            f"does exactly this: {definition} {anchors['contrast'][kind]} "
                            f"Examples of the intended kind of line (do not repeat them): {examples}. "
                            f"{constraints} No numbers. Write one per line, starting with '- ', and nothing else.")
                jobs.append(dict(pool=pool, kind=kind, n=n, seed=seed + len(jobs),
                                 prompt=text, sha256=digest(text.encode())))
    random.Random(seed).shuffle(jobs)
    return jobs


def engine(sampling):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_path = rtpaths.model_snapshot(pilot.T8)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    llm = load_vllm(LLM, model_path, **ENGINE)

    def batch(jobs):
        prompts = [tok.apply_chat_template([dict(role="user", content=j["prompt"])], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for j in jobs]
        params = [SamplingParams(**sampling, seed=j["seed"]) for j in jobs]
        return [r.outputs[0].text for r in llm.generate(prompts, params)]
    return batch


def generate(out, kinds, seed, refs, factory=None, clock=time.monotonic, watchdog=None, *,
             prompt="v1", count=None, pools=TARGETS, prior=()):
    jobs = requests(kinds, seed, prompt, count, pools)
    previous = {p: set() for p in TARGETS}
    for source in prior:
        for pool, classes in load_candidates(source).items():
            previous[pool].update(normalize(x) for texts in classes.values() for x in texts)
    raw = {pool: {k: [] for k in kinds} for pool in pools}
    sampling = dict(SAMPLING, temperature=0.8) if prompt != "v1" else SAMPLING
    receipt = dict(model=rtpaths.teacher_model(), snapshot=pilot.T8, engine=ENGINE, sampling=sampling,
                   prompt=prompt, anchors_sha256=ANCHOR_SETS.get(prompt, (None, None))[1], prior=list(map(str, prior)),
                   enable_thinking=False, seed=seed, requests=jobs, classes_sha256=CLASSES_SHA,
                   exclusion_sha256=collision.V2B_EXCLUSION_SHA, case6_sha256=CASE6_SHA,
                   eval_sha256=gate.EVAL_SHA256, v1_sha256=V1_SHA, projections=[])
    start = clock()
    batch = factory() if factory else engine(sampling)
    ready = clock()
    size = math.ceil(len(jobs) / 10)
    for i in range(0, len(jobs), size):
        chunk = jobs[i:i + size]
        for j, text in zip(chunk, batch(chunk), strict=True):
            lines = list(pilot.cue_lines(text))
            j.update(lines=len(text.splitlines()), parsed=len(lines))
            raw[j["pool"]][j["kind"]].extend(lines)
        done = i + len(chunk)
        now = clock()
        projected = ready - start + (now - ready) * len(jobs) / done
        progress = dict(done=done, total=len(jobs), seconds=now-start, projected_seconds=projected)
        receipt["projections"].append(progress)
        gate.save(out / "progress.json", progress)
        if watchdog:
            watchdog(1200)
        print(progress, flush=True)
        if projected > BUDGET:
            raise RuntimeError(f"Projected above 0.8 GPU-h: {progress}")
    pools, receipt["counts"] = screen_candidates(raw, refs, previous)
    if any(not items for group in pools.values() for items in group.values()):
        raise ValueError(f"Empty candidate class: {receipt['counts']}")
    path = out / "candidates.json"
    gate.save(path, pools)
    receipt.update(gpu_seconds=clock()-start, candidates_sha256=digest(path.read_bytes()))
    gate.save(out / "receipt.json", receipt)


def sheets(out, pools, foils=None):
    rng = secrets.SystemRandom()
    key = {}
    for pool, classes in pools.items():
        for group, definitions in GROUPS.items():
            first, second = [], []
            for kind, definition in definitions.items():
                if not classes.get(kind):
                    continue
                items = [(kind, x) for x in classes[kind]]
                accepted_pool = (foils or {}).get(pool, {})
                others = [(k, x) for k in definitions if k != kind
                          for x in (accepted_pool.get(k) or classes.get(k, []))]
                # One foil for every nine genuine items, independently per queried class.
                n = round(len(items) / 9)
                if n and not others:
                    raise ValueError(f"No foils for {pool}/{kind}, supply --foils")
                items.extend(rng.sample(others, n) if n <= len(others) else rng.choices(others, k=n))
                rng.shuffle(items)
                question = (f"Does this utterance belong to class {kind} ({definition})? "
                            "Is it natural spoken English a user might say mid-conversation? "
                            "Answer {belongs: true/false, natural: true/false}")
                for i, (source, text) in enumerate(items):
                    uid = secrets.token_hex(16)
                    subset = i < round(len(items) / 5)
                    key[uid] = {"pool": pool, "class": source, "asked": kind, "text": text, "subset": subset}
                    row = dict(id=uid, text=text, question=question)
                    first.append(row)
                    if subset:
                        second.append(row)
            for role, rows in (("primary", first), ("second", second)):
                rng.shuffle(rows)
                for i in range(0, len(rows), 300):
                    gate.save(out / role / (secrets.token_hex(16) + ".json"), rows[i:i+300])
    gate.save(out / "private.json", key)


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate label field")
    return dict(pairs)


def labels(folder, expected):
    result = {}
    for path in sorted(folder.glob("*.json")):
        rows = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
        if not isinstance(rows, list):
            raise ValueError(f"Expected array in {path}")
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {"id", "belongs", "natural"}
                    or not isinstance(row["id"], str) or not re.fullmatch("[0-9a-f]{32}", row["id"])
                    or type(row["belongs"]) is not bool or type(row["natural"]) is not bool):
                raise ValueError(f"Invalid label in {path}")
            uid = row["id"]
            if uid in result or uid not in expected:
                raise ValueError(f"Duplicate or unexpected ID in {path}: {uid}")
            result[uid] = row
    if result.keys() != set(expected):
        raise ValueError(f"Missing {len(set(expected) - result.keys())} labels in {folder}")
    return result


def accepted(row):
    return row["belongs"] and row["natural"]


def attention(values):
    return dict(n=len(values), passed=sum(values), rate=sum(values)/len(values) if values else None)


def evaluate(key, first, second, old):
    pools = {p: {k: [] for k in KINDS} for p in TARGETS}
    checks = {"primary": [], "second": []}
    pairs = defaultdict(list)
    for uid, item in key.items():
        kind = item["asked"]
        if item["class"] != kind:
            checks["primary"].append(not first[uid]["belongs"])
            if item["subset"]:
                checks["second"].append(not second[uid]["belongs"])
            continue
        if accepted(first[uid]):
            pools[item["pool"]][kind].append(item["text"])
        if item["subset"]:
            pairs[kind].append((accepted(first[uid]), accepted(second[uid])))
    report = dict(agreement={k: gate.agreement(pairs[k]) for k in KINDS},
                  attention={r: attention(v) for r, v in checks.items()})
    report.update(pool_report(pools, old))
    return pools, report


def pool_report(pools, old):
    report = dict(counts={}, jaccard={})
    for pool, classes in pools.items():
        report["counts"][pool] = {}
        for kind, items in classes.items():
            items.sort(key=normalize)
            target = TARGETS[pool][KINDS[kind]]
            report["counts"][pool][kind] = dict(accepted=len(items), target=target,
                                                shortfall=max(0, target-len(items)))
    new = {normalize(x) for items in pools["train"].values() for x in items}
    nearest = gate.nearest_train(new)
    for kind, items in pools["heldout_eval"].items():
        previous = gate.nearest_train(old[KINDS[kind]])
        report["jaccard"][kind] = [dict(text=x, new=nearest(normalize(x)) if new else None,
                                         old=previous(normalize(x))) for x in items]
    return report


def load_candidates(source):
    receipt = gate.load(source / "receipt.json")
    if receipt["classes_sha256"] != CLASSES_SHA:
        raise ValueError("Class definitions changed")
    return pinned(source / "candidates.json", receipt["candidates_sha256"])


def merge(merged, data):
    for pool, classes in data.items():
        for kind, items in classes.items():
            merged[pool][kind].extend(items)


def candidates(sources, refs):
    merged = {p: {k: [] for k in KINDS} for p in TARGETS}
    for source in sources:
        merge(merged, load_candidates(source))
    return screen_candidates(merged, refs)[0]


def review_round(review, primary, second, old):
    key = gate.load(review / "private.json")
    first = labels(primary, key)
    other = labels(second, {uid for uid, row in key.items() if row["subset"]})
    return evaluate(key, first, other, old)


def accept(out, review, primary, second, refs):
    pools, report = review_round(review, primary, second, refs[2])
    # Positional replay predates v2 anchors, including one accepted in round one.
    if screen(pools, *refs[:2])[0] != pools:
        raise ValueError("Accepted forms failed final screen")
    save_result(out, pools, report)


def accept_rounds(out, rounds, refs):
    merged = {p: {k: [] for k in KINDS} for p in TARGETS}
    reports = []
    for review, primary, second in rounds:
        pools, report = review_round(review, primary, second, refs[2])
        merge(merged, pools)
        report.pop("jaccard")
        reports.append(dict(review=str(review), **report))
    pools, _ = screen_candidates(merged, refs)
    save_result(out, pools, dict(rounds=reports, **pool_report(pools, refs[2])))


def save_result(out, pools, report):
    out.mkdir(parents=True)
    path = out / "wordings_v2.json"
    gate.save(path, pools)
    report["sha256"] = digest(path.read_bytes())
    (out / "wordings_v2.json.sha256").write_text(f"{report['sha256']}  {path.name}\n")
    gate.save(out / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "jaccard"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("out", type=Path)
    gen.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    gen.add_argument("--seed", type=int, default=20261214)
    gen.add_argument("--prompt", choices=("v1", "v2", "v3", "v4q"), default="v1")
    gen.add_argument("--count", type=int)
    gen.add_argument("--pools", nargs="+", choices=TARGETS, default=list(TARGETS))
    gen.add_argument("--prior", action="append", type=Path, default=[])
    review = commands.add_parser("sheets")
    review.add_argument("out", type=Path)
    review.add_argument("sources", nargs="+", type=Path)
    review.add_argument("--foils", type=Path)
    verdict = commands.add_parser("accept")
    verdict.add_argument("out", type=Path)
    verdict.add_argument("paths", nargs="*", type=Path, metavar="PATH")
    verdict.add_argument("--round", nargs=3, action="append", type=Path, metavar=("REVIEW", "PRIMARY", "SECOND"))
    args = parser.parse_args()
    refs = references(Path(rtpaths.root()) / "runs/timing")
    if args.action == "generate":
        if len(set(args.kinds)) != len(args.kinds) or (args.out / "progress.json").exists():
            parser.error("Use distinct kinds and a fresh generation directory")
        if len(set(args.pools)) != len(args.pools) or (args.count is not None and args.count < 1):
            parser.error("Use distinct pools and a positive count")
        signal.alarm(1200)
        generate(args.out, args.kinds, args.seed, refs, watchdog=signal.alarm, prompt=args.prompt,
                 count=args.count, pools=args.pools, prior=args.prior)
        signal.alarm(0)
    elif args.action == "sheets":
        pools = candidates(args.sources, refs)
        foils = None
        if args.foils:
            sha = args.foils.with_suffix(".json.sha256").read_text().split()[0]
            foils = pinned(args.foils, sha)
        args.out.mkdir(parents=True)
        sheets(args.out, pools, foils)
    elif args.round and not args.paths:
        accept_rounds(args.out, args.round, refs)
    elif not args.round and len(args.paths) == 3:
        accept(args.out, *args.paths, refs)
    else:
        verdict.error("Supply REVIEW PRIMARY SECOND or one or more --round REVIEW PRIMARY SECOND")


if __name__ == "__main__":
    main()
