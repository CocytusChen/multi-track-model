"""Build the B35d restricted queries and preserve the original B35 teacher batches."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from analysis.exp02 import decision_head as h0, timing_dagger as td, timing_policy as policy
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE, TARGETS, listening_positions, query_points
from analysis.exp02.rl_eot_calibration import rows
from analysis.exp02.timing_boundary import boundary_test
from analysis.exp02.timing_prepare import label_cache
from rtstream.format import BASE_VOCAB, Ids
from rtstream.timing_rl_pool import family
from smodel import joint_head_data as data

MICRO_BATCH = 8
ACCUMULATION = 8
B35_TEACHER_BATCH_SHA256 = "7df42851d8ae2297bb1b2ae3e9647a552d78296312d8c63b46a9042f45860a3e"


def position_inputs(timing, *, checkin_tail=None):
    collection = h0.read_json(timing / "b34/collect.json")
    label_path = timing / "b18/strict.json"
    if h0.sha256(label_path) != collection["labels_sha256"]:
        raise ValueError("B34 strict labels changed")
    labels, _ = label_cache(None, [label_path], threshold=.5)
    tok = AutoTokenizer.from_pretrained(timing / "b30/sft_bt_s0/final", local_files_only=True)
    markers, special = Ids.of(tok), set(tok.all_special_ids)
    is_boundary = boundary_test(tok)

    def is_text(token):
        return token < BASE_VOCAB and token not in special

    def positions(trace, *, supervise_probes=True):
        return listening_positions(trace, markers, is_boundary, is_text, labels, supervise_probes=supervise_probes,
                                   checkin_tail=checkin_tail)

    return tok, markers, labels, positions, collection


def restricted_positions(positions):
    mask = query_points([p["type"] for p in positions])
    return [tuple(p[k] for k in data.POSITION_FIELDS) for p, keep in zip(positions, mask, strict=True) if keep]


def collect_rollout(trace, positions):
    plain = positions(trace, supervise_probes=False)
    if any(p["target"] == PROBE for p in plain):
        supervised = positions(trace, supervise_probes=True)
        for pos, trained in zip(plain, supervised, strict=True):
            if pos["index"] != trained["index"]:
                raise ValueError("Probe supervision changed the decision order")
            if pos["target"] == PROBE:
                if trained["target"] != SURVIVE or trained["episode"] < 0:
                    raise ValueError("Probe does not have a listening episode")
                pos["probe_episode"] = trained["episode"]
    spec = trace["spec"]
    return dict(item=spec["id"], source="rollout", split="fit",
                family="wait" if policy.wait_rule(spec) else family(spec), end=trace["clock"],
                ids=trace["ids"], positions=plain)


def collect(timing):
    out = timing / "b35/roll"
    paths = td.rollout_paths(out / "roll_bt", seed=3)
    manifest = out / "positions.jsonl.gz"
    receipt = out / "collect.json"
    if manifest.exists() or receipt.exists():
        raise FileExistsError(f"Rollout position output already exists at {out}")
    slice_path = out / "slice/specs_jh.jsonl"
    specs = td.unique_index(rows(slice_path))
    _, _, labels, positions, b34 = position_inputs(timing)
    heldout = {item for items in b34["heldout_items"].values() for item in items}
    overlap = heldout & specs.keys()
    if overlap:
        raise ValueError(f"New slice overlaps B34 held-out items: {sorted(overlap)[:5]}")
    counts, types, families = Counter(), Counter(), Counter()
    no_labels, missing_eligible, no_decisions = [], {}, []
    seen = set()

    def checked_traces():
        for path in paths:
            for trace in rows(path):
                sid = trace["spec"]["id"]
                if sid in seen or sid not in specs or "units" not in trace["spec"]:
                    raise ValueError(f"{path}: unexpected, duplicate or unprepared rollout spec {sid}")
                seen.add(sid)
                yield trace
        if seen != specs.keys():
            raise ValueError(f"Rollout dumps miss {len(specs.keys() - seen)} seed-3 slice specs")

    def records():
        for trace in checked_traces():
            row = collect_rollout(trace, positions)
            points, item = row["positions"], row["item"]
            counts.update(traces=1, positions=len(points), input_tokens=len(row["ids"]),
                          prefix_tokens=points[-1]["index"] if points else 0,
                          query_points=int(query_points([p["type"] for p in points]).sum()),
                          episodes=len({p["episode"] for p in points if p["target"] != PROBE}))
            counts.update(TARGETS[p["target"]] for p in points)
            types.update(p["type"] for p in points)
            families[row["family"]] += 1
            if not points:
                no_decisions.append(item)
            spec = trace["spec"]
            if not any(text in labels for text in policy.prefixes(spec["units"])):
                no_labels.append(item)
            delivered = [a for a in trace["arrivals"] if a[0] <= trace["clock"]]
            missing = [i for i, text in policy.eligible_prefixes(spec, delivered) if text not in labels]
            if missing:
                missing_eligible[item] = missing
            yield row

    dump_hashes = {str(path): h0.sha256(path) for path in paths}
    h0.save_positions_manifest(manifest, records())
    result = dict(counts=counts, position_types=types, families=families, traces=counts["traces"],
                  items_by_split={"fit": counts["traces"]}, b34_heldout_overlap=0,
                  specs_without_labels=sorted(no_labels), specs_with_missing_eligible_prefix_labels=missing_eligible,
                  specs_without_decisions=sorted(no_decisions), source_dumps=dump_hashes,
                  labels_sha256=b34["labels_sha256"], slice_sha256=h0.sha256(slice_path),
                  manifest_sha256=h0.sha256(manifest))
    h0.save_json(receipt, result)
    print(dict(counts), "specs without labels", len(no_labels), flush=True)


def from_collected(row, *, query="restricted"):
    points = []
    for pos in row["positions"]:
        if pos["target"] == PROBE:
            pos = dict(pos, episode=pos["probe_episode"], target=SURVIVE)
        points.append(pos)
    packed = (restricted_positions(points) if query == "restricted"
              else [tuple(pos[k] for k in data.POSITION_FIELDS) for pos in points])
    return data.rollout_row({"spec": {"id": row["item"]}, "ids": row["ids"]}, packed)


def teacher_order_digest(batches, accumulation=ACCUMULATION):
    blocks = h0.chunks(batches, accumulation)
    positions = [[[[slot, row["id"]] for slot, row in enumerate(batch) if row["kind"] != "rollout"]
                  for batch in block] for block in blocks]
    return hashlib.sha256(json.dumps(positions, separators=(",", ":")).encode()).hexdigest()


def prepare_base(timing):
    root, dest = timing / "b35", timing / "b35/rq_data"
    dest.mkdir(exist_ok=True)
    if (dest / "base.json").exists():
        read_base(root)
        return
    rollouts, teachers, _, stats = data.load_mix(root)
    original = data.mixed_batches(rollouts, teachers, MICRO_BATCH)
    digest = teacher_order_digest(original)
    if digest != B35_TEACHER_BATCH_SHA256:
        raise ValueError(f"Teacher-row order differs from B35: {digest}")
    print("B35 teacher order", digest, flush=True)
    tok, markers, _, positions, b34 = position_inputs(timing)
    manifest = timing / "b34/positions.jsonl.gz"
    if h0.sha256(manifest) != b34["manifest_sha256"]:
        raise ValueError("B34 rollout positions changed")
    previous = {row["id"]: row for row in rollouts}
    filtered_rollouts = {}
    for frozen in rows(manifest):
        if frozen["source"] != "rollout" or frozen["split"] != "fit":
            continue
        row = previous.pop(frozen["item"])
        indices = [p["index"] for p in frozen["positions"]]
        if indices != [p[0] for p in row["positions"]] or row["input_ids"][:len(frozen["ids"])] != frozen["ids"]:
            raise ValueError(f"B31 position join differs for {row['id']}")
        query = query_points([p["type"] for p in frozen["positions"]])
        filtered = [p for p, keep in zip(row["positions"], query, strict=True) if keep]
        filtered_rollouts[row["id"]] = dict(row, positions=filtered)
    if previous:
        raise ValueError("Missing B31 fit positions")
    print(f"Joined {len(filtered_rollouts)} B31 fit rollouts", flush=True)

    source = timing / "b30/export_bt4/arm_S"
    timed = {row["id"]: row for row in teachers if row["kind"] != "chat"}
    examples = [row for row in rows(source / "train.jsonl") if row["id"] in timed]
    if len(examples) != len(timed):
        raise ValueError("BT4 misses a prepared B35 teacher row")

    changed = {}
    for sid, points in data.teacher_positions(source, examples, tok, markers, positions):
        baseline = timed.pop(sid)
        old = [tuple(p[k] for k in data.POSITION_FIELDS) for p in points]
        if old != [tuple(p) for p in baseline["positions"]]:
            raise ValueError(f"Rebuilt B35 teacher positions differ for {sid}")
        changed[sid] = dict(baseline, positions=restricted_positions(points))
    if timed:
        raise ValueError("Missing teacher positions in restricted mix")
    filtered_teachers = [changed[row["id"]] if row["kind"] != "chat" else row for row in teachers]
    target = dest / "base.jsonl.gz"
    h0.save_positions_manifest(target, (*filtered_rollouts.values(), *filtered_teachers))
    report = dict(sha256=h0.sha256(target), b35_data_sha256=stats["data_sha256"], teacher_order_sha256=digest,
                  labels_sha256=b34["labels_sha256"], b31_rows=len(filtered_rollouts), teacher_rows=len(filtered_teachers),
                  queries=dict(b31=sum(len(row["positions"]) for row in filtered_rollouts.values()),
                               teacher=sum(len(row["positions"]) for row in filtered_teachers)))
    h0.save_json(dest / "base.json", report)
    print(report, flush=True)


def read_base(root):
    path = root / "rq_data/base.jsonl.gz"
    receipt = h0.read_json(path.with_name("base.json"))
    if h0.sha256(path) != receipt["sha256"]:
        raise ValueError("Restricted B35 base rows differ from their receipt")
    return path, receipt


def refill_rollouts(b31, fresh, count, *, seed=0):
    """Include every fit trace and use one without-replacement draw before any replacement."""
    pool = list(b31) + list(fresh)
    if len({r["id"] for r in pool}) != len(pool) or not 0 < len(pool) <= count:
        raise ValueError("Expected distinct rollout fit rows within the fixed rollout budget")
    rng = random.Random(seed)
    draws = min(count - len(pool), len(pool))
    replacement = count - len(pool) - draws
    result = pool + rng.sample(pool, draws) + rng.choices(pool, k=replacement)
    rng.shuffle(result)
    return result, dict(b31=len(b31), fresh=len(fresh), distinct=len(pool), repeats=count - len(pool),
                        without_replacement=draws, with_replacement=replacement)


def replace_halves(original, teachers, draws):
    """Replace rollout slots in encounter order by length while freezing every teacher slot."""
    slots = [(len(row["input_ids"]), i, j) for i, batch in enumerate(original)
             for j, row in enumerate(batch) if row["kind"] == "rollout"]
    batches = [[row if row["kind"] == "rollout" else teachers[row["id"]] for row in b] for b in original]
    for (_, i, j), row in zip(sorted(slots), sorted(draws, key=lambda x: len(x["input_ids"])), strict=True):
        batches[i][j] = row
    if teacher_order_digest(batches) != teacher_order_digest(original):
        raise ValueError("Replacing rollout slots changed B35 teacher placement")
    return batches


def padded_tokens(batches):
    return sum(((max(len(r["input_ids"]) for r in batch) + 7) // 8) * 8 * len(batch) for batch in batches)


def verify_ce_reference(root, stats, batches):
    path = root / "A_lam0full/train_log.jsonl"
    info = h0.read_json(path.with_name("run_info.json"))
    if (info["data_sha256"] != stats["data_sha256"] or info["lambda_value"] != 0
            or info["micro_batch"] != MICRO_BATCH or info["global_batch"] != MICRO_BATCH * ACCUMULATION
            or info["tap"] != "last" or info["epochs"] != 1):
        raise ValueError("Lambda-zero reference differs from the original B35 setup")
    log = iter(rows(path))
    if next(log)["step"] != 0:
        raise ValueError("Lambda-zero reference misses step 0")
    for step, (block, record) in enumerate(zip(h0.chunks(batches, ACCUMULATION), log, strict=True), 1):
        teachers = [row for batch in block for row in batch if row["kind"] != "rollout"]
        ce_tokens = sum(target != -100 for row in teachers for target in row["labels"])
        if record["step"] != step or record["lambda_s"] != 0 or record["ce_tokens"] != ce_tokens:
            raise ValueError(f"Teacher CE targets differ from the lambda-zero reference at step {step}")
    return path


def load_batches(root, *, fixture=False, mix="rq", query="restricted"):
    rollouts, teachers, guard, original_stats = data.load_mix(root)
    original = data.mixed_batches(rollouts, teachers, MICRO_BATCH)
    digest = teacher_order_digest(original)
    if digest != B35_TEACHER_BATCH_SHA256:
        raise ValueError("Joint mix does not preserve the original B35 teachers")
    base_rows = [*rollouts, *teachers]
    base_digest = original_stats["data_sha256"]
    labels_digest = h0.read_json(root.parent / "b34/collect.json")["labels_sha256"]
    if query == "restricted":
        path, base_receipt = read_base(root)
        if (base_receipt["b35_data_sha256"] != base_digest or base_receipt["teacher_order_sha256"] != digest
                or base_receipt["labels_sha256"] != labels_digest):
            raise ValueError("Restricted B35 base receipt differs from the original mix or labels")
        base_digest = base_receipt["sha256"]
        replacements = {(r["kind"], r["id"]): r for r in rows(path)}
        for row in base_rows:
            filtered = replacements[row["kind"], row["id"]]
            if dict(filtered, positions=row["positions"]) != row:
                raise ValueError(f"Restricted base row changed non-survival fields for {row['id']}")
        base_rows = [replacements[row["kind"], row["id"]] for row in base_rows]
    b31, teacher_rows = base_rows[:len(rollouts)], base_rows[len(rollouts):]
    source = root / "roll/positions.jsonl.gz"
    if fixture or mix == "b35":
        # A B31-only dry run exercises the actual teacher placement while the fresh job is running.
        fresh, manifest_digest = [], None
    else:
        receipt_path = source.with_name("collect.json")
        if not receipt_path.is_file():
            raise ValueError("Collect the completed seed-3 rollout positions before building the B35d mix")
        receipt = h0.read_json(receipt_path)
        manifest_digest = h0.sha256(source)
        if (receipt["manifest_sha256"] != manifest_digest or receipt["b34_heldout_overlap"] != 0
                or receipt["labels_sha256"] != labels_digest):
            raise ValueError("New rollout positions differ from the B35d collection receipt")
        fresh = []
        for row in rows(source):
            if row["split"] != "fit" or row["source"] != "rollout":
                raise ValueError(f"Invalid fresh rollout assignment for {row['item']}")
            fresh.append(from_collected(row, query=query))
        if len(fresh) != receipt["traces"] or not fresh:
            raise ValueError("Fresh rollout count differs from the collection receipt")
    data.validate_rows([*base_rows, *fresh], set(original_stats["heldout_items"]))
    if mix == "rq":
        draws, composition = refill_rollouts(b31, fresh, len(teachers))
        batches = replace_halves(original, {row["id"]: row for row in teacher_rows}, draws)
    else:
        by_row = {(row["kind"], row["id"]): row for row in base_rows}
        batches = [[by_row[row["kind"], row["id"]] for row in batch] for batch in original]
        composition = dict(b31=len(b31), fresh=0, distinct=len(b31), repeats=len(teachers) - len(b31))
    reference = verify_ce_reference(root, original_stats, batches)
    steps = len(list(h0.chunks(batches, ACCUMULATION)))
    if steps != 216:
        raise ValueError(f"Expected 216 B35 optimizer steps, got {steps}")
    counts, tokens, decisions, episodes = (Counter() for _ in range(4))
    for batch in batches:
        for row in batch:
            kind = row["kind"]
            counts[kind] += 1
            tokens[kind] += len(row["input_ids"])
            decisions[kind] += len(row["positions"])
            episodes[kind] += len({p[1] for p in row["positions"]})
    digest_inputs = [base_digest, manifest_digest, digest]
    mix_digest = hashlib.sha256(json.dumps(digest_inputs).encode()).hexdigest()
    stats = dict(data_sha256=mix_digest, teacher_order_sha256=digest, rollout_composition=composition, steps=steps,
                 rows=counts, tokens=tokens, decisions=decisions, episodes=episodes,
                 padded_tokens=padded_tokens(batches), base_padded_tokens=padded_tokens(original),
                 ce_reference=str(reference), fresh_manifest_sha256=manifest_digest)
    return batches, guard, stats
