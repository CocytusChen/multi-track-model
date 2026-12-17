"""Audit copy direction in the pinned Experiment 02 training mixes."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
from itertools import groupby
import json
import re

from analysis.exp02 import release_text_provenance as p, release_text_lineage as lineage
from analysis.exp02.release_text_tables import cell, dataset_table, write_release_tables
from assemble_mix_exp02 import update_token_digest

INSERTED_CLAUDE = "builder-inserted Claude-written text"
INSERTED_CODEX = "builder-inserted Codex-written text"
INSERTED_UNCLEAR = "builder-inserted wording of unclear authorship"
REQUESTED = "teacher reproduction of requested wording"
ECHO = "teacher echo of prompt wording"
SOURCE = "source dataset"
OPEN = "open-model text"
CATEGORY = {"a": "builder-inserted", "b": REQUESTED, "c": ECHO,
            "d": "teacher output quoted in the repository"}
ORIGINS = (INSERTED_CLAUDE, INSERTED_CODEX, INSERTED_UNCLEAR, REQUESTED, ECHO, p.IFEVAL, SOURCE, OPEN)
AUTHOR_ORIGIN = {p.CLAUDE: INSERTED_CLAUDE, p.CODEX: INSERTED_CODEX, lineage.UNCLEAR: INSERTED_UNCLEAR, p.IFEVAL: p.IFEVAL}
INSERTED_UNION = "any builder-inserted Claude- or Codex-written text"
CLAUDE_FAMILIES = {
    "listen_instruction": ("instruction", "Instruction line"),
    "p2_remarks": ("user", "P2 remarks (IRRELEVANT / DETAIL)"),
    "p2_events": ("user", "Filler and backchannel events"),
    "null_remarks": ("user", "Null remarks"),
    "corrections": ("user", "Corrections"),
    "confirm_templates": ("user", "Confirm templates"),
    "dolly_constraint": ("user", "Dolly constraint paraphrases (PARA)"),
    "checkin_cue": ("user", "Check-in cues"),
    "other": ("user", "Other user templates"),
    p.ACK_INSERTED: ("assistant", "Acknowledgement phrases"),
}
REQUEST_FAMILIES = {
    "dolly_requested_ending": "END_PHRASES (our list)",
    "dolly_requested_reply": "IFEval options",
    "teacher_requested_phrase": "Other requests",
}
THINK_LEAK = re.compile(r"detailed steps for this\s*(?:Okay|Alright)|\wOkay, the user asked", re.I)
CHECKIN_KINDS = {"checkin", "wait_checkin", "twin", "twin_wc", "b2"}


@dataclass
class Row:
    dataset: str
    key: str
    id: str
    item: str
    kind: str
    copies: int
    private: bool
    fields: dict
    track: list
    source: str
    ref: tuple
    parent: str = ""
    ack: str = ""
    checkin: str = ""
    noise: tuple | None = None
    tags: tuple = ()
    lineage_meta: dict = field(default_factory=dict)


def asr_surface(spec):
    noise = spec.get("asr_noise")
    if not noise or not isinstance(spec.get("text"), str):
        return None
    # The realized units include punctuation, fillers and ASR edits in their delivered order.
    heard = "".join(u[1] for u in spec.get("units", ()) if len(u) > 1)
    heard = heard or noise.get("heard_text")
    return (heard, spec["text"]) if heard else None


def rollout_writers(storage, wanted):
    timing = storage / "runs/timing"
    writers = {}
    files = []
    for name in ("b34/collect.json", "b35/roll/collect.json"):
        for filename, sha in p.read_json(timing / name)["source_dumps"].items():
            path = p.run_path(storage, filename)
            if p.digest(path) != sha:
                raise ValueError(f"Rollout dump hash mismatch at {path}")
            files.append(str(path.relative_to(storage)))
            for row in p.read_jsonl(path):
                spec = row["spec"]
                sid = spec["id"]
                if sid in wanted:
                    if sid in writers:
                        raise ValueError("Ambiguous rollout writer mask")
                    writers[sid] = (row["ids"], row["roles"], asr_surface(spec), name.removesuffix("/collect.json"),
                                    {k: spec[k] for k in ("task", "kind", "events", "event_text", "detail_text") if k in spec})
    return writers, files


def bt_parent_rows(timing):
    path = timing / p.BT_PATH
    rows = {r["id"]: r for r in p.frozen_rows(path)}
    masks = {}
    for sid, row in rows.items():
        branch = row.get("branch")
        mask = bytes(row["model"])
        if branch:
            stop = branch["o"]
            parent = rows.get(row["provenance"]["spec_id"])
            shared = 0
            if parent:
                shared = next((i for i, (a, b) in enumerate(zip(row["input_ids"][:stop],
                                                                parent["input_ids"])) if a != b),
                              min(stop, len(parent["input_ids"])))
            prefix = bytes(parent["model"][:shared]) if shared else b""
            mask = prefix + bytes([2]) * (stop - shared) + mask[stop:]
        masks[sid] = mask
    return rows, masks


def restore_branch_writers(timing, parent, masks, wanted):
    """Reconstruct masked prefixes whose BT stream was retimed or omitted."""
    from rtstream.machine import Ids
    from rtstream.p4_grpo import load_tokenizer
    from smodel.joint_head_data import teacher_positions

    pending = {sid for sid in wanted if 2 in masks[sid]}
    if not pending:
        return
    checkpoint = timing / "b30/sft_bt_s0/final"
    if not checkpoint.is_dir():
        raise FileNotFoundError("Missing the archived BT tokenizer checkpoint")
    tok = load_tokenizer(checkpoint)
    examples = [parent[sid] for sid in sorted(pending)]
    for sid, trace in teacher_positions((timing / p.BT_PATH).parent, examples, tok, Ids.of(tok), lambda trace: trace):
        if trace["ids"] != parent[sid]["input_ids"]:
            raise ValueError("Reconstructed BT writer trace differs from its export")
        masks[sid] = bytes(role == "model" for role in trace["roles"])
        pending.remove(sid)
    if pending:
        raise ValueError("Missing reconstructed BT writer traces")


def row_reference(row):
    prov = row.get("provenance", {})
    return (prov.get("spec_id", row["id"]), prov.get("round", 0), prov.get("cand", 0))


def bt_tags(row):
    tags = []
    timing = row.get("timing_policy") or {}
    if timing.get("treatment"):
        tags.append("bt_" + timing["treatment"])
    if row.get("boundary_open"):
        tags.append("bt_boundary")
    if row.get("branch"):
        tags.append("bt_branch")
    if row.get("provenance", {}).get("repaired"):
        tags.append("bt_repair")
    return tuple(tags)


def input_key(row):
    digest = hashlib.sha256()
    update_token_digest(digest, row)
    return row["kind"], digest.digest()


def collect_rows(storage, release, decoder, acks):
    timing = storage / "runs/timing"
    parent, masks = bt_parent_rows(timing)
    n1 = {}
    n1_copies = Counter()
    for row in p.frozen_rows(timing / p.N1_PATH):
        key = p.row_identity(row)
        n1_copies[key] += 1
        n1.setdefault(key, row)
    branches = {r["id"] for r in n1.values() if r["kind"] == "branch"}
    for sid, mask in masks.items():
        if 2 not in mask or sid in branches:
            continue
        row = parent[sid]
        fields, _, track = decoder.spans(row, p.shifted_targets(row, bt=True), row["model"])
        if any(THINK_LEAK.search(value) for value in [*fields.get("user", ()), *track]):
            branches.add(sid)
    restore_branch_writers(timing, parent, masks, branches)
    rollouts, dumps = rollout_writers(storage, {r["id"] for r in n1.values() if r["kind"] == "rollout"})
    checkin_pool = {}
    wait = timing / "checkin_p2/build/scratch/wait.jsonl.gz"
    wait_manifest = p.read_json(timing / "checkin_p2/build/manifest.json")["files"]
    if p.digest(wait) != wait_manifest[str(wait.relative_to(timing))]:
        raise ValueError("B3 check-in traces differ from their build receipt")
    for trace, row, clock in p.read_jsonl(wait):
        if clock is not None and trace["spec"].get("checkin_text"):
            checkin_pool[row["item"]] = trace["spec"]["checkin_text"].strip()
    result = defaultdict(list)
    legacy = {d: Counter() for d in p.DATASETS}
    assignments = Counter()

    def add(dataset, key, row, copies, roles=None, *, source="", base=None, default_kind="", noise=None):
        target = p.shifted_targets(row, bt=dataset == "BT")
        fields, stats, track = decoder.spans(row, target, roles)
        legacy_roles = row.get("model") if dataset == "BT" else None
        old, _, old_track = decoder.spans(row, target, legacy_roles) if roles is not None else (fields, {}, track)
        legacy[dataset].update({s for v in old.get("assistant", ()) for s in p.sentences(v)
                                if any(c.isalnum() for c in s)})
        if dataset in {"N1d160", "BT"}:
            for name, spans in (("before", [*old.get("user", ()), *old_track]),
                                ("after", [*fields.get("user", ()), *track])):
                assignments[f"{dataset}_reported_pattern_{name}"] += any(THINK_LEAK.search(v) for v in spans)
        if dataset == "N1d160":
            assignments["rows_with_source_writers"] += int(roles is not None)
            changed = old.get("user", []) != fields.get("user", []) or old_track != track
            assignments["user_rows_changed"] += changed
            if changed:
                assignments[f"user_rows_changed/{row['kind']}"] += 1
                assignments["user_mix_rows_changed"] += copies
            for name, count in stats.items():
                if name.startswith("writer_mask_recovers_"):
                    assignments[name] += count
                    assignments[name + "_rows"] += 1
        reference = row_reference(base or row)
        rid = row["id"]
        kind = row.get("part") or row.get("kind") or default_kind
        private = p.is_wildchat(row, source) or (base is not None and p.is_wildchat(base))
        item = row.get("item") or reference[0]
        checkin = checkin_pool.get(item, "") if dataset == "B3" and kind in CHECKIN_KINDS else ""
        result[dataset].append(Row(dataset, key, rid, item,
                                   kind, copies, private, fields, track, source, reference,
                                   (base or {}).get("id", ""), acks.get(rid, "") if dataset == "B3" else "",
                                   checkin, noise, bt_tags(base or row),
                                   dict(**{k: row[k] for k in ("block", "part", "form", "cue", "probe", "repaired")
                                           if k in row}, bt=(base or {}).get("provenance"),
                                        branch=bool((base or {}).get("branch")))))

    if len(parent) != 31806:
        raise ValueError("BT distinct row count changed")
    for sid, row in parent.items():
        prov = row["provenance"]
        kind = "chat" if prov["source"] == "chat" else "branch" if row.get("branch") else "streaming"
        add("BT", sid, row, 1, masks[sid], default_kind=kind, source=prov["task"], base=row)
    print("BT rows decoded", flush=True)

    def inherited(row):
        sid = row["id"]
        if row.get("kind") == "rollout":
            source_ids, roles, noise, _, _ = rollouts[sid]
            return (roles, None, noise) if source_ids == row["input_ids"] else (None, None, None)
        base = parent.get(sid)
        roles = masks[sid] if base and base["input_ids"] == row["input_ids"] else None
        return roles, base, None

    for key, row in n1.items():
        roles, base, noise = inherited(row)
        if roles is None:
            raise ValueError("N1d160 source token sequence does not match the frozen row")
        add("N1d160", key, row, n1_copies[key], roles, base=base, noise=noise,
            source=(base or {}).get("task", row["id"].partition("/")[0]))
    print("N1d160 rows joined to source writer masks", flush=True)

    original_mix = storage / "runs/timing/build3/fix_dev/run3/build_cf/mix.jsonl.gz"
    if p.digest(original_mix) != p.read_json(release / "manifests/export_meta.json")["original_mix_sha256"]:
        raise ValueError("Original B3 mix differs from the release manifest")
    original = defaultdict(dict)
    for row in p.frozen_rows(original_mix):
        if p.is_wildchat(row):
            original[input_key(row)][row["id"]] = row
    records = p.load_training_rows(release)
    copies = p.order_counts(records, p.read_jsonl(release / "manifests/b3_final.order.jsonl"))
    for entry, (rid, _, body, _) in records.items():
        row = json.loads(body)
        if p.is_wildchat(row, entry[0].removesuffix("_train_rows")):
            source_rows = original.get(input_key(row), {})
            if len(source_rows) == 1:
                row = next(iter(source_rows.values()))
        roles, base, noise = inherited(row) if row.get("kind") != "rollout" or row["id"] in rollouts else (None, None, None)
        add("B3", entry[0] + "/" + entry[1], row, copies[entry], roles, base=base, noise=noise,
            source=entry[0].removesuffix("_train_rows"))
    print("B3 rows decoded", flush=True)

    guard = storage / p.GUARD_PATH
    private_guard = {r["id"] for name, _, r in p.parquet_records(guard.parents[3], "guard_rows", ["id"])
                     if name == "wildchat"}
    for row in p.frozen_rows(guard):
        roles, base, noise = inherited(row) if row.get("kind") != "rollout" or row["id"] in rollouts else (None, None, None)
        add("Guard", p.row_identity(row), row, 1, roles, base=base, noise=noise,
            source="wildchat" if row["id"] in private_guard else "")
    rollout_receipts = {sid: value[3:] for sid, value in rollouts.items()}
    return result, legacy, dict(assignments, writer_dumps=dumps), parent, rollout_receipts


def sentence_index(rows, side):
    counts = {name: Counter() for name in p.DATASETS}
    private = set()
    for name, records in rows.items():
        for row in records:
            values = {s for v in row.fields.get(side, ()) for s in p.sentences(v)
                      if any(c.isalnum() for c in s)}
            counts[name].update(values)
            if row.private:
                private.update(values)
    return counts, private


def cohort(counts):
    return set().union(*({s for s, n in counts[d].items() if n >= 5} for d in p.DATASETS[:3]))


def row_matches(rows, side, values):
    values = set(values)
    for dataset_rows in rows.values():
        for row in dataset_rows:
            fields = row.fields.get(side, ())
            hits = {s for v in fields for s in p.sentences(v)} & values
            if hits:
                yield row, hits


def relative(storage, path):
    return str(path.relative_to(storage))


def raw_files(storage, parent):
    root, timing = storage / "runs", storage / "runs/timing"
    build = timing / "build3/fix_dev/run3"
    match = {
        *root.glob("rt_p2/full/**/episodes.jsonl*"), *root.glob("p2v2_pilot/*/episodes.jsonl*"),
        *root.glob("p2v2_rm/d2_repair/full5_*/episodes.jsonl*"), *root.glob("p3v3/a3/*/gpu/*/episodes.jsonl*"),
        *root.glob("p3v3/noise/*/episodes.jsonl*"), *root.glob("rt_p3/wait_*/**/episodes.jsonl*"),
        *timing.glob("b18/resume_*/episodes.jsonl*"), *timing.glob("checkin_p2/**/gen*/episodes.jsonl*"),
        *timing.glob("b19/wait_gen/episodes.jsonl*"),
        *timing.glob("collision/fix/*/raw.jsonl.gz"),
        *timing.glob("build3/regen/plan/regen/shards/*/raw.jsonl.gz"),
        *build.glob("fixplan*/fix/shards/*/raw.jsonl.gz"), *build.glob("rgfa/fix/shards/*/raw.jsonl.gz"),
        *build.glob("repair_gold/**/attempt_[1-3].jsonl"), *build.glob("repair_gold/shards/*/raw.jsonl.gz"),
        build / "resume_cf/gen/generations.jsonl", root / "rt_p3/chat_mix/completions_b3.jsonl",
    }
    for row in parent.values():
        boundary = (row.get("boundary_open") or {}).get("source")
        if boundary:
            match.add(p.run_path(storage, boundary))
    cells = {row["provenance"]["cell"] for row in parent.values()}
    return sorted(path for path in match if path.is_file()
                  and not any("clean" in part or part.startswith(("pytest", "scratch", "stub_"))
                              for part in path.relative_to(root).parts)
                  and (not path.is_relative_to(root / "rt_p2/full") or path.parent.name in cells)
                  and (not path.name.startswith("episodes.") or
                       (path.name in {"episodes.jsonl", "episodes.jsonl.gz"} and any(
                           (path.parent / f).exists() for f in
                           ("run_info.json", "resume_info.json", "DONE", "generation.json")))))


def raw_text(decoder, record):
    if "completion" in record:
        yield record["completion"]
        return
    if "token_ids" in record:
        yield decoder.tokenizer.decode(record["token_ids"], skip_special_tokens=True)
        return
    ids, roles = record["ids"], record["roles"]
    # Ignore all environment payload. Markers in the model track delimit
    # separately generated spans, even across a user arrival.
    model = (token for token, role in zip(ids, roles, strict=True) if role == "model")
    for marker, span in groupby(model, key=lambda token: token in decoder.special):
        if not marker:
            yield decoder.tokenizer.decode(list(span), skip_special_tokens=False)


def raw_reference(raw):
    if "completion" in raw:
        return ("chat/" + raw["key"], 0, 0)
    if "token_ids" in raw:
        return (raw["id"], 0, 0)
    spec = raw["spec"]
    return (spec["id"], spec.get("round", 0), spec.get("cand", 0))


def raw_records(path, damaged):
    """Keep complete JSON records if an archived generation ends mid-stream."""
    try:
        yield from p.read_jsonl(path)
    except (EOFError, json.JSONDecodeError):
        damaged.add(path)


def reply_rewrites(text):
    """Reproduce the deterministic wording changes in the archived cleaner."""
    from rtstream.p2_clean import BOX_DOLLAR_RE, BOX_FULL_RE, LATEX_RE, LIST_RE, md_rewrite, strip_box

    if re.search(LIST_RE, text) or re.search(LATEX_RE, text) or re.search(BOX_DOLLAR_RE, text):
        rendered = md_rewrite(text)
        if rendered != text:
            yield "rtstream/p2_clean.py:md_rewrite", rendered
    if re.search(BOX_FULL_RE, text):
        rendered = strip_box(text)
        if rendered != text:
            yield "rtstream/p2_clean.py:strip_box", rendered


def raw_audit(storage, decoder, rows, candidates, parent):
    """Match the selected row's episode key and the verbatim sentence in its model output."""
    wanted = defaultdict(list)
    for row, hits in row_matches(rows, "assistant", candidates):
        if not hits:
            continue
        keys = {row.ref}
        if not row.parent:
            keys.add((row.id, 0, 0))
            keys.add((str(row.item).split("#", 1)[0], 0, 0))
        for key in keys:
            wanted[key].append((row, hits))
    found, rewritten, joined, noise_by_parent = defaultdict(set), defaultdict(set), set(), {}
    patterns = {sentence: re.compile((r"(?<!\w)" if sentence[0].isalnum() else "") + re.escape(sentence)
                                     + (r"(?!\w)" if sentence[-1].isalnum() else ""))
                for sentence in candidates}
    parent_refs = {row_reference(row) for row in parent.values()}
    repair = storage / "runs/timing/build3/fix_dev/run3/repair_gold/repaired.jsonl"
    repair_attempts = {record["spec"]["id"]: record["spec"]["repair"]["attempt"]
                       for record in p.read_jsonl(repair)}
    files = raw_files(storage, parent)
    damaged = set()
    for path in files:
        filename = relative(storage, path)
        for record in raw_records(path, damaged):
            if record.get("reason") is not None or record.get("generator") == "stub":
                continue
            raw = record.get("dump", record)
            if raw is None or not any(k in raw for k in ("spec", "completion", "token_ids")):
                continue
            ref = raw_reference(raw)
            if "repair_gold" in path.parts and record.get("attempt") is not None:
                if repair_attempts.get(ref[0]) != record["attempt"]:
                    continue
            choices = wanted.get(ref, ())
            if ref in parent_refs and (noise := asr_surface(raw.get("spec", {}))):
                noise_by_parent[ref] = noise
            raw_model = None
            rendered = None
            for row, hits in choices:
                provenance = parent.get(row.parent, {}).get("provenance", {})
                cell = provenance.get("cell")
                if cell and row.kind not in {"chat", "resume"}:
                    same_cell = any(part == cell or part.startswith(cell + "_") for part in path.parts)
                    repair = "/d2_repair/" in filename and "bt_repair" in row.tags
                    overlay = "/b18/resume_" in filename and "resume_" in provenance.get("clean_dir", "")
                    boundary = (parent[row.parent].get("boundary_open") or {}).get("source")
                    same_boundary = boundary and p.run_path(storage, boundary) == path
                    if not (same_cell or repair or overlay or same_boundary):
                        continue
                key = row.dataset, row.key
                joined.add(key)
                if raw_model is None:
                    raw_model = [(value, p.normalize(value)) for value in raw_text(decoder, raw)]
                for sentence in hits:
                    if any(patterns[sentence].search(span) for _, span in raw_model):
                        found[key, sentence].add(filename)
                    else:
                        if rendered is None:
                            rendered = [(site, p.normalize(value)) for text, _ in raw_model
                                        for site, value in reply_rewrites(text)]
                        for site, value in rendered:
                            if patterns[sentence].search(value):
                                rewritten[key, sentence].add((site, filename))
    print("Raw teacher files searched by source row", flush=True)
    coverage = dict(raw_files_searched=len(files), incomplete_archives=sorted(relative(storage, p) for p in damaged))
    return found, rewritten, joined, noise_by_parent, coverage


def sample_rows(row_hits, sentence):
    selected = sorted(row_hits, key=lambda row: hashlib.sha256(
        f"{sentence}\0{row.dataset}\0{row.key}".encode()).digest())
    return selected[:10]


def verification_for(sentence, hit_rows, raw, joined):
    sampled = sample_rows([row for row in hit_rows if row.dataset != "Guard"], sentence)
    exact = [raw.get(((r.dataset, r.key), sentence), ()) for r in sampled]
    any_row = set().union(*(raw.get(((r.dataset, r.key), sentence), set()) for r in hit_rows))
    return dict(sampled=len(sampled), raw_joined=sum((r.dataset, r.key) in joined for r in sampled),
                verbatim=sum(bool(paths) for paths in exact), raw_dump_paths=sorted(any_row),
                evidence_rows_by_dataset=dict(Counter(r.dataset for r in hit_rows
                                                      if ((r.dataset, r.key), sentence) in raw)))


REQUEST_VERB = re.compile(r"\b(?:end|finish|close|conclude|respond|reply|answer|say|write|print|include|use)\b",
                          re.I)


def requests_phrase(user, phrase):
    quoted = f'"{phrase}"'
    for match in re.finditer(re.escape(quoted), user):
        lead = user[max(0, match.start() - 230):match.start()]
        if REQUEST_VERB.search(lead):
            return True
    pattern = (r"\b(?:say|write|print|respond with|reply with|answer with|end with)\s+"
               r"(?:exactly\s+|only\s+|the (?:words|phrase|sentence)\s+)*" + re.escape(phrase))
    return bool(re.search(pattern, user))


def explicit_requests(entries, fields, track=()):
    """A target phrase must also be quoted inside the active request."""
    user = p.normalize(" ".join(track or fields.get("user", ())))
    assistant = {p.normalize(v) for v in fields.get("assistant", ())}
    thinking = {p.normalize(v) for v in fields.get("thinking", ())}
    hits = set()
    for entry in entries:
        phrase = p.normalize(entry.text)
        if phrase not in user or not requests_phrase(user, phrase):
            continue
        for side, values in (("assistant", assistant), ("thinking", thinking)):
            if any(phrase in value for value in values):
                hits.add((entry.id, side))
    return hits


def best_repo_evidence(hits, *, prompt=False, revision=None):
    rank = {"teacher calibration excerpt": 0, "tracked text": 2, "JSON string": 3,
            "Python string": 4, "teacher source string": 5, "teacher prompt": 6}
    if prompt:
        rank["teacher prompt"] = -1
    return next(p.repo_evidence({min(hits, key=lambda hit: (rank[hit[3]], hit[0], hit[2], hit[1]))}, revision))


def classify_assistant(storage, release, rows, legacy, matcher, entries, decoder, parent, previous, revision):
    selected = cohort(legacy)
    ordered = sorted(selected, key=lambda s: (-max(legacy[d][s] for d in p.DATASETS[:3]), s))
    legacy_pool = p.legacy_generated_wordings(storage, release)
    if previous:
        matches = {r["id"]: r["repo_match"] for r in previous["repeated"]["assistant"]
                   if r["classification"] == p.MISS}
        candidates = {value: dict(id=f"assistant.{i:05d}", repo_match=matches[f"assistant.{i:05d}"])
                      for i, value in enumerate(ordered, 1) if f"assistant.{i:05d}" in matches}
        for record in previous["repeated"]["assistant"]:
            if record["id"] in matches:
                value = ordered[int(record["id"].split(".")[1]) - 1]
                if (record.get("sentence", value) != value
                        or any(record["rows"][d] != legacy[d][value] for d in p.DATASETS)):
                    raise ValueError("Round-two assistant cohort no longer reproduces")
    else:
        checked = {s for s in selected if not matcher.sentence_matches("assistant", s) and s not in legacy_pool}
        excludes = {f"analysis/exp02/{path.name}" for path in p.ROOT.glob("analysis/exp02/release_text_*.py")}
        excludes.update(("tests/test_release_text_provenance.py", "docs/text_provenance.md"))
        overlaps, _ = p.repo_literals(checked, revision, exclude=excludes)
        candidates = {s: dict(id=f"assistant.{i:05d}",
                              repo_match=best_repo_evidence(overlaps[s], prompt=True, revision=revision))
                      for i, s in enumerate(ordered, 1) if s in overlaps}
    if previous and len(candidates) != 249:
        raise ValueError(f"Expected 249 round-two assistant misses, found {len(candidates)}")
    raw, rewrites, joined, noise, raw_coverage = raw_audit(storage, decoder, rows, candidates, parent)
    requests = [e for e in entries if e.kind in {"dolly_requested_ending", "dolly_requested_reply"}]
    hit_rows = defaultdict(list)
    for row, hits in row_matches(rows, "assistant", candidates):
        for sentence in hits:
            hit_rows[sentence].append(row)
    echo_entries = []
    # A hit in an active static cue establishes echo potential; report the
    # actual symbol, rather than inheriting the author of a later quotation.
    prompt_paths = {name for name, _ in (item["repo_match"]["source"].split(":", 1)
                                         for item in candidates.values())
                    if name in {"rtstream/teacher.py", "rtstream/teacher_rules.py"}}
    prompt_parts = []
    for path in sorted(prompt_paths):
        code = p.tree(path)
        symbols = sorted(p.py_symbols(code), key=lambda s: (s[2].count("."), s[0]), reverse=True)
        for value, line in p.rendered_prompt_parts(code):
            symbol = next((name for lo, hi, name in symbols if lo <= line <= hi), f"L{line}")
            prompt_parts.append((p.normalize(value), f"{path}:{symbol}"))
    records = []
    for sentence, detail in candidates.items():
        linked = hit_rows[sentence]
        repo = detail["repo_match"]
        expected = []
        for row in linked:
            if row.ack and p.normalize(row.ack) == sentence:
                expected.append(("a", "analysis/exp02/build3_checkin.py:insert_ack"))
            if row.checkin and p.normalize(row.checkin) == sentence:
                expected.append(("a", "rtstream/teacher.py:Teacher.decide_wait"))
            user = p.normalize(" ".join(row.track or row.fields.get("user", ())))
            if sentence in user and requests_phrase(user, sentence):
                fixed = [entry.source for entry in requests if p.normalize(entry.text) == sentence]
                request = ("rtstream/p3_chat_mix.py:prompts, gen (completions_b3.jsonl:prompt)"
                           if row.kind == "chat" else "selected spec:text or events[].text")
                expected.extend(("b", source) for source in fixed or [request])
        cues = sorted({symbol for text, symbol in prompt_parts if sentence in text and len(sentence.split()) >= 3})
        if cues:
            expected.extend(("c", symbol) for symbol in cues)
        category = min((entry[0] for entry in expected), default="d")
        observed = verification_for(sentence, linked, raw, joined)
        if category == "d" and not observed["raw_dump_paths"]:
            edits = set().union(*(rewrites.get(((r.dataset, r.key), sentence), set()) for r in linked))
            if edits:
                category = "a"
                expected.extend(("a", site) for site, _ in edits)
                detail["rewrite_evidence"] = [{"site": site, "raw_dump_path": filename}
                                              for site, filename in sorted(edits)]
        detail.update(category=category, classification=CATEGORY[category],
                      evidence=sorted({symbol for cls, symbol in expected if cls == category}),
                      rows={d: legacy[d][sentence] for d in p.DATASETS})
        if category == "d":
            detail["verification"] = observed
        elif category in {"b", "c"}:
            for side in ("assistant", "thinking"):
                if category == "c":
                    echo_entries.append(p.Entry(f"{detail['id']}.echo.{side}", "teacher_echo", sentence, None,
                                                cues[0], ECHO, side, repo["commit"], False, True))
                else:
                    echo_entries.append(p.Entry(f"{detail['id']}.request.{side}", "teacher_requested_phrase",
                                                sentence, None, detail["evidence"][0], REQUESTED, side,
                                                repo["commit"], False, True))
        records.append(detail)
    return records, echo_entries, noise, raw_coverage


FRAGMENT_TOKEN = re.compile(rf"\{{[a-zA-Z_]\w*\}}|(?<!\w)(?:{p.NUMBER})(?!\w)|\w+(?:['-]\w+)*")


def fragment_words(text):
    return tuple(word if p.SLOT.fullmatch(word) else word.casefold()
                 for word in FRAGMENT_TOKEN.findall(p.without_fillers(text)))


class UserFragments:
    """Look up contiguous, word-bounded parts of the fixed user wording."""

    def __init__(self, matcher):
        self.whole = defaultdict(set)
        self.literals = defaultdict(set)
        patterns = defaultdict(set)
        endings = [matcher.entries[key].text for key in matcher.ifeval_values
                   if matcher.entries[key].kind == "dolly_constraint_builder_ending"]
        for entry in matcher.entries.values():
            if (entry.side != "user" or entry.exact_substring or entry.id in matcher.ifeval_values
                    or entry.kind.endswith("/ifeval_kwargs")):
                continue
            forms = ([entry.text.replace("{end_phrase}", ending) for ending in endings]
                     if "{end_phrase}" in entry.text else [entry.text])
            for form in forms:
                self.index(fragment_words(form), entry.id, patterns)
        self.patterns = {word: [(re.compile(pattern), key) for pattern, key in values]
                         for word, values in patterns.items()}

    def index(self, words, key, patterns):
        if not any(map(p.SLOT.fullmatch, words)):
            self.whole[words].add(key)
        for start in range(len(words)):
            for end in range(start + 1, len(words) + 1):
                fragment = words[start:end]
                pieces = []
                fixed = []
                for word in fragment:
                    slot = p.SLOT.fullmatch(word)
                    if slot:
                        pieces.append(p.NUMBER if slot[1] in {"old", "new"}
                                      else p.SLOTS.get(slot[1], r".{1,100}"))
                    else:
                        pieces.append(re.escape(word))
                        fixed.append(word)
                if len(fixed) == len(fragment):
                    self.literals[fragment].add(key)
                elif fixed:
                    patterns[fixed[0]].add((" ".join(pieces), key))

    def candidates(self, text):
        words = fragment_words(text)
        if not words or (len(words) < 3 and not text.rstrip("\"')]} ").endswith("?")):
            return set()
        if exact := self.whole.get(words) or self.literals.get(words):
            return set(exact)
        surface = " ".join(words)
        return {
            key for word in set(words) for pattern, key in self.patterns.get(word, ())
            if pattern.fullmatch(surface)
        }


@lru_cache(maxsize=256)
def asr_alignment(noise):
    heard, clean = map(fragment_words, noise)
    return heard, clean, SequenceMatcher(None, heard, clean, autojunk=False).get_opcodes()


def asr_fragment(text, noise):
    """Project a uniquely positioned heard span through complete ASR edits."""
    words = fragment_words(text)
    if not words:
        return ""
    heard, clean, edits = asr_alignment(noise)
    starts = [i for i in range(len(heard) - len(words) + 1) if heard[i:i + len(words)] == words]
    if len(starts) != 1:
        return ""
    start = starts[0]
    end = start + len(words)
    pieces = []
    changed = False
    for tag, a, b, c, d in edits:
        if tag == "insert":
            if start < a < end:
                pieces.extend(clean[c:d])
                changed = True
        elif a < end and b > start:
            if tag == "equal":
                pieces.extend(heard[max(a, start):min(b, end)])
            elif start <= a and b <= end:
                pieces.extend(clean[c:d])
                changed = True
            else:
                return ""
    if changed and pieces:
        return " ".join(pieces) + ("?" if text.rstrip("\"')]} ").endswith("?") else "")
    return ""


def match_user_fragments(rows, matcher, texts):
    fragment_index = UserFragments(matcher)
    candidates = {s: fragment_index.candidates(s) for s in texts}
    fragments = {s: ids for s, ids in candidates.items() if len(ids) == 1}
    # A row's full user track or its aligned clean ASR words can disambiguate a fragment.
    # Require every occurrence of an ambiguous sentence to have a unique assignment.
    contextual = defaultdict(dict)
    for row, values in row_matches(rows, "user", texts - fragments.keys()):
        row_hits = set()
        for value in (*row.fields.get("user", ()), *row.track):
            row_hits.update(matcher.find("user", value, clean_asr=row.noise))
        for sentence in values:
            ids = candidates[sentence]
            if row.noise and (cleaned := asr_fragment(sentence, row.noise)):
                clean_ids = fragment_index.candidates(cleaned)
                clean_ids.update(matcher.sentence_matches("user", cleaned))
                if clean_ids:
                    ids = clean_ids
            if len(ids) != 1:
                ids = ids & row_hits
            contextual[sentence][row.dataset, row.key] = ids
    contextual = {s: hits for s, hits in contextual.items() if all(len(ids) == 1 for ids in hits.values())}
    accepted = {**fragments, **{s: set().union(*hits.values()) for s, hits in contextual.items()}}
    aliases_by_row = {}
    for row, values in row_matches(rows, "user", accepted):
        key = row.dataset, row.key
        aliases_by_row[key] = {s: fragments[s] if s in fragments else contextual[s][key] for s in values}
    return accepted, aliases_by_row


def resolve_user(storage, release, rows, matcher, noise, decoder, previous, gate=None):
    counts, _ = sentence_index(rows, "user")
    selected = cohort(counts)
    previous_public = {r["sentence"]: r for r in (previous or {}).get("repeated", {}).get("user", [])
                       if "sentence" in r and r["classification"] in {p.SOURCE, p.GENERATED}}
    legacy_pool = p.legacy_generated_wordings(storage, release)
    matches = {s: matcher.sentence_matches("user", s) for s in selected}
    asr_matches = defaultdict(set)
    for dataset_rows in rows.values():
        for row in dataset_rows:
            row.noise = row.noise or noise.get(row.ref)
            if row.noise:
                values = {s for value in (*row.fields.get("user", ()), *row.track) for s in p.sentences(value)}
                for sentence in values & selected:
                    hits = matcher.sentence_matches("user", sentence, clean_asr=row.noise)
                    if hits:
                        asr_matches[sentence].update(hits)
    for sentence, hits in asr_matches.items():
        matches[sentence].update(hits)
    if gate:
        candidates = matches
        matches = defaultdict(set)
        for row, values in row_matches(rows, "user", {s for s, hits in candidates.items() if hits}):
            stages, picks = gate.training(row)
            for sentence in values:
                local = matcher.sentence_matches("user", sentence, clean_asr=row.noise)
                hits, _ = gate.choose(local, stages, picks)
                matches[sentence].update(hits)
    remaining = {s for s in selected if not matches[s] and s not in previous_public and s not in legacy_pool}
    aliases = {s: {s, p.without_fillers(s)} for s in remaining}
    aliases = {s: {form for form in forms if len(form.split()) >= 3 or form == s} for s, forms in aliases.items()}
    source, source_coverage = p.source_search(storage, set().union(*aliases.values()))
    print("Remaining user candidates searched against the source datasets", flush=True)
    generated, generation_coverage = p.generation_search(
        storage, set().union(*(forms for forms in aliases.values() if not forms & source.keys())), decoder)
    print("Remaining user candidates searched against generation receipts", flush=True)
    external = source.keys() | generated.keys()
    fragment_inputs = {s for s, forms in aliases.items() if not forms & external}
    accepted, aliases_by_row = match_user_fragments(rows, matcher, fragment_inputs)
    if gate:
        accepted = defaultdict(set)
        for row in (r for group in rows.values() for r in group):
            aliases = aliases_by_row.get((row.dataset, row.key), {})
            if not aliases:
                continue
            stages, picks = gate.training(row)
            for sentence, ids in tuple(aliases.items()):
                eligible, _ = gate.choose(ids, stages, picks)
                if eligible:
                    accepted[sentence].update(eligible)
                    aliases[sentence] = eligible
                else:
                    del aliases[sentence]
    print("Recurring user fragments checked against inventory and row context", flush=True)

    unresolved, records, entries = {}, [], []
    for index, sentence in enumerate(sorted(selected, key=lambda s: (-max(counts[d][s] for d in p.DATASETS[:3]), s)), 1):
        ids = sorted(matches[sentence])
        rid = f"user.{index:05d}"
        by_dataset = {d: counts[d][sentence] for d in p.DATASETS}
        evidence = []
        if ids:
            origin = "inventory wording"
        elif sentence in previous_public:
            evidence = previous_public[sentence].get("evidence", [])
            origin = SOURCE if previous_public[sentence]["classification"] == p.SOURCE else OPEN
            if origin == OPEN:
                evidence = evidence or previous_public[sentence].get("generation", [])
        elif found := set().union(*(source.get(form, ()) for form in aliases.get(sentence, (sentence,)))):
            origin, evidence = SOURCE, sorted(found)
        elif sentence in legacy_pool or (forms := aliases.get(sentence, {sentence}) & generated.keys()):
            origin = OPEN
            evidence = sorted(legacy_pool.get(sentence, ())) or [value for form in sorted(forms)
                                                                   for value in generated[form].values()]
        elif sentence in accepted:
            origin, ids = "inventory wording", sorted(accepted[sentence])
        else:
            origin = p.UNRESOLVED
            unresolved[sentence] = by_dataset
        if origin in {SOURCE, OPEN}:
            key = rid + ".origin"
            entries.append(p.Entry(key, "resolved_user/" + origin, sentence, None, "corpus evidence",
                                   origin, "user", "", False, True))
            ids = [key]
        record = dict(id=rid, classification=origin, rows=by_dataset, inventory_ids=ids)
        if sentence in accepted:
            record["match"] = "word fragment"
        if evidence:
            record["evidence"] = evidence
        records.append(record)
    # Compare expected and enumerated sentence-row pairs before counting kind unions.
    expected = sum(counts[d][s] for s in accepted for d in p.DATASETS)
    if not gate and expected != sum(len(values) for values in aliases_by_row.values()):
        raise ValueError("Fragment coverage differs from the recurring sentence index")
    return records, unresolved, entries, aliases_by_row, dict(
        source_search=source_coverage, generation_search=generation_coverage, recurring_candidates=len(selected),
        asr_candidates=len(asr_matches), fragment_sentences=len(accepted))


def pool_entries(release, storage):
    root = release / "subsets/wordings/pools"
    wordings = p.read_json(root / "wordings_v4.json")
    confirm = p.read_json(root / "confirm_pool.json")
    null = p.read_json(root / "null_remarks_heldout.json")
    unseen = p.read_json(root / "unseen_remarks.json")
    suite_words = storage / lineage.EVAL_WORDINGS
    suite_receipt = p.read_json(storage / lineage.SUITES)
    if p.digest(suite_words) != suite_receipt["wordings_sha256"]:
        raise ValueError("Held-out wording source differs from the frozen suites")
    if p.read_json(suite_words)["heldout_eval"] != wordings["heldout_eval"]:
        raise ValueError("Release changed the frozen suites' held-out wording inventory")
    pools = [(f"wordings_v4/{split}/{group}", texts) for split, groups in wordings.items()
             for group, texts in groups.items()]
    pools.extend((f"confirm_pool/{split}", confirm[split]) for split in ("train", "eval"))
    pools.extend((f"null_remarks_heldout/{group}", texts) for group, texts in null["keep"].items())
    pools.append(("unseen_remarks", [row["text"] for row in unseen["kept"]]))
    wait_eval = p.read_json(root / "wait_cues_eval.json")
    pools.extend((f"wait_cues_eval/{group}", texts) for group, texts in wait_eval.items())
    entries = []
    for kind, texts in pools:
        for index, text in enumerate(dict.fromkeys(texts), 1):
            source = (lineage.EVAL_WORDINGS if kind.startswith("wordings_v4/heldout_eval/") else
                      str(root.relative_to(release) / (kind.split("/")[0] + ".json")))
            entries.append(p.Entry(f"{kind}.{index:03d}", kind, text, p.slot_regex(text) if p.SLOT.search(text) else None,
                                   source, OPEN, "user", "", len(text.split()) <= 2))
    # Keep copies from distinct sources so the row's builder can select the eligible one.
    for run in ("wait_pilot", "wait_pilot2", "wait_pilot3", "wait_scale", "wait_scale2"):
        path = storage / "runs/rt_p3" / run / "train_cues.json"
        for group, texts in p.read_json(path).items():
            kind = f"qwen_wait_cue/{path.parent.name}/{group}"
            for index, text in enumerate(dict.fromkeys(texts), 1):
                entries.append(p.Entry(f"{kind}.{index:03d}", kind, text, None, relative(storage, path),
                                       OPEN, "user", "", len(text.split()) <= 2))
    additions = p.read_json(release / "manifests/eval/heldout_additions.json")["forms"]
    for index, value in enumerate(additions, 1):
        entries.append(p.Entry(f"eval_additions.{index:03d}", "eval_additions", value, None,
                               "manifests/eval/heldout_additions.json", OPEN, "user", "", False))
    for index, value in enumerate(p.AMI_FILLERS, 1):
        entries.append(p.Entry(f"ami.{index:03d}", "ami_fillers", value, None, lineage.AMI,
                               SOURCE, "user", "7422a83", True))
    return entries


def rubric_copies(entries):
    """The collision suite renderers use event wording as the rubric outside correction cells."""
    kinds = {"backchannel", "continue", "stop", "confirm", "new_question", "addition"}
    for entry in entries:
        kind = entry.kind
        if (kind.startswith("collision_heldout_") and kind.removeprefix("collision_heldout_") in kinds
                or kind.startswith("wordings_v4/heldout_eval/") and kind.rsplit("/", 1)[-1] in kinds
                or kind in {"collision_prefix", "confirm_pool/eval", "eval_additions"}):
            yield p.replace(entry, id=entry.id + "/rubric", side="eval_rubric")


def cue_entries():
    """Track distinctive cue wording on both model sides, including rare echoes."""
    path = "rtstream/teacher.py"
    values = {}
    for symbol in ("REVISE", "REVISE3", "CORR_DIRECT_CUE", "CORR_DIRECT_CUE2"):
        for value in re.findall(r'"([^"]+)"', p.literal(path, symbol)):
            if len(value.split()) >= 5 and not p.SLOT.search(value):
                values.setdefault(value, symbol)
    for symbol in ("UPTAKE_CUE", "NULLACK4", "NULLACK5"):
        for cue in p.literal(path, symbol).values():
            first = next(p.sentences(cue), "").lstrip("(")
            if len(first.split()) >= 8 and not p.SLOT.search(first):
                values.setdefault(first, symbol)
    result = []
    for index, (text, symbol) in enumerate(sorted(values.items()), 1):
        for side in ("assistant", "thinking"):
            result.append(p.Entry(f"teacher_cue_echo.{side}.{index:03d}", "teacher_cue_echo", text,
                                  None, f"{path}:{symbol}", ECHO, side, p.origin(path, symbol), False, True))
    return result


def claude_family(kind):
    if kind in {"listen_instruction", p.ACK_INSERTED}:
        return kind
    if kind in {"p2_irrelevant", "p2_detail"}:
        return "p2_remarks"
    if kind in {"p2_filler_event", "p2_backchannel_event"}:
        return "p2_events"
    if kind.startswith(("items_null_", "event_groups_null")):
        return "null_remarks"
    if kind in {"items_corr_train", "p2v2_correction", "timing_corr"}:
        return "corrections"
    if kind.startswith("confirm_") and kind != "confirm_stub":
        return "confirm_templates"
    if kind.startswith(("dolly_constraint/", "dolly_constraint_builder_ending")):
        return "dolly_constraint"
    if kind.startswith("checkin_"):
        return "checkin_cue"
    return "other"


def codex_family(kind):
    if kind.startswith("collision_fixture_"):
        return kind
    for split in ("collision_train_", "collision_heldout_"):
        if kind.startswith(split):
            return "collision/" + kind.removeprefix(split)
    if kind.startswith("collision_"):
        category = {
            "collision_panel_bc": "backchannel", "collision_panel_lexicon": "backchannel",
            "collision_panel_corrections": "correction", "collision_panel_fillers": "correction",
            "collision_gsm_rubric": "correction", "collision_panel_continue": "continue",
            "collision_control_rubric": "continue", "collision_panel_additions": "addition",
            "collision_addition_rubric": "addition", "collision_detail": "detail",
            "collision_dolly_rubric": "dolly_constraint", "collision_prefix": "prefix",
        }[kind]
        return "collision/" + category
    return kind


def family_of(entry):
    if entry.kind in REQUEST_FAMILIES:
        return REQUESTED, entry.side, entry.kind
    if entry.kind == p.ACK_INSERTED:
        return AUTHOR_ORIGIN[entry.author_class], entry.side, entry.kind
    if entry.kind == p.ACK_TEACHER:
        return OPEN, entry.side, entry.kind
    if entry.author_class in {p.CLAUDE, p.CODEX, lineage.UNCLEAR}:
        kind = (codex_family(entry.kind) if entry.kind.startswith(("collision_", "null_v2_probe/", "checkin_recombined"))
                else claude_family(entry.kind) if entry.side not in {"assistant", "thinking"} else entry.kind)
        return AUTHOR_ORIGIN[entry.author_class], entry.side, kind
    if entry.author_class in {OPEN, SOURCE, ECHO, p.IFEVAL} and not entry.kind.startswith("resolved_user/"):
        return entry.author_class, entry.side, entry.kind


def release_families(entries, gate=None):
    families = {}
    for entry in entries.values():
        group = family_of(entry)
        if group is None:
            continue
        _, side, key = group
        if key in CLAUDE_FAMILIES:
            label = CLAUDE_FAMILIES[key][1]
        elif key in REQUEST_FAMILIES:
            label = REQUEST_FAMILIES[key]
        elif key.startswith("collision/"):
            label = "Collision forms / " + key.split("/")[1].replace("_", " ")
        elif key.startswith("null_v2_probe/"):
            label = "Null-v2 probes / " + key.split("/")[1].replace("_", " ")
        elif key == "checkin_recombined_cue":
            label = "Recombined check-in cues"
        else:
            label = key.replace("_", " ")
        item = families.setdefault(group, dict(label=label, source_file=set(), evidence=set()))
        item["source_file"].add(entry.source)
        if gate:
            item["evidence"].add(gate.entry_info[entry.id][1])
    return {group: dict(label=item["label"], source_file=sorted(item["source_file"]),
                        evidence=sorted(item["evidence"])) for group, item in families.items()}


def release_origins(entries, requests, hits, fields, track, ack="", *, model=True, source=True):
    groups = set()
    families = set()
    for key in hits:
        entry = entries[key]
        if entry.author_class in {SOURCE, OPEN, ECHO}:
            groups.add((entry.author_class, entry.side))
        elif entry.author_class == p.IFEVAL and entry.kind != "dolly_requested_reply":
            groups.add((p.IFEVAL, entry.side))
        elif entry.side not in {"assistant", "thinking"} and entry.author_class in AUTHOR_ORIGIN:
            origin = AUTHOR_ORIGIN[entry.author_class]
            groups.add((origin, entry.side))
            families.add(family_of(entry))
        elif entry.kind == p.ACK_INSERTED and ack and p.normalize(entry.text) == p.normalize(ack):
            groups.add((AUTHOR_ORIGIN[entry.author_class], entry.side))
            families.add(family_of(entry))
        if entry.kind not in REQUEST_FAMILIES and entry.author_class in {OPEN, SOURCE, ECHO, p.IFEVAL}:
            if family := family_of(entry):
                families.add(family)
        if entry.kind == p.ACK_TEACHER:
            families.add(family_of(entry))
    for key, side in explicit_requests(requests, fields, track):
        groups.add((REQUESTED, side))
        families.add((REQUESTED, side, entries[key].kind))
        if entries[key].author_class == p.IFEVAL:
            groups.add((p.IFEVAL, side))
    if model:
        for side in ("assistant", "thinking"):
            if fields.get(side) and (side != "assistant" or any(p.normalize(value) != p.normalize(ack)
                                                                for value in fields[side])):
                groups.add((OPEN, side))
    if source and fields.get("user"):
        groups.add((SOURCE, "user"))
    for origin in (INSERTED_CLAUDE, INSERTED_CODEX):
        if any(group == origin for group, _ in groups):
            groups.add(("any " + origin, "all"))
    if any(origin in {INSERTED_CLAUDE, INSERTED_CODEX} for origin, _ in groups):
        groups.add((INSERTED_UNION, "all"))
    return groups, families


def final_tables(rows, matcher, evals, user_fragments=None, gate=None, *, unresolved_rows=None):
    audit = {d: p.Audit(matcher) for d in rows}
    totals = defaultdict(Counter)
    specs = defaultdict(set)
    profiles = defaultdict(Counter)
    ambiguous = defaultdict(set)
    inventory_entries = matcher.entries
    requests = [e for e in inventory_entries.values()
                if e.kind in {"dolly_requested_ending", "dolly_requested_reply", "teacher_requested_phrase"}]
    track_acks = p.ACK_TEACHER in matcher.ack_kinds
    user_fragments = user_fragments or {}
    unresolved_rows = unresolved_rows or {}
    for dataset, items in rows.items():
        for row in items:
            matched = audit[dataset].training_hits(row.fields, row.track, clean_asr=row.noise)
            fragment_ids = set().union(*user_fragments.get((dataset, row.key), {}).values())
            gated_literals = matched
            if gate:
                stages, picks = gate.training(row)
                profiles[dataset, stages].update(distinct_rows=1, mix_rows=row.copies)
                fragment_ids, _ = gate.choose(fragment_ids, stages, picks)
                gated_literals, literal_conflicts = gate.choose(
                    matched, stages, picks, fields={**row.fields, "user": [*row.track, *row.fields.get("user", ())]},
                    matcher=matcher)
                matched, conflicts = gate.choose(gated_literals | fragment_ids, stages, picks)
                fragment_ids &= matched
                conflicts |= literal_conflicts
                if conflicts:
                    totals[dataset, ("ambiguous generic form", "all")].update(distinct_rows=1, mix_rows=row.copies)
                for conflict in conflicts:
                    totals[dataset, conflict].update(distinct_rows=1, mix_rows=row.copies)
                    ambiguous[dataset].add(conflict)
                row_requests = [e for e in requests if e.kind == "teacher_requested_phrase" or gate.allowed(e.id, stages)]
            else:
                row_requests = requests
            required_kinds = {inventory_entries[key].kind for key in fragment_ids}
            if required_kinds:
                counted = {inventory_entries[key].kind for key in gated_literals}
                audit[dataset].stats["fragment_rows_verified"] += 1
                if required_kinds - counted:
                    audit[dataset].stats["fragment_rows_added_to_inventory_kinds"] += 1
            hits = audit[dataset].training_row(row.fields, row.track, row.copies, row.private, collect=False,
                                               matched_hits=matched | fragment_ids,
                                               ack=p.normalize(row.ack) if track_acks and row.ack else None)
            if required_kinds - {inventory_entries[key].kind for key in hits}:
                raise ValueError("A classified user fragment was omitted from its row's inventory kinds")
            origins, families = release_origins(inventory_entries, row_requests, hits, row.fields, row.track, row.ack,
                                                source=bool(row.source or row.parent) and row.kind != "null")
            if row.key in unresolved_rows.get(dataset, ()) and not (hits or families):
                audit[dataset].stats["unresolved_rows_without_family"] += 1
            for group in origins | families:
                totals[dataset, group].update(distinct_rows=1, mix_rows=row.copies)
    for key, category, values, *metadata in evals:
        if category == "sheet" and gate:
            audit["B3"].eval_record(key, category, values, matched_hits=set())
            continue
        fields = defaultdict(list)
        for side, value in values:
            fields[side].append(value)
        hits = {entry_id for side, value in values for entry_id in matcher.find(side, value)}
        if gate:
            stages, picks = gate.evaluation(key, category, metadata[0])
            specs["B3", ("lineage", stages)].add(key)
            hits, conflicts = gate.choose(hits, stages, picks, fields=fields, matcher=matcher)
            if conflicts:
                specs["B3", ("ambiguous generic form", "all")].add(key)
            for conflict in conflicts:
                specs["B3", conflict].add(key)
                ambiguous["B3"].add(conflict)
            eval_requests = [e for e in requests if e.kind == "teacher_requested_phrase" or gate.allowed(e.id, stages)]
        else:
            eval_requests = requests
        audit["B3"].eval_record(key, category, values, matched_hits=hits)
        if category == "sheet":
            continue
        source = key[0] in {"gsm8k", "dolly", "aqua_rat", "math", "numina", "oasst2", "wildchat"}
        origins, families = release_origins(inventory_entries, eval_requests, hits, fields, (),
                                            model=category != "spec", source=source)
        for group in origins | families:
            specs["B3", group].add(key)
    combinations = {(o, s) for o in ORIGINS for s in p.SIDES}
    combinations.update(("any " + origin, "all") for origin in (INSERTED_CLAUDE, INSERTED_CODEX))
    combinations.add((INSERTED_UNION, "all"))
    family_labels = release_families(inventory_entries, gate)
    datasets = {}
    for d, a in audit.items():
        def counts_for(group):
            counts = totals[d, group]
            return dict(distinct_rows=counts["distinct_rows"], mix_rows=counts["mix_rows"],
                        eval_specs=len(specs[d, group]))

        table = [dict(origin=o, side=s, **counts_for((o, s))) for o, s in sorted(combinations)]
        family_table = [dict(origin=o, side=s, family=k, **metadata, **counts_for((o, s, k)))
                        for (o, s, k), metadata in family_labels.items()]
        datasets[d] = dict(counts=dict(a.stats), final=table, release_families=family_table,
                           inventory_kinds=a.totals(), entries=a.entry_totals())
        if gate:
            datasets[d]["ambiguous_generic_forms"] = [
                dict(side=side, candidate_sources=list(sources), credited_source=winner,
                     **counts_for((side, sources, winner))) for side, sources, winner in sorted(ambiguous[d])]
            datasets[d]["ambiguous_generic_form_union"] = counts_for(("ambiguous generic form", "all"))
            datasets[d]["lineage"] = [
                dict(stages=list(stages), distinct_rows=profiles[d, stages]["distinct_rows"],
                     mix_rows=profiles[d, stages]["mix_rows"], eval_specs=len(specs[d, ("lineage", stages)]))
                for stages in sorted({s for dataset, s in profiles if dataset == d} |
                                     {g[1] for dataset, g in specs if dataset == d and g[0] == "lineage"})]
    return datasets


def compare_codex(before, after):
    """Compare every former or current Codex family, with counts in the original units."""
    fields = ("distinct_rows", "mix_rows", "eval_specs")
    result = {}
    for dataset in p.DATASETS:
        def index(report):
            return {(r["side"], r["family"]): r for r in report["datasets"][dataset]["release_families"]
                    if r["origin"] == INSERTED_CODEX}

        previous, current = index(before), index(after)
        result[dataset] = [
            dict(side=side, family=family,
                 before={count: previous.get((side, family), {}).get(count, 0) for count in fields},
                 after={count: current.get((side, family), {}).get(count, 0) for count in fields},
                 source_file=sorted({source for item in after["datasets"][dataset]["release_families"]
                                     if (item["side"], item["family"]) == (side, family)
                                     for source in item["source_file"]}),
                 evidence=sorted({evidence for item in after["datasets"][dataset]["release_families"]
                                  if (item["side"], item["family"]) == (side, family)
                                  for evidence in item["evidence"]}))
            for side, family in sorted(previous.keys() | current.keys())]
    return result


def run(storage, output, previous_path=None, previous_private_path=None, baseline_path=None):
    release = storage / p.B3_PATH
    timing = storage / "runs/timing"
    for path, digest in ((timing / p.N1_PATH, p.N1_SHA), (timing / p.BT_PATH, p.BT_SHA),
                         (storage / p.GUARD_PATH, p.GUARD_SHA)):
        if p.digest(path) != digest:
            raise ValueError(f"Frozen input hash mismatch at {path}")
    n1_receipt = p.read_json(timing / "b38/N1d160/run_info.json")
    if n1_receipt["data_sha256"] != p.N1_SHA:
        raise ValueError("N1d160 run receipt no longer points at the audited mix")
    round2 = storage / "runs/release/reltextprov/tmp/round2_provenance.json"
    if previous_path is None and round2.is_file():
        previous_path = round2
    previous = p.read_json(previous_path) if previous_path else None
    checkout_revision = p.git("rev-parse", "HEAD").strip()
    lineage_revision = previous["commit"] if previous else checkout_revision
    entries, acks = p.inventory(storage, release)
    decoder = p.RowDecoder(p.Tokenizer.from_file(str(storage / "runs/rt_base_markers_4b/tokenizer.json")))
    rows, legacy, n1, bt, rollout_receipts = collect_rows(storage, release, decoder, acks)
    if sum(bool(row.ack) for row in rows["B3"]) != 47 or sum(row.copies for row in rows["B3"] if row.ack) != 94:
        raise ValueError("B3 acknowledgement assignments differ from the frozen build")
    legacy_entries = [e for e in entries if not e.kind.endswith("/ifeval_kwargs")
                      and e.kind not in {"dolly_constraint_ifeval_options", "dolly_constraint_builder_ending"}]
    assistant, echoes, noise, raw_coverage = classify_assistant(storage, release, rows, legacy,
                                                               p.Matcher(legacy_entries), entries, decoder, bt, previous,
                                                               lineage_revision)
    clean, clean_covered, clean_noise, bt_receipts = clean_receipts(storage, bt)
    noise.update(clean_noise)
    print("Selected cleaner receipts checked", flush=True)
    # The receipt-backed acknowledgement is the only assistant pool entry
    # whose literal can be attributed exclusively to an insertion.
    entries = [e for e in entries if e.kind != "ack_pool"] + [
        p.replace(e, id=e.id.replace("ack_pool", kind, 1), kind=kind, author_class=author, source=lineage.ACK_FILE)
        for e in entries if e.kind == "ack_pool" for kind, author in ((p.ACK_INSERTED, p.CLAUDE),
                                                                     (p.ACK_TEACHER, p.TEACHER))]
    entries += pool_entries(release, storage)
    entries += list(rubric_copies(entries))
    user_gate = lineage.Gate(storage, entries, bt_receipts, rollout_receipts)
    user_matcher = p.Matcher(user_gate.entries.values(), filler_robust=True)
    user, unresolved, resolved, fragments, coverage = resolve_user(
        storage, release, rows, user_matcher, noise, decoder, previous, user_gate)
    unresolved_rows = {d: set() for d in p.DATASETS}
    for row, _ in row_matches(rows, "user", unresolved):
        unresolved_rows[row.dataset].add(row.key)
    coverage["unresolved_rows_by_dataset"] = {d: len(keys) for d, keys in unresolved_rows.items()}
    coverage["unresolved_distinct_rows"] = sum(coverage["unresolved_rows_by_dataset"].values())
    if previous_private_path:
        with previous_private_path.open(encoding="utf-8", newline="") as stream:
            prior = list(csv.DictReader(stream, delimiter="\t"))
        coverage["previous_unresolved"] = len(prior)
        coverage["previous_unresolved_still_unresolved"] = sum(r["sentence"] in unresolved for r in prior)
        coverage["previous_pattern_counts"] = {
            dataset: sum(int(r[dataset]) for r in prior if THINK_LEAK.search(r["sentence"]))
            for dataset in p.DATASETS
        }
    evals = p.eval_records(release, decoder, include_specs=True)
    gate = lineage.Gate(storage, entries + echoes + cue_entries() + resolved, bt_receipts, rollout_receipts)
    all_entries = gate.entries.values()
    tally = final_tables(rows, p.Matcher(all_entries, filler_robust=True), evals, fragments, gate,
                         unresolved_rows=unresolved_rows)
    coverage["unresolved_rows_without_family_by_dataset"] = {
        d: tally[d]["counts"].get("unresolved_rows_without_family", 0) for d in p.DATASETS}
    print("Lineage-gated inventory and release families recounted", flush=True)
    if (tally["N1d160"]["counts"]["mix_rows"] != sum(n1_receipt["rows"].values())
            or tally["B3"]["counts"]["mix_rows"] != p.read_json(release / "manifests/export_meta.json")["mix_rows"]):
        raise ValueError("Recounted mix multiplicities differ from the build receipts")
    output.mkdir(parents=True, exist_ok=True)
    p.write_private(output, unresolved)
    verification = [r["verification"] for r in assistant if r["category"] == "d"]
    builders = set(lineage.READERS)
    builders.update(reader for stage in gate.stages.values() for reader in stage.readers)
    builders.update(builder for assemblers in lineage.ASSEMBLERS.values() for builder in assemblers)
    result = dict(audit_commit=checkout_revision, lineage_revision=lineage_revision, datasets=tally,
                  pins=dict(B3=p.read_json(release / "manifests/export_meta.json")["mix_sha256"], BT=p.BT_SHA,
                            N1d160=p.N1_SHA, Guard=p.GUARD_SHA),
                  lineage=dict(
                      B3=["runs/timing/build3/train/B3/candidate/run_info.json",
                          "runs/timing/build3/fix_dev/run3/build_cf/report.json",
                          p.B3_PATH + "/manifests/b3_final.report.json"],
                      BT=["runs/timing/b30/sft_bt_s0/run_info.json",
                          "runs/timing/b30/export_bt4/arm_S/manifest.json"],
                      N1d160=["runs/timing/b38/N1d160/run_info.json",
                              "runs/timing/b38/N1d/labels_report.json",
                              "runs/timing/b35/A_mixu/run_info.json",
                              "runs/timing/b34/collect.json", "runs/timing/b35/roll/collect.json"]),
                  lineage_imports=gate.imports.graph(builders),
                  lineage_builders_outside_checkout=sorted(gate.imports.missing_builders(builders)),
                  lineage_stages={name: dict(
                                      build_time=lineage.stamp(stage.time), precision=stage.precision,
                                      receipt=stage.receipt, builder_reads={reader: lineage.READERS.get(reader, ())
                                                                          for reader in stage.readers},
                                      import_reads={reader: sources for reader in stage.readers
                                                    if (sources := gate.imported_reads(reader))})
                                  for name, stage in sorted(gate.stages.items())},
                  authorship_changes=gate.changes,
                  inventory={e.id: dict(kind=e.kind, side=e.side, source=e.source,
                                        author_class=e.author_class, commit=e.commit,
                                        available_at=lineage.stamp(gate.entry_info[e.id][0])
                                        if gate.entry_info[e.id][0] is not None else None,
                                        wording_author_class=gate.wording_author[e.id],
                                        evidence=gate.entry_info[e.id][1]) for e in all_entries},
                  insertion_sites=insertion_sites(storage, rows, clean, clean_covered), assistant_overlap=assistant,
                  assistant_summary=dict(counts=dict(Counter(r["category"] for r in assistant)),
                                         sampled=sum(r["sampled"] for r in verification),
                                         raw_joined=sum(r["raw_joined"] for r in verification),
                                         verbatim=sum(r["verbatim"] for r in verification),
                                         sentences_with_raw_evidence=sum(bool(r["raw_dump_paths"]) for r in verification),
                                         **raw_coverage),
                  user_recurring=user, user_summary=dict(coverage, unresolved=len(unresolved),
                                                         fillers=list(p.AMI_FILLERS)), n1d160=n1)
    if baseline_path:
        result["codex_family_comparison"] = compare_codex(p.read_json(baseline_path), result)
    write_reports(result, output)
    return result


def write_reports(result, output):
    for name, stage in result["lineage_stages"].items():
        for prefix, assemblers in lineage.ASSEMBLERS.items():
            if name.startswith(prefix):
                stage["builders"] = list(assemblers)
    kinds = defaultdict(lambda: (set(), set()))
    for entry in result["inventory"].values():
        sources, evidence = kinds[entry["kind"], entry["side"], entry["author_class"]]
        sources.add(entry["source"])
        evidence.add(entry["evidence"])
    for dataset in result["datasets"].values():
        for item in dataset["inventory_kinds"]:
            sources, evidence = kinds[item["kind"], item["side"], item["author_class"]]
            item.update(source_file=sorted(sources), evidence=sorted(evidence))
    (output / "provenance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    (output / "provenance.md").write_text(markdown(result), encoding="utf-8")
    write_release_tables(output / "provenance.json", output / "release_tables.md")


def clean_receipts(storage, parent):
    """Use per-episode cleaner counters and the pinned thought-box input/output pair."""
    timing = storage / "runs/timing"
    by_path = defaultdict(dict)
    for sid, row in parent.items():
        prov = row["provenance"]
        path = p.run_path(storage, prov["clean_dir"]) / "episodes.jsonl"
        if path.is_file():
            by_path[path][row_reference(row)] = sid if sid == prov["spec_id"] else prov["spec_id"]
        elif "d2_repair" in path.parts:
            for name in ("full5_old_clean.jsonl", "full5_new_clean.jsonl"):
                by_path[path.with_name(name)][row_reference(row)] = prov["spec_id"]
    flags = defaultdict(set)
    specs = {}
    noise = {}
    covered = set()
    for path, refs in sorted(by_path.items()):
        for record in p.read_jsonl(path):
            if (ref := raw_reference(record)) not in refs or record.get("accepted_clean") is False:
                continue
            sid = refs[ref]
            spec = record.get('spec', {})
            specs[ref] = {k: spec[k] for k in ('events', 'event_text', 'kind', 'detail_text') if k in spec}
            covered.add(sid)
            pruned = record.get("pruned") or {}
            if pruned.get("md_segments"):
                flags[sid].add("clean_reply_rewrite")
            if record.get("box_answer") is not None:
                flags[sid].add("clean_reply_box")
            if record.get("box_insert"):
                flags[sid].add("clean_reply_box_value")
            if pruned.get("tokens"):
                flags[sid].add("clean_content_cut")
            if record.get("synthetic_sleep"):
                flags[sid].add("teacher_empty_bridge_sleep")
            if (surface := asr_surface(record.get("spec", {}))):
                noise[ref] = surface

    box = storage / "runs/p3v3/regen/think_strip/final"
    box_report = p.read_json(box / "summary.json")
    original = p.run_path(storage, box_report["source"])
    for filename in ("streaming.jsonl", "branches.jsonl"):
        for before, after in zip(p.read_jsonl(original / filename), p.read_jsonl(box / filename), strict=True):
            if before["id"] != after["id"]:
                raise ValueError("Thought-box edit output reordered source rows")
            if before["input_ids"] != after["input_ids"]:
                flags[after["id"]].add("think_box_edit")
    if sum("think_box_edit" in keys for sid, keys in flags.items() if not sid.endswith("#branch")) != (
            box_report["streaming"]["affected_before"] - box_report["streaming"]["affected_after"]):
        raise ValueError("Thought-box comparison differs from its verified totals")
    return flags, covered, noise, specs


def b3_bank_sites(storage):
    """Split the released bank by the provenance preserved in the packed rows."""
    release = storage / p.B3_PATH
    counts = defaultdict(Counter)
    for _, _, body, copies in p.load_training_rows(release).values():
        row = json.loads(body)
        if row.get("part") == "bank":
            counts[row["source"]].update(distinct_rows=1, mix_rows=copies)
    annotations = {
        "teacher": ("analysis/exp02/collision_rows.py:direct", "Direct CE targets use the teacher dump."),
        "synthetic": ("analysis/exp02/collision_rows.py:synthetic, recover",
                      "The synthetic branch cuts a teacher reply and supervises its retained suffix. "
                      "The builder supplies replay, close and sleep markers."),
        "on_policy": ("analysis/exp02/collision_rows.py:recover",
                      "The on-policy recovery uses the teacher's observed continuation with a masked prefix "
                      "and builder control markers."),
    }
    if counts.keys() - annotations.keys():
        raise ValueError("An unclassified collision bank source entered the release")
    return [
        dict(site=symbol, side="assistant, thinking", token_source="Teacher generation output",
             counts={d: {k: counts[source][k] if d == "B3" else 0 for k in ("distinct_rows", "mix_rows")}
                     for d in p.DATASETS},
             evidence=evidence + " Counted from the released bank's packed source field.")
        for source, (symbol, evidence) in annotations.items()
    ]


def insertion_sites(storage, rows, cleanup, clean_covered):
    timing = storage / "runs/timing"
    build = timing / "build3/fix_dev/run3"
    b3_report = p.read_json(build / "build_cf/report.json")
    resume = build / "resume_cf/gen"
    repair = build / "repair_gold/gen"
    resume_receipt = p.read_json(resume / "generation.json")
    if (p.digest(resume / "generation.json") != b3_report["inputs"]["resume/gen/generation.json"]
            or p.digest(resume / "generations.jsonl") != resume_receipt["generations_sha256"]
            or resume_receipt["stub"] or any(r["generator"] == "stub" for r in p.read_jsonl(resume / "generations.jsonl"))):
        raise ValueError("Released B3 resume generation does not pass the stub gate")
    repair_receipt = p.read_json(repair / "generation.json")
    if repair_receipt["stub"] or p.read_json(repair.parent / "repair.json")["stub"]:
        raise ValueError("Released B3 repair is marked as a stub")
    for path in sorted(repair.glob("attempt_*.jsonl")):
        if p.digest(path) != repair_receipt["files"][path.name] or any(
                r["generator"] == "stub" for r in p.read_jsonl(path)):
            raise ValueError("Released B3 repair generation does not pass the stub gate")
    fixes = {}
    repair_ids = set()
    for entry in b3_report["fix"]["files"]:
        path = p.run_path(storage, entry["path"])
        if p.digest(path) != entry["sha256"]:
            raise ValueError("Released B3 fix file changed")
        for record in p.read_jsonl(path):
            spec = record["spec"]
            fixes[spec["id"]] = path
            if spec.get("repair") and path.name == "repaired.jsonl":
                repair_ids.add(spec["id"])
    actions = defaultdict(set)
    for record in p.read_jsonl(build / "build_cf/repairs.jsonl.gz"):
        for action in record.get("actions", ()):
            key = action["action"] if isinstance(action, dict) else action
            actions[key].add(record["id"])

    sites = []

    def site(symbol, side, source, selector, evidence, *, unknown=(), release_cleanup=None):
        count = {}
        for dataset, items in rows.items():
            selected = [r for r in items if selector(r)]
            count[dataset] = None if dataset in unknown else dict(
                distinct_rows=len(selected), mix_rows=sum(r.copies for r in selected))
        sites.append(dict(site=symbol, side=side, token_source=source, counts=count, evidence=evidence))
        if release_cleanup:
            cleanup_id, label = release_cleanup
            sites[-1]["release_cleanup"] = dict(id=cleanup_id, label=label)

    teacher = "Teacher generation output"
    protocol = "Builder control markers and timers"
    kinds = lambda *values: lambda row: row.kind in values
    tags = lambda value: lambda row: value in row.tags
    clean = lambda mark: lambda row: mark in cleanup.get(row.ref[0], ())
    site("rtstream/teacher.py:Teacher.absorb, absorb_b, absorb_f; rtstream/resume.py:ResumeTeacher.run_resume",
         "assistant, thinking", teacher, kinds("streaming", "branch"),
         "BT teacher and recovery streams and inherited rows. Branch prefixes can be masked.")
    site("rtstream/p3_chat_mix.py:build", "assistant, thinking", teacher, kinds("chat"),
         "Raw Qwen completion in runs/rt_p3/chat_mix/completions_b3.jsonl. Appends im_end.")
    site("smodel/joint_head_data.py:source_traces", "assistant, thinking", teacher, kinds("rollout"),
         "B31 and B35 BT rollouts. Token targets are masked. The rollouts train timing decisions.")
    site("analysis/exp02/build3_collision.py:substitute_bank, partner_examples, render_fix; "
         "analysis/exp02/collision_rows.py:direct", "assistant, thinking",
         teacher, kinds("partner"),
         "Partner block. Replay preserves generated words and creates recovery markers.")
    sites.extend(b3_bank_sites(storage))
    site("analysis/exp02/build3_regen.py:run_shard; analysis/exp02/build3_collision.py:render_fix",
         "assistant, thinking", teacher,
         lambda r: r.dataset == "B3" and r.kind in {"bank", "partner"} and r.id in fixes and r.id not in repair_ids,
         "Whole regenerated episodes from the build's selected fix files, intersected with released rows.")
    site("analysis/exp02/build3_repair.py:splice, repair_rows", "assistant", teacher,
         lambda r: r.dataset == "B3" and r.kind in {"bank", "partner"} and r.id in repair_ids,
         "Accepted repair_gold/repaired.jsonl IDs intersect released rows. Prefix is prior teacher output. "
         "Only the new continuation comes from gen/attempt_*.jsonl. The splice appends end and sleep.")
    site("analysis/exp02/build3_collision.py:resume_history, resume_rows", "assistant", teacher,
         kinds("resume"), "B3 resume block. Preserves prior teacher prefix as masked history and trains the new "
         "generation from resume_cf/gen/generations.jsonl bracketed with reply and end markers.")
    site("rtstream/teacher.py:Teacher.decide_wait; analysis/exp02/checkin_p2_build.py:build_waits; "
         "analysis/exp02/build3_checkin.py:wait_checkin_row, twin_row", "assistant",
         "Builder-inserted Qwen-written check-in pool", lambda r: bool(r.checkin),
         "B3 check-in, twin, wait_checkin, twin_wc and B2 blocks reuse the Rule B check-in. "
         "Cue changes write to the user track. Twin and B2 masks may remove check-in CE.")
    site("analysis/exp02/build3_checkin.py:insert_ack, ack_phrases", "assistant",
         "Builder literal pool (Claude)", lambda r: bool(r.ack),
         "Approved assignment receipt and frozen CE span. The splice also replaces trailing sleeps.")
    site("analysis/exp02/build3_checkin.py:build; analysis/exp02/checkin_p2_build.py:build_waits", "assistant, thinking",
         "Teacher generation output with builder masks and timers", kinds("rule_A"),
         "Rule A keeps the generated answer after waiting and uses no in-window check-in.")
    site("analysis/exp02/checkin_p2_build.py:null_trace, build_replay; "
         "smodel/joint_head_checkin_p2.py:silence_tail", "assistant, thinking", protocol,
         kinds("after", "null"), "Standalone null uses a user remark plus timers. After-answer reuses the teacher "
         "answer as context and adds a silence tail.")
    site("analysis/exp02/build3_collision.py:stop_continuation", "assistant, thinking", protocol,
         kinds("stop_cont"), "B3 stop_cont block replaces terminal sleep with a timed silence. All CE is masked.")
    site("analysis/exp02/build3_repairs.py:splice; analysis/exp02/checkin_p2_splice.py:render, still_due", "assistant",
         "Teacher continuation where due, builder timers (Codex/Claude)",
         lambda r: r.dataset == "B3" and r.id in actions["null_v2_splice"],
         "Original B3 report counts null-v2 splices. The packed repair receipt is intersected with B3.")
    site("analysis/exp02/build3_repairs.py:clamp_trace", "assistant, thinking", protocol,
         lambda r: r.dataset == "B3" and r.id in actions["clamp"],
         "Original B3 report and packed repair receipt. Shifts original model tokens by inserted sleeps.")
    site("analysis/exp02/timing_export.py:sl_branch_splice; analysis/exp02/timing_null.py:sleep_suffix",
         "assistant, thinking", protocol, tags("bt_branch"),
         "BT branch metadata marks timed-recovery branches. The spoken suffix is teacher output.")
    for suffix in ("retime_later", "retime_earlier", "absorb"):
        site("analysis/exp02/timing_export.py:retime_pair, resume_pair (" + suffix + ")", "assistant, thinking",
             "Teacher generation or replay with builder controls", tags("bt_" + suffix),
             "BT timing_policy receipt. Later uses timers and replay; earlier can regenerate from a prefix; "
             "absorb keeps the original response.")
    site("analysis/exp02/timing_boundary.py:trim_opening", "thinking", "Teacher output with builder cuts",
         tags("bt_boundary"), "BT boundary_open row metadata. These rows carry the overlay; a row can retain its opening.")
    site("rtstream/resume.py:build; rtstream/p2_clean.py:clean_one", "assistant, thinking",
         "Teacher output with copied teacher prefix", tags("bt_repair"),
         "BT repaired-row metadata; full5 teacher resume and approved clean path.")
    site("rtstream/p2_clean.py:clean_one, md_rewrite; rtstream/spoken_math.py:plain_value",
         "assistant", "Teacher reply rewritten with builder words and punctuation (Claude)",
         clean("clean_reply_rewrite"), "Lower bound from selected parent pruned.md_segments. This counts "
         "Markdown, LaTeX and boxed-value replacements together.",
         release_cleanup=("clean_reply_rewrite", "Markdown and LaTeX rewrites"))
    site("rtstream/p2_clean.py:strip_box, box_fragments; analysis/exp02/timing_export.py:wait_reply_edits",
         "assistant", "Teacher boxed value rendered or deleted by builder (Claude/Codex)",
         clean("clean_reply_box"), "Lower bound from selected parent box_answer receipts. Plain rendered values "
         "come from the teacher box. Standalone boxes and broken fragments can be deleted.",
         release_cleanup=("clean_reply_box", "Boxed-value rendering and deletion"))
    site("rtstream/p2_clean.py:strip_box; rtstream/spoken_math.py:plain_value", "assistant",
         "Builder rendering of a teacher answer value (Claude)", clean("clean_reply_box_value"),
         "Lower bound from selected parent box_insert receipts for an inline plain value.",
         release_cleanup=("clean_reply_box_value", "Inline rendered boxed values"))
    site("rtstream/p2_clean.py:clean_one", "thinking, assistant", "Teacher tokens cut by builder (Claude/Codex)",
         clean("clean_content_cut"), "Lower bound from selected parent pruned.tokens receipts for content deletions.",
         release_cleanup=("clean_content_cut", "Token cuts"))
    site("analysis/exp02/strip_think_box.py:apply_stream_edits, apply_branch_edits", "thinking",
         "Teacher math surface rewritten (Codex)", lambda r: "think_box_edit" in cleanup.get(r.parent, ()),
         "Byte comparison of parent and box-stripped input token arrays. The pinned pre-overlay source had "
         "264 affected streams and 15 affected branches.",
         release_cleanup=("think_box_edit", "Thought-box rewrites"))
    site("rtstream/p2_clean.py:think_box_rewrites", "thinking", "Teacher math surface rewritten (Claude)",
         lambda _: False, "The cleaner did not retain a separate per-row think-box counter. The later BT thought-box "
         "pass has a separate byte comparison.", unknown=("B3", "BT", "N1d160", "Guard"))
    site("rtstream/teacher.py:Teacher.run", "thinking, assistant", protocol, clean("teacher_empty_bridge_sleep"),
         "Lower bound from selected synthetic_sleep receipts for generated empty bridge waits.")
    site("rtstream/teacher.py:Teacher.decide, decide_wait, _write; rtstream/machine.py:EpisodeMachine",
         "assistant, thinking", protocol, lambda r: r.kind != "chat",
         "Streaming protocol path exposure. Reply, think, end and sleep decisions can be builder-forced; "
         "input, now and wake are environment tokens. Counts reflect rows on this path.")
    site("analysis/exp02/build3_repair.py:STUB_TEXT, repair_generate.stub_ids; "
         "analysis/exp02/build3_build.py:resume_generate", "assistant", "Test fixture literals (Claude)",
         lambda _: False, "B3 repair_rows rejects stub row receipts unless explicitly test-enabled. B3 build rejects "
         "a stub resume receipt or any stub generator; the pinned real repair and resume receipts and outputs were "
         "checked. BT and N1d160 precede these paths. The optional gold answer sentence occurs only in the repair stub.")
    site("Direct source-dataset copy into a target", "assistant, thinking", "Source dataset",
         lambda _: False, "The traced source-document reads feed user input and reference checks. The teacher and "
         "chat paths take prose targets from generated tokens. The gold-answer fixture route has zero real rows.")
    site("Selected cleaner receipt coverage", "assistant, thinking", "Coverage",
         lambda row: row.ref[0] in clean_covered,
         "Rows linked to a selected clean parent record. Cleanup counts with incomplete coverage are lower bounds.")
    return sites


def markdown(result):
    assistant = result["assistant_summary"]
    lines = ["# Experiment 02 text provenance", "",
             "Training counts use distinct frozen rows and their mix multiplicities. Evaluation counts deduplicate "
             "the released B3 specs, contexts and windows by their record key. BT, N1d160 and Guard counts "
             "cover their frozen input rows. The same row can contain text from several origins. "
             "Assistant counts use spoken CE spans, and thinking counts include retained model context. "
             "Entries and recurring sentences use opaque audit IDs.", ""]
    if "audit_commit" in result:
        lines.extend([f"Audit code commit `{result['audit_commit']}`.", ""])
    if "lineage" in result:
        lines.extend(["## Build lineage", ""])
        for dataset, paths in result["lineage"].items():
            lines.append(f"- **{dataset}** " + ", ".join(f"`{path}`" for path in paths))
        lines.append("")
    if "lineage_stages" in result:
        lines.extend(["Each frozen row is assigned the lineage of its content builder and any downstream assembly.",
                      "Times marked as upper bounds come from a build-day receipt or the first receipt using the "
                      "artifact. Later packaging and training dates do not extend a content builder's cutoff.", "",
                      "| Stage | Build time upper bound (UTC) | Receipt | Builders and inventory sources read |",
                      "|---|---|---|---|"])
        for name, stage in result["lineage_stages"].items():
            reads = [f"`{builder}` assembles upstream rows" for builder in stage.get("builders", ())]
            reads.extend(f"`{reader}` reads " + ", ".join(f"`{s}`" for s in sources)
                         for reader, sources in stage["builder_reads"].items() if sources)
            reads.extend(f"`{reader}` reaches via imports " + ", ".join(f"`{s}`" for s in sources)
                         for reader, sources in stage.get("import_reads", {}).items())
            lines.append(f"| {name} | {stage['build_time']} | {stage['receipt']} | "
                         f"{'<br>'.join(reads) or 'Inherited tokens'} |")
        lines.append("")
    if "lineage_imports" in result:
        graph = result["lineage_imports"]
        lines.extend([f"The JSON import graph records {sum(map(len, graph.values())):,} repository-local import "
                      f"edges across {len(graph):,} Python files, including imports inside routines. "
                      "A content routine can use inventory sources reached by static references through those imports.", ""])
    lines.extend([
             "## Assistant copy direction", "",
             "| Category | Sentences |", "|---|---:|"])
    lines.extend(f"| ({key}) {value} | {assistant['counts'].get(key, 0):,} |" for key, value in CATEGORY.items())
    fraction = assistant["verbatim"] / assistant["sampled"] if assistant["sampled"] else 0
    lines.extend(["", "Category (a) includes deterministic cleanup when the cleaner can reproduce the released "
                  "sentence from the linked teacher output. Teacher words and numeric payloads retain their "
                  "open-model origin in the final row table.", "",
                  f"Category (d) had {assistant['verbatim']:,} verbatim hits among {assistant['sampled']:,} sampled "
                  f"rows ({fraction:.1%}). The raw join covered {assistant['raw_joined']:,} sampled rows. "
                  f"{assistant['sentences_with_raw_evidence']:,} sentences have at least one same-row raw hit. "
                  "Sampling uses a fixed hash ordering of main-mix rows and takes ten rows per sentence, or all "
                  "available rows when fewer than ten qualify.", "",
                  "The JSON records repo citations and raw dump paths per sentence. Category (d) assignments "
                  "without a same-row raw hit are provisional. Raw dumps come from "
                  "`runs/rt_p2/full/**/episodes.jsonl`, `runs/p2v2_pilot/*/episodes.jsonl`, "
                  "`runs/p2v2_rm/d2_repair/full5_*/episodes.jsonl`, "
                  "`runs/timing/build3/**/raw.jsonl.gz`, the pinned resume and repair generations and "
                  "`runs/rt_p3/chat_mix/completions_b3.jsonl`.", "",
                  "## Insertion sites", "",
                  "Counts show distinct rows / mix rows. A dash indicates missing per-row evidence.", "",
                  "| Source file and site | Side | Token origin | B3 distinct / mix rows | BT distinct / mix rows | "
                  "N1d160 distinct / mix rows | Guard distinct / mix rows | Evidence |",
                  "|---|---|---|---:|---:|---:|---:|---|"])
    if assistant.get("incomplete_archives"):
        first_site = lines.index("## Insertion sites")
        lines[first_site:first_site] = [
            "The raw search retained the complete records it could read from these incomplete archives.",
            "",
            *(f"- `{path}`" for path in assistant["incomplete_archives"]), "",
        ]
    for site in result["insertion_sites"]:
        counts = " | ".join("—" if count is None else f"{count['distinct_rows']:,} / {count['mix_rows']:,}"
                            for count in (site["counts"][d] for d in p.DATASETS))
        lines.append(f"| `{site['site']}` | {site['side']} | {site['token_source']} | {counts} | {site['evidence']} |")
    user = result["user_summary"]
    unresolved = f"{user['unresolved']:,} recurrent user sentences remain unresolved"
    if "unresolved_distinct_rows" in user:
        unresolved += f" across {user['unresolved_distinct_rows']:,} distinct rows"
    lines.extend(["", "## User wording", "",
                  unresolved + ". "
                  "Matching removes the AMI fillers for the template comparison and uses the clean counterpart "
                  "of recorded ASR surfaces when it aligns with the decoded row. Separate literal matches retain "
                  "filler-only templates. Unique word fragments are credited to their matched inventory kinds."])
    if "previous_unresolved" in user:
        lines.append(f"Of the {user['previous_unresolved']:,} previously unresolved sentences, "
                     f"{user['previous_unresolved_still_unresolved']:,} remain unresolved in the new recount.")
    if "unresolved_rows_without_family_by_dataset" in user:
        lines.extend(["", "| Dataset | Distinct rows with unresolved wording | Rows without an inventory or pool family |",
                      "|---|---:|---:|"])
        for dataset, count in user["unresolved_rows_by_dataset"].items():
            lines.append(f"| {dataset} | {count:,} | "
                         f"{user['unresolved_rows_without_family_by_dataset'][dataset]:,} |")
    lines.extend(["", "## N1d160 side assignment", ""])
    n1 = result["n1d160"]
    lines.extend([f"Joined {n1['rows_with_source_writers']:,} distinct rows to token-identical BT export rows or the "
                  "B31 and B35 rollout dumps. In the rollouts, thinking can continue after input without a "
                  "new thinking marker while CE is masked. Writer roles keep that thinking out of the user track. "
                  f"The user decoder changed {n1['user_rows_changed']:,} distinct rows "
                  f"({n1['user_mix_rows_changed']:,} mix rows).",
                  ""])
    if "writer_mask_recovers_thinking_rows" in n1:
        lines.append(f"The source roles moved {n1['writer_mask_recovers_thinking']:,} masked thinking tokens "
                     f"out of inferred user spans in {n1['writer_mask_recovers_thinking_rows']:,} distinct rows.")
    if "previous_pattern_counts" in user:
        before = n1["BT_reported_pattern_before"]
        after = n1["BT_reported_pattern_after"]
        lines.append("The splice described in the brief appeared in BT in the round-two private list. "
                     f"A broader check for the same kind of joined text found it in {before:,} BT rows before "
                     f"the writer-mask correction and {after:,} after it.")
    if result.get("authorship_changes"):
        lines.extend(["", "## Authorship changes", "",
                      "| Source file | Side | Previous class | Revised class | Inventory entries changed | Evidence |",
                      "|---|---|---|---|---:|---|"])
        for change in result["authorship_changes"]:
            lines.append(f"| `{change['source']}` | {change['side'].replace('_', ' ')} | {change['before']} | "
                         f"{change['after']} | {len(change['inventory_ids'])} | {change['evidence']} |")
    if result.get("codex_family_comparison"):
        lines.extend(["", "## Codex family counts before and after the recount", "",
                      "| Dataset | Side | Family | Source file | Evidence | Distinct rows before → after | "
                      "Mix rows before → after | Eval specs before → after |", "|---|---|---|---|---|---:|---:|---:|"])
        for dataset, comparisons in result["codex_family_comparison"].items():
            for item in comparisons:
                counts = " | ".join(f"{item['before'][key]:,} → {item['after'][key]:,}"
                                    for key in ("distinct_rows", "mix_rows", "eval_specs"))
                lines.append(f"| {dataset} | {item['side'].replace('_', ' ')} | `{item['family']}` | "
                             f"{cell(item['source_file'], code=True)} | {cell(item['evidence'])} | {counts} |")
    lines.extend(["", "## Final provenance tables", "",
                  "Open-model model-side totals include ordinary Qwen generation and the Qwen check-in pool. "
                  "The source-dataset row count includes source-derived user requests and matched AMI fillers. "
                  "The JSON includes every origin and side combination, including zero counts. It also includes "
                  "counts for each wording kind.", ""])
    for d in result["datasets"]:
        lines.extend([f"### {d}", "", *dataset_table(result, d), ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    p.add_audit_arguments(parser)
    args = parser.parse_args()
    run(p.audit_storage(parser, args), args.output.resolve(), args.round2, args.round2_private, args.baseline)


if __name__ == "__main__":
    main()
