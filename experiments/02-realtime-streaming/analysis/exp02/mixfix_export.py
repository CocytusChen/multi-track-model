"""Apply the mix fix to the published arm S export."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
import subprocess

from analysis.exp02 import mix_export as mix, rl_eot_calibration as cal, strip_think_box
from analysis.exp02.mixfix_specs import FORMS, SEED
from analysis.exp02.prior_audit import src_of
from analysis.exp02 import p3v3_mix_export as v3

LONG_DELAYS = (5, 8)
LONG_FRACTION = 0.10


def selections(spec_dir):
    if spec_dir is None:
        return {}, {}
    paths = {kind: spec_dir / f"{kind}.jsonl" for kind in FORMS}
    picked = v3.indexed((spec for path in paths.values() for spec in mix.rows(path)),
                        lambda spec: spec["mixfix_from"])
    return picked, paths


def replacements(pilot, picked, spec_paths, tok):
    from langdetect import DetectorFactory
    from rtstream import p2_filter as pf

    DetectorFactory.seed = 0
    records, present, inputs = {}, set(), set()
    for kind in spec_paths:
        path = pilot / f"mixfix_{kind}_clean/episodes.jsonl"
        if not path.is_file():
            continue
        inputs.add(path)
        for record in mix.rows(path):
            spec = record["spec"]
            sid = spec.get("mixfix_from")
            if (sid not in picked or spec["kind"] != kind
                    or any(spec.get(key) != value for key, value in picked[sid].items())):
                raise ValueError(f"{path}: unexpected regenerated spec {spec['id']}")
            present.add(sid)
            candidate = v3.Candidate(record, path, "mixfix")
            order = (spec.get("round", 0), spec.get("cand", 0))
            if sid in records and order >= records[sid][0]:
                continue
            if v3.mix_reject(record, tok, "arm_s", pf.accept(record, tok)) is None:
                records[sid] = order, candidate
    return {sid: value[1] for sid, value in records.items()}, present, inputs


def opening_clocks(record, r_id):
    return [clock for token, role, clock in zip(record["ids"], record["roles"], record["clock_at"], strict=True)
            if token == r_id and role == "model"]


def long_selection(eligible, n, seed):
    ids = sorted(eligible)
    random.Random(f"mixfix/branches/{seed}").shuffle(ids)
    return {sid: LONG_DELAYS[i % 2] for i, sid in enumerate(ids[:round(n * LONG_FRACTION)])}


def long_eligibility(record, opens, tok):
    from rtstream.p3_data import branch_of

    end = cal.main_end(record)
    if len(opens) != 1 or end is None or opens[0] < end:
        return "requires_one_post_end_opening"
    branch, why = branch_of(record, tok, max(LONG_DELAYS))
    return why if branch is None else None


def long_branch(parent, receipt, candidate, delay, tok):
    """Align the C4 splice with any thought-only edits in the exported parent."""
    from analysis.exp02.turnstate_export import align_source

    ep = candidate.record
    raw = dict(parent, input_ids=ep["ids"])
    raw_receipt = dict(receipt, reply=mix.compact_mask([int(k == "reply") for k in ep["kinds"]]))
    pair, why = v3.rebuild_branch(raw, raw_receipt, candidate, delay, tok)
    if why:
        raise ValueError(f"{parent['id']}: long branch eligibility changed: {why}")
    branch, _ = pair
    _, anchor_map = align_source(parent, receipt, ep)
    start = branch["branch"]["o"]
    splice = anchor_map[start]
    suffix = branch["input_ids"][start:]
    if suffix[2 * delay:] != parent["input_ids"][splice:splice + len(suffix) - 2 * delay]:
        raise ValueError(f"{parent['id']}: long branch reply differs from the exported parent")
    mask_start = splice + 2 * delay
    branch.update(id=parent["id"] + "#branch_long", input_ids=parent["input_ids"][:splice] + suffix,
                  model=[0] * mask_start + [1] * (len(suffix) - 2 * delay),
                  branch=dict(branch["branch"], o=splice, mixfix_long=True))
    reply = mix.expand_mask(receipt["reply"], len(parent["input_ids"]))
    path = Path(receipt["input"])
    return branch, mix.receipt("branch", branch, path, reply=[0] * mask_start
                               + reply[splice:splice + len(suffix) - 2 * delay])


def write_overlay(out, source, edits, added, inputs, metadata, *, latecons_rows=(), latecons_metadata=None,
                  timing_rows=(), timing_metadata=None, boundary_metadata=None):
    """Copy original lines byte-for-byte, replacing only affected rows and receipts."""
    if not edits and not added and not latecons_rows and timing_metadata is None and boundary_metadata is None:
        shutil.copytree(source, out)
        return v3.read_json(out / "manifest.json")

    manifest = v3.read_json(source / "manifest.json")
    out.mkdir(parents=True)
    stats, cells = defaultdict(Counter), Counter()

    def write(file, rows, key_of, slot):
        with (out / file).open("xb") as target:
            for line, row in rows:
                key = key_of(row)
                if key in edits:
                    pair = edits[key]
                    if pair is None:
                        continue
                    row, line = pair[slot], None
                if slot == 0:
                    kind, task, p = key[0], row["task"], row["provenance"]
                    stats[kind, task, p["source"]].update(examples=1, tokens=len(row["input_ids"]),
                                                         model_tokens=sum(row["model"]))
                    cells[kind, p["cell"], task, p["source"]] += 1
                target.write(line if line is not None else json.dumps(row, separators=(",", ":")).encode() + b"\n")

    def read(file):
        with (source / file).open("rb") as stream:
            for line in stream:
                yield line, json.loads(line)

    for kind, file in mix.KINDS.items():
        def rows():
            yield from read(file)
            extra = (*latecons_rows, *timing_rows) if kind == "streaming" else added if kind == "branch" else ()
            yield from ((None, ex) for ex, _ in extra)
        write(file, rows(), lambda row: (kind, row["id"]), 0)
    file = "selection_ids.jsonl"

    def receipt_rows():
        yield from read(file)
        yield from ((None, receipt) for _, receipt in added)
        yield from ((None, receipt) for _, receipt in latecons_rows)
        yield from ((None, receipt) for _, receipt in timing_rows)

    write(file, receipt_rows(), lambda row: (row["kind"], row["id"]), 1)
    with (out / "train.jsonl").open("xb") as target:
        for name in mix.KINDS.values():
            with (out / name).open("rb") as part:
                shutil.copyfileobj(part, target)
    if (source / "_selection").is_dir():
        shutil.copytree(source / "_selection", out / "_selection")
    counts = [dict(kind=kind, task=task, source=origin, **stats[kind, task, origin])
              for kind in mix.KINDS for k, task, origin in sorted(stats) if k == kind]
    paths = {str(path): mix.fingerprint(path) for path in sorted(inputs)}
    code = [Path(__file__).resolve(), Path(v3.__file__).resolve()]
    if latecons_metadata is not None:
        manifest["latecons"] = latecons_metadata
    if timing_metadata is not None:
        manifest["timing_policy"] = timing_metadata
        code.extend(Path(__file__).with_name(name).resolve()
                    for name in ("timing_export.py", "timing_policy.py", "timing_prepare.py", "timing_wait.py"))
        if "sleeping_listener_branches" in timing_metadata:
            code.append(Path(__file__).with_name("timing_diag.py").resolve())
    if boundary_metadata is not None:
        manifest["boundary_open"] = boundary_metadata
        code.extend(Path(__file__).with_name(name).resolve() for name in ("timing_boundary.py", "timing_dagger.py"))
        if boundary_metadata.get("b29") or boundary_metadata.get("b30"):
            code.extend(Path(__file__).with_name(name).resolve()
                        for name in ("timing_boundary_guard.py", "timing_boundary_diag.py", "opening_cuts.py"))
    manifest.update(
        counts=counts, totals={key: sum(c[key] for c in counts) for key in ("examples", "tokens", "model_tokens")},
        by_cell=[dict(kind=k, cell=c, task=t, source=s, examples=n) for (k, c, t, s), n in sorted(cells.items())],
        code_commit=mix.code_commit(),
        assembler_source=manifest["assembler_source"] | {str(path): mix.sha256(path) for path in code},
        inputs=manifest["inputs"] | paths, outputs={name: mix.sha256(out / name) for name in manifest["outputs"]},
    )
    if metadata is not None:
        manifest["mixfix"] = metadata
    mix.write_json(out / "manifest.json", manifest)
    return manifest


def add_latecons(source, out, latecons, tok):
    """Append cleaned, accepted late-constraint rows to the published fixed arm."""
    from analysis.exp02.mix_export_eval import question, source_ids
    from analysis.exp02.p3v3_mix_gate import REKEYS

    path = (latecons / "accepted.jsonl").resolve()
    parents = v3.by_id(r for r in mix.rows(source / "selection_ids.jsonl") if r["kind"] == "streaming")
    additions, ids, cells = [], set(), defaultdict(Counter)
    for ep in mix.rows(path):
        sp = ep["spec"]
        sid = sp["id"]
        meta = ep.get("resume") or {}
        verdict = meta.get("latecons") or {}
        k = len(sp.get("constraints") or [])
        if (ep.get("accepted_clean") is not True or not meta.get("replay_ok") or not meta.get("prefix_unchanged")
                or "open_at_cut" not in meta.get("overrides", ()) or meta.get("fallback")
                or meta.get("t") != meta.get("cut") or meta.get("interrupted_at") is None
                or verdict.get("reject") is not None or not k or verdict.get("strict_each") != [True] * k):
            raise ValueError(f"{sid}: missing a successful late-constraint resume verdict")
        parent = parents.get(sid)
        new_id = sid + "#latecons"
        if (new_id in ids or new_id in parents or parent is None or sp["task"] != "dolly" or parent["task"] != "dolly"
                or sp["kind"] not in ("speech", "typing") or not sp["src"].startswith("general/train/")
                or sorted(source_ids(sp, training=True)) != parent["source_ids"]
                or question(sp) != parent["question"]):
            raise ValueError(f"{sid}: late-constraint source does not match a unique fixed Dolly row")
        if why := v3.mix_reject(ep, tok, "arm_s", True):
            raise ValueError(f"{sid}: accepted late-constraint row failed export eligibility ({why})")
        template = dict(parent, id=new_id)
        pair = v3.rendered(template, v3.Candidate(ep, path, "latecons"))
        pair, _, _ = strip_think_box.reclean_pair(pair, None, tok)
        additions.append(pair)
        ids.add(new_id)
        cells[sp["kind"]][k] += 1
    manifest = v3.read_json(source / "manifest.json")
    metadata = dict(source=str(source.resolve()), source_manifest_sha256=mix.sha256(source / "manifest.json"),
                    input=str(path), ids=sorted(ids), rekeys=str(REKEYS))
    result = write_overlay(out, source, {}, (), {path, REKEYS, source.resolve() / "manifest.json"}, manifest.get("mixfix"),
                           latecons_rows=additions, latecons_metadata=metadata)
    report = dict(source=str(source), arm=str(out), accepted=str(path), added=len(additions),
                  k_by_form={form: dict(sorted(values.items())) for form, values in sorted(cells.items())})
    return result, report


def run(storage, source, out, *, spec_dir=None, long_branches=False, seed=SEED, tok=None, latecons=None,
        timing_policy=None, timing_resumed=(), timing_wait=None, timing_generated=(), timing_wait_labels=(),
        timing_preview=False, timing_unrun_ok=False, timing_no_wait=False, timing_splice="earliest",
        timing_sl_branches=False):
    """Write the fixed arm and return its realised composition and timing report."""
    from analysis.exp02.turnstate_export import ordering_index, read_at

    tok = tok or v3.load_tokenizer(storage)
    if timing_policy is not None:
        from analysis.exp02 import timing_export

        if spec_dir is not None or long_branches or latecons is not None:
            raise ValueError("timing policy requires the fixed arm S as its base")
        return timing_export.run(source, out, timing_policy, tok, resumed=timing_resumed, wait=timing_wait,
                                 generated=timing_generated, wait_labels=timing_wait_labels, preview=timing_preview,
                                 unrun_ok=timing_unrun_ok, no_wait=timing_no_wait, splice=timing_splice,
                                 sleeping_listener_branches=timing_sl_branches)
    if timing_sl_branches:
        raise ValueError("sleeping-listener branches require the timing policy")
    if latecons is not None:
        if spec_dir is not None or long_branches:
            raise ValueError("late constraints require the fixed arm S as their base")
        return add_latecons(source, out, latecons, tok)
    r_id = tok.convert_tokens_to_ids("<|rt_r|>")
    picked, paths = selections(spec_dir)
    candidates, present, inputs = replacements(storage / "runs/p2v2_pilot", picked, paths, tok)
    receipts = v3.indexed(mix.rows(source / "selection_ids.jsonl"), lambda row: (row["kind"], row["id"]))
    wanted, tasks, _, _ = cal.episode_sources(source / "train.jsonl")
    if not picked.keys() <= tasks.keys():
        raise ValueError("Selected mix-fix ids are missing from the source export")
    inputs.update(paths.values())
    inputs.add(source / "manifest.json")

    edits, eligible, delays = {}, set(), {}
    shares, rejects, c4_drops, silences = defaultdict(Counter), Counter(), {}, Counter()
    speech_bare = 0
    source_rows = {path: refs.copy() for path, refs in wanted.items()} if long_branches else {}
    for sid, original, _ in cal.selected_episodes(wanted):
        old = original["spec"]
        candidate = candidates.get(sid)
        if sid in picked and (not old["src"].startswith("general/") or old["id"] != sid
                              or any(old[key] != picked[sid][key] for key in ("src", "seed", "kind", "tier", "case", "events"))):
            raise ValueError(f"{sid}: selected spec does not match the arm S source")
        record = candidate.record if candidate else original
        spec = record["spec"]
        k = len(spec.get("constraints") or [])
        shares[tasks[sid], src_of(spec), spec["kind"]][k] += 1

        original_opens = opening_clocks(original, r_id)
        opens = opening_clocks(record, r_id) if candidate else original_opens
        for label, ep, clocks in (("original", original, original_opens), ("fixed_base", record, opens)):
            end = cal.main_end(ep)
            if clocks and end is not None:
                silences[label] += min(clocks) - end > 5 * cal.R
        if candidate:
            origin = receipts["streaming", sid]
            pair = v3.rendered(origin, candidate)
            pair[1].update(frozen_input=origin.get("frozen_input", origin["input"]),
                           frozen_provenance=origin.get("frozen_provenance", origin["provenance"]),
                           mixfix_question=spec["text"])
            branch_key = "branch", sid + "#branch"
            branch = None
            if branch_key in receipts:
                delay = receipts[branch_key]["branch"]["delay_s"]
                branch, why = v3.rebuild_branch(*pair, candidate, delay, tok)
                if why:
                    c4_drops[branch_key[1]] = why
            pair, branch, _ = strip_think_box.reclean_pair(pair, branch, tok)
            edits["streaming", sid] = pair
            if branch_key in receipts:
                edits[branch_key] = branch

        if tasks[sid] == "dolly" and spec["kind"] == "speech" and k == 0:
            speech_bare += 1
            if long_branches:
                if why := long_eligibility(record, opens, tok):
                    rejects[why] += 1
                else:
                    eligible.add(sid)
                    delays[sid] = min(opens) - cal.main_end(record)

    chosen = long_selection(eligible, speech_bare, seed)
    added = []
    if chosen:
        needed = {path: {key: value for key, value in refs.items()
                         if value[0] in chosen and value[0] not in candidates} for path, refs in source_rows.items()}
        needed = {path: refs for path, refs in needed.items() if refs}
        original_records = {sid: ep for sid, ep, _ in cal.selected_episodes(needed)}
        with (source / mix.KINDS["streaming"]).open("rb") as source_file:
            offsets = ordering_index(source_file)
            for sid, delay in chosen.items():
                if sid in candidates:
                    parent, receipt = edits["streaming", sid]
                    candidate = candidates[sid]
                else:
                    parent = read_at(source_file, offsets[sid])
                    receipt = receipts["streaming", sid]
                    candidate = v3.Candidate(original_records.pop(sid), Path(receipt["input"]), "mixfix_long")
                pair = long_branch(parent, receipt, candidate, delay, tok)
                if len(pair[0]["input_ids"]) > v3.MAX_LEN:
                    raise ValueError(f"{sid}: long branch exceeds the SFT length cap")
                added.append(pair)
                silences["new_branches"] += delays[sid] + delay * cal.R > 5 * cal.R

    metadata = dict(source=str(source.resolve()), source_manifest_sha256=mix.sha256(source / "manifest.json"),
                    replaced=sorted(candidates), dropped_c4=c4_drops, long_branches={ex["id"]: ex["branch"]["delay_s"]
                                                                                 for ex, _ in added}, seed=seed)
    manifest = write_overlay(out, source, edits, added, inputs, metadata)
    general = sum((counts for (_, src, _), counts in shares.items() if src == "general"), Counter())
    report = dict(source=str(source), arm=str(out), selected=len(picked), replaced=len(candidates),
                  kept_original=len(picked) - len(candidates), missing_regenerated=len(picked) - len(present),
                  rejected_regenerated=len(present) - len(candidates),
                  retained_constrained_dolly=sum(sum(n for k, n in values.items() if k) for (t, _, _), values
                                                 in shares.items() if t == "dolly"),
                  general_p_end_after_request=general[0] / general.total() if general else None,
                  k_by_source_and_form=[dict(task=t, source=s, form=f, n=c.total(), k_counts=dict(sorted(c.items())),
                                             k_shares={k: n / c.total() for k, n in sorted(c.items())})
                                        for (t, s, f), c in sorted(shares.items())],
                  long_branches=dict(enabled=long_branches, target=round(speech_bare * LONG_FRACTION) if long_branches else 0,
                                     k0_speech_dolly=speech_bare, eligible=len(eligible), rows=len(added),
                                     by_delay=dict(sorted(Counter(chosen.values()).items())), exclusions=dict(rejects)),
                  c4=dict(rebuilt=sum(kind == "branch" and pair is not None for (kind, _), pair in edits.items()),
                          dropped=c4_drops),
                  silences_over_5s=dict(original_base=silences["original"], fixed_base=silences["fixed_base"],
                                        new_branches=silences["new_branches"], base_rows=len(tasks),
                                        fixed_base_and_new=silences["fixed_base"] + silences["new_branches"]))
    return manifest, report
