"""Export and audit the frozen P2v2 selection as P3 pre-shifted SFT data (CPU).

Usage: PYTHONPATH=. python analysis/exp02/mix_export.py export OUT_DIR PRED.jsonl [PRED.jsonl ...]
       PYTHONPATH=. python analysis/exp02/mix_export.py export NEW_OUT_DIR --from-manifest OUT_DIR/manifest.json
       PYTHONPATH=. python analysis/exp02/mix_export.py check OUT_DIR --max-len 12288 --accepted REVIEWED.jsonl
       PYTHONPATH=. python analysis/exp02/mix_export.py residual OUT_DIR --max-len 12288
Use --verification-dir NEW_DIR on check to leave an existing export read-only.
Set MIX_EXCLUDE_MANUAL=analysis/exp02/data/mix_exclude_manual.jsonl to apply the reviewed exclusions.
The export uses the final mix_dryrun environment. For scripts/p3_sft.sh, change its --p2_examples argument to
"${P2V2_DATA}/train.jsonl" and set P2V2_DATA=OUT_DIR. The combined file is the three files concatenated.
"""
from __future__ import annotations

from rtstream import paths as rtpaths

import argparse
import collections
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from analysis.exp02.mix_export_eval import (
    PARA_WHITELIST, EvalIndex, chat_question, eval_items, hit_key, load_accepted, load_para_whitelist,
    question, residual_rows, source_ids,
)
from analysis.exp02.mix_manual import CHAT_SEED, chat_sample, load_manual, manual_key


KINDS = {"streaming": "streaming.jsonl", "branch": "branches.jsonl", "chat": "chat.jsonl"}
DRY_FILES = ("mix_dryrun.json", "mix_dryrun_ids.jsonl")
SHUFFLE_SEED = 20261128
BRANCH_SEED = 20261127
ENV_KEYS = (
    "RTSTREAM_ROOT", "OLD_SUFFIX", "NEW_SUFFIX", "FRAC", "CHAT_SHARE", "RM_FLOOR", "MIX_RULES",
    "D2_HITS", "D2_REPAIRED", "RT_JOIN_DIGIT", "RT_JOIN_LETTER", "RT_V3", "RT_V4", "RT_V46",
    "RT_SENT", "RT_ARM", "RT_CLEAN5", "RT_RELAYOUT2", "RT_FINALREPLY", "RT_P2V2_RULES",
    "RT_ANSWER_REF", "RT_DOLLYCHK", "RT_SPOKEN_ANS", "RT_SPOKEN_TAIL", "RT_STATUS_MAX_S",
    "RT_PH_LEX", "NLTK_DATA", "MIX_EXCLUDE_MANUAL",
)
PROVENANCE = {"source", "cell", "spec_id", "task", "round", "cand", "repaired", "branch", "clean_dir"}



def code_commit():
    """Commit of the running code: git when run from a checkout, else the hashed snapshot's COMMIT file (wt-*/COMMIT,
    first token; 5 Dec: the mix-fix export runs from a git-archive snapshot)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = Path(__file__).resolve().parents[2] / "COMMIT"
        if commit.is_file():
            return commit.read_text().split()[0]
        raise

def rows(path):
    with Path(path).open() as f:
        yield from map(json.loads, f)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(path):
    if path.name == "episodes.jsonl.gz":
        st = path.stat()
        return dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    return dict(sha256=sha256(path))


def write_rows(path, entries):
    with path.open("x") as f:
        for row in entries:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def dryrun_dir(storage):
    return storage / "runs/p2v2_gpu/mix_dryrun_final"


class LocatedLine(str):
    def __new__(cls, line, path):
        obj = super().__new__(cls, line)
        obj.path = path
        return obj


class SelectorCapture:
    """Read the existing CLI's selection while it runs, preserving its code and reports.

    The CLI has no return value. A trace confined to its main frame reads the selection
    at return and records exclusion counters at their increment sites. Source filenames
    travel with the decoded rows. The watched statements are checked on startup.
    """

    def __init__(self, selector):
        self.selector = selector
        self.paths = set()
        self.probes = {}
        self.exclusions = collections.Counter()
        self.repair_cells = {}
        self.delays = {}
        self.selected = None
        lines, first = inspect.getsourcelines(selector.main)
        self.exclusion_lines = {}
        for name, statement in (
            ("d2", "del eps[sid]"),
            ("rule", 'c[f"{src}_{task}_excl_{why}"] += 1'),
            ("repair", 'eps[sid] = d2_rep[(src, sid)]'),
        ):
            matches = [i for i, line in enumerate(lines, first) if line.strip() == statement]
            if len(matches) != 1:
                raise RuntimeError(f"Selector statement changed: {statement}")
            self.exclusion_lines[matches[0]] = name

    def open(self, path, mode="r"):
        path = Path(path).absolute()
        if mode in ("w", "x"):
            return path.open("x")
        self.paths.add(path)
        return located_lines(path)

    def open_jsonl(self, path):
        if os.path.exists(path):
            return self.open(path)
        return self.open(path + ".gz")

    def loads(self, line):
        row = json.loads(line)
        if "spec" in row or "input_ids" in row:
            row["_mix_input"] = line.path
        return row

    def local_trace(self, frame, event, arg):
        if event == "return":
            self.selected = {k: frame.f_locals[k] for k in ("kept", "br", "chat", "chat_n", "chat_selected", "tok", "rep")
                             if k in frame.f_locals}
        elif event == "line" and (kind := self.exclusion_lines.get(frame.f_lineno)):
            loc = frame.f_locals
            src, sid = loc["src"], loc["sid"]
            if kind == "repair":
                self.repair_cells[(src, sid)] = cell_of(loc["eps"][sid]["_mix_input"])
            elif kind == "d2":
                self.exclusions[src, "null", cell_of(loc["eps"][sid]["_mix_input"]), f'd2_cut{loc["st"]}'] += 1
            else:
                self.exclusions[src, loc["task"], self.cell(src, sid, loc["d"]), loc["why"]] += 1
        return self.local_trace

    def trace(self, frame, event, arg):
        if frame.f_code is self.selector.main.__code__:
            return self.local_trace
        return None

    def cell(self, src, sid, row):
        return self.repair_cells.get((src, sid)) or cell_of(row["_mix_input"])

    def run(self, out, preds, baseline=None):
        from rtstream import jsonl_io, p3_data

        real_branch = p3_data.branch_of

        def branch(d, tok, delay):
            result, reason = real_branch(d, tok, delay)
            if result is not None:
                self.delays[id(d)] = delay
            return result, reason

        def exists(path):
            found = os.path.exists(path)
            self.probes[str(Path(path).absolute())] = found
            return found

        storage = Path(self.selector.S).absolute()
        data = storage / "data"
        nltk = Path(os.environ.get("NLTK_DATA") or storage / "nltk_data").absolute()
        base = storage / "runs/rt_base_markers"
        rtstream = Path(__file__).resolve().parents[2] / "rtstream"
        active = True

        def record_open(event, args):
            if active and event == "open" and isinstance(args[0], (str, bytes)) and not args[2] & os.O_ACCMODE:
                path = Path(os.fsdecode(args[0])).absolute()
                if (path.is_relative_to(data) or path.is_relative_to(base) or path.is_relative_to(nltk)
                        or path == rtstream / "teacher.py"
                        or str(path) == os.environ.get("RT_PH_LEX")) and path.is_file():
                    self.paths.add(path)

        sys.addaudithook(record_open)
        selector_os = SimpleNamespace(path=SimpleNamespace(exists=exists, basename=os.path.basename, join=os.path.join),
                                      makedirs=os.makedirs, environ=os.environ)
        previous = sys.gettrace()
        try:
            with (
                patch.object(self.selector, "open", self.open, create=True),
                patch.object(self.selector, "os", selector_os),
                patch.object(self.selector, "json", SimpleNamespace(loads=self.loads, dump=json.dump, dumps=json.dumps)),
                patch.object(jsonl_io, "open_jsonl", self.open_jsonl),
                patch.object(p3_data, "branch_of", branch),
            ):
                sys.settrace(self.trace)
                self.selector.main(str(out), *preds, baseline_dir=baseline)
        finally:
            sys.settrace(previous)
            active = False
        return self.selected


def located_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        yield from (LocatedLine(line, path) for line in f)


def cell_of(path):
    return path.parent.name.split("_clean", 1)[0]


def compact_mask(mask):
    edges = [i for i, (a, b) in enumerate(zip([0, *mask], [*mask, 0])) if a != b]
    return list(zip(edges[::2], edges[1::2]))


def expand_mask(spans, n):
    mask = [0] * n
    for start, end in spans:
        if not 0 <= start < end <= n:
            raise ValueError(f"invalid mask span {start}:{end}/{n}")
        mask[start:end] = [1] * (end - start)
    return mask


def provenance(src, cell, path, sp, repaired=False, branch=False):
    return dict(source=src, cell=cell, spec_id=sp["id"], task=sp["task"], round=sp.get("round", 0),
                cand=sp.get("cand", 0), repaired=repaired, branch=branch, clean_dir=str(path.parent))


def stream_example(task, src, sid, d, cell, repaired):
    sp = d["spec"]
    return dict(id=sid, task=task, set="8b" if src == "old_p2" else "p2v2", round=sp.get("round", 0),
                attempt=(d.get("resume") or {}).get("attempt"), input_ids=d["ids"],
                model=[int(r == "model") for r in d["roles"]], prompt_len=d["prompt_len"],
                provenance=provenance(src, cell, d["_mix_input"], sp, repaired=repaired))


def branch_example(main, branch):
    return dict(id=main["id"] + "#branch", task=main["task"], set=main["set"], **branch,
                provenance=dict(main["provenance"], branch=branch["branch"]["delay_s"]))


def receipt(kind, example, path, question_text=None, source=(), reply=()):
    return dict(kind=kind, id=example["id"], task=example["task"], input=str(path),
                provenance=example["provenance"], prompt_len=example["prompt_len"],
                model=compact_mask(example["model"]), question=question_text, source_ids=sorted(source),
                reply=compact_mask(reply), **({"branch": example["branch"]} if kind == "branch" else {}))


def assemble(capture, selected, repaired_files):
    from rtstream.p3_data import branch_of

    files = {k: [] for k in KINDS}
    branches = set(map(tuple, selected["br"]))
    audit = []
    for task, src, sid, d in selected["kept"]:
        path = d["_mix_input"]
        ex = stream_example(task, src, sid, d, capture.cell(src, sid, d), str(path) in repaired_files)
        sp = d["spec"]
        reply = [int(k == "reply") for k in d["kinds"]]
        files["streaming"].append(ex)
        r = receipt("streaming", ex, path, question(sp), source_ids(sp, training=True), reply)
        r["think"] = compact_mask([int(role == "model" and k == "think") for role, k in zip(d["roles"], d["kinds"])])
        audit.append(r)
        if (task, src, sid) in branches:
            b, why = branch_of(d, selected["tok"], capture.delays[id(d)])
            if b is None:
                raise RuntimeError(f"Selected branch {sid}: {why}")
            ex_b = branch_example(ex, b)
            o, delay = b["branch"]["o"], b["branch"]["delay_s"]
            suffix = len(b["input_ids"]) - o - 2 * delay
            reply_b = [0] * (o + 2 * delay) + reply[o:o + suffix]
            files["branch"].append(ex_b)
            audit.append(receipt("branch", ex_b, path, reply=reply_b))
    chat = selected["chat_selected"]
    if chat is None:
        chat = chat_sample(selected["chat"], selected["chat_n"])
    for record in chat:
        ex = dict(record)
        path = ex.pop("_mix_input")
        ex["provenance"] = provenance("chat", path.parent.name, path, ex)
        files["chat"].append(ex)
        audit.append(receipt("chat", ex, path))
    return files, audit


def summary(files):
    out = []
    for kind, examples in files.items():
        buckets = collections.defaultdict(collections.Counter)
        for ex in examples:
            c = buckets[ex["task"], ex["provenance"]["source"]]
            c["examples"] += 1
            c["tokens"] += len(ex["input_ids"])
            c["model_tokens"] += sum(ex["model"])
        out.extend(dict(kind=kind, task=task, source=src, **c) for (task, src), c in sorted(buckets.items()))
    return out


def same_reference(selector_out, reference):
    return {name: (selector_out / name).read_bytes() == (reference / name).read_bytes() for name in DRY_FILES}


def export(out, preds, replay=None):
    if replay:
        for key, value in replay["env"].items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        preds = replay["prediction_files"]
        for path, expected in replay["inputs"].items():
            if fingerprint(Path(path)) != expected:
                raise ValueError(f"Recorded input changed: {path}")
        for path, expected in replay["path_exists"].items():
            if Path(path).exists() != expected:
                raise ValueError(f"Recorded path existence changed: {path}")
    if not preds:
        raise ValueError("Pass the final dry-run prediction files in order")
    if manual_path := os.environ.get("MIX_EXCLUDE_MANUAL"):
        os.environ["MIX_EXCLUDE_MANUAL"] = str(Path(manual_path).absolute())
    # The manifest names the code commit, so the code that builds the export must be committed (review 28 Nov).
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "analysis", "rtstream", "smodel", "scripts",
                                     "tests", "analysis/exp02/data/mix_exclude_manual.jsonl", "analysis/exp02/data/contam_whitelist_para.txt"],
                                    text=True, cwd=Path(__file__).resolve().parents[2]).strip()
    if dirty:
        raise RuntimeError(f"Uncommitted code changes; commit before exporting:\n{dirty}")
    from analysis.exp02 import mix_dryrun

    storage = Path(rtpaths.root()).absolute()
    reference = dryrun_dir(storage)
    tokenizer = storage / "runs/rt_base_markers"
    out.mkdir(parents=True, exist_ok=True)
    selection = out / "_selection"
    selection.mkdir()  # Reserve this export, including on failure.
    baseline = None
    if os.environ.get("MIX_EXCLUDE_MANUAL"):
        baseline = selection / "baseline"
        baseline.mkdir()
    capture = SelectorCapture(mix_dryrun)
    preds = [str(Path(p).absolute()) for p in preds]
    selected = capture.run(selection, preds, baseline)
    matches = same_reference(baseline or selection, reference)
    print("frozen dry-run byte comparison:", json.dumps(matches), flush=True)
    if not all(matches.values()):
        raise ValueError(f"Selector output diverged from {reference}")
    repaired_files = {str(Path(p).absolute()) for p in mix_dryrun.D2_REPAIRED}
    files, audit = assemble(capture, selected, repaired_files)
    rng = random.Random(SHUFFLE_SEED)
    for kind, name in KINDS.items():
        rng.shuffle(files[kind])
        write_rows(out / name, files[kind])
    write_rows(out / "selection_ids.jsonl", audit)
    with (out / "train.jsonl").open("xb") as combined:
        for name in KINDS.values():
            with (out / name).open("rb") as part:
                shutil.copyfileobj(part, combined)
    stats = summary(files)
    per_cell = [dict(source=src, task=task, cell=cell, reason=reason, count=count)
                for (src, task, cell, reason), count in sorted(capture.exclusions.items())]
    rolled_up = collections.Counter()
    for r in per_cell:
        rolled_up[f"{r['source']}_{r['task']}_excl_{r['reason']}"] += r["count"]
    if rolled_up != selected["rep"]["exclusions"]:
        raise ValueError("Per-cell exclusions do not sum to the dry-run exclusions")
    source_files = [Path(__file__).absolute(), Path(inspect.getfile(mix_dryrun)).absolute(),
                    Path(inspect.getfile(EvalIndex)).absolute(), Path(inspect.getfile(load_manual)).absolute()]
    capture.paths.update(source_files)
    capture.paths.update(reference / name for name in DRY_FILES)
    capture.paths.add(tokenizer / "tokenizer.json")
    capture.paths.update(Path(p) for p, present in capture.probes.items() if present and Path(p).name == "DONE")
    outputs = [*KINDS.values(), "train.jsonl", "selection_ids.jsonl", *(f"_selection/{n}" for n in DRY_FILES)]
    manual = selected["rep"].get("manual_exclusions")
    if manual:
        capture.paths.add(Path(manual["path"]))
        outputs.extend(f"_selection/baseline/{n}" for n in DRY_FILES)
    manifest = dict(
        code_commit=code_commit(),
        python=sys.version.split()[0], env={k: os.environ.get(k) for k in ENV_KEYS},
        tokenizer=dict(path=str(tokenizer), sha256=sha256(tokenizer / "tokenizer.json"),
                       vocab_size=151643, added_tokens=68),
        shuffle_seed=SHUFFLE_SEED, chat_seed=CHAT_SEED, branch_seed=BRANCH_SEED,
        prediction_files=preds, reference=str(reference), selection=matches,
        counts=stats, totals={key: sum(r[key] for r in stats) for key in ("examples", "tokens", "model_tokens")},
        exclusions=selected["rep"]["exclusions"], exclusions_by_cell=per_cell,
        inputs={str(p): fingerprint(p) for p in sorted(capture.paths)}, path_exists=capture.probes,
        outputs={p: sha256(out / p) for p in outputs},
    )
    if manual:
        manifest["manual_exclusions"] = manual
    if replay and manifest["outputs"] != replay["outputs"]:
        raise ValueError("Export output hashes differ from the replay manifest")
    write_json(out / "manifest.json", manifest)
    print(json.dumps(dict(totals=manifest["totals"], counts=stats, inputs=len(manifest["inputs"]),
                          manifest=str(out / "manifest.json")), indent=1), flush=True)


def selection_key(ex):
    provenance = ex.get("provenance")
    source = provenance.get("source") if isinstance(provenance, dict) else None
    return ex["task"], source if isinstance(source, str) else "", ex["id"]


def reference_counts(rep):
    counts = {
        kind: {(r["task"], r["source"]): r[column] for r in rep["rows"] if r[column]}
        for kind, column in (("streaming", "episodes"), ("branch", "branches"))
    }
    return counts


def selection_expectations(out, reference, frozen, manifest, selected, draft, fail):
    """Compare the active selection with the frozen mix and optional draft receipt."""
    selection = out / "_selection"
    manual = manifest.get("manual_exclusions")
    baseline = selection / "baseline" if manual is not None else selection
    if Path(manifest["reference"]) != reference or not all(same_reference(baseline, reference).values()):
        fail("dryrun_file_comparison", str(reference))

    frozen_ids = [(r["task"], r["source"], r["id"]) for r in rows(reference / DRY_FILES[1])]
    totals = dict(streaming=frozen["streaming_episodes"], branch=frozen["branches"], chat=frozen["chat"])
    expected_counts = reference_counts(frozen)
    dropped = {kind: {} for kind in KINDS}
    manual_path = manifest["env"].get("MIX_EXCLUDE_MANUAL")
    if manual_path:
        meta, entries = load_manual(manual_path)
        dropped.update(entries)
        if not manual or any(manual.get(k) != v for k, v in meta.items()):
            fail("manual_exclusion_metadata", meta)
        else:
            for row in manual["dropped"]["branch"]:
                task, source, sid = manual_key(row)
                parent = entries["streaming"].get((task, source, sid.removesuffix("#branch")))
                if parent is None or row != dict(parent, id=parent["id"] + "#branch", kind="branch"):
                    fail("manual_exclusion_branch", row)
                    continue
                dropped["branch"][manual_key(row)] = row
            if (manual["dropped"] != {k: list(v.values()) for k, v in dropped.items()}
                    or manifest["inputs"].get(meta["path"]) != {"sha256": meta["sha256"]}):
                fail("manual_exclusion_metadata", meta)
        if entries["streaming"].keys() - set(frozen_ids):
            fail("manual_exclusions_not_in_frozen_ids", str(manual_path))
        for kind in KINDS:
            totals[kind] -= len(dropped[kind])
            if kind != "chat":
                counts = collections.Counter(expected_counts[kind])
                counts.subtract(collections.Counter(key[:2] for key in dropped[kind]))
                if any(n < 0 for n in counts.values()):
                    fail("manual_exclusion_counts", kind)
                expected_counts[kind] = +counts
        active = json.loads((selection / DRY_FILES[0]).read_text())
        active_totals = dict(streaming=active["streaming_episodes"], branch=active["branches"], chat=active["chat"])
        if (active_totals != totals or active["total_examples"] != sum(totals.values())
                or reference_counts(active) != expected_counts or active.get("manual_exclusions") != manual):
            fail("manual_dryrun_report", str(selection / DRY_FILES[0]))
        active_ids = [(r["task"], r["source"], r["id"]) for r in rows(selection / DRY_FILES[1])]
        if active_ids != [key for key in frozen_ids if key not in dropped["streaming"]]:
            fail("manual_dryrun_ids", str(selection / DRY_FILES[1]))
    elif manual is not None:
        fail("manual_exclusion_metadata", "Missing MIX_EXCLUDE_MANUAL")

    expected_streaming = set(frozen_ids) - dropped["streaming"].keys()
    if {selection_key(r) for r in selected["streaming"].values()} != expected_streaming:
        fail("selection_streaming_ids", "frozen dry-run IDs")
    if draft is not None:
        original = {kind: {} for kind in KINDS}
        for r in rows(draft):
            key = selection_key(r)
            if key in original[r["kind"]]:
                fail("duplicate_draft_selection_id", r["id"])
            original[r["kind"]][key] = r
        expected_branches_dropped = {
            key for key in original["branch"] if (*key[:2], key[2].removesuffix("#branch")) in dropped["streaming"]
        }
        if expected_branches_dropped != dropped["branch"].keys():
            fail("manual_draft_branch_exclusions", sorted(expected_branches_dropped))
        for kind in KINDS:
            current = {selection_key(r): r for r in selected[kind].values()}
            expected = {key for key in original[kind] if key not in dropped[kind]
                        and not (kind == "chat" and ("chat", "chat", key[2]) in dropped["chat"])}
            if current.keys() != expected:
                fail(f"{kind}.draft_selection_ids", dict(missing=sorted(expected - current.keys())[:10],
                                                        extra=sorted(current.keys() - expected)[:10]))
            if kind == "branch":
                for key in current.keys() & expected:
                    if current[key]["branch"] != original[kind][key]["branch"]:
                        fail("draft_branch_metadata", key[2])
    forbidden = {key[2] for kind in ("streaming", "chat") for key in dropped[kind]}
    forbidden.update(key[2] + "#branch" for key in dropped["streaming"])
    return totals, expected_counts, forbidden, {key[2] for key in dropped["chat"]}


SL_BRANCH_DELAYS = (1, 2, 3, 5)


def branch_delay_valid(branch):
    """Check legacy timing or an explicitly recorded short-timer schedule."""
    from rtstream.format import STEPS_PER_TICK
    from rtstream.p3_data import short_branch_timers

    delay = branch.get("delay_s")
    if "delay_ticks" not in branch:
        if branch.get("sleeping_listener") is True:
            allowed = SL_BRANCH_DELAYS
        else:
            allowed = (5, 8) if branch.get("mixfix_long") is True else (1, 2)
        return type(delay) is int and delay in allowed
    ticks = branch["delay_ticks"]
    return (type(ticks) is int and ticks > 0 and type(delay) is float
            and delay == ticks * STEPS_PER_TICK / 50
            and type(branch.get("delay_steps")) is int
            and branch["delay_steps"] == ticks * STEPS_PER_TICK + len(short_branch_timers(ticks)))


def verify_provenance(kind, ex, selected, manifest, d2_states, repairs):
    p = ex.get("provenance")
    if not isinstance(p, dict) or not PROVENANCE <= p.keys():
        return False
    if any(not isinstance(p[k], str) or not p[k] for k in ("source", "cell", "spec_id", "task", "clean_dir")):
        return False
    if any(type(p[k]) is not int or p[k] < 0 for k in ("round", "cand")) or type(p["repaired"]) is not bool:
        return False
    if selected is None or p != selected["provenance"] or p["task"] != ex["task"]:
        return False
    source, sid = p["source"], p["spec_id"]
    origin = selected["input"]
    if origin not in manifest["inputs"] or Path(origin).parent != Path(p["clean_dir"]):
        return False
    if kind == "branch":
        if (ex["id"] != sid + "#branch" or ex.get("branch") != selected["branch"]
                or not branch_delay_valid(ex["branch"]) or ex["branch"]["delay_s"] != p["branch"]
                or type(p["branch"]) is not type(ex["branch"]["delay_s"])):
            return False
    elif p["branch"] is not False or ex["id"] != sid:
        return False
    if kind == "chat":
        return source == "chat" and not p["repaired"] and p["cell"] == Path(origin).parent.name
    if source not in ("old_p2", "new_p2v2") or ex.get("round", p["round"]) != p["round"]:
        return False
    state = d2_states.get((source, sid))
    if p["repaired"]:
        return state == "5" and (p["round"], p["cand"], origin) in repairs.get((source, sid), ())
    return state is None and p["cell"] == cell_of(Path(origin))


def repair_index(manifest):
    env = manifest["env"]
    hit_file = env.get("D2_HITS")
    states = {(r["src"], r["id"]): str(r["state2"]) for r in rows(hit_file)} if hit_file else {}
    repaired = collections.defaultdict(set)
    for file in (env.get("D2_REPAIRED") or "").split(","):
        if file:
            for r in rows(file):
                sp = r["spec"]
                repaired[r["src"], sp["id"]].add((sp.get("round", 0), sp.get("cand", 0), str(Path(file).absolute())))
    return states, repaired


def check_mask(kind, ex, selected, markers, *, permitted_sleep_targets=()):
    from rtstream import p3_data

    ids, mask, pl = ex["input_ids"], ex["model"], ex["prompt_len"]
    if (len(ids) != len(mask) or type(pl) is not int or not 0 < pl < len(ids)
            or any(type(m) is not int or m not in (0, 1) for m in mask)):
        return None, ["shape"]
    lab = p3_data.labels(ids, mask)
    expected = expand_mask(selected["model"], len(ids)) if selected else []
    targets = [t if m else -100 for t, m in zip(ids[1:], expected[1:])] + [-100]
    fails = []
    if len(lab) != len(ids) or lab != targets or mask != expected:
        fails.append("model_alignment")
    if (selected is not None and pl != selected["prompt_len"]) or any(mask[:pl]) or any(x != -100 for x in lab[:pl - 1]):
        fails.append("prompt_label")
    env, sleeps, all_rt = markers
    if any(t in env for t in lab):
        fails.append("environment_label")
    if kind == "chat" and (mask != [0] * pl + [1] * (len(ids) - pl) or any(t in all_rt for t in ids)):
        fails.append("chat_mask_or_marker")
    if kind == "branch" and any(t in sleeps and i + 1 not in permitted_sleep_targets for i, t in enumerate(lab)):
        fails.append("branch_sleep_label")
    return lab, fails


def check_branch(ex, parent, branch_markers, short_ids=None):
    if parent is None or not isinstance(ex.get("branch"), dict):
        return False
    b = ex["branch"]
    if type(b.get("o")) is not int or not branch_delay_valid(b):
        return False
    o = b["o"]
    ids, parent_ids = ex["input_ids"], parent["input_ids"]
    reply, sleep, wake = branch_markers
    if "delay_ticks" in b:
        if short_ids is None or b["delay_ticks"] > 3 * (len(ids) - o) // 2:
            return False
        from rtstream.p3_data import short_branch_sleep

        pairs, _ = short_branch_sleep(short_ids, b["delay_ticks"])
    else:
        pairs = [sleep, wake] * b["delay_s"]
    late = o + len(pairs)
    return (ex["prompt_len"] <= o < late < len(ids) - 1
            and ex["prompt_len"] == parent["prompt_len"] and ids[:o] == parent_ids[:o]
            and ids[o:late] == pairs and ids[late] == reply
            and ids[late:] == parent_ids[o:o + len(ids) - late] and parent["model"][o]
            and ex["model"] == [0] * late + [1] * (len(ids) - late))


def distribution(lengths):
    if not lengths:
        return {}
    lengths = sorted(lengths)
    return {k: lengths[round(p * (len(lengths) - 1))] for k, p in
            (("min", 0), ("p50", .5), ("p90", .9), ("p99", .99), ("max", 1))}


def thought_text(ids, origin, stop, tok, rt_markers):
    model = expand_mask(origin["model"], len(ids))
    if "think" in origin:
        think = expand_mask(origin["think"], len(ids))
    else:
        # Legacy receipts record reply spans. The other model text is thinking.
        think = [not reply for reply in expand_mask(origin["reply"], len(ids))]
    # Keep model control markers as boundaries between thought segments.
    return tok.decode([t for i, t in enumerate(ids[:stop]) if model[i] and (think[i] or t in rt_markers)])


def box_counts():
    return dict(examples=0, occurrences=0, first_ids=[])


def add_box_count(counts, sid, n):
    counts["examples"] += 1
    counts["occurrences"] += n
    if len(counts["first_ids"]) < 10:
        counts["first_ids"].append(sid)


def check(out, max_len, base_model=None, *, accepted, selection_reference=None, compare_lengths=(),
          eval_index=None, tokenizer=None, whitelist_path=PARA_WHITELIST):
    import torch
    from transformers import AutoTokenizer

    from rtstream import p2_filter, p3_data
    from smodel.masks import single_collate

    whitelist = load_para_whitelist(whitelist_path)
    reviews = load_accepted(accepted) if accepted is not None else {}
    matched_reviews = set()
    torch.set_num_threads(2)
    manifest = json.loads((out / "manifest.json").read_text())
    env = {k: v for k, v in manifest["env"].items() if v is not None}
    storage = Path(env["RTSTREAM_ROOT"])
    reference = dryrun_dir(storage)
    frozen = json.loads((reference / DRY_FILES[0]).read_text())
    selected = {k: {} for k in KINDS}
    issues, first = collections.Counter(), collections.defaultdict(list)

    def fail(reason, detail):
        issues[reason] += 1
        if len(first[reason]) < 10:
            first[reason].append(detail)

    for r in rows(out / "selection_ids.jsonl"):
        if r["id"] in selected[r["kind"]]:
            fail("duplicate_selection_id", r["id"])
        selected[r["kind"]][r["id"]] = r
    totals, expected_counts, forbidden_ids, dropped_chat = selection_expectations(
        out, reference, frozen, manifest, selected, selection_reference, fail,
    )
    for kind, expected in selected.items():
        if len(expected) != totals[kind]:
            fail("selection_count", kind)
        by_task = collections.Counter(selection_key(r)[:2] for r in expected.values())
        if kind != "chat" and by_task != expected_counts[kind]:
            fail("selection_task_source_counts", kind)
    if manifest["exclusions"] != frozen["exclusions"]:
        fail("exclusions", "frozen dry run")
    cell_totals = collections.Counter()
    for r in manifest["exclusions_by_cell"]:
        cell_totals[f"{r['source']}_{r['task']}_excl_{r['reason']}"] += r["count"]
    if cell_totals != frozen["exclusions"]:
        fail("cell_exclusions", "frozen dry run")

    base = Path(base_model or manifest["tokenizer"]["path"])
    tok_hash = sha256(base / "tokenizer.json")
    if tok_hash != manifest["tokenizer"]["sha256"]:
        fail("tokenizer_hash", str(base))
    tok = tokenizer or AutoTokenizer.from_pretrained(base, local_files_only=True)
    added = tok.get_added_vocab()
    c = tok.convert_tokens_to_ids
    markers = ({i for t, i in added.items() if t.startswith(p3_data.ENV_PREFIXES)},
               {i for t, i in added.items() if t.startswith("<|rt_sleep")},
               {i for t, i in added.items() if t.startswith("<|rt_")})
    branch_markers = tuple(c(t) for t in ("<|rt_r|>", "<|rt_sleep_5|>", "<|rt_wake_5|>"))
    if len(markers[0]) != 29 or len(markers[2]) != 42:
        fail("marker_vocabulary", [len(markers[0]), len(markers[2])])

    d2_states, repairs = repair_index(manifest)
    with patch.dict(os.environ, {"RTSTREAM_ROOT": str(storage)}):
        index = eval_index if eval_index is not None else EvalIndex(eval_items(storage), whitelist)
    # Cross-check the chat receipt using the canonical pool and sampling seed.
    chat_pool = [p for p in manifest["inputs"] if Path(p).name == "chat_examples_b3.jsonl"]
    if len(chat_pool) != 1:
        fail("chat_pool", chat_pool)
    else:
        pool = list(rows(chat_pool[0]))
        sampled = chat_sample(pool, frozen["chat"])
        if dropped_chat - {r["id"] for r in sampled}:
            fail("manual_exclusions_not_in_chat_sample", sorted(dropped_chat))
        expected_chat = {(r["task"], "chat", r["id"]) for r in sampled if r["id"] not in dropped_chat}
        if {selection_key(r) for r in selected["chat"].values()} != expected_chat:
            fail("selection_chat_ids", "chat pool and seed")
        del pool

    seen, parents = set(), {}
    wanted_parents = {sid.removesuffix("#branch") for sid in selected["branch"]}
    reports, observed = {}, []
    hits = []
    hit_counts = collections.Counter()
    hit_examples = collections.defaultdict(set)
    lengths_to_check = sorted({max_len, *compare_lengths})
    # The selection was filtered with these stream-text joining settings.
    join = {k: env.get(k, "0") for k in ("RT_CLEAN5", "RT_JOIN_DIGIT", "RT_JOIN_LETTER")}
    join["RTSTREAM_ROOT"] = str(storage)
    join["RT_PH_LEX"] = env.get("RT_PH_LEX", "")
    with patch.dict(os.environ, join):
        for kind, filename in KINDS.items():
            nums, buckets = collections.Counter(), collections.defaultdict(collections.Counter)
            keys, lengths, cues, batch = set(), [], [], []
            over = {n: [] for n in lengths_to_check}
            box_streams = ("chat",) if kind == "chat" else ("reply", "thinking")
            boxes = {stream: dict(box_counts(), by_task={}) for stream in box_streams}

            def check_boxes(stream, text, ex):
                report = boxes[stream]
                by_task = report["by_task"].setdefault(ex["task"], box_counts())
                if n := text.count("\\boxed"):
                    add_box_count(report, ex["id"], n)
                    add_box_count(by_task, ex["id"], n)
                    if stream == "reply":
                        fail(f"{kind}.box", ex["id"])

            def check_batch():
                if not batch:
                    return
                coll = single_collate([b[1] for b in batch], tok.pad_token_id)
                for i, (sid, b) in enumerate(batch):
                    n = len(b["labels"])
                    if coll["labels"][i, :n].tolist() != b["labels"] or (coll["labels"][i, n:] != -100).any():
                        fail(f"{kind}.collate_labels", sid)
                    nums["collated"] += 1
                batch.clear()

            for ex in rows(out / filename):
                sid = ex["id"]
                r = selected[kind].get(sid)
                if sid in seen:
                    fail("duplicate_id", sid)
                if sid in forbidden_ids:
                    fail("manually_excluded_id", sid)
                seen.add(sid)
                nums["examples"] += 1
                key = selection_key(ex)
                keys.add(key)
                bucket = buckets[key[:2]]
                bucket["examples"] += 1
                valid_p = verify_provenance(kind, ex, r, manifest, d2_states, repairs)
                if not valid_p:
                    fail(f"{kind}.provenance", sid)
                else:
                    nums["provenance_ok"] += 1
                    nums["repaired"] += ex["provenance"]["repaired"]

                ids = ex["input_ids"]
                lengths.append(len(ids))
                nums["tokens"] += len(ids)
                bucket["tokens"] += len(ids)
                for n in lengths_to_check:
                    if len(ids) > n:
                        over[n].append(dict(id=sid, task=ex["task"], length=len(ids)))

                lab, mask_fails = check_mask(kind, ex, r, markers)
                for reason in mask_fails:
                    fail(f"{kind}.mask.{reason}", sid)
                if lab is not None:
                    nums["mask_checked"] += 1
                    nums["model_tokens"] += sum(ex["model"])
                    bucket["model_tokens"] += sum(ex["model"])
                    nums["labels"] += sum(t != -100 for t in lab)
                    batch.append((sid, dict(input_ids=ids, labels=lab)))
                    if len(batch) == 16:
                        check_batch()
                    if kind in ("chat", "branch"):
                        target_text = tok.decode([t for t, m in zip(ids, ex["model"]) if m])
                        check_boxes("chat" if kind == "chat" else "reply", target_text, ex)

                if kind == "streaming" and sid in wanted_parents:
                    parents[sid] = ex
                if kind == "branch":
                    parent_id = sid.removesuffix("#branch")
                    if parent_id not in parents:
                        fail("missing_branch_parent", sid)
                    elif not check_branch(ex, parents[parent_id], branch_markers):
                        fail("branch_mask_or_parent_tokens", sid)
                    else:
                        nums["branch_parents_ok"] += 1
                        origin = selected["streaming"].get(parent_id)
                        if origin is not None:
                            parent_ids = parents[parent_id]["input_ids"]
                            check_boxes("thinking", thought_text(parent_ids, origin, ex["branch"]["o"], tok, markers[2]), ex)
                else:
                    parent_id = sid
                if kind != "chat" and r is not None:
                    reply = expand_mask(r["reply"], len(ids))
                    reply_text = p2_filter.stream_text(dict(ids=ids, kinds=["reply" if m else None for m in reply]),
                                                       tok, "reply")
                    if kind == "streaming":
                        check_boxes("reply", reply_text, ex)
                        check_boxes("thinking", thought_text(ids, r, len(ids), tok, markers[2]), ex)
                    if p2_filter.cue_leak(reply_text):
                        nums["cue_examples"] += 1
                        if len(cues) < 10:
                            cues.append(sid)
                        fail(f"{kind}.cue", sid)

                if kind == "chat":
                    text = chat_question(ex, tok)
                    source = {sid.removeprefix("chat/")}
                else:
                    origin = selected["streaming"].get(parent_id)
                    text = origin["question"] if origin else None
                    source = origin["source_ids"] if origin else ()
                if text:
                    for hit in index.hits(sid, kind, text, source):
                        review = reviews.get(hit_key(hit)) if hit.get("residual_13grams") else None
                        if review is not None:
                            matched_reviews.add(hit_key(hit))
                        hard = "exact" in hit or "source_ids" in hit
                        approved = (not hard and review is not None
                                    and all(review[k] == hit[k] for k in ("kind", "train_q", "eval_q")))
                        hit["accepted"] = approved
                        if not approved:
                            fail("contamination", hit)
                        hits.append(hit)
                        tag = hit["eval_set"]
                        hit_counts[tag] += 1
                        hit_examples[tag].add((kind, sid))
                else:
                    fail(f"{kind}.missing_question", sid)

            check_batch()
            expected_keys = {selection_key(r) for r in selected[kind].values()}
            if nums["examples"] != totals[kind]:
                fail(f"{kind}.count", dict(found=nums["examples"], expected=totals[kind]))
            if keys != expected_keys:
                fail(f"{kind}.ids", dict(missing=sorted(expected_keys - keys)[:10], extra=sorted(keys - expected_keys)[:10]))
            expected = expected_counts.get(kind, collections.Counter(key[:2] for key in expected_keys))
            source_counts = {key: c["examples"] for key, c in buckets.items()}
            observed.extend(dict(kind=kind, task=task, source=src, **c)
                            for (task, src), c in sorted(buckets.items()))
            if source_counts != expected:
                fail(f"{kind}.task_source_counts", filename)
            if over[max_len]:
                fail(f"{kind}.over_max_len", len(over[max_len]))
            reports[kind] = dict(
                **{k: nums[k] for k in ("examples", "tokens", "model_tokens", "mask_checked", "collated", "labels",
                                         "cue_examples", "provenance_ok",
                                         "repaired", "branch_parents_ok")},
                by_task_source=[dict(task=t, source=s, count=n) for (t, s), n in sorted(source_counts.items())],
                boxes=boxes, cue_first_ids=cues, length=distribution(lengths),
                over_max_len={n: dict(count=len(examples), examples=examples) for n, examples in over.items()},
            )
    if observed != manifest["counts"]:
        fail("manifest_counts", "task, source and example type")
    if {k: sum(r.get(k, 0) for r in observed) for k in manifest["totals"]} != manifest["totals"]:
        fail("manifest_totals", "examples, tokens and model tokens")
    combined = hashlib.sha256()
    for filename in KINDS.values():
        with (out / filename).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                combined.update(block)
    if sha256(out / "train.jsonl") != combined.hexdigest():
        fail("combined_training_file", "train.jsonl")
    for name, expected_hash in manifest["outputs"].items():
        if not (out / name).is_file() or sha256(out / name) != expected_hash:
            fail("output_hash", name)
    return dict(
        ok=not issues, max_len=max_len, tokenizer=dict(path=str(base), sha256=tok_hash),
        files=reports, failures=dict(issues), first_failures=dict(first),
        contamination={name: dict(eval_items=n, hits=hit_counts[name], examples=len(hit_examples[name]))
                       for name, n in sorted(index.counts.items())},
        contamination_hits=hits,
        para_whitelist=dict(path=str(whitelist_path), patterns=len(whitelist), sha256=sha256(whitelist_path)),
        accepted_residuals=sum(h["accepted"] for h in hits),
        unused_acceptances=[reviews[key] for key in sorted(reviews.keys() - matched_reviews)],
        manual_exclusions=manifest.get("manual_exclusions"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    exp = commands.add_parser("export")
    exp.add_argument("out", type=Path)
    exp.add_argument("predictions", nargs="*")
    exp.add_argument("--from-manifest", type=Path)
    chk = commands.add_parser("check")
    res = commands.add_parser("residual", help="Print residual pairs as JSONL for review")
    for cmd in (chk, res):
        cmd.add_argument("out", type=Path)
        cmd.add_argument("--max-len", "--max_len", required=True, type=int)
        cmd.add_argument("--base-model", type=Path)
        cmd.add_argument("--selection-reference", type=Path, help="Unfiltered draft selection_ids.jsonl")
    chk.add_argument("--accepted", required=True, type=Path, help="Reviewed residual pairs as JSONL")
    chk.add_argument("--compare-max-len", type=int, action="append", default=[])
    chk.add_argument("--verification-dir", type=Path, help="Write residuals here instead of OUT_DIR/_verification")
    chk.add_argument("--report", type=Path, help="Write the full JSON report to a new file and print a summary")
    a = ap.parse_args()
    try:
        if a.command == "export":
            if a.from_manifest and a.predictions:
                ap.error("--from-manifest supplies the prediction files")
            replay = json.loads(a.from_manifest.read_text()) if a.from_manifest else None
            export(a.out.absolute(), a.predictions, replay)
            return 0
        limits = a.compare_max_len if a.command == "check" else ()
        if min([a.max_len, *limits]) <= 0:
            ap.error("Maximum lengths must be positive")
        result = check(a.out.absolute(), a.max_len, a.base_model, compare_lengths=limits,
                       selection_reference=a.selection_reference, accepted=a.accepted if a.command == "check" else None)
        if a.command == "residual":
            for row in residual_rows(result["contamination_hits"], review=True):
                print(json.dumps(row, separators=(",", ":")))
            return 0 if not (result["failures"].keys() - {"contamination"}) else 1
        verification = a.verification_dir or a.out / "_verification"
        verification.mkdir(parents=True, exist_ok=True)
        residual_path = verification / "contam_residual.jsonl"
        write_rows(residual_path, residual_rows(result["contamination_hits"]))
        result["residual_path"] = str(residual_path)
        if a.report:
            write_json(a.report, result)
            result = dict(result, contamination_hits=len(result["contamination_hits"]), report=str(a.report))
            for r in result["files"].values():
                for limit in r["over_max_len"].values():
                    limit.pop("examples")
        print(json.dumps(result, indent=1), flush=True)
        return 0 if result["ok"] else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"{a.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
