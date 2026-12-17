"""Receipt-backed readers and authorship for the frozen release text audit.

Authorship evidence refers to the internal history and is shipped as data
in docs/text_provenance.md. Builder imports are read from the release tree.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
import re

from analysis.exp02 import release_text_provenance as p
from analysis.exp02.release_text_imports import BuilderImports

AMI = "rtstream/data/ami_fillers.json:fillers"
BANK = "rtstream/collision_forms_v1.json:"
PANEL = "analysis/exp02/collision_panel.py:"
CHECKIN = "analysis/exp02/checkin_p2_build.py:cue_templates"
P2 = "rtstream/p2_build.py:"
ITEMS = "smodel/interact/items.py:"
PARA = "smodel/sb_general.py:"
TEACHER = "rtstream/teacher.py:"
POOL = "subsets/wordings/pools/"
EVAL_WORDINGS = "runs/timing/build3/wordings_r2/frozen/wordings_v3.json"
WAIT_TRAIN = "runs/rt_p3/wait_scale2/train_cues.json"
ACK_FILE = "runs/timing/build3/step5_dev/ack_phrases.json"
UNCLEAR = "our code (author unclear)"
OPEN = "open-model text"

# Commit timestamps and authorship evidence from the internal audit.
FROZEN_COMMITS = {
    '1ec9b95': ('2026-11-08T13:06:55+01:00', p.CLAUDE, 'Claude (commit trailer 1ec9b95)'),
    '2a7cb31': ('2026-10-29T18:14:01+01:00', p.CLAUDE, 'Claude (commit trailer 2a7cb31)'),
    '45f51d6': ('2026-12-14T14:59:57+01:00', p.CLAUDE, 'Claude (commit trailer 45f51d6)'),
    '56e8456': ('2026-12-13T14:56:19+01:00', p.CODEX,
                'Codex (task log 20261213T133704Z-coll2, merge 56e8456); brief 42118a8 reviewed'),
    '58e39c2': ('2026-12-13T13:31:34+01:00', p.CODEX,
                'Codex (task log 20261213T121538Z-nullv2, merge 58e39c2); brief 9379561 reviewed'),
    '5a99ed2': ('2026-11-23T20:56:22+01:00', p.CLAUDE, 'Claude (commit trailer 5a99ed2)'),
    '6909e4f': ('2026-11-26T23:14:28+01:00', p.CLAUDE, 'Claude (commit trailer 6909e4f)'),
    '6f5a45c': ('2026-12-13T13:52:26+01:00', p.CLAUDE, 'Claude (commit trailer 6f5a45c)'),
    '7422a83': ('2026-11-19T18:01:25+01:00', p.CLAUDE, 'Claude (commit trailer 7422a83)'),
    '8a272cc': ('2026-11-25T15:27:47+01:00', p.CLAUDE, 'Claude (commit trailer 8a272cc)'),
    '9069f32': ('2026-11-26T22:55:48+01:00', p.CLAUDE, 'Claude (commit trailer 9069f32)'),
    '9d4797f': ('2026-11-27T17:21:01+01:00', p.CLAUDE, 'Claude (commit trailer 9d4797f)'),
    'a0f9bd3': ('2026-12-13T19:32:52+01:00', p.CODEX,
                'Codex (task log 20261213T181308Z-collfix2, merge a0f9bd3); brief 89791f7 reviewed'),
    'a5077cf': ('2026-12-14T21:44:31+01:00', p.CLAUDE, 'Claude (commit trailer a5077cf)'),
    'aa221bc': ('2026-12-13T20:08:20+01:00', p.CLAUDE, 'Claude (commit trailer aa221bc)'),
    'b4204e2': ('2026-10-20T21:21:37+02:00', p.CLAUDE, 'Claude (commit trailer b4204e2)'),
    'bf44057': ('2026-12-05T20:50:31+01:00', p.CLAUDE, 'Claude (commit trailer bf44057)'),
    'c0e35a5': ('2026-12-13T11:39:06+01:00', p.CODEX,
                'Codex (task log 20261213T101306Z-ckp2, merge c0e35a5); brief 8716d88 reviewed'),
    'c92789b': ('2026-11-19T21:55:48+01:00', p.CLAUDE, 'Claude (commit trailer c92789b)'),
    'cdefaf0': ('2026-10-29T14:30:34+01:00', p.CLAUDE, 'Claude (commit trailer cdefaf0)'),
    'd044992': ('2026-12-13T15:04:51+01:00', p.CODEX,
                'Codex (task log 20261213T135644Z-coll2b, merge d044992); brief 6303de2 reviewed'),
    'db18e23': ('2026-12-13T18:59:13+01:00', p.CODEX,
                'Codex (task log 20261213T172653Z-collfix, merge db18e23); brief aa56f05 reviewed'),
    'ddc2047': ('2026-12-15T05:12:01+01:00', p.CLAUDE, 'Claude (commit trailer ddc2047)'),
    'f19daa0': ('2026-12-15T09:48:18+01:00', p.CLAUDE, 'Claude (commit trailer f19daa0)'),
    'f7bd370': ('2026-12-14T23:46:00+01:00', p.CLAUDE, 'Claude (commit trailer f7bd370)'),
}

# The internal audit matched these code literals to quoted wording in the source briefs.
DICTATED_WORDING = {
    ('56e8456', 'analysis/exp02/collision_panel.py:BC', 'gotcha'): '42118a8',
    ('56e8456', 'analysis/exp02/collision_panel.py:BC', 'makes sense'): '42118a8',
    ('56e8456', 'analysis/exp02/collision_panel.py:BC', 'mhm, go on'): '42118a8',
    ('56e8456', 'analysis/exp02/collision_panel.py:BC', 'sure, sure'): '42118a8',
    ('56e8456', 'analysis/exp02/collision_panel.py:BC', 'uh-huh'): '42118a8',
    ('d044992', 'analysis/exp02/collision_panel.py:CONTINUE', 'right, continue'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:CONTINUE', 'thanks, keep going'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:FILLERS', 'ah, wait, {new} not {old}.'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:LEXICON', 'mm-hmm'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:LEXICON', 'okay'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:LEXICON', 'right'): '6303de2',
    ('d044992', 'analysis/exp02/collision_panel.py:LEXICON', 'yeah'): '6303de2',
    ('db18e23', 'rtstream/collision_forms_v1.json:train.stop', 'be quiet'): 'aa56f05',
    ('db18e23', 'rtstream/collision_forms_v1.json:train.stop', "don't respond"): 'aa56f05',
    ('db18e23', 'rtstream/collision_forms_v1.json:train.stop', 'stop'): 'aa56f05',
}

# Receipt-backed reads complement the static Python import scan. Prefixes select
# source families or a specific Python symbol.
READERS = {
    "rtstream/p2_build.py:episode": (P2 + "PROMPT", AMI),
    "rtstream/p2_build.py:make_spec": (P2 + "IRRELEVANT", P2 + "DETAIL", P2 + "FILLER_EVENT",
                                     P2 + "BACKCHANNEL_EVENT"),
    "rtstream/p2_build.py:alloc_sources": (ITEMS + "NULL_TRAIN",),
    "smodel/cf/event_groups.py:main": ("smodel/cf/event_groups.py:NULL_TRAIN", ITEMS + "CORR_TRAIN"),
    "rtstream/p3_eval_specs.py:items": ("smodel/cf/t7_groups.py:build", ITEMS + "NULL_TEST"),
    "rtstream/p2v2_specs.py:null_spec": (ITEMS + "NULL_TRAIN",),
    "rtstream/p2v2_specs.py:corr_spec": ("rtstream/p2v2_specs.py:CORR_TPL",),
    "analysis/exp02/timing_wait.py:supplement": (WAIT_TRAIN,),
    "analysis/exp02/timing_prepare.py:render": (P2 + "PROMPT", AMI),
    "analysis/exp02/timing_dagger.py:slice_context": (P2 + "PROMPT",),
    "smodel/sb_general.py:build_constraints": (PARA, p.IFEVAL_CODE + ":"),
    "analysis/exp02/timing_export.py:resume_pair": (TEACHER + "NULLACK", TEACHER + "CORR_DIRECT_CUE"),
    "rtstream/teacher.py:Teacher.prompt": (TEACHER + "REVISE", TEACHER + "CORR_DIRECT_CUE"),
    "rtstream/p3_wait_pilot.py:checkin_candidates": ("rtstream/p3_wait_pilot.py:CHECKIN_EXAMPLES",),
    "analysis/exp02/collision_specs.py:event": (BANK + "train.", BANK + "prefixes"),
    "analysis/exp02/collision_specs.py:gate_specs": (BANK + "heldout.", BANK + "prefixes"),
    "analysis/exp02/collision_panel.py:make_specs": tuple(PANEL + s for s in (
        "BC", "CORRECTIONS", "DETAIL", "DOLLY", "ADDITIONS", "bases", "make_specs")),
    "analysis/exp02/collision_panel.py:additions": tuple(PANEL + s for s in ("LEXICON", "FILLERS", "CONTINUE")),
    "analysis/exp02/build3_collision.py:substitute_bank": (POOL + "wordings_v4.json", POOL + "confirm_pool.json",
                                                          "analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES"),
    "analysis/exp02/build3_collision.py:resume_prompts": (POOL + "wordings_v4.json", POOL + "confirm_pool.json",
                                                          "analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES"),
    "analysis/exp02/build3_regen.py:build_partners": (POOL + "wordings_v4.json",),
    "analysis/exp02/build3_regen.py:fix_spec": (TEACHER + "UPTAKE_CUE",),
    "analysis/exp02/build3_checkin.py:cue_pool": (POOL + "wordings_v4.json",),
    "analysis/exp02/build3_checkin.py:insert_ack": (ACK_FILE,),
    "analysis/exp02/checkin_p2_build.py:split_cues": (CHECKIN, WAIT_TRAIN),
    "analysis/exp02/build3_suites.py:wait_specs": (EVAL_WORDINGS,),
    "analysis/exp02/build3_suites.py:collision_specs": (EVAL_WORDINGS, BANK + "prefixes",
                                                       PANEL + "DETAIL", PANEL + "DOLLY", PANEL + "bases"),
    "analysis/exp02/build3_uptake.py:eval_confirm": (POOL + "confirm_pool.json",),
    "analysis/exp02/build3_additions.py:eval_suite": ("manifests/eval/heldout_additions.json",),
    "rtstream/p3_final_specs.py:wait": (POOL + "wait_cues_eval.json",),
    "rtstream/p3_null_remarks.py:build": (POOL + "null_remarks_heldout.json",),
    "analysis/exp02/null_v2_wording.py:prepare": ("analysis/exp02/null_v2_wording.py:PHRASES",),
    "analysis/exp02/ood_remarks.py:main": (POOL + "unseen_remarks.json",),
}

ASSEMBLERS = {
    "BT arm_S/": ("analysis/exp02/p3v3_mix_export.py:write_arm", "analysis/exp02/timing_export.py:run"),
    "N1d assembly": ("analysis/exp02/timing_b38_labels.py:build",),
    "Guard assembly": ("smodel/joint_head_data.py:prepare", "smodel/joint_head_checkin.py:build",
                       "scripts/data/export_hf_b3_guard.py:write_timing"),
    "B3 assembly": ("analysis/exp02/build3_build.py:build",),
}


EPISODE = "rtstream/p2_build.py:episode"
P2_SPEC = "rtstream/p2_build.py:make_spec"
TEACH = "rtstream/teacher.py:Teacher.prompt"
DOLLY = "smodel/sb_general.py:build_constraints"
TIMING = "analysis/exp02/timing_prepare.py:render"
WAIT_SELECT = "analysis/exp02/timing_wait.py:supplement"
P2_CUES = "analysis/exp02/checkin_p2_build.py:split_cues"
CHECKIN_EXAMPLES = "rtstream/p3_wait_pilot.py:checkin_candidates"
TRAIN_BANK = "analysis/exp02/collision_specs.py:event"
SUBSTITUTE = "analysis/exp02/build3_collision.py:substitute_bank"
FIX = "analysis/exp02/build3_regen.py:fix_spec"

# Each tuple gives the source's availability at day precision and the receipt for that bound.
# Dates apply to the underlying artifact, including when a release path is a verbatim copy.
ARTIFACTS = {
    ACK_FILE: ("2026-12-14", "Approved phrase hash and per-row assignment receipt"),
    EVAL_WORDINGS: ("2026-12-14", "Original held-out Qwen3-8B pools pinned in the B3 suite manifest"),
    POOL + "wordings_v4.json": ("2026-12-14", "Qwen3-8B pool documented in docs/exp02/build3_wordings_result.md"),
    POOL + "confirm_pool.json": ("2026-12-15", "run3/confirm_pool_r3/confirm_pool.json; reviewed final pool"),
    POOL + "null_remarks_heldout.json": ("2026-12-06", "Frozen null_remarks_checked pool and accompanying specs"),
    POOL + "unseen_remarks.json": ("2026-12-06", "Frozen ood_probes/p1_release pool and accompanying specs"),
    POOL + "wait_cues_eval.json": ("2026-12-06", "Frozen final_tests cue pool and accompanying specs"),
    "manifests/eval/heldout_additions.json": ("2026-12-15", "run3/eval_suite_r3/manifest.json"),
    p.IFEVAL_CODE: ("2026-11-08", "1ec9b95; imported lm-eval IFEval registry and options"),
}

BT_MANIFEST = "runs/timing/b30/export_bt4/arm_S/manifest.json"
BT_LOG = "runs/timing/b30/gpujob3/runs/rt_p3/run_record_p3.md"
N1_LOG = "runs/timing/b38/logs/n1d_chain.out"
N1_RECEIPT = "runs/timing/b38/N1d/labels_report.json"
GUARD_RECEIPT = "runs/timing/b36/mix/mix.json"
B3_ROOT = "runs/timing/build3/fix_dev/run3"
B3_REPORT = B3_ROOT + "/build_cf/report.json"
B3_LOG = B3_ROOT + "/build_cf_logs/build/host.jsonl"
COLLISION_EFFECTIVE = "runs/timing/collision/fix/regen/effective.jsonl"
COLLISION_EFFECTIVE_SHA = "1f871e50905b078ebc2b74f4a4e0c545734c115a7f1f1fc6d4d298dc31dea384"
COLLISION_PLAN = "runs/timing/collision/fix/plan_v2b/manifest.json"
COLLISION_PLAN_BUILDER = "analysis/exp02/collision_fix.py:inventory_v2"
SUITES = "runs/timing/build3/suites/manifest.json"


@lru_cache(maxsize=None)
def commit_time(commit):
    evidence = FROZEN_COMMITS.get(commit[:7])
    date = evidence[0] if evidence else p.git("show", "-s", "--format=%cI", commit).strip()
    return datetime.fromisoformat(date).timestamp()


def day(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()


def stamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def generic_form(text):
    return p.no_arrival_punctuation(p.normalize(text)).casefold()


def source_evidence(entry):
    source, commit = entry.source, entry.commit
    if source.startswith("analysis/exp02/collision_stub.py:"):
        # The function header changed in the repair merge. Attribute the original literal lines.
        index = int(entry.id.rsplit(".", 1)[-1])
        commit = "db18e23" if entry.side == "assistant" and index <= 2 else "a0f9bd3"
    path = source.split(":", 1)[0]
    if source == AMI:
        return entry, stamp(commit_time(commit)), "AMI annotations 1.7; rtstream/arrival.py:_fillers; 7422a83", entry.author_class
    if path == p.IFEVAL_CODE:
        return entry, *ARTIFACTS[path], p.IFEVAL
    if source in ARTIFACTS and entry.author_class not in {p.CLAUDE, p.CODEX}:
        when, evidence = ARTIFACTS[source]
        return entry, when, evidence, entry.author_class
    if source.startswith("runs/rt_p3/"):
        return entry, "2026-12-06", "Qwen3 wait-cue generation; frozen train_cues.json", entry.author_class
    if not commit:
        return entry, "", "Corpus or model evidence in the recurring-text audit", entry.author_class
    if historical := FROZEN_COMMITS.get(commit[:7]):
        _, author, evidence = historical
    else:
        author, evidence = UNCLEAR, f"Release checkout commit {commit[:7]}"
    if brief := DICTATED_WORDING.get((commit[:7], source, entry.text)):
        author = p.CLAUDE
        evidence = f"Claude (commit trailer {brief}); wording supplied by brief; implementation {commit[:7]}"
    if entry.author_class in {p.CLAUDE, p.CODEX}:
        entry = p.replace(entry, author_class=author)
    when = stamp(commit_time(commit))
    if source in ARTIFACTS:
        available, receipt = ARTIFACTS[source]
        when = max(when, available)
        evidence += "; " + receipt
    return p.replace(entry, commit=commit), when, evidence, author


def timestamp(text):
    return datetime.fromisoformat(re.search(r"2026-\d\d-\d\dT\d\d:\d\d:\d\dZ", text)[0]).timestamp()


@dataclass(frozen=True)
class Stage:
    name: str
    time: float
    receipt: str
    readers: tuple
    precision: str = "upper bound"


class Gate:
    def __init__(self, storage, entries, bt_receipts, rollout_receipts):
        self.stages = {}
        self.reads = {}
        self.bt_receipts = bt_receipts
        self.rollout_receipts = rollout_receipts
        self.imports = BuilderImports(p.ROOT)
        self.entry_info = {}
        changes = defaultdict(list)
        self.entries = {}
        self.wording_author = {}
        self.groups = {}
        for entry in entries:
            revised, when, evidence, author = source_evidence(entry)
            self.entries[entry.id] = revised
            self.wording_author[entry.id] = author
            self.entry_info[entry.id] = (datetime.fromisoformat(when).timestamp() if "T" in when else
                                         day(when) if when else None, evidence)
            if entry.author_class != revised.author_class:
                changes[entry.source, entry.side, entry.author_class, revised.author_class, evidence].append(entry.id)
            self.groups[entry.id] = (entry.side, generic_form(entry.text))
        self.changes = [dict(source=source, side=side, before=before, after=after, evidence=evidence,
                             inventory_ids=ids)
                        for (source, side, before, after, evidence), ids in changes.items()]
        # These inventory entries describe forms the builder filters out of its pools.
        self.importable_sources = {entry.source for entry in self.entries.values()
                                   if entry.kind not in {"confirm_dropped", "confirm_eval_reserved",
                                                         "confirm_train_removed"}}
        sources = defaultdict(set)
        for key, group in self.groups.items():
            sources[group].add(self.entries[key].source)
        self.duplicates = {group for group, values in sources.items() if len(values) > 1}
        self.bt = timestamp(next(line for line in (storage / BT_LOG).read_text().splitlines()
                                 if "b30_sft_bt start" in line))
        rollout_logs = {
            "b34": ("runs/timing/b31/gpujob3/runs/rt_p3/run_record_p3.md", " b31_roll_bt"),
            "b35/roll": ("runs/timing/b35/roll/gpujob3/runs/rt_p3/run_record_p3.md", " b35r_roll_bt"),
        }
        self.rollout_bounds = {}
        for collection, (receipt, name) in rollout_logs.items():
            matching = [line for line in (storage / receipt).read_text().splitlines() if name in line and " end " in line]
            if matching:
                self.rollout_bounds[collection] = timestamp(matching[-1]), receipt
            else:
                self.rollout_bounds[collection] = day("2026-12-11"), "runs/timing/b34/report.md"
        self.n1 = timestamp((storage / N1_LOG).read_text().splitlines()[0])
        with (storage / B3_LOG).open() as stream:
            b3_start = json.loads(stream.readline())["at"]
        self.b3 = commit_time("f19daa0")
        # The manifest's git_commit is the code snapshot. The result commit records the completed build.
        self.suites = commit_time("45f51d6")
        self.checkin = commit_time("6f5a45c")
        self.bank = self.read_bank(storage)
        self.eval_edits = {}
        for folder, source in (
            ("eval_confirm_r3", POOL + "confirm_pool.json"),
            ("eval_suite_r3", "manifests/eval/heldout_additions.json"),
        ):
            root = storage / B3_ROOT / folder
            diff = root / "diff.jsonl"
            if p.digest(diff) != p.read_json(root / "manifest.json")["diff_sha256"]:
                raise ValueError(f"{folder} diff differs from the eval build receipt")
            self.eval_edits.update({item["id"]: (item["form"], source) for item in p.read_jsonl(diff)})
        if datetime.fromtimestamp(b3_start, timezone.utc).date() != datetime.fromtimestamp(self.b3, timezone.utc).date():
            raise ValueError("Build 3 completion receipt does not agree with the host log")
        manifest = p.read_json(storage / BT_MANIFEST)
        if manifest["outputs"]["train.jsonl"] != p.BT_SHA:
            raise ValueError("BT arm-S manifest does not pin the audited train rows")
        if p.read_json(storage / N1_RECEIPT)["training"]["data_sha256"] != p.N1_SHA:
            raise ValueError("N1d label receipt does not pin the audited mix")
        if p.read_json(storage / GUARD_RECEIPT)["guard_sha256"] != p.GUARD_SHA:
            raise ValueError("B36 guard receipt does not pin the released rows")
        self.add("N1d assembly", self.n1, N1_RECEIPT + " and " + N1_LOG, ())
        self.add("Guard assembly", day("2026-12-13"), GUARD_RECEIPT + " and runs/timing/b36/summary.md", ())
        self.add("B3 assembly", self.b3, B3_REPORT + " and " + B3_LOG + " (completion recorded at f19daa0)", ())
        self.add("Collision v2b training specs", commit_time("aa221bc"),
                 COLLISION_PLAN + " (6988ab5, aa221bc) and " + COLLISION_EFFECTIVE, (COLLISION_PLAN_BUILDER,))

    @staticmethod
    @lru_cache(maxsize=2)
    def read_bank(storage):
        path = storage / COLLISION_EFFECTIVE
        if p.digest(path) != COLLISION_EFFECTIVE_SHA:
            raise ValueError("Collision bank effective specs differ from the build pin")
        return {spec["id"]: spec["events"][0]["text"] for spec in p.read_jsonl(path)}

    def add(self, name, when, receipt, readers):
        if name not in self.stages:
            self.stages[name] = Stage(name, when, receipt, tuple(readers))
            self.reads[name] = tuple(dict.fromkeys(source for reader in readers
                                                   for source in READERS.get(reader, ())))
        return name

    @lru_cache(maxsize=None)
    def imported_reads(self, reader):
        explicit = READERS.get(reader, ())
        return tuple(sorted(source for source in self.imports.references(reader) & self.importable_sources
                            if not source.startswith(explicit)))

    @lru_cache(maxsize=None)
    def stage_imports(self, stage):
        return frozenset(source for reader in self.stages[stage].readers for source in self.imported_reads(reader))

    def bt_profile(self, info, branch):
        source, task = (info[key] for key in ("source", "task"))
        if source == "chat":
            readers = [DOLLY] if task == "chat_dolly_con" else []
        elif source in {"old_p2", "new_p2v2"}:
            readers = [EPISODE, P2_SPEC, TEACH]
            if task == "null" and source == "new_p2v2":
                readers += ["rtstream/p2v2_specs.py:null_spec"]
            if source == "old_p2" and task in {"null", "corr"}:
                readers += ["rtstream/p2_build.py:alloc_sources", "smodel/cf/event_groups.py:main"]
            elif source == "new_p2v2" and task == "corr":
                readers += ["rtstream/p2v2_specs.py:corr_spec"]
            if task == "dolly":
                readers += [DOLLY]
            if info.get("repaired") or info.get("override") or task in {"corr", "null"}:
                readers += ["analysis/exp02/timing_export.py:resume_pair"]
        else:
            raise ValueError(f"Unmapped BT arm-S source {source}")
        return self.add(f"BT arm_S/{source}/{task}/{'branch' if branch else 'direct'}", self.bt, BT_MANIFEST, readers)

    def training(self, row):
        meta = row.lineage_meta
        parent = meta.get("bt")
        stage = []
        pick = []
        if parent:
            stage.append(self.bt_profile(parent, meta["branch"]))
        elif row.kind == "rollout":
            collection, info = self.rollout_receipts[row.id]
            readers = [TIMING, P2_SPEC, TEACH]
            task = info.get("task")
            pick.extend(spec_assignments(info, task))
            if task == "dolly":
                readers += [DOLLY]
            if task == "null":
                readers += ["rtstream/p2v2_specs.py:null_spec"]
            if task == "corr":
                readers += ["rtstream/p2v2_specs.py:corr_spec"]
            when, receipt = self.rollout_bounds[collection]
            stage.append(self.add(f"Rollout/{collection}/{task}", when,
                                  f"runs/timing/{collection}/collect.json and {receipt}", readers))
        if row.dataset == "B3":
            part = meta.get("part") or meta.get("block", "").removeprefix("build_b2/")
            probe = "stop" if part == "stop_cont" else meta.get("probe")
            form = meta.get("form")
            if part in {"bank", "partner", "resume", "stop_cont"}:
                stage.append("Collision v2b training specs")
                readers = [EPISODE, TEACH, TRAIN_BANK]
                if part == "partner":
                    readers += ["analysis/exp02/build3_regen.py:build_partners"]
                elif part == "resume":
                    readers += ["analysis/exp02/build3_collision.py:resume_prompts"]
                elif form and probe not in {"addition", "correction", "new_question"}:
                    readers += [SUBSTITUTE]
                if part in {"bank", "partner", "resume"} and probe in {"addition", "correction", "new_question"}:
                    readers += [FIX]
                stage.append(self.add(f"B3 {part}/{probe or 'stop'}/{'substitution' if form else 'inherited'}",
                                      self.b3, B3_REPORT, readers))
                if form:
                    if probe == "confirm":
                        source = ("analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES" if "{value}" in form else
                                  POOL + "confirm_pool.json")
                    else:
                        source = POOL + "wordings_v4.json"
                    pick.append(("user", form, (source,)))
                elif part in {"bank", "stop_cont"}:
                    text = self.bank[row.id.removesuffix("#stop_cont")]
                    pick.append(("user", text, (BANK + "train." + probe,)))
            elif part in {"checkin", "rule_A", "twin", "after", "null", "wait_checkin", "twin_wc", "b2"}:
                readers = [EPISODE, TEACH]
                if part in {"checkin", "rule_A", "twin", "wait_checkin", "twin_wc", "b2"}:
                    readers += [DOLLY, WAIT_SELECT, CHECKIN_EXAMPLES]
                if part == "twin":
                    readers += [P2_CUES]
                if part == "null":
                    readers += ["rtstream/p2v2_specs.py:null_spec"]
                if part in {"wait_checkin", "twin_wc", "b2"}:
                    readers += ["analysis/exp02/build3_checkin.py:cue_pool"]
                if row.ack:
                    readers += ["analysis/exp02/build3_checkin.py:insert_ack"]
                    pick.append(("assistant", row.ack, (ACK_FILE,)))
                if part != "twin" and meta.get("cue"):
                    source = WAIT_TRAIN if part == "rule_A" else POOL + "wordings_v4.json"
                    pick.append(("user", meta["cue"], (source,)))
                inherited = part in {"checkin", "rule_A", "twin", "after", "null"}
                when = self.checkin if inherited else self.b3
                receipt = "runs/timing/checkin_p2/build_b2/manifest.json (6f5a45c)" if inherited else B3_REPORT
                stage.append(self.add(f"B3 {part}" + (" with assigned ack" if row.ack else ""), when, receipt, readers))
            elif not stage:
                raise ValueError(f"Unmapped B3 training block {part}")
            stage.append("B3 assembly")
        elif row.dataset == "N1d160":
            stage.append("N1d assembly")
        elif row.dataset == "Guard":
            stage.append("Guard assembly")
        if not parent and not any(self.reads[name] or self.stage_imports(name) for name in stage):
            raise ValueError(f"Missing content lineage for {row.dataset}/{row.kind}")
        spec = self.bt_receipts.get(row.ref) if parent else None
        if spec:
            pick.extend(spec_assignments(spec, parent["task"]))
        return tuple(stage), pick

    def evaluation(self, key, category, spec):
        subset, split, sid = key
        readers = []
        picks = spec_assignments(spec, spec.get("task"))
        when, receipt = day("2026-12-07"), "runs/rt_p3/eval_specs/specs.jsonl; B18 timing label inputs"
        if split == "collision_gate":
            when, receipt = day("2026-12-14"), "runs/timing/collision/fix/gate_n1d160/specs.jsonl"
            readers = ["analysis/exp02/collision_panel.py:make_specs"]
            if sid.startswith("held/"):
                readers += ["analysis/exp02/collision_specs.py:gate_specs"]
            elif spec.get("probe") in {"lexicon_backchannel", "continue_request", "filler_correction"}:
                readers += ["analysis/exp02/collision_panel.py:additions"]
            if sid.startswith("held/") or spec.get("probe") == "lexicon_backchannel":
                source = BANK + "heldout." + spec["probe"] if sid.startswith("held/") else PANEL + "LEXICON"
                for event in spec["events"]:
                    picks.append(("user", event["text"], (source,)))
                    if spec.get("rubric") == event["text"]:
                        picks.append(("eval_rubric", event["text"], (source,)))
        elif split == "collision_c":
            when, receipt = self.b3, B3_ROOT + "/eval_suite_r3/manifest.json and " + SUITES
            readers = ["analysis/exp02/build3_suites.py:collision_specs"]
            probe = spec.get("probe")
            if probe == "confirm":
                readers += ["analysis/exp02/build3_uptake.py:eval_confirm"]
            if probe == "addition":
                readers += ["analysis/exp02/build3_additions.py:eval_suite"]
            if sid in self.eval_edits:
                text, source = self.eval_edits[sid]
                pick_sides = ("user", "eval_rubric") if probe != "correction" else ("user",)
                picks.extend((side, text, (source,)) for side in pick_sides)
        elif split == "wait_c":
            when, receipt = self.suites, SUITES
            readers = ["analysis/exp02/build3_suites.py:wait_specs"]
            if category == "context":
                readers += [TIMING]
        elif split in {"wait_a", "wait_b"}:
            readers = ["rtstream/p3_final_specs.py:wait"]
            receipt = "runs/rt_p3/final_tests/specs_wait*.jsonl"
        elif split == "null_heldout":
            readers = ["rtstream/p3_null_remarks.py:build"]
            receipt = "runs/rt_p3/null_remarks_checked/specs_null_heldout.jsonl"
        elif split == "unseen_remarks":
            readers = ["analysis/exp02/ood_remarks.py:main"]
            receipt = "runs/rt_p3/ood_probes/p1_release/specs_null_p1.jsonl"
        elif split.startswith("timing_"):
            readers = [TIMING, P2_SPEC]
            if split in {"timing_corr", "timing_null"}:
                readers += ["rtstream/p3_eval_specs.py:items"]
        elif split == "v2":
            when, receipt = commit_time("bf44057"), "runs/dolly_v2/specs/specs.jsonl (bf44057)"
        elif category != "sheet":
            raise ValueError(f"Unmapped eval split {split}")
        if subset == "dolly":
            readers += [DOLLY]
        variant = "held" if sid.startswith("held/") else "panel"
        probe = spec.get("probe", "")
        return (self.add(f"Eval/{subset}/{split}/{category}/{variant}/{probe}", when, receipt, readers),), picks

    @lru_cache(maxsize=None)
    def allowed(self, key, stages):
        entry = self.entries[key]
        when, _ = self.entry_info[key]
        if when is None:
            return False
        return any(when < self.stages[stage].time and
                   (entry.source.startswith(self.reads[stage]) or entry.source in self.stage_imports(stage))
                   for stage in stages)

    def choose(self, hits, stages, picks, *, fields=(), matcher=None):
        hits = {key for key in hits if self.allowed(key, stages)}
        if matcher and picks:
            by_side = dict(fields)
            for side, text, preferred in picks:
                # The receipt can recover an arrival-rendered form after punctuation or case changed.
                # Require the full receipt surface in the decoded track before crediting it.
                surface = generic_form(text)
                if surface and any(surface in generic_form(value) for value in by_side.get(side, ())):
                    hits.update(key for key in matcher.find(side, text) if self.allowed(key, stages)
                                and self.entries[key].source.startswith(preferred))
        grouped = defaultdict(set)
        for key in hits:
            if self.groups[key] in self.duplicates:
                grouped[self.groups[key]].add(key)
        ambiguous = set()
        for (side, surface), keys in grouped.items():
            sources = {self.entries[key].source for key in keys}
            if len(sources) < 2:
                continue
            chosen = None
            for pick_side, text, preferred in picks:
                if pick_side == side and generic_form(text) == surface:
                    chosen = next((s for prefix in preferred for s in sorted(sources) if s.startswith(prefix)), None)
                    if chosen:
                        break
            if chosen is None:
                chosen = self.entries[min(keys, key=lambda k: (self.entry_info[k][0], self.entries[k].source))].source
                ambiguous.add((side, tuple(sorted(sources)), chosen))
            hits.difference_update(key for key in keys if self.entries[key].source != chosen)
        return hits, ambiguous


def spec_assignments(spec, task):
    result = []
    for event in spec.get("events", ()):
        if not isinstance(event.get("text"), str):
            continue
        name = event.get("label", event.get("kind"))
        if name in {"backchannel", "filler", "irrelevant"}:
            result.append(("user", event["text"], (P2 + name.upper() + ("_EVENT" if name != "irrelevant" else ""),)))
    if detail := spec.get("detail_text"):
        result.append(("user", detail, (P2 + "DETAIL",)))
    # event_text also occurs in evaluator specs. A labelled event is stronger than its surface.
    if task == "null" and not result and spec.get("event_text"):
        result.append(("user", spec["event_text"], (ITEMS + "NULL_TRAIN",)))
    return result
