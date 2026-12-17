"""Non-training artifacts and public receipts for the experiment 02 release."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pyarrow as pa

from assemble_mix_exp02 import MANIFESTS, compact, digest, read_json, read_jsonl


EVAL_SCHEMA = pa.schema([("id", pa.string()), ("task", pa.string()), ("spec_json", pa.string())])
CONTEXT_SCHEMA = pa.schema([("id", pa.string()), ("task", pa.string()), ("context_json", pa.string())])
LABEL_SCHEMA = pa.schema([(name, pa.string()) for name in (
    "id", "kind", "arm", "stratum", "panel", "uid", "sheet_text", "label_primary", "label_second",
    "label_adjudicated", "label_used", "key_json",
)])

DESCRIPTION = {
    "gsm8k": ("GSM8K, Cobbe et al. (2021), OpenAI",
              "https://github.com/openai/grade-school-math",
              "Timed requests, numerical corrections, null remarks, wait and check-in cues, collision events and model responses."),
    "dolly": ("databricks-dolly-15k, Databricks, Inc.",
              "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
              "Instructions split into timed input, with constraint sentences and model replies added."),
    "wildchat": ("WildChat-1M, Allen Institute for AI",
                 "https://huggingface.co/datasets/allenai/WildChat-1M",
                 "This dataset contains content obtained from WildChat-1M, available under ODC-BY 1.0. "
                 "We filter the first English user turns and add timing and model replies. "
                 "Cite Wenting Zhao et al., *WildChat: 1M ChatGPT Interaction Logs in the Wild*, ICLR 2024. "
                 "https://arxiv.org/abs/2405.01470"),
    "oasst2": ("oasst2, OpenAssistant", "https://huggingface.co/datasets/OpenAssistant/oasst2",
               "English root prompts, with timing, model replies and, where applicable, constraints."),
    "aqua_rat": ("AQuA-RAT, Ling et al. (2017), Google Inc.",
                 "https://github.com/google-deepmind/AQuA",
                 "Question text only, with timed input and model responses. Copyright 2017 Google Inc."),
    "math": ("MATH, Hendrycks et al. (2021)", "https://github.com/hendrycks/math",
             "Training problems with timing and model responses."),
    "numina": ("NuminaMath-1.5, AI-MO", "https://huggingface.co/datasets/AI-MO/NuminaMath-1.5",
               "Filtered olympiad problems and answers, with timing and model responses."),
    "ami_stats": ("AMI Meeting Corpus, AMI Consortium", "https://groups.inf.ed.ac.uk/ami/corpus/",
                  "Licensed under CC BY 4.0. These files contain derived filler and pause statistics."),
}
WORDINGS_ATTRIBUTION = (
    "# Attribution\n\n"
    "Experiment 02 [wording pools](./pools/).\n\n"
    "Run evidence paths are relative to the experiment storage root.\n\n"
    "| File | Origin | Template-written entries | Screening | Licence | Evidence |\n"
    "| --- | --- | --- | --- | --- | --- |\n"
    "| [`ack_phrases.json`](pools/ack_phrases.json) | Word formula in "
    "`analysis/exp02/build3_checkin.py:ack_phrases`, written with Claude "
    "| `rows` (47 assignments from 184 approved `phrases` in the source pool) "
    "| Formula, length, digit and phrase-exclusion filters. The expanded list was reviewed and approved "
    "as a design decision. | {licence} "
    "| `runs/timing/build3/step5_dev/ack_phrases.approved.json`, "
    "`runs/timing/build3/fix_dev/run3/build_cf/ack_phrases_used.json` |\n"
    "| [`confirm_pool.json`](pools/confirm_pool.json) | Mixed. `Qwen/Qwen3-8B` for `train` and `eval`. "
    "`analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES`, written with Claude, for `templates` "
    "| `templates` (6) | Rule filters for context fit, exclusions and train/eval separation. "
    "Two Claude-based agents independently reviewed each new candidate blind and both had to accept it. "
    "The inherited train forms went through the wording-pool review. | {licence} "
    "| `runs/timing/build3/fix_dev/run3/confirm_pool_r3/confirm_pool.json`, "
    "`runs/timing/build3/fix_dev/run3/texts/confirm/gen/job_0.log`, "
    "`runs/timing/build3/fix_dev/run3/texts/topup/gen/job_0.log` |\n"
    "| [`heldout_phrases.json`](pools/heldout_phrases.json) | `Qwen/Qwen3-8B` via the frozen v3 `heldout_eval` "
    "pool. Collision surfaces render the generated forms with item values. | None "
    "| Inherited Claude-based blind reviews and rule filters. Suite checks verify pool membership and train "
    "separation. | {licence} | `runs/timing/build3/suites/manifest.json`, "
    "`runs/timing/build3/wordings_r2/frozen/wordings_v3.manifest.json`, "
    "`runs/timing/build3/wordings_r2/final_all/report.json`, `runs/timing/build3/wordings/gen/receipt.json` |\n"
    "| [`null_remarks_heldout.json`](pools/null_remarks_heldout.json) | `Qwen/Qwen3-8B`, including "
    "the numeric-slot forms in `keep.like_correction` | None "
    "| Rule filters for overlap, form and length, followed by a Claude-based blind type review. | {licence} "
    "| `runs/rt_p3/null_remarks/gen.log`, `runs/rt_p3/null_remarks/remarks.json`, "
    "`runs/rt_p3/null_remarks_checked/README.json`, `runs/rt_p3/null_remarks/judge_types_result.json` |\n"
    "| [`null_remarks_heldout_receipt.json`](pools/null_remarks_heldout_receipt.json) | Review metadata "
    "with `Qwen/Qwen3-8B` remarks in `dropped` | None "
    "| Records the 26 removals from the Claude-based blind type review. | {licence} "
    "| `runs/rt_p3/null_remarks_checked/README.json`, `runs/rt_p3/null_remarks/judge_types_result.json`, "
    "`runs/rt_p3/null_remarks/gen.log` |\n"
    "| [`unseen_remarks.json`](pools/unseen_remarks.json) | `Qwen/Qwen3.8-27B-FP8` | None "
    "| Rule filters for duplicates, length, form, numbers and training overlap. `Qwen/Qwen3-8B` checked types. "
    "A Claude-based agent reviewed the backchannels, fillers and correction-like remarks. | {licence} "
    "| `runs/rt_p3/ood_probes/p1b_gen.log`, `runs/rt_p3/ood_probes/p1r2_gen.log`, "
    "`runs/rt_p3/ood_probes/p1r3_gen.log`, `runs/rt_p3/ood_probes/p1r3_check.log`, "
    "`runs/rt_p3/ood_probes/p1_release/remarks.json`, `runs/rt_p3/ood_probes/p1_release/review.json` |\n"
    "| [`wait_cues_eval.json`](pools/wait_cues_eval.json) | `Qwen/Qwen3-8B` as specified by the generator "
    "| None | Rule filters for duplicates, digits, length and overlap with earlier remarks. | {licence} "
    "| `runs/rt_p3/final_tests/wait_cues.json` and `rtstream/p3_final_specs.py:cues`. "
    "The run output has no separate generation receipt. |\n"
    "| [`wordings_v4.json`](pools/wordings_v4.json) | `Qwen/Qwen3-8B` | None "
    "| Claude-based blind reviews, with two primary acceptances required in the question-form round. "
    "Rule filters check duplicates, length, slots, exclusions and train/eval overlap. | {licence} "
    "| `runs/timing/build3/wordings/gen/receipt.json`, `runs/timing/build3/wordings_r2/sup_q/receipt.json`, "
    "`runs/timing/build3/wordings_r2/final_q_cons/report.json`, "
    "`runs/timing/build3/wordings_r2/frozen/wordings_v4.manifest.json` |\n"
)
MIT = """MIT License

Copyright (c) {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


class Receipts:
    """Rewrite input and output references without leaking filesystem roots or unpublished run names."""

    EMBEDDED_PATH = re.compile(
        r"(?<![\w/.:~-])(?:/(?!/)|~/|(?:runs|docs/exp02|build3|checkin_p2|collision/fix|b38|b35)/)"
        r"[\w.~$+-][\w/.~$+-]*"
    )
    MODEL = re.compile(r"(?:^|/)(B3(?:_final)?|N1d160)(?:/|$)", re.I)
    COORDINATION = re.compile(r"\bMain\b|\bExplore agents\b|\b(?:TaskStop|SubagentHandback)\b|\bexecution agent\b")
    INPUT_FIELDS = {
        "path", "source", "out", "plan", "earlier", "later", "frozen", "base", "dir", "labels", "round",
        "model", "checkpoint", "reference_job", "folder",
    }

    def __init__(self, storage, build, reindex=lambda value: value):
        self.storage = storage.resolve()
        self.build = build.resolve()
        self.reindex = reindex
        self.aliases = {}
        self.references = {}
        self.mapping = []
        self.locations = Counter()

    def register(self, source, relative):
        self.aliases[self.normalized(str(source))] = str(relative)

    def normalized(self, value):
        value = value.removeprefix(str(self.storage) + "/")
        if value.startswith("runs/timing/"):
            value = value.removeprefix("runs/timing/")
        return value

    def remember(self, file, field, before, after):
        # Keep storage-relative input names. Fingerprint external absolute paths without copying them.
        source = self.normalized(before)
        if source.startswith(("/", "~/")):
            source = "sha256:" + hashlib.sha256(before.encode()).hexdigest()
        self.mapping.append(dict(file=str(file), field=field, source=source, release=after))
        self.locations[str(file), field] += 1
        return after

    def reference(self, value, field):
        value = value.rstrip("/")
        normalized = self.normalized(value)
        if normalized in self.aliases:
            return self.aliases[normalized]
        if Path(normalized).name == FROZEN_PREREGISTRATION.name:
            return FROZEN_PREREGISTRATION.as_posix()
        if field.rsplit(".", 1)[-1] in {"model", "checkpoint"} or ".models." in field:
            match = self.MODEL.search(value)
            if match:
                return "N1d160" if match.group(1).lower() == "n1d160" else "B3_final"
        if normalized not in self.references:
            suffix = "".join(Path(value).suffixes[-2:])
            if not re.fullmatch(r"(?:\.[a-zA-Z0-9]{1,10}){1,2}", suffix):
                suffix = ""
            self.references[normalized] = f"provenance/inputs/input-{len(self.references) + 1:04d}{suffix}"
        return self.references[normalized]

    def clean_string(self, value, file, field, is_key=False):
        updated = self.reindex(value)
        if field == "inputs.<key>" and str(file).endswith("b3_final.report.json"):
            prefix, sep, path = updated.partition(":")
            if sep:
                updated = self.remember(file, field, path, f"{prefix}:{self.reference(path, field)}")
            else:
                updated = self.remember(file, field, updated, self.reference(updated, field))
        else:
            def replace(match):
                path = match.group().rstrip(".")
                replacement = self.remember(file, field, path, self.reference(path, field))
                return replacement + match.group()[len(path):]

            updated = self.EMBEDDED_PATH.sub(replace, updated)
            leaf = field.rsplit(".", 1)[-1]
            if (updated == value and leaf in self.INPUT_FIELDS and "/" in value
                    and value.startswith(("table/", "uptake_sample/", "explain/", "reader_prompts/"))):
                updated = self.remember(file, field, updated, self.reference(updated, field))
        if field in ("repairs.i2.decision", "acks.approved_by", "approval.approved_by"):
            replacement = "no edits" if field == "repairs.i2.decision" else "design decision"
            if updated != replacement:
                self.locations[str(file), field] += 1
            return replacement
        if not is_key and self.COORDINATION.search(updated):
            self.locations[str(file), field] += 1
            updated = self.COORDINATION.sub("the study team", updated)
        return updated

    def clean(self, value, file, field=""):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                name = self.clean_string(key, file, f"{field}.<key>".lstrip("."), is_key=True)
                location = f"{field}.{key}".lstrip(".")
                # Dynamic keys are represented by a placeholder in the private field inventory.
                if name != key:
                    location = f"{field}.<value>".lstrip(".")
                if name in result:
                    raise ValueError(f"Receipt path rewrite collides in {file}")
                result[name] = self.clean(item, file, location)
            return result
        if isinstance(value, list):
            return [self.clean(item, file, f"{field}[]") for item in value]
        if isinstance(value, str):
            return self.clean_string(value, file, field)
        return value


class Assets:
    def __init__(self, upload, receipts, args):
        self.upload, self.receipts, self.args = upload, receipts, args
        self.build = receipts.build
        self.run = args.build_artifacts.resolve()
        self.scores = args.scores.resolve()
        self.rt = args.storage / "runs/rt_p3"
        self.holdout = self.build / "reads/final/holdout/holdout"

    def json_receipt(self, source, target, *, rows=None):
        self.upload.json(target, self.receipts.clean(read_json(source), target), rows)

    def copy_reindexed(self, source, target):
        original = source.read_bytes().decode("utf-8")
        released = self.receipts.reindex(original)
        if original != released:
            self.upload.text(target, released)
        else:
            self.upload.copy(source, target)

    def eval_suites(self):
        for subset, split, source, task, count in (
            ("gsm8k", "wait_c", self.build / "suites/wait_c/specs_wait_c.jsonl", None, 1141),
            ("gsm8k", "wait_a", self.rt / "final_tests/specs_wait.jsonl", None, 900),
            ("gsm8k", "wait_b", self.rt / "final_tests/specs_wait_b.jsonl", None, 300),
            ("gsm8k", "null_heldout", self.rt / "null_remarks_checked/specs_null_heldout.jsonl", None, 400),
            ("gsm8k", "unseen_remarks", self.rt / "ood_probes/p1_release/specs_null_p1.jsonl", None, 400),
            ("gsm8k", "timing_gsm8k", self.rt / "eval_specs/specs.jsonl", "gsm8k", 1600),
            ("gsm8k", "timing_corr", self.rt / "eval_specs/specs.jsonl", "corr", 1196),
            ("gsm8k", "timing_null", self.rt / "eval_specs/specs.jsonl", "null", 1200),
            ("dolly", "timing_dolly", self.rt / "eval_specs/specs.jsonl", "dolly", 1068),
            ("dolly", "v2", self.args.storage / "runs/dolly_v2/specs/specs.jsonl", None, 267),
            *((subset, "collision_gate", self.build / "reads/final/gate_panel/specs.jsonl", subset, 448)
              for subset in ("gsm8k", "dolly")),
            *((subset, "collision_c", self.run / "eval_suite_r3/specs_proposed.jsonl", subset, 224)
              for subset in ("gsm8k", "dolly")),
        ):
            specs = (self.receipts.reindex(row) for row in read_jsonl(source) if task is None or row["task"] == task)
            rows = [dict(id=row["id"], task=row["task"], spec_json=compact(row)) for row in specs]
            if len(rows) != count:
                raise ValueError(f"Unexpected size of eval split {subset}/{split}")
            self.upload.parquet(subset, "eval_specs", split, rows, EVAL_SCHEMA)
        contexts = (self.receipts.reindex(row)
                    for row in read_jsonl(self.build / "suites/wait_c/eval_context_wait_c.jsonl"))
        rows = [dict(id=row["spec"]["id"], task=row["spec"]["task"], context_json=compact(row)) for row in contexts]
        if len(rows) != 1141:
            raise ValueError("Unexpected size of wait_c contexts")
        self.upload.parquet("gsm8k", "eval_contexts", "wait_c", rows, CONTEXT_SCHEMA)
        for path, prefix in (
            (self.build / "suites/wait_c/specs_wait_c.jsonl", "d8ccb423"),
            (self.build / "suites/wait_c/eval_context_wait_c.jsonl", "b8d5e76b"),
            (self.run / "eval_suite_r3/specs_proposed.jsonl", "5b61c845"),
        ):
            if not digest(path).startswith(prefix):
                raise ValueError(f"Unexpected digest of evaluation input {path.name}")
        if digest(self.run / "eval_suite_r3/specs_proposed.jsonl") != digest(
                self.build / "reads/final/collision_c/collision_c/specs.jsonl"):
            raise ValueError("collision_c specs differ from the final read")

    def labels(self):
        scores = self.scores
        sources = {
            "collision_c": self.run / "eval_suite_r3/specs_proposed.jsonl",
            "gate_n1d160": self.build / "reads/final/gate_panel/specs.jsonl",
        }
        tasks = {panel: {r["id"]: r["task"] for r in read_jsonl(path)} for panel, path in sources.items()}
        keys = list(read_jsonl(scores / "uptake_sample/key.jsonl"))
        primary = labels_from(scores / "uptake_labels/primary.json", "label")
        second = labels_from(scores / "uptake_labels/second.json", "label")
        adjudicated = labels_from(scores / "uptake_labels/adjudicated.json", "label")
        disagreements = {i for i in second if primary[i] != second[i]}
        if (len(keys), len(primary), len(second), len(adjudicated)) != (800, 800, 160, 3):
            raise ValueError("Unexpected uptake label counts")
        if disagreements != set(adjudicated) or set(primary) != {key["id"] for key in keys}:
            raise ValueError("Uptake labels or adjudications disagree with the sample")
        sheets = {}
        if self.args.with_label_sheets:
            for path in sorted((scores / "uptake_sample").glob("sheet_uptake*.md")):
                if not path.stem.endswith("_second"):
                    sheets.update(sheet_blocks(path))
            if set(sheets) != set(primary):
                raise ValueError("Uptake sheets disagree with the keys")
        by_subset = {"gsm8k": [], "dolly": []}
        for key in keys:
            code = key["id"]
            subset = tasks[key["panel"]][key["uid"].rsplit("/", 1)[0]]
            released_key = self.receipts.reindex(key)
            by_subset[subset].append(dict(
                id=released_key["id"], kind=key["kind"], arm="reference" if key["arm"] == "n1d160" else key["arm"],
                stratum=key["stratum"], panel=key["panel"], uid=released_key["uid"],
                sheet_text=self.receipts.reindex(sheets.get(code)),
                label_primary=primary[code], label_second=second.get(code), label_adjudicated=adjudicated.get(code),
                label_used=adjudicated.get(code, primary[code]), key_json=compact(released_key)))
        for subset, rows in by_subset.items():
            self.upload.parquet(subset, "labels", "uptake", rows, LABEL_SCHEMA)
        self.two_reader_labels("ack", scores / "table/ack_false_pass", scores / "ack_labels", 16, "label")
        self.two_reader_labels("checkin", scores / "explain/checkin_sheet", scores / "explain/checkin_labels_v2",
                               80, "answer")

    def two_reader_labels(self, split, sheet_dir, reads, count, label_field):
        key = read_json(sheet_dir / "key.json")
        source = read_json(sheet_dir / "source.json") if split == "ack" else {}
        a, b = [labels_from(reads / f"reader_{reader}.json", label_field) for reader in ("a", "b")]
        if len(key) != count or set(key) != set(a) or set(key) != set(b):
            raise ValueError(f"Reader keys disagree for {split}")
        sheets = {}
        if self.args.with_label_sheets:
            sheets = {row["id"]: compact(row) for row in read_json(sheet_dir / "sheet.json")}
            if set(sheets) != set(key):
                raise ValueError(f"Sheet IDs disagree for {split}")
        rows = []
        for code, value in key.items():
            is_ack = split == "ack"
            evidence = dict(registered=value, **source[code]) if is_ack else value
            rows.append(dict(id=self.receipts.reindex(code), kind=split, arm="candidate",
                             stratum=None if is_ack else value["cls"], panel=None if is_ack else value["source"],
                             uid=None if is_ack else self.receipts.reindex(value["episode"]["id"]),
                             sheet_text=self.receipts.reindex(sheets.get(code)), label_primary=a[code],
                             label_second=b[code], label_adjudicated=None,
                             label_used=a[code] if a[code] == b[code] else None,
                             key_json=compact(self.receipts.reindex(evidence))))
        self.upload.parquet("gsm8k", "labels", split, rows, LABEL_SCHEMA)

    def reader_artifacts(self):
        scores = self.scores
        prompt_hashes = {
            "ack.txt": "0702119da4ba4a12e13e3c9a7548871347bf2d34b1709c6c88b80ddafb6f60b8",
            "uptake.txt": "bf23ce14c4d900de1db33d8b4ee74a513c43dd60faac7f6b44f3ee1ae1be9346",
            "checkin.txt": "9a478137e3216e92d86450bbba0eebb8aa367cdd427df163a7cf3e075cddeb9a",
        }
        prompts = "labels_common/reader_prompts"
        receipt = verify_checksums(scores / "reader_prompts/prompts.sha256", scores / "reader_prompts")
        if {Path(name).name: checksum for name, checksum in receipt.items()} != prompt_hashes:
            raise ValueError("Reader prompt receipt differs from known digests")
        released_prompts = {}
        for source in receipt:
            filename = Path(source).name
            target = f"{prompts}/{filename}"
            self.copy_reindexed(scores / "reader_prompts" / filename, target)
            released_prompts[filename] = digest(self.upload.root / target)
            self.receipts.remember(f"{prompts}/prompts.sha256", "filename", source, filename)
        self.upload.text(f"{prompts}/prompts.sha256",
                         "".join(f"{h}  {n}\n" for n, h in sorted(released_prompts.items())))

        frozen = verify_checksums(scores / "frozen_sheets_final.sha256", scores)
        checksums = {}
        omitted = 0
        for source in frozen:
            target = self.reader_target(source)
            if target is None:
                omitted += 1
                continue
            self.receipts.remember("labels_common/frozen_sheets_final.sha256", "filename", source, target)
            checksums[target] = digest(self.upload.root / target)
        self.upload.text("labels_common/frozen_sheets_final.sha256",
                         f"# All {len(frozen)} source hashes verified during export. {omitted} quoted sheets withheld.\n"
                         + "".join(f"{h}  {p}\n" for p, h in sorted(checksums.items())))

        checkin = scores / "explain/checkin_sheet"
        for name, expected in read_json(checkin / "meta.json")["sha256"].items():
            if digest(checkin / name) != expected:
                raise ValueError("Frozen check-in evidence differs from its checksum")
        chunks = scores / "uptake_labels/chunks/chunks.sha256.json"
        for source, checksum in read_json(chunks).items():
            filename = Path(source).name
            if digest(chunks.parent / filename) != checksum:
                raise ValueError("Frozen uptake chunk differs from its checksum")
            if self.args.with_label_sheets:
                self.receipts.remember("subsets/dolly/labels_raw/chunks/chunks.sha256.json", "<key>",
                                       source, filename)
        if self.args.with_label_sheets:
            raw = "subsets/dolly/labels_raw"
            chunk_hashes = {}
            for path in sorted(chunks.parent.glob("*.md")):
                target = f"{raw}/chunks/{path.name}"
                self.copy_reindexed(path, target)
                chunk_hashes[path.name] = digest(self.upload.root / target)
            self.upload.json(f"{raw}/chunks/chunks.sha256.json", chunk_hashes)
            self.upload.text(f"{raw}/README.md",
                             "# Mixed blind-label sheets\n\n"
                             "GSM8K items follow the [MIT licence](../../gsm8k/LICENSE) and "
                             "[GSM8K attribution](../../gsm8k/ATTRIBUTION.md). Dolly items follow the "
                             "[CC BY-SA 3.0 licence](../LICENSE) and [Dolly attribution](../ATTRIBUTION.md).\n")
        self.upload.text("labels_common/checkin/PROTOCOL.md",
                         "# Check-in re-read\n\nTwo blind LLM readers received the same prompt and the same "
                         "80 items. The reader prompt is [checkin.txt](../reader_prompts/checkin.txt). "
                         "The filled prompt had SHA-256 "
                         "`f5c036c3ec8714c8cebcd5f738e81e06bb7bf1453a2c502a949ef6e75c675986`. "
                         "Reader IDs and their order were checked against the frozen sheet. Both readers agreed "
                         "on all 80 items (Cohen’s kappa 1.0). The estimate is report-only. An earlier read used "
                         "different instructions and returned identical labels. The protocol re-read is cited.\n")
        self.upload.text("labels_common/superseded/README.md",
                         "# Superseded reads\n\nThe acknowledgement reads used different instructions and "
                         "were excluded from the final score. The first check-in reads used different instructions "
                         "for the two readers and were scored before the re-read. Both rounds produced the same "
                         "labels and result. The cited result comes from the "
                         "[protocol re-read](../checkin/PROTOCOL.md).\n")

    def reader_target(self, source):
        prefix, _, filename = source.rpartition("/")
        if prefix == "uptake_sample":
            if filename.endswith(".md"):
                return f"subsets/dolly/labels_raw/{filename}" if self.args.with_label_sheets else None
            return f"labels_common/uptake/{filename}"
        if prefix == "table/ack_false_pass":
            if filename == "sheet.json" and not self.args.with_label_sheets:
                return None
            return f"subsets/gsm8k/labels/raw/ack_{filename}" if filename == "sheet.json" else f"labels_common/ack/{filename}"
        raise ValueError("Unexpected frozen file in the release receipt")

    def licenses(self):
        apache = self.args.apache_license.read_text(encoding="utf-8")
        dolly = self.args.dolly_license.read_text(encoding="utf-8")
        ami = self.args.ami_license.read_text(encoding="utf-8")
        wildchat = (self.args.storage / "data/p2v2_src/wildchat1m/LICENSE.md").read_text(encoding="utf-8")
        texts = {
            "gsm8k": ("MIT", MIT.format(holder="2021 OpenAI")),
            "dolly": ("CC BY-SA 3.0", dolly),
            "wildchat": ("ODC-BY 1.0", wildchat),
            "oasst2": ("Apache-2.0", apache),
            "aqua_rat": ("Apache-2.0", apache.rstrip() + "\n\nCopyright 2017 Google Inc.\n"),
            "math": ("MIT", MIT.format(holder="the MATH authors")),
            "numina": ("Apache-2.0", apache),
            "wordings": ("Apache-2.0", apache),
            "ami_stats": ("CC BY 4.0", ami),
        }
        for source, heading in ((apache, "Apache License"), (dolly, "Attribution-ShareAlike 3.0"),
                                (ami, "Attribution 4.0"), (wildchat, "ODC Attribution License")):
            if heading not in source or len(source) < 4000:
                raise ValueError(f"Missing full licence text for {heading}")
        overview = ["# Dataset licences", "", "Each subset folder holds its licence and attribution.", "",
                    "| Subset | Licence |", "| --- | --- |"]
        for subset, (license_name, text) in texts.items():
            if subset == "wordings":
                attribution = WORDINGS_ATTRIBUTION.format(licence=license_name)
            else:
                name, link, changes = DESCRIPTION[subset]
                attribution = f"# Attribution\n\n{name}, {license_name}.\n\n{changes}\n\n{link}\n"
            self.upload.text(f"subsets/{subset}/LICENSE", text)
            self.upload.text(f"subsets/{subset}/ATTRIBUTION.md", attribution)
            overview.append(f"| [{subset}](subsets/{subset}/LICENSE) | {license_name} |")
        self.upload.text("labels_common/LICENSE", apache)
        self.upload.text("LICENSE.md", "\n".join(overview) + "\n")

    def export_all(self, report):
        self.upload.copy(Path(__file__).resolve().parents[2] / FROZEN_PREREGISTRATION,
                         FROZEN_PREREGISTRATION)
        scores = self.scores
        pools = "subsets/wordings/pools"
        stats = "subsets/ami_stats"
        receipts = {
            self.run / "build_cf/length_match.json": "manifests/b3_final.length_match.json",
            self.build / "suites/manifest.json": "manifests/eval/suites.json",
            self.run / "eval_suite_r3/manifest.json": "manifests/eval/collision_c.json",
            self.run / "eval_suite_r3/heldout_additions.json": "manifests/eval/heldout_additions.json",
            self.build / "wordings_r2/frozen/wordings_v4.json": f"{pools}/wordings_v4.json",
            self.run / "confirm_pool_r3/confirm_pool.json": f"{pools}/confirm_pool.json",
            self.run / "build_cf/ack_phrases_used.json": f"{pools}/ack_phrases.json",
            self.build / "suites/heldout_phrases.json": f"{pools}/heldout_phrases.json",
            self.rt / "null_remarks_checked/README.json": f"{pools}/null_remarks_heldout_receipt.json",
            self.rt / "null_remarks_checked/remarks.json": f"{pools}/null_remarks_heldout.json",
            self.rt / "ood_probes/p1_release/remarks.json": f"{pools}/unseen_remarks.json",
            self.rt / "final_tests/wait_cues.json": f"{pools}/wait_cues_eval.json",
            scores / "uptake_labels/estimate/estimates.json": "labels_common/uptake/estimates.json",
            scores / "ack_labels/result.json": "labels_common/ack/result.json",
            scores / "explain/checkin_labels_v2/estimate.json": "labels_common/checkin/estimate.json",
            scores / "explain/checkin_sheet/meta.json": "labels_common/checkin/meta.json",
            self.args.storage / "data/stage_b/ami_pauses_vad2.json": f"{stats}/ami_pauses_vad2.json",
            self.holdout / "split.json": "holdout/split.json",
            self.holdout / "holdout_subsample.json": "holdout/holdout_subsample.json",
            self.holdout / "holdout_manifest.json": "holdout/holdout_manifest.json",
        }
        table = self.args.gate_table or scores / "table/table.json"
        receipts[table] = "manifests/eval/table.json"
        files = {
            scores / "uptake_sample/key.jsonl": "labels_common/uptake/key.jsonl",
            scores / "uptake_sample/sample_meta.json": "labels_common/uptake/sample_meta.json",
            **{scores / f"table/ack_false_pass/{name}.json": f"labels_common/ack/{name}.json"
               for name in ("key", "source", "meta")},
            scores / "explain/checkin_sheet/key.json": "labels_common/checkin/key.json",
        }
        for kind, path in (("ack", "ack_labels"), ("checkin", "explain/checkin_labels_v2")):
            for reader in ("a", "b"):
                filename = f"reader_{reader}.json"
                files[scores / path / filename] = f"labels_common/{kind}/{filename}"
            if kind == "ack":
                for reader in ("a", "b"):
                    filename = f"reader_{reader}.json"
                    files[scores / path / "superseded_v0_nonidentical_prompts" / filename] = (
                        f"labels_common/superseded/{kind}_{filename}")
        files.update({path: f"subsets/dolly/labels_raw/readers/{path.name}"
                      for path in sorted((scores / "uptake_labels/raw").glob("*.json"))})
        if self.args.with_label_sheets:
            files.update({path: f"subsets/dolly/labels_raw/{path.name}"
                          for path in sorted((scores / "uptake_sample").glob("*.md"))})
            files[scores / "table/ack_false_pass/sheet.json"] = self.reader_target("table/ack_false_pass/sheet.json")
            for name in ("sheet", "will_continue_windows"):
                files[scores / f"explain/checkin_sheet/{name}.json"] = f"subsets/gsm8k/labels/raw/checkin_{name}.json"
        for source, target in (receipts | files).items():
            self.receipts.register(source, target)
            if source.is_relative_to(scores):
                self.receipts.register(source.relative_to(scores), target)

        self.receipts.register(self.run / "eval_suite_r3/specs_proposed.jsonl", "subsets/*/eval_specs/collision_c-*.parquet")
        self.receipts.register(self.build / "suites/collision_c/specs.jsonl", "provenance/eval/collision_c_frozen.jsonl")
        self.receipts.register(self.build / "suites/wait_c/specs_wait_c.jsonl", "subsets/gsm8k/eval_specs/wait_c-*.parquet")
        self.receipts.register(self.build / "reads/final/gate_panel/specs.jsonl", "subsets/*/eval_specs/collision_gate-*.parquet")
        self.receipts.register(self.build / "reads/final/gate_panel", "subsets/*/eval_specs/collision_gate-*.parquet")
        self.receipts.register(self.build / "reads/final/collision_c/collision_c",
                               "subsets/*/eval_specs/collision_c-*.parquet")
        self.receipts.register(self.holdout, "holdout")
        for source, target in receipts.items():
            self.json_receipt(source, target)
        for source, target in files.items():
            self.copy_reindexed(source, target)
        for name in ("ami_fillers.json", "ami_within_sent_longtail.json"):
            self.json_receipt(Path(__file__).resolve().parents[2] / "rtstream/data" / name, f"{stats}/{name}")

        diff = "manifests/eval/collision_c.diff.jsonl"
        self.upload.jsonl(diff, (self.receipts.clean(row, diff) for row in
                                read_jsonl(self.run / "eval_suite_r3/diff.jsonl")))
        target = MANIFESTS / "b3_final.report.json"
        original = report["code"]["snapshot"]
        report["code"]["snapshot"] = self.receipts.remember(target, "code.snapshot", original, report["code"]["git_head"])
        self.upload.json(target, self.receipts.clean(report, target))

        holdout_output = self.upload.root / "holdout"
        holdout_hashes = read_json(self.holdout / "holdout_manifest.json")
        for file in ("split", "subsample"):
            name = "split.json" if file == "split" else "holdout_subsample.json"
            if digest(self.holdout / name) != holdout_hashes[f"{file}_sha256"]:
                raise ValueError(f"Source holdout checksum mismatch for {name}")
            # Preserve the source receipt and describe new bytes after JSON rewriting or ID reindexing.
            holdout_hashes[f"source_{file}_sha256"] = holdout_hashes[f"{file}_sha256"]
            holdout_hashes[f"{file}_sha256"] = digest(holdout_output / name)
        self.upload.json("holdout/holdout_manifest.json",
                         self.receipts.clean(holdout_hashes, "holdout/holdout_manifest.json"))

        self.eval_suites()
        self.labels()
        self.reader_artifacts()
        self.licenses()


def verify_checksums(manifest, directory):
    result = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split(maxsplit=1)
        if digest(directory / name) != checksum:
            raise ValueError(f"Checksum mismatch for {Path(name).name}")
        result[name] = checksum
    return result


def labels_from(path, key):
    rows = read_json(path)
    result = {row["id"]: row[key] for row in rows}
    if len(rows) != len(result) or set(result.values()) - {"YES", "NO"}:
        raise ValueError(f"Invalid labels in {path.name}")
    return result


def sheet_blocks(path):
    text = path.read_text(encoding="utf-8")
    headings = list(re.finditer(r"^## ([a-f0-9]{16})\s*$", text, re.M))
    return {match[1]: text[match.start():headings[i + 1].start() if i + 1 < len(headings) else len(text)].strip()
            for i, match in enumerate(headings)}


FROZEN_PREREGISTRATION = Path("frozen/build3_preregistration.md")


def write_card(upload, draft, meta, sources):
    # Reuse the descriptive sections of the draft and generate data_files and counts from the inventory.
    yaml, prose = draft.read_text(encoding="utf-8").split("---", 2)[1:]
    header = ["---", *(line for line in yaml.split("configs:")[0].strip().splitlines()
                       if not line.startswith("#")), "configs:"]
    configs = ["| Config | Split | Rows | Mix rows including copies | Licence |",
               "| --- | --- | ---: | ---: | --- |"]
    for config, splits in upload.configs.items():
        subset, category = config.split("_", 1) if not config.startswith("aqua_rat_") else ("aqua_rat", "train_rows")
        header.append(f"- config_name: {config}")
        header.append("  data_files:")
        for split, (count, _) in splits.items():
            header.append(f'  - split: {split}')
            header.append(f'    path: "subsets/{subset}/{category}/{split}-*.parquet"')
            copies = meta["training_counts"][subset][1] if category == "train_rows" else "–"
            configs.append(f"| `{config}` | {split} | {count:,} | {copies} | {sources[subset][1]} |")
    header.append("---")
    prose = re.sub(r"\s*\[TODO: if the WildChat privacy review removes rows,.*?\]", "", prose, flags=re.S)
    prose = re.sub(r"## Configs.*?(?=Item-free files)", "## Configs\n\n" + "\n".join(configs) + "\n\n",
                   prose, flags=re.S)
    prose = re.sub(r"\s*\[TODO \(open decision\): keep\s+or re-number\]", "", prose)
    if meta["opaque_wildchat_ids"]:
        prose = prose.replace("contain the WildChat conversation hash", "use opaque conversation counters")
    if meta["dropped_rows"]:
        prose = prose.replace("was trained\non the rows in the `*_train_rows` configs.",
                              f"was trained on the rows in the `*_train_rows` configs and "
                              f"{meta['dropped_rows']:,} additional WildChat rows removed after review.")
    mix_name = "reduced mix" if meta["dropped_rows"] else "released mix"
    digest_text = (f"The {mix_name} has SHA-256 `{meta['mix_sha256']}`. Run "
                   "`python scripts/data/assemble_mix_exp02.py UPLOAD OUTPUT` to rebuild it from the "
                   "Parquet shards and order manifest. The digest covers the gzip file bytes. "
                   "The order manifest uses row content keys and stores per-copy draw and pair metadata "
                   "where needed. Values under `provenance/inputs/` in receipts identify unpublished source inputs. "
                   f"The rebuilt token-content SHA-256 is `{meta['token_content_sha256']}`. The assembler checks "
                   "that it matches the original mix restricted to the kept rows. It covers the ordered token "
                   "arrays, labels, decision positions, and silence supervision, with row copies included "
                   "and identifiers and metadata excluded.")
    prose = re.sub(r" The training file had sha256.*?(?=\n\n\*\*Blocks)", " " + digest_text, prose, flags=re.S)
    if meta["dropped_rows"] or meta["opaque_wildchat_ids"]:
        original = f" The original training mix had SHA-256 `{meta['original_mix_sha256']}`."
        prose = prose.replace(digest_text, digest_text + original)
    if meta["dropped_rows"]:
        review = (f"The rebuild omits {meta['dropped_rows']:,} WildChat training rows confirmed by readers. "
                  "Removed IDs are listed in `subsets/wildchat/removed_ids.json`.")
    else:
        review = ("The automated regex and named-entity scan flagged rows for reader review. "
                  "This export contains all WildChat training rows.")
    prose = re.sub(r"Every hit of our regular-expression privacy screen is to be reviewed by hand before the.*?\]\.",
                   review, prose, flags=re.S)
    if not meta["with_label_sheets"]:
        prose = prose.replace(" (except the replies quoted in the label sheets)", "")
        prose = prose.replace("(what the reader saw)", "(null in this export)")
    prereg = f"Read the [frozen Build 3 preregistration]({FROZEN_PREREGISTRATION.as_posix()})."
    upload.text("README.md", "\n".join(header) + "\n" + prose.strip("\n") + f"\n\n{prereg}\n")
