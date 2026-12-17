"""Audit fixed wording and recurrent sentences in the frozen Experiment 02 data.

The authorship evidence in docs/text_provenance.md refers to the internal
history and is shipped as data. Git scans inspect the release checkout.
"""

import argparse
import ast
from bisect import bisect_right
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
from itertools import chain, groupby, product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile


import pyarrow.parquet as pq
import pyarrow as pa
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
# The exporter scripts also run directly and use sibling imports.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/data"))
from assemble_mix_exp02 import digest, load_training_rows, read_json, read_jsonl, row_identity
from pii_scan_exp02 import decode_tracks
from rtstream.paths import datasets_cache, vllm_python

CLAUDE = "Claude-written code"
CODEX = "Codex-written file"
OTHER = "other"
IFEVAL = "IFEval (lm-eval) wording"
TEACHER = "teacher/model output (inferred from target lineage)"
SOURCE = "source dataset wording"
GENERATED = "open-model wording pool"
UNRESOLVED = "source or open-model wording (unresolved)"
MISS = "inventory miss"
ACK_INSERTED = "ack_pool_builder_inserted"
ACK_TEACHER = "ack_pool_teacher_wording"
IFEVAL_CODE = "lm_eval/tasks/ifeval/instructions.py"
PARA_PATH = "smodel/sb_general.py"
DATASETS = ("B3", "BT", "N1d160", "Guard")
SIDES = ("instruction", "user", "assistant", "thinking", "eval_rubric")
B3_PATH = "runs/release/relexport_b/out-20261217T014352Z"
GUARD_PATH = "runs/release/relguard_final/out-20261217T004938Z/timing/b36/mix/guard.jsonl.gz"
BT_PATH = "b30/export_bt4/arm_S/train.jsonl"
N1_PATH = "b38/N1d/mix.jsonl.gz"
N1_SHA = "45d81d5f453296bb8c5873f8f5cddc6c7c3240e25583a4b3177158773267d65a"
BT_SHA = "128194854d0e91c711639cd72888a04e405c87a1e4e8603bad29b9d175d8b16a"
GUARD_SHA = "b7c828fd89b7288fae698d04c4f24f6994b1553000bffc61d29c65913a4cd081"
ACK_SHA = "dfdc96a10fbca9f914c22bdf53954a513232d911f4c0e2341eebff72ff7f3f23"

# Definition origins from the internal history, keyed by experiment-relative source.
FROZEN_ORIGINS = {
    'analysis/exp02/build3_additions.py:STUB_TEXT': 'f7bd37081946',
    'analysis/exp02/build3_checkin.py:ack_phrases': 'a5077cf6a8be',
    'analysis/exp02/build3_confirm_words.py:STUB_TEXT': 'f7bd37081946',
    'analysis/exp02/build3_repair.py:STUB_TEXT': 'ddc20474f2f6',
    'analysis/exp02/build3_uptake.py:CONFIRM_DROPPED': 'f7bd37081946',
    'analysis/exp02/build3_uptake.py:CONFIRM_EVAL_RESERVED': 'f7bd37081946',
    'analysis/exp02/build3_uptake.py:CONFIRM_TRAIN_REMOVED': 'f7bd37081946',
    'analysis/exp02/build3_uptake.py:CONFIRM_VALUE_TEMPLATES': 'f7bd37081946',
    'analysis/exp02/checkin_p2_build.py:cue_templates': 'c0e35a584a76',
    'analysis/exp02/collision_panel.py:ADDITIONS': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:BC': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:CONTINUE': 'd044992cb247',
    'analysis/exp02/collision_panel.py:CORRECTIONS': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:DETAIL': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:DOLLY': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:FILLERS': 'd044992cb247',
    'analysis/exp02/collision_panel.py:LEXICON': 'd044992cb247',
    'analysis/exp02/collision_panel.py:bases': '56e84565f1fe',
    'analysis/exp02/collision_panel.py:make_specs': '56e84565f1fe',
    'analysis/exp02/collision_stub.py:simulate': 'ddc20474f2f6',
    'analysis/exp02/null_v2_wording.py:PHRASES': '58e39c243170',
    'rtstream/p2_build.py:BACKCHANNEL_EVENT': '7422a83c4be2',
    'rtstream/p2_build.py:DETAIL': 'c92789bf7251',
    'rtstream/p2_build.py:FILLER_EVENT': '7422a83c4be2',
    'rtstream/p2_build.py:IRRELEVANT': '7422a83c4be2',
    'rtstream/p2_build.py:PROMPT': '7422a83c4be2',
    'rtstream/p2v2_specs.py:CORR_TPL': '8a272cce7f30',
    'rtstream/p3_wait_pilot.py:CHECKIN_EXAMPLES': '5a99ed2a0cb0',
    'rtstream/teacher.py:CORR_DIRECT_CUE': '9069f32d068a',
    'rtstream/teacher.py:CORR_DIRECT_CUE2': '6909e4feaebe',
    'rtstream/teacher.py:NULLACK4': '9d4797feb218',
    'rtstream/teacher.py:NULLACK5': '9d4797feb218',
    'rtstream/teacher.py:REVISE': 'c92789bf7251',
    'rtstream/teacher.py:UPTAKE_CUE': 'f7bd37081946',
    'smodel/cf/event_groups.py:NULL_TRAIN': '2a7cb31712f3',
    'smodel/interact/items.py:CORR_TRAIN': 'b4204e23c085',
    'smodel/interact/items.py:NULL_TEST': 'b4204e23c085',
    'smodel/interact/items.py:NULL_TRAIN': 'b4204e23c085',
    'smodel/sb_general.py:END_PHRASES': '1ec9b95826b9',
    'smodel/sb_general.py:PARA': '1ec9b95826b9',
}

# Frozen wording from historical builders outside the release tree.
ARCHIVED_LITERALS = {
    "analysis/exp02/null_v2_wording.py:PHRASES": {
        'thanks': [
            'Much appreciated.',
            'Thanks for listening.',
            'I appreciate your patience.',
            'Cheers for that.',
            'Many thanks.',
            "I'm grateful for your time.",
            'Thanks a bunch.',
            'I appreciate the help.',
        ],
        'confirmation': [
            'I can confirm I meant {}.',
            'Yes, I did say {}.',
            'My notes confirm {}.',
            'I checked and {} is accurate.',
            'The figure I meant really is {}.',
            'I verified that {} is correct.',
            'Yes, my copy also says {}.',
            'I can confirm the figure was {}.',
        ],
        'backchannel': [
            'Ah, okay.',
            'Mhm, sure.',
            'Oh, right.',
            'I see.',
            'Mm, yes.',
            'Ah, yes.',
            'Oh, sure.',
            'Alright.',
        ],
        'aside': [
            'My notebook is nearly full.',
            "I've got a pencil handy.",
            "I'm sitting by a window.",
            "I'm reading from a printout.",
            "I'm on the bus.",
            "I've got my glasses on now.",
            "I'm taking notes in blue ink.",
            'I have the page open here.',
        ],
        'not_addressed': [
            'Mum, your tea is ready.',
            'Sam, the doorbell rang.',
            'Dad, your keys are on the shelf.',
            'Jess, your bus is here.',
            'Ben, the kettle just boiled.',
            'Gran, your slippers are nearby.',
            'Maya, the puppy is asleep.',
            'Leo, your lunch is packed.',
        ],
        'explicit_wait': [
            'Please hold off until I finish speaking.',
            'Stay quiet while I check my notebook.',
            'Wait until I give the signal.',
            "Don't answer until I say so.",
            'Please pause while I find my place.',
            "Hold your reply until I'm ready.",
            'Wait while I turn the page.',
            "Please don't speak until I finish checking.",
        ],
    },
    "smodel/cf/event_groups.py:NULL_TRAIN": [
        'No rush, take your time.',
        'Thanks for helping with this.',
        'I hope that makes sense.',
        'Take your time with it.',
        'Let me know if anything is unclear.',
    ],
}

QUOTES = str.maketrans("‘’“”", "''\"\"")
SPACE = re.compile(r"\s+")
AMI_FILLERS = tuple(json.loads((ROOT / "rtstream/data/ami_fillers.json").read_text())["fillers"])
AMI_FILLER = re.compile(r"(?<![\w'-])(?:" + "|".join(AMI_FILLERS) + r")(?![\w'-])[,;:]?", re.I)
SLOT = re.compile(r"\{([a-zA-Z_]\w*)\}")
NUMBER = r"[+-]?\$?\d+(?:[,.]\d+)*(?:/\d+)?%?"
SLOTS = {
    **dict.fromkeys(("N", "N2", "frequency", "let_frequency", "num_sentences", "num_paragraphs",
                     "num_words", "nth_paragraph", "num_placeholders", "num_bullets", "num_highlights",
                     "num_sections", "capital_frequency"), NUMBER),
    "value": rf"(?:{NUMBER}|[a-z]+(?:[ -][a-z]+){{0,8}})",
    "letter": r"[^\W\d_]",
    "rel": r"(?:fewer than|less than|under|at least|no fewer than|a minimum of)",
    "rel_al": r"(?:at least|no fewer than|a minimum of)",
    "kws": r'"[^"]+"(?:(?:, | and )"[^"]+")*',
    "fws": r'"[^"]+"(?:(?:, | and )"[^"]+")*',
}
SENTENCE_BREAK = re.compile(r"""[.!?。！？]+["')\]}]*(?=\s+|$)|\n\s*\n""")
ABBREVIATION = re.compile(r"(?i)(?:\b(?:mr|mrs|ms|dr|prof|st|vs|e\.g|i\.e|etc|a\.m|p\.m)\.|\b[A-Z]\.)$")


def normalize(text):
    return SPACE.sub(" ", text.translate(QUOTES)).strip()


def no_arrival_punctuation(text):
    """The literal spelling produced by arrival._punctuate(case="none")."""
    return " ".join(word.rstrip(".,?!;:") for word in text.split())


def without_fillers(text):
    return normalize(AMI_FILLER.sub("", text))


def template_surface(text):
    return normalize(no_arrival_punctuation(without_fillers(text)))


def sentences(text):
    """Preserve punctuation and case, with paragraph breaks and common abbreviations."""
    text = text.translate(QUOTES)
    start = 0
    for end in SENTENCE_BREAK.finditer(text):
        span = text[start:end.end()].strip()
        if end.group().startswith(".") and ABBREVIATION.search(span):
            continue
        if span:
            yield normalize(span)
        start = end.end()
    if tail := normalize(text[start:]):
        yield tail


def slot_regex(template):
    text = normalize(template)
    pattern, start = [], 0
    for slot in SLOT.finditer(text):
        pattern.append(re.escape(text[start:slot.start()]))
        pattern.append(SLOTS.get(slot[1], r'[^\n";!?]{1,100}?'))
        start = slot.end()
    pattern.append(re.escape(text[start:]))
    return "".join(pattern)


@dataclass(frozen=True)
class Entry:
    id: str
    kind: str
    text: str
    slot_regex: str | None
    source: str
    author_class: str
    side: str
    commit: str
    whole: bool
    exact_substring: bool = False


@lru_cache(maxsize=None)
def tree(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def assignment(path, symbol):
    for node in tree(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == symbol
                                                for target in node.targets):
            return node.value
    raise ValueError(f"Missing inventory assignment {path}:{symbol}")


def literal(path, symbol):
    if f"{path}:{symbol}" in ARCHIVED_LITERALS and not (ROOT / path).is_file():
        return ARCHIVED_LITERALS[f"{path}:{symbol}"]
    return ast.literal_eval(assignment(path, symbol))


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def run_path(storage, value):
    """Rebase an archived receipt's run path onto the supplied storage root."""
    path = Path(value)
    if path.is_absolute():
        if path.is_relative_to(storage):
            path = path.relative_to(storage)
        elif "runs" in path.parts:
            path = Path(*path.parts[path.parts.index("runs"):])
    if not path.parts or path.parts[0] != "runs" or ".." in path.parts:
        raise ValueError("Expected a receipt path under runs/")
    return storage / path


@lru_cache(maxsize=None)
def origin(path, symbol):
    if path == "rtstream/collision_forms_v1.json":
        return "db18e23"
    if commit := FROZEN_ORIGINS.get(f"{path}:{symbol}"):
        return commit
    node = next((node for node in tree(path).body if getattr(node, "name", None) == symbol), None)
    if node is None:
        node = assignment(path, symbol)
    # Use the first line of the definition. Explicitly pinned sources with shared literals are listed separately.
    return git("blame", "-l", "-L", f"{node.lineno},{node.lineno}", "HEAD", "--", path).split()[0].lstrip("^")[:12]


def inventory(storage, release):
    entries = []

    def add(path, symbol, kind, texts, side="user", author=CLAUDE, *, whole=False, commit=None):
        commit = commit or origin(path, symbol)
        for index, text in enumerate(texts, 1):
            slot = slot_regex(text) if SLOT.search(text) else None
            entries.append(Entry(f"{kind}.{index:03d}", kind, text, slot, f"{path}:{symbol}", author,
                                 side, commit, whole))

    def use(path, symbol, kind, side="user", author=CLAUDE, *, whole=False):
        add(path, symbol, kind, literal(path, symbol), side, author, whole=whole)

    p2 = "rtstream/p2_build.py"
    add(p2, "PROMPT", "listen_instruction",
        [literal(p2, "PROMPT").split("\n", 1)[1].split("<|im_end|>", 1)[0]], "instruction")
    for symbol in ("IRRELEVANT", "DETAIL", "FILLER_EVENT", "BACKCHANNEL_EVENT"):
        use(p2, symbol, f"p2_{symbol.lower()}", whole=symbol in {"FILLER_EVENT", "BACKCHANNEL_EVENT"})
    use("smodel/cf/event_groups.py", "NULL_TRAIN", "event_groups_null")
    for symbol in ("NULL_TRAIN", "NULL_TEST", "CORR_TRAIN"):
        use("smodel/interact/items.py", symbol, f"items_{symbol.lower()}")
    use("rtstream/p2v2_specs.py", "CORR_TPL", "p2v2_correction")
    add("smodel/cf/t7_groups.py", "build", "timing_corr", ["Sorry, I meant {N2} instead of {N}."],
        commit="cdefaf0")
    for symbol in ("CONFIRM_VALUE_TEMPLATES", "CONFIRM_EVAL_RESERVED", "CONFIRM_DROPPED", "CONFIRM_TRAIN_REMOVED"):
        use("analysis/exp02/build3_uptake.py", symbol, symbol.lower())

    ack_source = storage / "runs/timing/build3/step5_dev/ack_phrases.json"
    phrases = read_json(ack_source)["phrases"]
    receipt = read_json(release / "subsets/wordings/pools/ack_phrases.json")
    phrase_sha = hashlib.sha256(json.dumps(phrases, sort_keys=True).encode()).hexdigest()
    if (phrase_sha != ACK_SHA or len(phrases) != 184 or receipt["approval"]["phrases_sha256"] != ACK_SHA
            or not set(receipt["rows"].values()) <= {p["text"] for p in phrases}):
        raise ValueError("Acknowledgement pool differs from the frozen build")
    add("analysis/exp02/build3_checkin.py", "ack_phrases", "ack_pool", [p["text"] for p in phrases],
        "assistant", whole=True)

    path = "rtstream/collision_forms_v1.json"
    bank = read_json(ROOT / path)
    for split in ("train", "heldout"):
        for category, forms in bank[split].items():
            add(path, f"{split}.{category}", f"collision_{split}_{category}", forms, author=CODEX,
                whole=category in {"backchannel", "continue", "stop"})
    add(path, "prefixes", "collision_prefix", bank["prefixes"], author=CODEX)

    path = "analysis/exp02/collision_panel.py"
    for symbol in ("BC", "CORRECTIONS", "LEXICON", "FILLERS", "CONTINUE"):
        use(path, symbol, f"collision_panel_{symbol.lower()}", author=CODEX,
            whole=symbol in {"BC", "LEXICON", "CONTINUE"})
    add(path, "DETAIL", "collision_detail", literal(path, "DETAIL").values(), author=CODEX)
    add(path, "DOLLY", "collision_dolly_rubric", [v[2] for v in literal(path, "DOLLY").values()],
        "eval_rubric", CODEX)
    additions = [v for group in literal(path, "ADDITIONS").values() for v in group]
    add(path, "ADDITIONS", "collision_panel_additions", [v[0] for v in additions], author=CODEX)
    add(path, "ADDITIONS", "collision_addition_rubric", [v[1] for v in additions], "eval_rubric", CODEX)
    add(path, "make_specs", "collision_control_rubric", ["Continue without reopening."], "eval_rubric", CODEX)
    add(path, "bases", "collision_gsm_rubric", ["Use {N2} in place of {N} in the calculation."], "eval_rubric", CODEX)

    path = "smodel/sb_general.py"
    for group, forms in literal(path, "PARA").items():
        add(path, "PARA", f"dolly_constraint/{group}", forms)
    use(path, "END_PHRASES", "dolly_requested_ending", "assistant", whole=True)
    for cid, symbol in ifeval_registry().items():
        kind = f"dolly_constraint/{cid}"
        for entry in tuple(e for e in entries if e.kind == kind and e.slot_regex):
            slots = sorted(set(SLOT.findall(entry.text)) - {"rel", "rel_al", "end_phrase", "nth_paragraph"})
            if slots:
                fields = " ".join("{" + slot + "}" for slot in slots)
                entries.append(replace(entry, id=f"{entry.id}/ifeval_kwargs", kind=f"{kind}/ifeval_kwargs",
                                       text=fields, slot_regex=None, source=f"{IFEVAL_CODE}:{symbol}.build_description",
                                       author_class=IFEVAL, commit="lm-eval"))
    for index, text in enumerate(ifeval_options(), 1):
        for side, kind in (("assistant", "dolly_requested_reply"), ("user", "dolly_constraint_ifeval_options")):
            entries.append(Entry(f"{kind}.{index:03d}", kind, text, None,
                                 f"{IFEVAL_CODE}:_CONSTRAINED_RESPONSE_OPTIONS", IFEVAL, side,
                                 "lm-eval", side == "assistant"))
    use(path, "END_PHRASES", "dolly_constraint_builder_ending")

    use("rtstream/p3_wait_pilot.py", "CHECKIN_EXAMPLES", "checkin_prompt_example", "assistant", whole=True)
    path = "analysis/exp02/checkin_p2_build.py"
    node = next(n for n in tree(path).body if getattr(n, "name", None) == "cue_templates")
    wait, carry = (product(*(ast.literal_eval(arg) for arg in loop.iter.args)) for loop in node.body)
    add(path, "cue_templates", "checkin_recombined_cue",
        [f"{first} {last}" for first, last in wait] + [f"{first}, {last}" for first, last in carry], author=CODEX)
    path = "analysis/exp02/null_v2_wording.py"
    for category, forms in literal(path, "PHRASES").items():
        add(path, "PHRASES", f"null_v2_probe/{category}", [text.replace("{}", "{N}") for text in forms],
            author=CODEX, whole=category == "backchannel")
    path = "rtstream/teacher.py"
    for symbol in ("CORR_DIRECT_CUE", "CORR_DIRECT_CUE2"):
        quoted = re.findall(r'"([^"]+)"', literal(path, symbol))
        # The cue was observed to leak its example into answers in a smoke run.
        add(path, symbol, f"teacher_{symbol.lower()}_example",
            [x for x in quoted if x.lower().startswith("got it")], "assistant")
    for path, kind, side in (
        ("analysis/exp02/build3_repair.py", "repair_stub", "assistant"),
        ("analysis/exp02/build3_confirm_words.py", "confirm_stub", "user"),
        ("analysis/exp02/build3_additions.py", "addition_stub", "user"),
    ):
        add(path, "STUB_TEXT", kind, [literal(path, "STUB_TEXT")], side)
    add("analysis/exp02/collision_stub.py", "simulate", "collision_fixture_reply",
        ["First we calculate the distance, then we check the result against the original question.",
         "Next we examine each intermediate value and verify the calculation.",
         "For row {N} we add {old} and {new}, giving a total of {value}.",
         "Thanks for the correction. I will fix the total.", "I will address the update."],
        "assistant", CODEX)
    add("analysis/exp02/collision_stub.py", "simulate", "collision_fixture_thought",
        ["I should ask for clarification."], "thinking", CODEX)
    return entries, receipt["rows"]


@lru_cache(maxsize=None)
def ifeval_dir(python):
    location = subprocess.check_output(
        [python, "-B", "-c",
         "from importlib.util import find_spec; print(find_spec('lm_eval').submodule_search_locations[0])"],
        text=True,
    )
    return Path(location.strip()) / "tasks/ifeval"


def ifeval_module(name):
    return ast.parse((ifeval_dir(vllm_python()) / f"{name}.py").read_text(encoding="utf-8"))


def ifeval_options():
    options = next(node for node in ifeval_module("instructions").body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "_CONSTRAINED_RESPONSE_OPTIONS"
                           for t in node.targets))
    return sorted(ast.literal_eval(options.value))


def ifeval_registry():
    names = {node.targets[0].id: node.value for node in ifeval_module("instructions_registry").body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    para = literal(PARA_PATH, "PARA")
    registry = {}
    for key, value in zip(names["INSTRUCTION_DICT"].keys, names["INSTRUCTION_DICT"].values, strict=True):
        cid = ast.literal_eval(names[key.left.id]) + ast.literal_eval(key.right)
        if cid in para:
            registry[cid] = value.attr
    return registry


class Matcher:
    def __init__(self, entries, *, filler_robust=False):
        self.by_side = defaultdict(lambda: defaultdict(list))
        self.filler_robust = filler_robust
        self.by_sentence = defaultdict(set)
        self.entries = {e.id: e for e in entries}
        self.ack_kinds = {e.kind for e in entries if e.kind.startswith("ack_pool")}
        self.literal_ids = defaultdict(lambda: defaultdict(set))
        self.ifeval_values = {e.id for e in entries if e.kind in
                             {"dolly_constraint_ifeval_options", "dolly_constraint_builder_ending"}}
        for entry in entries:
            if entry.kind == ACK_INSERTED or entry.kind.endswith("/ifeval_kwargs"):
                continue
            if entry.exact_substring:
                self.literal_ids[entry.side][normalize(entry.text)].add(entry.id)
                continue
            text = normalize(entry.text)
            for sentence in sentences(entry.text):
                if not SLOT.search(sentence):
                    self.by_sentence[entry.side, sentence].add(entry.id)
            forms = self.surfaces(entry)
            if filler_robust and entry.side == "user":
                cleaned = {clean(form) for form in forms for clean in (without_fillers, template_surface)}
                forms = sorted(set(forms) | {form for form in cleaned if len(form.split()) >= 3})
            for form in forms:
                first = form.split()[0]
                key = re.match(r"[\w'-]+", first)
                index = key[0] if key else ""
                body = slot_regex(form) if entry.slot_regex else re.escape(form)
                if entry.whole:
                    pattern = rf"(?:^|(?<=[.!?] )){body}(?=$|[.!?](?: |$))"
                else:
                    pattern = rf"(?<!\w){body}" + (r"(?!\w)" if form[-1].isalnum() or form.endswith("}") else "")
                self.by_side[entry.side][index].append((re.compile(pattern), entry.id))
                if not entry.slot_regex:
                    self.by_sentence[entry.side, form].add(entry.id)
        self.literal_search = {side: LiteralSearch(values) for side, values in self.literal_ids.items()}

    @staticmethod
    def surfaces(entry):
        text = normalize(entry.text)
        forms = {text}
        if not entry.exact_substring and entry.side == "user" and (entry.whole or len(text.split()) >= 3):
            forms.add(no_arrival_punctuation(text))
        return sorted(forms)

    def find(self, side, text, *, clean_asr=None):
        text = normalize(text)
        surfaces = {text}
        if self.filler_robust and side == "user":
            surfaces.add(without_fillers(text))
            surfaces.add(template_surface(text))
            if clean_asr:
                heard, clean = map(normalize, clean_asr)
                for actual in tuple(surfaces):
                    for transform in (normalize, without_fillers, template_surface):
                        recorded, original = transform(heard), transform(clean)
                        if recorded and recorded in actual:
                            surfaces.add(actual.replace(recorded, original, 1))
        hits = set()
        for surface in surfaces:
            keys = set(re.findall(r"[\w'-]+", surface)) | {""}
            hits.update(key for word in keys for pattern, key in self.by_side[side].get(word, ())
                        if pattern.search(surface))
        for key in tuple(hits):
            if key + "/ifeval_kwargs" in self.entries:
                hits.add(key + "/ifeval_kwargs")
        hits = self.gate_ifeval_values(hits)
        if side in self.literal_search:
            for literal, _ in self.literal_search[side].find(text):
                hits.update(self.literal_ids[side][literal])
        return hits

    def gate_ifeval_values(self, hits):
        for key in hits & self.ifeval_values:
            group = ("detectable_format:constrained_response" if
                     self.entries[key].kind == "dolly_constraint_ifeval_options" else "startend:end_checker")
            if not any(self.entries[other].kind == f"dolly_constraint/{group}" for other in hits):
                hits.remove(key)
        return hits

    def sentence_matches(self, side, text, *, clean_asr=None):
        return self.gate_ifeval_values(self.by_sentence.get((side, text), set())
                                      | self.find(side, text, clean_asr=clean_asr))


class RowDecoder:
    """Assign sides before decoding, using shifted CE labels and the in-band protocol."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.special = {i: token for token, i in tokenizer.get_vocab().items()
                        if token.startswith("<|") or token in {"<think>", "</think>"}}
        self.headers = {self.tokenizer.encode(role + "\n", add_special_tokens=False).ids[0]: role
                        for role in ("assistant", "system", "user", "tool")}
        self.listen = "Listen; the message arrives while you think. Answer when it is complete."

    def spans(self, row, labels, roles=None):
        ids = row["input_ids"]
        if len(ids) != len(labels):
            raise ValueError("Input and CE lengths disagree")
        rt = any(self.special.get(token, "").startswith("<|rt_") for token in ids)
        channel = None
        recent_mode = None
        chat = None
        incoming = False
        header = False
        raw = []
        current = None
        stats = Counter()

        def append(side, token):
            nonlocal current
            if current is None or raw[current][0] != side:
                current = len(raw)
                raw.append((side, []))
            raw[current][1].append(token)

        user_groups = [[]]
        for index, (token, target) in enumerate(zip(ids, labels, strict=True)):
            marker = self.special.get(token, "")
            if target >= 0 and token != target:
                stats["replacement_targets"] += 1
            if marker == "<|im_start|>":
                header, chat, current = True, None, None
                recent_mode = None
                if user_groups[-1]:
                    user_groups.append([])
                continue
            if header:
                header, chat = False, self.headers.get(token)
                channel = "assistant" if chat == "assistant" else None
                continue
            if marker == "<|im_end|>":
                chat, current, incoming, channel = None, None, False, None
                recent_mode = None
                if user_groups[-1]:
                    user_groups.append([])
                continue
            if marker.startswith("<|rt_in_"):
                incoming = True
                continue
            if marker.startswith(("<|rt_wake_", "<|rt_now_", "<|rt_ts_")):
                incoming = False
                continue
            if marker in {"<|rt_t|>", "<|rt_r|>", "<think>", "</think>"}:
                new = "thinking" if marker in {"<|rt_t|>", "<think>"} else "assistant"
                if new != channel or new == "assistant":
                    current = None
                if new == "assistant" and channel != "assistant" and user_groups[-1]:
                    # Turns in the user track are joined at the row level as well. A reply
                    # can open while the same utterance is still arriving.
                    user_groups.append([])
                incoming, channel = False, new
                recent_mode = new
                continue
            if marker == "<|rt_end|>" or marker.startswith("<|rt_sleep"):
                closed_reply = marker == "<|rt_end|>" and channel == "assistant"
                incoming, channel, current = False, None, None
                if closed_reply and user_groups[-1]:
                    user_groups.append([])
                continue
            if marker in {"<|endoftext|>", "<|object_ref_start|>", "<|object_ref_end|>"}:
                continue
            writer = roles[index] if roles is not None else None
            known_writer = writer in {"env", "model", 0, 1}
            env = writer in {"env", 0} if known_writer else incoming and target < 0
            if known_writer and not env and incoming and target < 0 and not marker:
                stats[f"writer_mask_recovers_{channel or recent_mode or 'unknown'}"] += 1
            if chat in {"user", "system", "tool"}:
                append("instruction" if chat == "system" else "user", token)
            elif rt and env:
                user_groups[-1].append(token)
            elif channel and (channel == "thinking" or target >= 0):
                append(channel, target if target >= 0 and not self.special.get(target) else token)
            elif channel == "assistant":
                # A CE-masked spoken prefix is context. Keep it out of the target
                # and prevent two separated CE spans from becoming one sentence.
                current = None
                stats["masked_spoken_tokens"] += 1
            elif recent_mode and rt and (target >= 0 or
                                         (known_writer and not env and recent_mode == "thinking")):
                # Some re-laid teacher rows resume content after an input and
                # a timer without a fresh mode marker. CE supplies the writer
                # and the preceding explicit mode supplies the side.
                append(recent_mode, target if target >= 0 and not self.special.get(target) else token)
                stats[f"recovered_{recent_mode}_{'ce' if target >= 0 else 'masked'}_tokens"] += 1
            elif target >= 0:
                stats["unassigned_ce_tokens"] += 1
                if self.tokenizer.decode([target], skip_special_tokens=False).strip():
                    stats["unassigned_nonblank_ce_tokens"] += 1

        result = defaultdict(list)

        def decode(tokens):
            # Decode a side-filtered token sequence with the exporter's tokenizer path.
            return [value for _, value in decode_tracks(self.tokenizer, tokens, None)]

        for side, tokens in raw:
            for value in decode(tokens):
                if rt and side == "user" and normalize(value) == self.listen:
                    side = "instruction"
                result[side].append(value)
        for group in user_groups:
            if group:
                result["user"].extend(decode(group))
        return result, stats, decode(list(chain.from_iterable(user_groups)))


def shifted_targets(row, bt=False):
    if not bt:
        return [-100, *row["labels"][:-1]]
    # smodel.train.p2_item prefers explicit aligned labels over the model mask.
    if "label_ids" in row:
        return [-100, *row["label_ids"][1:]]
    return [-100, *(token if model else -100 for token, model in
                     zip(row["input_ids"][1:], row["model"][1:], strict=True))]


def order_counts(records, order):
    copies = Counter()
    batch, slot = -1, 0
    for entry in order:
        if entry["batch"] != batch:
            if entry["batch"] != batch + 1:
                raise ValueError("Discontinuous order manifest batches")
            batch, slot = entry["batch"], 0
        key = entry["config"], entry["row"]
        row_id, kind, _, _ = records[key]
        if (row_id, kind, slot) != (entry["id"], entry["kind"], entry["slot"]):
            raise ValueError("Order manifest entry differs from shard")
        copies[key] += 1
        slot += 1
    if copies != Counter({key: record[3] for key, record in records.items()}):
        raise ValueError("Per-row order multiplicities differ from shard copies")
    return copies


def parquet_records(root, category, columns):
    for path in sorted(root.glob(f"subsets/*/{category}/*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for record in batch.to_pylist():
                yield path.parent.parent.name, path.name.split("-00000", 1)[0], record


def spec_fields(spec):
    for field in ("text", "event_text", "wait_cue", "detail_text", "cue"):
        if isinstance(spec.get(field), str):
            yield "user", spec[field]
    for event in spec.get("events", []):
        if isinstance(event.get("text"), str):
            yield "user", event["text"]
    for constraint in spec.get("constraints", []):
        if isinstance(constraint.get("text"), str):
            yield "user", constraint["text"]
    for field in ("checkin_text", "reply"):
        if isinstance(spec.get(field), str):
            yield "assistant", spec[field]
    if isinstance(spec.get("rubric"), str):
        yield "eval_rubric", spec["rubric"]


def sheet_fields(text):
    if not text:
        return
    if text.startswith("{"):
        sheet = json.loads(text)
        for key in ("cue", "request", "interjection"):
            if isinstance(sheet.get(key), str):
                yield "user", sheet[key]
        for key in ("opening", "reply"):
            if isinstance(sheet.get(key), str):
                yield "assistant", sheet[key]
        return
    sections = re.split(r"(?m)^\*\*(Original request|Interjection|First reply|Later reply):\*\*[ \t]*", text)
    for name, body in zip(sections[1::2], sections[2::2], strict=True):
        if body := body.strip():
            yield ("assistant" if "reply" in name else "user"), body


def eval_records(release, decoder, *, include_specs=False):
    for subset, split, record in parquet_records(release, "eval_specs", ["id", "spec_json"]):
        spec = json.loads(record["spec_json"])
        yield ((subset, split, record["id"]), "spec", list(spec_fields(spec)),
               *((spec,) if include_specs else ()))
    for subset, split, record in parquet_records(release, "eval_contexts", ["id", "context_json"]):
        context = json.loads(record["context_json"])
        arrivals = context["arrivals"]
        fields = list(spec_fields(context["spec"]))
        units = context["spec"].get("units", [])
        if units:
            fields.append(("user", "".join(unit[1] for unit in units)))
        # The release's context records contain the rendered schedule, grouped by utterance.
        words = defaultdict(list)
        for arrival in arrivals:
            if isinstance(arrival, dict) and isinstance(arrival.get("ids"), list):
                words[arrival.get("utt", 0)].extend(arrival["ids"])
            elif isinstance(arrival, dict) and isinstance(arrival.get("text"), str):
                fields.append(("user", arrival["text"]))
        for tokens in words.values():
            fields.extend(("user", value) for _, value in decode_tracks(decoder.tokenizer, tokens, None))
        yield ((subset, split, record["id"]), "context", fields,
               *((context["spec"],) if include_specs else ()))
    for subset, split, record in parquet_records(release, "labels", ["id", "uid", "panel", "sheet_text"]):
        key = subset, "labels/" + split, record["id"]
        yield (key, "sheet", list(sheet_fields(record["sheet_text"])), *(({},) if include_specs else ()))
    path = release / "subsets/gsm8k/labels/raw/checkin_will_continue_windows.json"
    for window in read_json(path):
        key = "gsm8k", "wait_c", window["id"]
        yield (key, "window", [("assistant", opening["text"]) for opening in window["openings"]],
               *(({},) if include_specs else ()))


def is_wildchat(row, subset=""):
    if subset == "wildchat" or row.get("task") == "wildchat":
        return True
    provenance = row.get("provenance") or {}
    return any("wildchat" in str(value).lower() for value in (row["id"], row.get("item"), row.get("task"),
                                                              provenance.get("cell"), provenance.get("src"),
                                                              provenance.get("source")))


class Audit:
    def __init__(self, matcher):
        self.matcher = matcher
        self.training = defaultdict(Counter)
        self.eval = defaultdict(lambda: defaultdict(set))
        self.per_entry = defaultdict(Counter)
        self.sentences = defaultdict(Counter)
        self.private_sentences = defaultdict(set)
        self.stats = Counter()
        self.author_training = defaultdict(Counter)
        self.author_eval = defaultdict(set)

    def training_hits(self, fields, user_track, *, clean_asr=None):
        hits = set()
        for side, values in fields.items():
            for value in values:
                hits.update(self.matcher.find(side, value, clean_asr=clean_asr))
        for value in user_track:
            hits.update(self.matcher.find("user", value, clean_asr=clean_asr))
        return hits

    def training_row(self, fields, user_track, copies, private, ack=None, *, collect=True, clean_asr=None,
                     matched_hits=None):
        self.stats.update(distinct_rows=1, mix_rows=copies, wildchat_rows=int(private))
        hits = (self.training_hits(fields, user_track, clean_asr=clean_asr)
                if matched_hits is None else set(matched_hits))
        if ack is not None:
            inserted = {key for key in hits if self.matcher.entries[key].kind == ACK_TEACHER
                        and normalize(self.matcher.entries[key].text) == ack}
            if len(inserted) != 1:
                raise ValueError("Frozen acknowledgement did not match exactly one pool entry")
            hits.difference_update(inserted)
            hits.update(key.replace(ACK_TEACHER, ACK_INSERTED, 1) for key in inserted)
        for group in self.author_groups(hits):
            self.author_training[group].update(distinct_rows=1, mix_rows=copies)
        for key in hits:
            self.per_entry[key].update(distinct_rows=1, mix_rows=copies)
        for group in {(e.kind, e.side, e.author_class) for e in (self.matcher.entries[key] for key in hits)}:
            self.training[group].update(distinct_rows=1, mix_rows=copies)
        input_text = normalize(" ".join(user_track or fields.get("user", [])))
        for kind in ("dolly_requested_ending", "dolly_requested_reply"):
            confirmed = any(f'"{normalize(self.matcher.entries[key].text)}"' in input_text
                            for key in hits if self.matcher.entries[key].kind == kind)
            if confirmed:
                self.stats.update({f"{kind}_quoted_in_input_rows": 1, f"{kind}_quoted_in_input_mix_rows": copies})

        if not collect:
            return hits
        for side in ("assistant", "user"):
            present = {sentence for value in fields.get(side, []) for sentence in sentences(value)
                       if any(c.isalnum() for c in sentence)}
            self.sentences[side].update(present)
            if private:
                self.private_sentences[side].update(present)
                if side == "user":
                    self.private_sentences[side].update(sentence for value in user_track for sentence in sentences(value))
        return hits

    def author_groups(self, hits):
        entries = [self.matcher.entries[key] for key in hits]
        groups = {(entry.author_class, entry.side) for entry in entries}
        groups.update((f"any {name}-written text", "all")
                      for name, author in (("Claude", CLAUDE), ("Codex", CODEX))
                      if any(entry.author_class == author for entry in entries))
        return groups

    def eval_record(self, key, category, fields, *, matched_hits=None):
        self.stats[f"eval_{category}_records"] += 1
        hits = ({entry_id for side, value in fields for entry_id in self.matcher.find(side, value)}
                if matched_hits is None else matched_hits)
        for entry_id in hits:
            self.eval[entry_id][category].add(key)
        if category != "sheet":
            for group in self.author_groups(hits):
                self.author_eval[group].add(key)

    def summary(self):
        groups = self.author_training.keys() | self.author_eval.keys() | {
            ("any Claude-written text", "all"), ("any Codex-written text", "all")}
        return [dict(author_class=author, side=side, distinct_rows=self.author_training[author, side]["distinct_rows"],
                     mix_rows=self.author_training[author, side]["mix_rows"], eval_specs=len(self.author_eval[author, side]))
                for author, side in sorted(groups)]

    def totals(self):
        result = []
        groups = defaultdict(list)
        for entry in self.matcher.entries.values():
            groups[entry.kind, entry.side, entry.author_class].append(entry)
        for (kind, side, author), entries in groups.items():
            values = self.training[kind, side, author]
            by_category = {category: set().union(*(self.eval[e.id][category] for e in entries))
                           for category in ("spec", "context", "sheet", "window")}
            result.append(dict(kind=kind, side=side, author_class=author,
                               distinct_rows=values["distinct_rows"], mix_rows=values["mix_rows"],
                               eval_specs=len(by_category["spec"] | by_category["context"] | by_category["window"]),
                               eval_contexts=len(by_category["context"]), label_sheets=len(by_category["sheet"])))
        return result

    def entry_totals(self):
        result = {}
        for key in self.matcher.entries:
            values = self.per_entry[key]
            ev = self.eval[key]
            result[key] = dict(distinct_rows=values["distinct_rows"], mix_rows=values["mix_rows"],
                               eval_specs=len(ev["spec"] | ev["context"] | ev["window"]),
                               eval_contexts=len(ev["context"]),
                               label_sheets=len(ev["sheet"]))
        return result


def frozen_rows(path):
    for value in read_jsonl(path):
        yield from value if isinstance(value, list) else (value,)


def feed_frozen(audit, decoder, path, *, bt=False, wildchat_ids=None, row_counts=None, collect=True):
    counts, seen = Counter(), set()
    kinds = Counter()
    for row in frozen_rows(path):
        # The B3 canonical hash omits only draw and pair metadata. The packed
        # N1d mix uses that same copy convention. BT has unique export IDs.
        key = row["id"] if bt else row_identity(row)
        counts[key] += 1
        kinds[row.get("kind")] += 1
        if bt and wildchat_ids is not None and is_wildchat(row):
            wildchat_ids.add(row["id"])
    if row_counts is not None and kinds != row_counts:
        raise ValueError("Packed mix per-kind sizes differ from the run receipt")
    for row in frozen_rows(path):
        key = row["id"] if bt else row_identity(row)
        if key in seen:
            continue
        seen.add(key)
        labels = shifted_targets(row, bt)
        # BT retains the unmasked writer mask even on explicitly relabelled rows.
        roles = ["model" if model else "env" for model in row["model"]] if bt else None
        fields, stats, user_track = decoder.spans(row, labels, roles)
        audit.stats.update(stats)
        private = is_wildchat(row) or (wildchat_ids is not None and row["id"] in wildchat_ids)
        audit.training_row(fields, user_track, counts[key], private, collect=collect)
    if bt and (len(counts) != 31806 or sum(counts.values()) != 31806):
        raise ValueError("BT row count differs from the frozen export")


def feed_b3(audit, decoder, release, ack_rows, *, collect=True):
    records = load_training_rows(release)
    copies = order_counts(records, read_jsonl(release / "manifests/b3_final.order.jsonl"))
    metadata = read_json(release / "manifests/export_meta.json")
    if sum(copies.values()) != metadata["mix_rows"]:
        raise ValueError("B3 training size differs from release metadata")
    assigned = set()
    for key, (row_id, _, body, _) in records.items():
        row = json.loads(body)
        fields, stats, user_track = decoder.spans(row, shifted_targets(row))
        audit.stats.update(stats)
        ack = None
        if row_id in ack_rows:
            ack = normalize(ack_rows[row_id])
            if not any(ack == normalize(value) for value in fields["assistant"]):
                raise ValueError("A registered acknowledgement is missing from its CE span")
            assigned.add(row_id)
            audit.stats.update(assigned_ack_distinct_rows=1, assigned_ack_mix_rows=copies[key])
        audit.training_row(fields, user_track, copies[key], is_wildchat(row, key[0].removesuffix("_train_rows")),
                           ack if ACK_TEACHER in audit.matcher.ack_kinds else None, collect=collect)
    if assigned != set(ack_rows):
        raise ValueError("A released acknowledgement assignment has no training row")
    if (audit.stats["assigned_ack_distinct_rows"], audit.stats["assigned_ack_mix_rows"]) != (47, 94):
        raise ValueError("Unexpected frozen B3 acknowledgement assignment counts")
    for key, category, fields in eval_records(release, decoder):
        audit.eval_record(key, category, fields)


class LiteralSearch:
    """Find every exact normalized substring, including overlapping matches."""

    def __init__(self, texts):
        self.short = sorted(text for text in texts if 0 < len(text) < 5)
        self.prefixes = defaultdict(list)
        for text in sorted(texts):
            if len(text) >= 5:
                self.prefixes[text[:5]].append(text)

        def alternatives(keys):
            branches = []
            for ch, group in groupby(keys, key=lambda key: key[0]):
                tails = [key[1:] for key in group if len(key) > 1]
                branches.append(re.escape(ch) + (alternatives(tails) if tails else ""))
            return branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"

        self.pattern = re.compile(f"(?=({alternatives(sorted(self.prefixes))}))") if self.prefixes else None

    def find(self, normalized):
        for text in self.short:
            start = normalized.find(text)
            while start >= 0:
                yield text, start
                start = normalized.find(text, start + 1)
        if self.pattern:
            for match in self.pattern.finditer(normalized):
                for text in self.prefixes[match[1]]:
                    if normalized.startswith(text, match.start()):
                        yield text, match.start()


def parquet_fields(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        yield from batch.to_pylist()


def ami_documents(storage):
    """Scan both the continuous transcript and the rewriter's few-shot rendering."""
    from analysis.exp02.ami_fillers import sentences as ami_sentences, stream

    paths = sorted((storage / "data/ami/x/words").glob("*.words.xml"))
    if not paths:
        raise ValueError("Missing raw AMI word transcripts")
    for path in paths:
        words = stream(path)
        transcript = [text for _, _, text, _ in words]
        yield "AMI", path, re.sub(r" ([.,!?;:])", r"\1", " ".join(transcript))
        for sentence in ami_sentences(words):
            rendered, previous_end = [], None
            for start, end, text, punctuation in sentence:
                if previous_end is not None and start - previous_end >= 0.4:
                    rendered.append(f"({start - previous_end:.1f} s)")
                if punctuation and rendered:
                    rendered[-1] += text
                else:
                    rendered.append(text)
                previous_end = end
            yield "AMI", path, " ".join(rendered)


def source_documents(storage):
    """Yield the raw records, with dataset field boundaries retained."""
    raw = storage / "data/p2v2_src"
    cache = datasets_cache(storage)
    for name, pattern, fields in (
        ("GSM8K", "openai___gsm8k/main/*/*/gsm8k-*.arrow", ("question", "answer")),
        ("MATH", "EleutherAI___hendrycks_math/*/*/*/hendrycks_math-*.arrow", ("problem", "solution")),
        ("MATH", "HuggingFaceH4___math-500/*/*/*/math-500-*.arrow", ("problem", "solution")),
    ):
        paths = sorted(cache.glob(pattern))
        if not paths:
            raise ValueError(f"No cached raw records for {name} ({pattern})")
        for path in paths:
            with pa.memory_map(str(path), "r") as stream:
                for batch in pa.ipc.open_stream(stream):
                    for field in fields:
                        for value in batch[field].to_pylist():
                            yield name, path, value
    path = storage / "data/dolly/databricks-dolly-15k.jsonl"
    for row in read_jsonl(path):
        yield "Dolly", path, row["instruction"] + "\n\n" + row["context"]
        yield "Dolly", path, row["response"]
    path = storage / "data/p2v2/aqua_rat_26b64ed/train.json"
    for row in read_jsonl(path):
        for value in (row["question"], *row["options"], row["rationale"],
                      row["question"] + " " + " ".join(row["options"])):
            yield "AQuA-RAT", path, value
    path = raw / "oasst2/2023-11-05_oasst2_ready.messages.jsonl.gz"
    for row in read_jsonl(path):
        if row.get("parent_id") is None and row.get("role") == "prompter":
            yield "OASST2", path, row["text"]
    for folder, name, columns in (
        ("numinamath15", "NuminaMath", ["problem", "solution", "answer"]),
        ("wildchat1m", "WildChat", ["conversation.list.element.role", "conversation.list.element.content"]),
    ):
        paths = sorted((raw / folder / "data").glob("*.parquet"))
        if len(paths) != {"NuminaMath": 3, "WildChat": 14}[name]:
            raise ValueError(f"Incomplete raw shard set for {name}")
        for path in paths:
            for row in parquet_fields(path, columns):
                if name == "WildChat":
                    first = next((msg for msg in row["conversation"] or () if msg and msg["role"] == "user"), None)
                    if first:
                        yield name, path, first["content"]
                else:
                    for value in row.values():
                        yield name, path, value
    path = raw / "deepscaler/deepscaler.json"
    for row in read_json(path):
        for key in ("problem", "answer", "solution"):
            yield "DeepScaleR", path, row.get(key)
    yield from ami_documents(storage)


def source_batch(values, texts):
    """Prefilter fields with fixed-string matching and recover overlapping hits."""
    reader, writer = os.pipe()
    try:
        process = subprocess.Popen(
            ["rg", "--no-config", "--threads", "1", "--text", "--fixed-strings",
             "--color", "never", "-f", f"/proc/self/fd/{reader}", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, pass_fds=(reader,),
        )
    except OSError:
        os.close(writer)
        raise
    finally:
        os.close(reader)

    def write_patterns():
        with os.fdopen(writer, "w", encoding="utf-8") as patterns:
            patterns.write("\n".join(sorted(texts)) + "\n")

    with process, ThreadPoolExecutor(max_workers=1) as executor:
        writing = executor.submit(write_patterns)
        stdout, _ = process.communicate("\n".join(values) + "\n")
        if process.returncode not in (0, 1):
            raise ValueError("Source literal prefilter failed")
        writing.result()
    search = LiteralSearch(texts)
    return {text for value in stdout.split("\n") for text, _ in search.find(value)}


def source_search(storage, texts):
    hits = defaultdict(set)
    documents = Counter()
    files = defaultdict(set)
    for name, records in groupby(source_documents(storage), key=lambda doc: doc[0]):
        remaining = set(texts)
        batch = []
        for _, path, value in records:
            files[name].add(str(path))
            if isinstance(value, str):
                documents[name] += 1
                if remaining:
                    batch.append(normalize(value))
            if len(batch) == 4096:
                matched = source_batch(batch, remaining)
                for text in matched:
                    hits[text].add(name)
                remaining.difference_update(matched)
                batch.clear()
        if batch and remaining:
            for text in source_batch(batch, remaining):
                hits[text].add(name)
        print(f"Raw {name} source fields checked: {documents[name]:,}", flush=True)
    return hits, [dict(dataset=name, files=len(paths), fields=documents[name],
                       locations=sorted({str(Path(path).parent) for path in paths}))
                  for name, paths in files.items()]


def located_lines(content):
    """Normalize once and retain the original line numbers of hit starts."""
    parts, starts, lines = [], [], []
    offset = 0
    for line, value in enumerate(content.split("\n"), 1):
        if value := normalize(value):
            parts.append(value)
            starts.append(offset)
            lines.append(line)
            offset += len(value) + 1
    return " ".join(parts), starts, lines


def py_symbols(node, scope=""):
    for child in ast.iter_child_nodes(node):
        name = None
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = child.name
        elif isinstance(child, ast.Assign) and isinstance(child.targets[0], ast.Name):
            name = child.targets[0].id
        elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            name = child.target.id
        if name:
            qualified = f"{scope}.{name}" if scope else name
            yield child.lineno, child.end_lineno, qualified
            yield from py_symbols(child, qualified)
        else:
            yield from py_symbols(child, scope)


def string_values(node):
    """Read parsed and statically concatenated literals, without importing code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(string_values(part) or "{}" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = string_values(node.left), string_values(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def json_strings(value, symbol="$"):
    if isinstance(value, str):
        yield symbol, value
    elif isinstance(value, list):
        for item in value:
            yield from json_strings(item, symbol)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from json_strings(item, f"{symbol}.{key}")


def rendered_prompt_parts(code):
    """Expand static teacher prompt alternatives, including named system-text joins."""
    assignments = {target.id: node.value for node in ast.walk(code) if isinstance(node, ast.Assign)
                   and node.col_offset == 0 for target in node.targets if isinstance(target, ast.Name)}

    def alternatives(node):
        if isinstance(node, ast.Name) and node.id in assignments:
            return alternatives(assignments[node.id])
        if isinstance(node, ast.IfExp):
            return alternatives(node.body) | alternatives(node.orelse)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            mapping = assignments.get(node.value.id)
            if isinstance(mapping, ast.Dict):
                if isinstance(node.slice, ast.Constant):
                    return set().union(*(alternatives(v) for key, v in zip(mapping.keys, mapping.values, strict=True)
                                         if isinstance(key, ast.Constant) and key.value == node.slice.value))
                return set().union(*(alternatives(v) for v in mapping.values))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return {left + right for left, right in product(alternatives(node.left), alternatives(node.right))}
        value = string_values(node)
        return {value} if value is not None else set()

    methods = [node for node in ast.walk(code) if isinstance(node, ast.FunctionDef)
               and (node.name.startswith("prompt") or node.name in {"p3_reply_cue", "reply_facts"})]
    used = {node.id for method in methods for node in ast.walk(method) if isinstance(node, ast.Name)}
    for name in sorted(used & assignments.keys()):
        node = assignments[name]
        for value in (node.values if isinstance(node, ast.Dict) else [node]):
            for form in sorted(alternatives(value)):
                yield form, value.lineno
    for method in methods:
        body = method.body[1:] if ast.get_docstring(method) is not None else method.body
        for statement in body:
            for node in ast.walk(statement):
                if isinstance(node, ast.BinOp) or string_values(node) is not None:
                    for form in sorted(alternatives(node)):
                        yield form, node.lineno


def repo_literals(texts, revision=None, *, exclude=()):
    """Search the tracked checkout, parsed data strings, and teacher prompt values."""
    names = git("ls-tree", "-r", "--name-only", "-z", revision) if revision else git("ls-files", "-z")
    paths = set(filter(None, names.split("\0"))).difference(exclude)
    matches = defaultdict(set)
    search = LiteralSearch(texts)
    checked = hashlib.sha256()
    teacher_values = 0
    rendered_prompts = 0
    for name in sorted(paths):
        path = ROOT / name
        raw = (subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:./{name}"])
               if revision else path.read_bytes())
        checked.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
        content = raw.decode("utf-8-sig", errors="surrogateescape")
        suffix = path.suffix
        symbols = []
        if suffix == ".py":
            try:
                code = ast.parse(content)
            except (SyntaxError, UnicodeError):
                if name == "rtstream/teacher.py":
                    raise
            else:
                symbols = sorted(py_symbols(code), key=lambda symbol: (symbol[2].count("."), symbol[0]), reverse=True)
        elif suffix == ".md":
            headers = [(i, f"heading@L{i}") for i, line in enumerate(content.split("\n"), 1)
                       if re.match(r"^#{1,6}\s", line)]
            symbols = [(i, j - 1, title) for (i, title), (j, _) in
                       zip(headers, headers[1:] + [(content.count("\n") + 2, "")])]

        def symbol_at(line):
            return next((symbol for first, last, symbol in symbols if first <= line <= last), f"L{line}")

        normalized, starts, lines = located_lines(content)
        for sentence, position in search.find(normalized):
            line = lines[bisect_right(starts, position) - 1]
            matches[sentence].add((name, symbol_at(line), line, "tracked text"))
        if suffix == ".py" and symbols:
            for node in ast.walk(code):
                value = string_values(node)
                if value is None:
                    continue
                is_prompt = name == "rtstream/teacher.py" or (
                    name in {"rtstream/teacher_rules.py", "rtstream/p3_wait_pilot.py", "analysis/exp02/build3_repair.py"}
                )
                if is_prompt:
                    teacher_values += 1
                for sentence, _ in search.find(normalize(value)):
                    matches[sentence].add((name, symbol_at(node.lineno), node.lineno,
                                           "teacher source string" if is_prompt else "Python string"))
            if name in {"rtstream/teacher.py", "rtstream/teacher_rules.py"}:
                parts = (rendered_prompt_parts(code) if name == "rtstream/teacher.py" else
                         ((string_values(node.value), node.lineno) for node in code.body
                          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                          and node.targets[0].id in {"CANT_TELL_CUE", "EARLY_STUB_CUE"}))
                for value, line in set(parts):
                    if value is None:
                        continue
                    rendered_prompts += 1
                    for sentence, _ in search.find(normalize(value)):
                        matches[sentence].add((name, symbol_at(line), line, "teacher prompt"))
        elif suffix in {".json", ".jsonl"}:
            chunks = enumerate(content.splitlines(), 1) if suffix == ".jsonl" else [(0, content)]
            for line, chunk in chunks:
                try:
                    value = json.loads(chunk)
                except ValueError:
                    continue
                for symbol, string in json_strings(value):
                    for sentence, _ in search.find(normalize(string)):
                        matches[sentence].add((name, symbol, line, "JSON string"))
                if name.startswith("docs/exp02/p2_calibration_") and name.endswith("_episodes.json"):
                    for i, episode in enumerate(value):
                        for j, row in enumerate(episode.get("rows", ())):
                            if row.get("who") in {"Reply", "Thinking"}:
                                for sentence, _ in search.find(normalize(row["text"])):
                                    symbol = f"$[{i}].rows[{j}].text"
                                    matches[sentence].add((name, symbol, line, "teacher calibration excerpt"))
    return matches, dict(tracked_files=len(paths), tracked_contents_sha256=checked.hexdigest(),
                         teacher_source_strings=teacher_values, teacher_prompt_parts=rendered_prompts)


@lru_cache(maxsize=None)
def commit_author(commit):
    if not commit:
        return OTHER
    subject = git("show", "-s", "--format=%s", commit).strip()
    if subject.startswith("Brief:"):
        return OTHER
    if re.match(r"Merge .*\(Codex\b", subject) or re.search(r"\bCodex(?:,| run| collfix|\))", subject):
        return CODEX
    body = git("show", "-s", "--format=%an%n%B", commit)
    if "Co-Authored-By: Codex" in body:
        return CODEX
    if "Co-Authored-By: Claude" in body or "Claude-Session:" in body:
        return CLAUDE
    return OTHER


@lru_cache(maxsize=None)
def blamed_line(path, line, revision=None):
    if line <= 0:
        return git("log", "-1", "--format=%h", revision or "HEAD", "--", path).strip()
    blame = git("blame", "-l", "-L", f"{line},{line}", *(revision,) if revision else (), "--", path).split()
    if not blame:
        raise ValueError(f"Missing blame for {path}:{line}")
    commit = blame[0].lstrip("^")
    return commit[:12] if set(commit) != {"0"} else ""


def repo_evidence(matches, revision=None):
    groups = defaultdict(set)
    for path, symbol, line, source in matches:
        groups[path, symbol].add((line, source))
    for (path, symbol), locations in sorted(groups.items()):
        line = min(line for line, _ in locations)
        pending_audit = path in {"analysis/exp02/release_text_provenance.py", "tests/test_release_text_provenance.py"}
        latest = git("log", "-1", "--format=%h", "--", path).strip() if pending_audit else None
        commit = blamed_line(path, line, revision) if latest or not pending_audit else ""
        representations = sorted({kind for _, kind in locations})
        author = CODEX if pending_audit else commit_author(commit)
        if "teacher calibration excerpt" in representations:
            author = TEACHER
        yield dict(source=f"{path}:{symbol}", line=line or None, commit=commit,
                   author_class=author, representations=representations)


def legacy_generated_wordings(storage, release):
    pools = release / "subsets/wordings/pools"
    sources = defaultdict(set)

    def note(name, leaves):
        for leaf in leaves:
            if isinstance(leaf, str):
                rendered = no_arrival_punctuation(leaf)
                for sentence in chain(sentences(leaf), sentences(rendered)):
                    sources[sentence].add(name)

    for name in ("wordings_v4", "confirm_pool", "null_remarks_heldout", "unseen_remarks", "wait_cues_eval"):
        value = read_json(pools / f"{name}.json")
        if name == "confirm_pool":
            leaves = chain(value["train"], value["eval"])
        elif name == "unseen_remarks":
            leaves = (row["text"] for row in value["kept"])
        elif name == "wordings_v4":
            leaves = chain.from_iterable(chain(value["train"].values(), value["heldout_eval"].values()))
        elif name == "null_remarks_heldout":
            leaves = chain.from_iterable(value["keep"].values())
        else:
            leaves = chain.from_iterable(value.values())
        note(name, leaves)
    for path in sorted((storage / "runs/rt_p3").glob("wait_*/train_cues.json")):
        note(f"{path.parent.name}/train_cues", chain.from_iterable(read_json(path).values()))
    path = storage / "runs/rt_p3/wait_scale2/specs_B_final.json"
    note("wait_scale2/specs_B_final (Qwen check-ins)", (spec.get("checkin_text") for spec in read_json(path)))
    return sources


def legacy_source_sentences(storage, texts):
    hits = defaultdict(set)

    def note(name, value):
        if isinstance(value, str):
            for sentence in sentences(value):
                if sentence in texts:
                    hits[sentence].add(name)
                rendered = no_arrival_punctuation(sentence)
                if rendered in texts:
                    hits[rendered].add(name)

    for name, path in (
        ("Dolly", "data/dolly/databricks-dolly-15k.jsonl"),
        ("Dolly", "data/p2v2/clean_dolly.jsonl"),
        ("WildChat", "data/p2v2/clean_wildchat.jsonl"),
        ("OASST2", "data/p2v2/clean_oasst2.jsonl"),
        ("AQuA-RAT", "data/p2v2/clean_aqua.jsonl"),
        ("MATH", "data/p2v2/clean_math_train.jsonl"),
        ("NuminaMath", "data/p2v2/clean_numina.jsonl"),
    ):
        for row in read_jsonl(storage / path):
            for key in ("question", "instruction", "context", "response", "text"):
                note(name, row.get(key))
    cache = datasets_cache(storage)
    for path in cache.glob("openai___gsm8k/main/*/*/gsm8k-*.arrow"):
        with pa.memory_map(str(path), "r") as stream:
            for batch in pa.ipc.open_stream(stream):
                for name in ("question", "answer"):
                    for value in batch[name].to_pylist():
                        note("GSM8K", value)
    return hits


def model_id(value):
    if not isinstance(value, str):
        return None
    if match := re.search(r"models--([^/]+)--([^/]+)", value):
        return "/".join(match.groups())
    if re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        return value
    if re.fullmatch(r"Qwen[\w.-]+", value):
        return f"Qwen/{value}"
    return {"rt_base_markers": "Qwen/Qwen3-1.7B", "rt_base_markers_4b": "Qwen/Qwen3-4B"}.get(Path(value).name)


@lru_cache(maxsize=None)
def log_model(path):
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if match := re.search(r"config: model='([^']+)'", line):
                    if name := model_id(match[1]):
                        return name
    return None


def generation_search(storage, texts, decoder):
    """Match complete normalized sentences in generated fields and model token spans."""
    hits = defaultdict(dict)
    files = set()
    absent = set()
    root = storage / "runs"

    def note(path, receipt, model, values):
        if not path.is_file():
            return
        key = str(path.parent.relative_to(storage)), model
        if not model:
            absent.add(str(path.relative_to(storage)))
            return
        files.add(path)
        matched = set()
        for value in values:
            if isinstance(value, str):
                normalized = normalize(value)
                if normalized in texts:
                    matched.add(normalized)
                matched.update(text for text in sentences(value) if text in texts)
        evidence = dict(run_dir=str((receipt.parent if not path.is_relative_to(root) else path.parent).relative_to(storage)),
                        model_id=model, receipt=str(receipt.relative_to(storage)),
                        output_file=path.name, match="exact normalized sentence or field")
        for text in matched:
            hits[text].setdefault(key, evidence)

    def json_note(path, receipt, model, get_values):
        if path.is_file():
            note(path, receipt, model, get_values(read_json(path)))

    def jsonl_note(path, receipt, model, get_values):
        if path.is_file():
            note(path, receipt, model, (value for row in read_jsonl(path) for value in get_values(row)))

    build = root / "timing/build3"
    for receipt in sorted(chain((build / "wordings").glob("*/receipt.json"),
                                (build / "wordings_r2").glob("*/receipt.json"),
                                (build / "wordings_r2_codex").glob("*/receipt.json"))):
        meta = read_json(receipt)
        path = receipt.parent / "candidates.json"
        if path.is_file() and meta.get("candidates_sha256") and digest(path) != meta["candidates_sha256"]:
            raise ValueError(f"Wording generation receipt hash differs for {path}")
        json_note(path, receipt, model_id(meta.get("model")), lambda pool: (value for _, value in json_strings(pool)))

    for generation in sorted((build / "fix_dev/run3/texts").glob("**/gen/generation.json")):
        meta = read_json(generation)
        if meta["stub"]:
            continue
        run = generation.parent.parent
        for filename, para, output_fields in (
            ("raw.jsonl", "requests.json", ("text",)),
            ("texts.jsonl", "manifest.json", ("text", "alternates")),
            ("attempts.jsonl", "manifest.json", ("output", "candidates")),
        ):
            receipt, path = run / para, generation.parent / filename
            if filename not in meta["files"] or not receipt.is_file():
                continue
            if digest(path) != meta["files"][filename]:
                raise ValueError(f"Generation output hash differs for {path}")
            request = read_json(receipt)
            if meta["requests_sha256"] != request["requests_sha256"]:
                raise ValueError(f"Generation request hash differs for {path}")
            jsonl_note(path, receipt, model_id(request["model"]),
                       lambda row: (val for field in output_fields
                                    for symbol, val in json_strings(row.get(field))
                                    if not symbol.endswith(".reasons")))

    rt = root / "rt_p3"
    for folder, logs in (("null_remarks", ("gen.log",)), ("null_remarks_checked", ("../null_remarks/gen.log",)),
                         ("ood_probes/p1", ("../p1_gen.log", "../p1b_gen.log")),
                         ("ood_probes/p1_release", ("../p1r3_gen.log", "../p1r2_gen.log", "../p1b_gen.log"))):
        run = rt / folder
        receipt = next((p for p in (run / log for log in logs) if log_model(p)), run / logs[0])
        for filename in ("candidates.json", "remarks.json"):
            json_note(run / filename, receipt, log_model(receipt), lambda obj: (
                val for field in ("keep", "kept", "candidates", "irrelevant", "backchannel", "filler", "like_correction")
                for symbol, val in json_strings(obj.get(field))
                if not any(symbol.endswith("." + key) for key in ("id", "type", "category", "hash", "reason"))))

    for path in sorted((root / "p3v3/remarks").glob("r[0-3]/**/raw_*.json")):
        generation = read_json(path)
        if generation.get("mock") is not False:
            continue
        by_model = defaultdict(list)
        for row in generation["rows"]:
            by_model[model_id(row.get("generator"))].append(row.get("text"))
        for model, values in by_model.items():
            note(path, path, model, values)

    for path in sorted(rt.glob("wait_*/train_cues.json")):
        receipt = path.parent / "prep.log"
        json_note(path, receipt, log_model(receipt), lambda obj: chain.from_iterable(obj.values()))
    path = rt / "wait_scale2/specs_B_final.json"
    receipt = path.parent / "more_cands.log"
    json_note(path, receipt, log_model(receipt), lambda obj: (spec.get("checkin_text") for spec in obj))
    path = rt / "final_tests/wait_cues.json"
    # This file's builder has a pinned Qwen snapshot but no generation receipt.
    if path.is_file():
        absent.add(str(path.relative_to(storage)))

    for path in sorted((rt / "chat_mix").glob("completions*.jsonl")):
        receipt = path.with_name(path.stem.replace("completions", "gen") + ".log")
        jsonl_note(path, receipt, log_model(receipt), lambda row: (row.get("completion"),))

    # Rewriting and subsequent answer generation can use different engines.
    # The rewriter job's saved output is outside runs and carries no model ID.
    # Use its matching generation log when present.
    rewrite = storage / "data/p2v2/pilot_aux/rewrite_raw.jsonl"
    rewrite_logs = sorted(chain(root.glob("p2v2_pilot/*rewrit*.log"), root.glob("p2v2_gpu/*rewrit*.log")))
    receipt = next((log for log in rewrite_logs if log_model(log)), None)
    if receipt is not None and rewrite.is_file():
        def rewrites(row):
            segments = [seg["text"] for seg in row.get("segments") or ()]
            return [*segments, " ".join(segments)]

        jsonl_note(rewrite, receipt, log_model(receipt), rewrites)
    elif rewrite.is_file():
        absent.add(str(rewrite.relative_to(storage)))

    def teacher_values(row, tokenizer):
        if "ids" not in row or "roles" not in row:
            return
        for role, track in groupby(zip(row["ids"], row["roles"], strict=True), key=lambda pair: pair[1]):
            if role != "model":
                continue
            ids = [token for token, _ in track]
            # Split work at control markers, which also delimit target spans in the audit.
            for is_marker, piece in groupby(ids, key=lambda token: token in decoder.special):
                if not is_marker:
                    yield tokenizer.decode(list(piece), skip_special_tokens=False)

    # Raw teacher generations have a colocated run_info. Clean derivatives, model
    # evaluations, stubs, and report sheets are excluded from this evidence.
    patterns = ("rt_p2/full/*/run_info.json", "p2v2_pilot/*/run_info.json", "rt_p3/wait_*/gen/run_info.json",
                "p2v2_rm/d2_repair/**/run_info.json", "timing/checkin_p2/**/run_info.json",
                "timing/build3/**/gen*/run_info.json", "timing/dolly_panel/**/run_info.json",
                "p3v3/noise/*/run_info.json")
    for receipt in sorted({p for pattern in patterns for p in root.glob(pattern)}):
        if any(part.startswith(("pytest", "stub")) for part in receipt.relative_to(root).parts):
            continue
        run = receipt.parent
        episode_files = [path for path in (run / "episodes.jsonl", run / "episodes.jsonl.gz") if path.is_file()]
        if not episode_files:
            continue
        meta = read_json(receipt)
        model = model_id(meta.get("base") or meta.get("model"))
        for path in episode_files:
            # Base teacher traces use the Qwen3 tokenizer vocabulary. Its added
            # protocol marker IDs match the frozen release tokenizer.
            jsonl_note(path, receipt, model, lambda row: teacher_values(row, decoder.tokenizer))
    return hits, dict(files=len(files), files_without_model_evidence=sorted(absent))


def repeated(audits, legacy_matcher, storage, release, decoder):
    """Recover the original cohorts, then apply the ordered evidence checks."""
    original = DATASETS[:3]
    selected = {side: set().union(*({s for s, n in audits[d].sentences[side].items() if n >= 5}
                                  for d in original)) for side in ("assistant", "user")}
    legacy_matches = {side: {s: legacy_matcher.sentence_matches(side, s) for s in selected[side]} for side in selected}
    missing = {s for side in selected for s in selected[side] if not legacy_matches[side][s]}
    old_generated = legacy_generated_wordings(storage, release)
    old_source = legacy_source_sentences(storage, missing)
    checks = {"assistant": {s for s in selected["assistant"] if not legacy_matches["assistant"][s]
                            and s not in old_generated},
              "user": {s for s in selected["user"] if not legacy_matches["user"][s]
                       and s not in old_generated and s not in old_source}}
    if tuple(map(len, checks.values())) != (1831, 876):
        raise ValueError(f"Original recurring sentence cohort sizes differ: {tuple(map(len, checks.values()))}")
    print("Reproduced original recurring cohorts: assistant 1,831, user 876", flush=True)
    repo, repo_coverage = repo_literals(checks["assistant"] | checks["user"])
    print("Tracked and teacher literal searches complete", flush=True)
    source, source_coverage = source_search(storage, checks["user"])
    print("Raw source dataset search complete", flush=True)
    generated, generation_coverage = generation_search(storage, checks["user"] - source.keys(), decoder)
    print("Receipt-backed open-model output search complete", flush=True)
    private = set().union(*(values for audit in audits.values() for values in audit.private_sentences.values()))
    records, misses, unresolved = {}, [], {}
    classes = defaultdict(Counter)
    for side, values in selected.items():
        records[side] = []
        for n, value in enumerate(sorted(values, key=lambda s: (-max(audits[d].sentences[side][s]
                                                                   for d in original), s)), 1):
            rid, evidence = f"{side}.{n:05d}", []
            checked = value in checks[side]
            ids = sorted(legacy_matches[side][value])
            if checked:
                if side == "user" and value in source:
                    classification, evidence = SOURCE, sorted(source[value])
                elif side == "user" and value in generated:
                    classification = GENERATED
                elif value in repo:
                    classification = MISS
                else:
                    classification = TEACHER if side == "assistant" else UNRESOLVED
                classes[side][classification] += 1
            elif ids:
                classification = "inventory wording"
            elif value in old_generated:
                classification, evidence = GENERATED, sorted(old_generated[value])
            else:
                classification, evidence = SOURCE, sorted(old_source[value])
            row = dict(id=rid, classification=classification, inventory_ids=ids, evidence=evidence,
                       rows={d: audits[d].sentences[side][value] for d in DATASETS})
            if checked:
                row["original_cohort"] = True
            records[side].append((value, row))
            if checked and classification == GENERATED:
                row["generation"] = list(generated[value].values())
            if classification == MISS:
                # A word fragment may be found in hundreds of documents. Record
                # the number of literal locations and a representative source.
                rank = {"teacher prompt": 0, "teacher source string": 1, "teacher calibration excerpt": 2,
                        "Python string": 3, "JSON string": 4, "tracked text": 5}
                best = min(repo[value], key=lambda hit: (rank[hit[3]], hit[0], hit[2], hit[1]))
                hit = next(repo_evidence({best}))
                row["repo_match"] = hit
                row["repo_literal_locations"] = len(repo[value])
                entry_id = f"inventory_miss.{rid}"
                row["inventory_ids"] = [entry_id]
                misses.append(Entry(entry_id, entry_id, value, None, hit["source"], hit["author_class"], side,
                                    hit["commit"], False, exact_substring=True))
            if classification == UNRESOLVED:
                unresolved[value] = row["rows"]
            if "WildChat" in source.get(value, ()) or "WildChat" in old_source.get(value, ()):
                private.add(value)
    for side_records in records.values():
        for value, row in side_records:
            if value not in private and value not in unresolved:
                row["sentence"] = value
    repo_coverage.update(assistant_checked=len(checks["assistant"]), user_checked=len(checks["user"]),
                         assistant_literal_hits=len(checks["assistant"] & repo.keys()),
                         assistant_teacher_string_hits=sum(any(hit[3] == "teacher source string" for hit in repo.get(s, ()))
                                                           for s in checks["assistant"]),
                         assistant_teacher_prompt_hits=sum(any(hit[3] == "teacher prompt" for hit in repo.get(s, ()))
                                                           for s in checks["assistant"]))
    return ({side: [row for _, row in rows] for side, rows in records.items()}, misses, unresolved, private,
            dict(class_counts=classes, repo_search=repo_coverage, raw_sources=source_coverage,
                 generation_search=generation_coverage))


def write_private(output, unresolved):
    path = output / "private_unresolved_user.tsv"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output, delete=False) as stream:
        try:
            os.fchmod(stream.fileno(), 0o600)
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("sentence", *DATASETS))
            for sentence, counts in sorted(unresolved.items(), key=lambda item: (-sum(item[1].values()), item[0])):
                writer.writerow((sentence, *(counts[name] for name in DATASETS)))
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


EXCLUSIONS = (
    ("rtstream/teacher.py: SYS*, RESUME*, BOXED, LIVE_LABEL, REPLY*, B_CUE*, FSEG_CUE, FPLAN_CUE*, "
     "LATECONS_CUE, UPTAKE_CUE, ACK*_CUE, CONT4_NOTE, NULLACK*, LMATH_CUE, SHORTMATH_CUE, APPEND_CUES",
     "Transient prompts to the teacher. Exact recurring literal hits enter the inventory alongside the fixed "
     "correction examples."),
    ("rtstream/teacher.py: Teacher.open_v4, Teacher.open_v2, Teacher.decide_wait; rtstream/teacher_rules.py: CANT_TELL_CUE",
     "Early and garble stubs are teacher generations. Wait check-ins splice spec.checkin_text supplied by Qwen generation; the ten authored prompt examples are searched separately."),
    ("rtstream/p3_wait_pilot.py: CHECKIN_ASK, CUE_ASK, CUE_DESC; rtstream/p3_final_specs.py: CUE_CATS",
     "Prompts or categories for Qwen wording generation. The retained cues, including punctuation supplied by the builder, have Qwen lexical provenance."),
    ("rtstream/p3_null_remarks.py: DESC, TARGET; released null_remarks_heldout, unseen_remarks, wait_cues_eval",
     "Generation prompts, selection quotas and open-model wording output. The release's exact pool strings are used as classification evidence."),
    ("analysis/exp02/build3_wordings.py; build3_confirm_words.py; build3_additions.py; wordings_v4, confirm_pool, heldout_phrases",
     "Open-model wording and holdout indexes, with the authored value slots, reserves and test stubs inventoried separately."),
    ("analysis/exp02/null_v2.py: REMARK, ACK regexes; analysis/exp02/build3_checkin.py: OMITTED",
     "Detector rules and rejected ack alternatives."),
    ("analysis/exp02/timing_*; p3_*; checkin_*; build3_*; collision_*; null_v2*; rtstream/rl_native_*",
     "Runner flags, labels, modes, paths, logging, judge prompts and report prose are control metadata. The row/spec strings with an identified insertion path appear in the inventory."),
    ("smodel/sb_timing.py:TEMPL, TRIG, demo_rounds",
     "Exp 01 pause-round corpus. The audited streaming exporter never uses this generator's demonstrations."),
    ("analysis/exp02/build3_regen.py:RETIRED_ADDITION_FORMS; build3_repair.py:CUE_PHRASES",
     "The retired bank forms are covered by the collision JSON. CUE_PHRASES identifies leaks from the transient repair prompt."),
    ("rtstream/p2v2_rewrite.py:build_prompt, test; rtstream/closed_loop.py:user_prompt; rtstream/p2v2_cards.py:LABELS",
     "Open-model rewrite or user-simulation prompts, regression fixtures and card labels."),
    ("rtstream/arrival.py: _fillers; released ami_stats/ami_fillers.json",
     "AMI dataset-derived filler vocabulary and frequencies. Shared forms can also appear in fixed P2 event lists."),
    ("rtstream/asr_noise.py; rtstream/p2_clean.py: md_rewrite, _plain; punctuation/spacing transforms",
     "Deterministic rendering of input or teacher text. Without the pre-transform token history, literal occurrences of common replacement words cannot identify which rows used those edits."),
    ("smodel/sb_general.py: REL, _words, render",
     "Claude-written scaffolding and relations appear under PARA. IFEval kwargs are counted only inside matched "
     "PARA surfaces. Numeric arguments are included. The nth paragraph may be adjusted by the builder, and "
     "END_PHRASES are supplied by the builder."),
    ("Chat template role headers, timing tokens, IDs, numeric gold values and task metadata",
     "Structural tokens or derived metadata. Natural-language payloads are scanned by side."),
)


def markdown(result):
    lines = [
        "# Released text provenance", "",
        f"Repository revision `{result['commit']}`.", "",
        "Training counts measure normalized wording on the declared side. Rows count once per kind, even when "
        "multiple members match. Mix counts use the order manifest for B3 and stored draws for BT, N1d160 and guard. "
        "Author-class and side summaries count each matching row once per group. The Claude and Codex union "
        "rows count across all sides. Eval specs count the union of each spec and its released context. "
        "Label-sheet counts are separate because "
        "each sheet may quote multiple replies for one spec.", "",
        "A wording match documents text presence. The approved B3 ack assignment manifest establishes direct "
        "insertion for its registered rows, and all assignments were checked against CE spans. "
        "Common phrases, explicitly requested answer strings and prompt echoes may also occur in model output.", "",
        "Matching normalizes apostrophes, quotes and whitespace. The inventory also lists the explicit alternate "
        "surfaces of forms when speech rendering suppresses punctuation. Case is preserved. ASR-edited surfaces "
        "and fillers inside a phrase can prevent a match. Counts are exact for the listed surface patterns.", "",
        "The decoder follows the stream markers and shifted CE targets. Where a re-laid stream resumes supervised "
        "content after a timer without marking a new mode, the preceding explicit mode supplies the side. The "
        "JSON records the number of these tokens and any targets whose side could not be established.", "",
        "## Assistant targets", "",
    ]
    for dataset, report in result["datasets"].items():
        stats = report["counts"]
        counts = {row["kind"]: row for row in report["totals"] if row["side"] == "assistant"}
        def fmt(kind):
            return f"{counts[kind]['distinct_rows']:,} / {counts[kind]['mix_rows']:,}"

        lines.extend([
            f"- **{dataset}**. Builder-inserted ack pool {fmt(ACK_INSERTED)}, teacher-produced ack pool wording "
            f"{fmt(ACK_TEACHER)}, requested Dolly END_PHRASES wording "
            f"{fmt('dolly_requested_ending')}, IFEval constrained-response wording {fmt('dolly_requested_reply')} "
            "(distinct rows / draws). The matching assistant wording was also quoted in the user input in "
            f"{stats.get('dolly_requested_ending_quoted_in_input_rows', 0):,} ending rows and "
            f"{stats.get('dolly_requested_reply_quoted_in_input_rows', 0):,} constrained-reply rows."
        ])
    lines.extend(["",
                  "The direct check-in insertion in B3 is the approved acknowledgement before silence. The ordinary "
                  "check-in is selected from Qwen's check-in wording candidate files and spliced by the teacher. "
                  "After-answer reactions use the teacher acknowledgement prompts when a reply is retained. The "
                  "long-math status path opens a model reply and samples one sentence from Qwen before returning to "
                  "thinking. The teacher file supplies the instructions for that sentence.", ""])
    for dataset, report in result["datasets"].items():
        stats = report["counts"]
        lines.extend([f"## {dataset}", "",
                      f"{stats['distinct_rows']:,} distinct training rows, {stats['mix_rows']:,} draws, "
                      f"{stats.get('eval_spec_records', 0):,} specs, {stats.get('eval_context_records', 0):,} contexts, "
                      f"{stats.get('eval_sheet_records', 0):,} label records, "
                      f"{stats.get('eval_window_records', 0):,} quoted check-in windows.", ""])
        if dataset == "B3":
            lines.extend([f"Verified direct ack insertions in {stats['assigned_ack_distinct_rows']:,} distinct rows "
                          f"and {stats['assigned_ack_mix_rows']:,} draws.", ""])
        lines.extend(["| Author class | Side | Distinct rows | Mix rows | Eval specs |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for row in report["summary"]:
            lines.append("| " + " | ".join(str(row[key]) for key in
                         ("author_class", "side", "distinct_rows", "mix_rows", "eval_specs")) + " |")
        lines.extend(["", "| Kind | Author class | Side | Distinct rows | Mix rows | Eval specs | Eval contexts | Label sheets |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in report["totals"]:
            lines.append("| " + " | ".join(str(row[key]) for key in
                         ("kind", "author_class", "side", "distinct_rows", "mix_rows", "eval_specs", "eval_contexts",
                          "label_sheets")) + " |")
        lines.append("")
    verification = result["verification"]
    repo = verification["repo_search"]
    lines.extend(["## Follow-up verification", "",
                  f"Searched {repo['tracked_files']:,} tracked files and decoded Python and JSON strings. "
                  f"The exact search matched {repo['assistant_literal_hits']:,} of {repo['assistant_checked']:,} "
                  "assistant candidates. "
                  f"{repo['assistant_teacher_string_hits']:,} also matched parsed literals from teacher-related "
                  f"source files ({repo['teacher_source_strings']:,} values checked). "
                  f"{repo['assistant_teacher_prompt_hits']:,} matched static teacher prompt parts and rendered "
                  f"system-text alternatives ({repo['teacher_prompt_parts']:,} checked). "
                  "The scanner preserved case and punctuation, normalized whitespace and typographic quotes, "
                  "and included substrings and overlapping matches. Incidental substrings and excerpts in reports "
                  "are counted as literal inventory misses. Author classes follow the tracked source's Git "
                  "provenance or the speaker roles recorded in calibration excerpts.", "",
                  f"Tracked content digest (SHA-256) `{repo['tracked_contents_sha256']}`.", "",
                  "| Original cohort | Class | Sentences |", "| --- | --- | ---: |"])
    for side, counts in verification["class_counts"].items():
        for classification, count in sorted(counts.items()):
            lines.append(f"| {side} | {classification} | {count:,} |")
    lines.extend(["", "| Raw source | Files | Text fields |", "| --- | ---: | ---: |"])
    for row in verification["raw_sources"]:
        lines.append(f"| {row['dataset']} | {row['files']:,} | {row['fields']:,} |")
    generated = verification["generation_search"]
    lines.extend(["", f"Open-model search read {generated['files']:,} output files with model evidence. "
                  "JSON records the generation directory, model ID, and receipt or generation log for resolved matches. "
                  "The JSON also lists output files lacking model evidence.", "",
                  "The private TSV contains remaining user sentences and their distinct-row counts. "
                  "Inventory-miss rankings sum distinct rows across all four datasets.", "",
                  "| Template ID | Distinct rows |", "| --- | ---: |"])
    for row in verification["top_user_inventory_misses"]:
        lines.append(f"| {row['template_id']} | {row['distinct_rows']:,} |")
    lines.append("")
    lines.extend(["## Inventory sources", "",
                  "The JSON contains each exact wording, slot pattern and per-entry count.", "",
                  "| Kind | Entries | Source | Commit | Author class | Side |",
                  "| --- | ---: | --- | --- | --- | --- |"])
    for kind, group in groupby(result["inventory"], key=lambda e: e["kind"]):
        entries = list(group)
        first = entries[0]
        lines.append(f"| {kind} | {len(entries)} | `{first['source']}` | `{first['commit']}` | "
                     f"{first['author_class']} | {first['side']} |")
    lines.extend(["", "## Candidates excluded", ""])
    lines.extend(f"- `{source}` — {why}" for source, why in result["excluded"])
    lines.extend(["", "## Recurring sentences", "",
                  "A sentence enters the table if it occurs in at least five distinct rows of B3, BT or N1d160. "
                  "Counts include every distinct row with the normalized sentence, including counts below five in "
                  "the other datasets, including Guard. WildChat wording is suppressed. "
                  "Unresolved user wording appears in the private TSV.", ""])
    for side, records in result["repeated"].items():
        lines.extend([f"### {side.capitalize()}", "",
                      f"{len(records):,} recurring sentences or span-ending fragments.", "",
                      "| ID | Sentence | B3 | BT | N1d160 | Guard | Classification | Inventory IDs or evidence |",
                      "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"])
        for row in records:
            text = row.get("sentence", "[suppressed]").replace("|", "&#124;").replace("<", "&lt;")
            evidence = ", ".join(row["inventory_ids"] or row["evidence"])
            if "repo_match" in row:
                evidence += f" ({row['repo_match']['source']})"
            if "generation" in row:
                evidence = ", ".join(f"{r['run_dir']} ({r['model_id']})" for r in row["generation"])
            evidence = evidence.replace("|", "&#124;")
            counts = " | ".join(str(row["rows"][d]) for d in DATASETS)
            lines.append(f"| {row['id']} | {text} | {counts} | {row['classification']} | {evidence} |")
        lines.append("")
    return "\n".join(lines)


def run(storage, output):
    storage = storage.resolve()
    release = storage / B3_PATH
    timing = storage / "runs/timing"
    n1 = timing / N1_PATH
    n1_receipt = read_json(timing / "b38/N1d160/run_info.json")
    if n1_receipt["data_sha256"] != N1_SHA or digest(n1) != N1_SHA:
        raise ValueError("N1d160 mix differs from the training pin")
    bt = timing / BT_PATH
    guard = storage / GUARD_PATH
    if digest(bt) != BT_SHA or digest(guard) != GUARD_SHA:
        raise ValueError("BT or guard rows differ from their export pins")
    entries, ack_rows = inventory(storage, release)
    legacy_matcher = Matcher([e for e in entries if not e.kind.endswith("/ifeval_kwargs")
                              and e.kind not in {"dolly_constraint_ifeval_options", "dolly_constraint_builder_ending"}])
    entries = [e for e in entries if e.kind != "ack_pool"] + [
        replace(e, id=e.id.replace("ack_pool", kind, 1), kind=kind, author_class=author,
                source=e.source if kind == ACK_INSERTED else "frozen teacher targets:ack_pool overlap")
        for e in entries if e.kind == "ack_pool" for kind, author in ((ACK_INSERTED, CLAUDE), (ACK_TEACHER, TEACHER))]
    decoder = RowDecoder(Tokenizer.from_file(str(storage / "runs/rt_base_markers_4b/tokenizer.json")))
    wildchat_ids = {record["id"] for subset, _, record in parquet_records(guard.parents[3], "guard_rows", ["id"])
                    if subset == "wildchat"}

    def tally(matcher, collect):
        audits = {name: Audit(matcher) for name in DATASETS}
        feed_b3(audits["B3"], decoder, release, ack_rows, collect=collect)
        print("B3 training, evaluation and label records checked", flush=True)
        for name, path in (("BT", bt), ("N1d160", n1), ("Guard", guard)):
            feed_frozen(audits[name], decoder, path, bt=name == "BT", wildchat_ids=wildchat_ids,
                        row_counts=n1_receipt["rows"] if name == "N1d160" else None, collect=collect)
            print(f"{name} training rows checked", flush=True)
        return audits

    initial = tally(Matcher(entries), collect=True)
    records, misses, unresolved, private, verification = repeated(initial, legacy_matcher, storage, release, decoder)
    del initial
    output.mkdir(parents=True, exist_ok=True)
    write_private(output, unresolved)
    entries += misses
    matcher = Matcher(entries)
    print("Recounting the four datasets with inventory misses included", flush=True)
    audits = tally(matcher, collect=False)

    def report_entry(entry):
        ready = dict(asdict(entry), rendered_surfaces=matcher.surfaces(entry))
        if entry.exact_substring and (entry.text in private or entry.text in unresolved):
            ready.pop("text")
            ready.pop("rendered_surfaces")
        return ready

    for side_records in records.values():
        for row in side_records:
            ids = []
            for key in row["inventory_ids"]:
                if key.startswith("ack_pool."):
                    ids.extend(key.replace("ack_pool", kind, 1) for kind in (ACK_INSERTED, ACK_TEACHER)
                               if any(audit.per_entry[key.replace("ack_pool", kind, 1)] for audit in audits.values()))
                else:
                    ids.append(key)
            row["inventory_ids"] = ids
    entry_counts = {name: audit.entry_totals() for name, audit in audits.items()}
    ranked = [dict(template_id=e.id, distinct_rows=sum(counts[e.id]["distinct_rows"] for counts in entry_counts.values()))
              for e in misses if e.side == "user"]
    verification["top_user_inventory_misses"] = sorted(ranked, key=lambda row: (-row["distinct_rows"],
                                                                                row["template_id"]))[:20]
    result = dict(commit=git("rev-parse", "HEAD").strip(), n1d160_data_sha256=N1_SHA,
                  bt_data_sha256=BT_SHA, guard_data_sha256=GUARD_SHA, ack_phrases_sha256=ACK_SHA,
                  inventory=[report_entry(entry) for entry in entries], excluded=EXCLUSIONS,
                  datasets={name: dict(counts=dict(audit.stats), summary=audit.summary(), totals=audit.totals(),
                                      entries=entry_counts[name]) for name, audit in audits.items()},
                  repeated=records, verification=verification)
    (output / "provenance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "provenance.md").write_text(markdown(result), encoding="utf-8")


def main():
    """Run the copy-direction audit. Keep the original tally available for comparison."""
    from analysis.exp02.release_text_direction import run as direction_run

    parser = argparse.ArgumentParser(description=__doc__)
    add_audit_arguments(parser)
    parser.add_argument("--legacy", action="store_true", help="Reproduce the original literal audit")
    args = parser.parse_args()
    storage = audit_storage(parser, args)
    if args.legacy:
        run(storage, args.output)
    else:
        direction_run(storage, args.output.resolve(), args.round2, args.round2_private, args.baseline)


def add_audit_arguments(parser):
    parser.add_argument("storage", nargs="?", type=Path, help="Storage root (defaults to RTSTREAM_ROOT)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--round2", type=Path, help="Reuse pinned round-two evidence")
    parser.add_argument("--baseline", type=Path, help="Previous provenance JSON for the Codex family comparison")
    parser.add_argument("--round2-private", type=Path, help="Compare the previous private unresolved cohort")


def audit_storage(parser, args):
    storage = args.storage or os.environ.get("RTSTREAM_ROOT")
    if not storage:
        parser.error("set RTSTREAM_ROOT or provide a storage root before the output directory")
    return Path(storage).expanduser().resolve()


if __name__ == "__main__":
    main()
