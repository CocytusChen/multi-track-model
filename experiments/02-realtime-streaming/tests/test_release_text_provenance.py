import gzip
import json
import subprocess

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from analysis.exp02 import release_text_provenance as provenance
from analysis.exp02 import release_text_direction as direction
from analysis.exp02 import release_text_tables


def entry(text, *, side="user", whole=False):
    return provenance.Entry(
        "example.001", "example", text,
        provenance.slot_regex(text) if "{" in text else None,
        "example.py:FORM", provenance.CLAUDE, side, "test", whole,
    )


def test_confirm_value_slot_and_side():
    matcher = provenance.Matcher([entry("You’re right, the number is {value}.")])
    assert matcher.find("user", "You’re right, the number is 1,200.5.") == {"example.001"}
    assert matcher.find("user", "You're right, the number is twenty-one.") == {"example.001"}
    assert matcher.find("user", "You’re right, the number is .") == set()
    assert matcher.find("assistant", "You’re right, the number is 12.") == set()


def test_quote_normalization_preserves_case_and_punctuation():
    assert provenance.normalize("  “I’m\tready.”\n") == '"I\'m ready."'
    matcher = provenance.Matcher([entry("I’m ready.", side="assistant", whole=True)])
    assert matcher.find("assistant", "I'm ready.") == {"example.001"}
    assert matcher.find("assistant", "i'm ready.") == set()
    assert matcher.find("assistant", "I'm ready!") == set()
    assert list(provenance.sentences("Dr. Lee is ready. So am I!")) == ["Dr. Lee is ready.", "So am I!"]


def test_rt_user_thinking_and_assistant_target():
    words = ("[UNK]", "<|im_start|>", "user", "Listen;", "the", "message", "arrives", "while", "you",
             "think.", "Answer", "when", "it", "is", "complete.", "<|im_end|>", "assistant", "<|rt_in_0|>",
             "A", "B", "<|rt_t|>", "Thinking.", "<|rt_r|>", "Masked.", "Target.", "<|rt_end|>", "system", "tool")
    vocab = {word: index for index, word in enumerate(words)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    decoder = provenance.RowDecoder(tokenizer)
    row = dict(input_ids=[vocab[word] for word in words[1:words.index("<|rt_end|>") + 1]])
    row["labels"] = [t if words[t] in {"Thinking.", "Target."} else -100 for t in row["input_ids"][1:]] + [-100]
    sides, stats, user_track = decoder.spans(row, provenance.shifted_targets(row))
    assert set(sides) == {"instruction", "user", "assistant", "thinking"}
    assert sides["instruction"] == [decoder.listen]
    assert sides["thinking"] == ["Thinking."]
    assert sides["assistant"] == ["Target."]
    assert sides["user"] == ["A B"]
    assert stats["masked_spoken_tokens"] == 1
    assert user_track == ["A B"]


def test_bt_precedence_and_shift():
    assert provenance.shifted_targets(
        {"input_ids": [1, 2, 3], "model": [0, 1, 1], "label_ids": [-100, -100, 4]}, bt=True
    ) == [-100, -100, 4]
    assert provenance.shifted_targets({"input_ids": [1, 2, 3], "model": [0, 0, 1]}, bt=True) == [-100, -100, 3]


def test_relaid_reply_after_sleep_retains_the_reply_mode():
    words = ("[UNK]", "<|im_start|>", "user", "system", "assistant", "tool", "<|rt_r|>", "First.",
             "<|rt_sleep_1|>", "<|rt_in_0|>", "Heard.", "Second.", "<|rt_end|>")
    vocab = {word: index for index, word in enumerate(words)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    decoder = provenance.RowDecoder(tokenizer)
    row = dict(input_ids=[vocab[word] for word in ("<|im_start|>", *words[4:5], *words[6:])])
    targets = [token if words[token] in {"First.", "Second."} else -100 for token in row["input_ids"]]
    fields, stats, _ = decoder.spans(row, targets)
    assert fields["assistant"] == ["First.", "Second."]
    assert fields["user"] == ["Heard."]
    assert stats["recovered_assistant_ce_tokens"] == 1
    assert not stats["unassigned_ce_tokens"]


def test_order_manifest_copies_and_row_deduplication():
    records = {("gsm8k_train_rows", "key"): ("row", "wait", "{}", 2)}
    first = {"config": "gsm8k_train_rows", "row": "key", "batch": 0, "slot": 0, "id": "row", "kind": "wait"}
    second = dict(first, batch=1)
    counts = provenance.order_counts(records, [first, second])
    audit = provenance.Audit(provenance.Matcher([entry("Please wait.")]))
    audit.training_row({"user": ["Please wait. Please wait."]}, [], counts[("gsm8k_train_rows", "key")], False)
    assert audit.totals()[0]["distinct_rows"] == 1
    assert audit.totals()[0]["mix_rows"] == 2
    assert audit.sentences["user"]["Please wait."] == 1


def test_sheet_fields_preserve_inline_quoted_replies():
    sheet = """## Sample
**Original request:** A question.
**Interjection:** Please wait.
**First reply:**

First sentence.

**Later reply:** Another sentence.
"""
    assert list(provenance.sheet_fields(sheet)) == [
        ("user", "A question."), ("user", "Please wait."),
        ("assistant", "First sentence."), ("assistant", "Another sentence."),
    ]


def test_literal_search_finds_overlaps_after_exact_normalization():
    lookup = provenance.LiteralSearch({"Fair as it is.", "as it is.", "it is.", "is.", "fair"})
    content, starts, lines = provenance.located_lines("Heading\n\nFair    as\n it is.")
    hits = dict(lookup.find(content))
    assert hits == {"Fair as it is.": 8, "as it is.": 13, "it is.": 16, "is.": 19}
    assert (starts, lines) == ([0, 8, 16], [1, 3, 4])


def test_rendered_teacher_parts_include_static_alternatives_and_python_escapes():
    code = provenance.ast.parse(
        "SYS = {'a': 'Speak. ', 'b': 'Listen. '}\n"
        "CUE = 'He said ' '\\\"ready\\\".'\n"
        "def prompt():\n"
        "    return SYS[variant] + CUE\n"
    )
    forms = {text for text, _ in provenance.rendered_prompt_parts(code)}
    assert 'Speak. He said "ready".' in forms
    assert 'Listen. He said "ready".' in forms


def test_ack_assignment_and_author_unions_are_counted_per_row_and_spec():
    ack = entry("Please wait.", side="assistant", whole=True)
    teacher = provenance.replace(ack, id=provenance.ACK_TEACHER + ".001", kind=provenance.ACK_TEACHER,
                                 author_class=provenance.TEACHER)
    inserted = provenance.replace(ack, id=provenance.ACK_INSERTED + ".001", kind=provenance.ACK_INSERTED)
    audit = provenance.Audit(provenance.Matcher([teacher, inserted, entry("Question coming.")]))
    fields = {"assistant": ["Please wait."], "user": ["Question coming."]}
    audit.training_row(fields, [], 2, False, ack="Please wait.")
    audit.training_row(fields, [], 3, False)
    for category in ("spec", "context"):
        audit.eval_record(("set", "test", "1"), category, [(side, values[0]) for side, values in fields.items()])
    stats = {row["kind"]: row for row in audit.totals()}
    assert stats[provenance.ACK_INSERTED]["mix_rows"] == 2
    assert stats[provenance.ACK_TEACHER]["mix_rows"] == 3
    summary = {row["author_class"]: row for row in audit.summary() if row["side"] == "all"}
    assert summary["any Claude-written text"]["distinct_rows"] == 2
    assert summary["any Claude-written text"]["mix_rows"] == 5
    assert summary["any Claude-written text"]["eval_specs"] == 1


def test_kwargs_attribution_requires_the_matching_paraphrase():
    para = provenance.replace(entry("Use {num_words} words."),
                              kind="dolly_constraint/length_constraints:number_words")
    kwargs = provenance.replace(para, id=f"{para.id}/ifeval_kwargs", kind=f"{para.kind}/ifeval_kwargs",
                                author_class=provenance.IFEVAL)
    matcher = provenance.Matcher([para, kwargs])
    assert matcher.find("user", "Use 41 words.") == {para.id, kwargs.id}
    assert matcher.find("user", "I received 41 words.") == set()


def test_private_tsv_has_only_text_and_counts_with_private_permissions(tmp_path):
    provenance.write_private(tmp_path, {"Example only.": dict.fromkeys(provenance.DATASETS, 2)})
    path = tmp_path / "private_unresolved_user.tsv"
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.read_text().splitlines() == ["sentence\tB3\tBT\tN1d160\tGuard", "Example only.\t2\t2\t2\t2"]


def test_source_batch_keeps_substrings_inside_larger_literal_hits():
    fields = ["This exact line spans several words.", "Case stays fixed."]
    candidates = {"exact line spans", "line spans", "spans several words.", "case stays"}
    assert provenance.source_batch(fields, candidates) == candidates - {"case stays"}


def test_ami_scan_preserves_transcript_and_fewshot_pauses(tmp_path):
    words = tmp_path / "data/ami/x/words"
    words.mkdir(parents=True)
    transcript = words / "sample.words.xml"
    transcript.write_text(
        '<words><w starttime="0.0" endtime="0.1">Please</w>'
        '<w starttime="0.7" endtime="0.9">continue</w>'
        '<w starttime="0.9" endtime="0.9" punc="true">.</w>'
        '<w starttime="1.0" endtime="1.1">Thanks</w></words>'
    )
    assert list(provenance.ami_documents(tmp_path)) == [
        ("AMI", transcript, "Please continue. Thanks"),
        ("AMI", transcript, "Please (0.6 s) continue."),
        ("AMI", transcript, "Thanks"),
    ]


def test_filler_and_asr_surfaces_match_only_on_user_side():
    template = entry("Please use exactly {N} words.")
    matcher = provenance.Matcher([template], filler_robust=True)
    assert matcher.find("user", "Please um use, uh, exactly 4 words!") == {template.id}
    heard = "Please um utilize exactly 4 words!"
    asr = (heard, "Please use exactly 4 words.")
    assert matcher.find("user", heard) == set()
    assert matcher.find("user", heard, clean_asr=asr) == {template.id}
    assert matcher.find("user", "Please rely on five words.", clean_asr=asr) == set()
    assert matcher.find("assistant", heard, clean_asr=asr) == set()


def test_writer_mask_separates_masked_thought_continuation_after_input():
    words = ("[UNK]", "<|im_start|>", "user", "system", "assistant", "tool", "<|rt_t|>", "First.",
             "<|rt_in_0|>", "Heard.", "Think.", "<|rt_end|>")
    vocab = {word: index for index, word in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    decoder = provenance.RowDecoder(tok)
    row = dict(input_ids=[vocab[w] for w in ("<|im_start|>", "assistant", *words[6:])])
    fields, stats, user = decoder.spans(row, [-100] * len(row["input_ids"]), [0, 0, 1, 1, 0, 0, 1, 1])
    assert fields["thinking"] == ["First. Think."]
    assert user == ["Heard."]
    assert stats["writer_mask_recovers_thinking"] == 1


def test_origin_requires_assigned_ack_and_an_explicit_request():
    phrase = "That is all for now."
    ack = provenance.replace(entry("Sure.", side="assistant"), kind=provenance.ACK_INSERTED, id="ack")
    ending = provenance.replace(entry(phrase, side="assistant"), kind="dolly_requested_ending", id="ending")
    entries = {item.id: item for item in (ack, ending)}
    fields = {"assistant": ["Sure.", phrase], "user": ['End with "' + phrase + '"']}
    groups, families = direction.release_origins(entries, [ending], {"ack", "ending"}, fields, (), "Sure.")
    assert (direction.INSERTED_CLAUDE, "assistant") in groups
    assert (direction.REQUESTED, "assistant") in groups
    assert (direction.OPEN, "assistant") in groups
    assert (direction.REQUESTED, "assistant", "dolly_requested_ending") in families
    assert (direction.INSERTED_CLAUDE, "assistant", provenance.ACK_INSERTED) in families
    fields["user"] = ['The sign reads "' + phrase + '"']
    groups, _ = direction.release_origins(entries, [ending], {"ack", "ending"}, fields, ())
    assert (direction.INSERTED_CLAUDE, "assistant") not in groups
    assert (direction.REQUESTED, "assistant") not in groups


def test_truncated_raw_archive_records_its_coverage(tmp_path):
    dump = tmp_path / "episodes.jsonl.gz"
    dump.write_bytes(gzip.compress(b'{"example": 1}\n')[:-5])
    damaged = set()
    assert list(direction.raw_records(dump, damaged)) == [{"example": 1}]
    assert damaged == {dump}


def test_box_cleanup_reproduces_target_without_claiming_raw_wording():
    raw = r"The result is \boxed{5}."
    assert "The result is 5." not in raw
    assert ("rtstream/p2_clean.py:strip_box", "The result is 5.") in list(direction.reply_rewrites(raw))


def test_fragments_allow_word_infix_and_short_question_with_unique_member():
    first = entry("Please answer which city lies east of here?")
    second = provenance.replace(entry("Tell me which city lies west of here."), id="example.002")
    fragments = direction.UserFragments(provenance.Matcher([first, second], filler_robust=True))
    assert fragments.candidates("Which city lies") == {first.id, second.id}
    assert fragments.candidates("lies, uh, east of here.") == {first.id}
    assert fragments.candidates("of here?") == {first.id, second.id}
    assert fragments.candidates("of here.") == set()
    assert fragments.candidates("east of") == set()
    assert fragments.candidates("least of here.") == set()


def test_fragment_ending_slot_uses_the_inventory_of_requested_endings():
    template = entry('Finish the report with "{end_phrase}" on a separate line.')
    ending = provenance.replace(entry("The map is complete!"), id="example.002",
                                kind="dolly_constraint_builder_ending")
    fragments = direction.UserFragments(provenance.Matcher([template, ending], filler_robust=True))
    assert fragments.candidates('Finish the report with "The map is complete!"') == {template.id}
    assert fragments.candidates('Finish the report with "A different phrase!"') == set()


def test_asr_fragment_projects_only_unique_spans_with_complete_edits():
    noise = ("Please um tell me which tree supplies shade?", "Please tell me which oak provides shade?")
    assert direction.asr_fragment("which tree supplies shade?", noise) == "which oak provides shade?"
    assert direction.asr_fragment("supplies shade?", noise) == ""
    assert direction.asr_fragment("shade?", noise) == ""
    assert direction.asr_fragment("red tree?", ("red tree red tree", "red oak red oak")) == ""


def test_ambiguous_fragment_requires_a_unique_match_on_every_row():
    first = entry("Does the blue bicycle have a lock?")
    second = provenance.replace(entry("Does the red bicycle have a lock?"), id="example.002")
    matcher = provenance.Matcher([first, second], filler_robust=True)
    sentence = "Bicycle have a lock?"
    fields = {"user": [sentence]}
    rows = {"B3": [
        direction.Row("B3", "one", "", "", "", 1, False, fields, [first.text], "", ()),
        direction.Row("B3", "two", "", "", "", 1, False, fields, [second.text], "", ()),
    ]}
    matches, by_row = direction.match_user_fragments(rows, matcher, {sentence})
    assert matches == {sentence: {first.id, second.id}}
    assert by_row == {("B3", "one"): {sentence: {first.id}}, ("B3", "two"): {sentence: {second.id}}}
    rows["B3"][1].track = []
    assert direction.match_user_fragments(rows, matcher, {sentence}) == ({}, {})


def test_fragment_recount_and_family_unions_deduplicate():
    claude = provenance.replace(entry("Do you know the origin of oak trees?"), id="a", kind="p2_detail")
    codex = provenance.replace(entry("Please continue answering."), id="b", kind="collision_train_continue",
                               author_class=provenance.CODEX)
    matcher = provenance.Matcher([claude, codex], filler_robust=True)
    fields = {"user": ["Origin of oak trees?", "Please continue answering."]}
    row = direction.Row("B3", "sample-row", "", "", "", 3, False, fields, [], "", ())
    spec = ("set", "test", "1")
    evals = [(spec, category, [("user", e.text) for e in (claude, codex)]) for category in ("spec", "context")]
    data = direction.final_tables({"B3": [row]}, matcher, evals,
                                  {("B3", "sample-row"): {"Origin of oak trees?": {claude.id}}})["B3"]
    assert data["counts"]["fragment_rows_verified"] == data["counts"]["fragment_rows_added_to_inventory_kinds"] == 1
    family = next(item for item in data["release_families"] if item["family"] == "p2_remarks")
    union = next(item for item in data["final"] if item["origin"] == direction.INSERTED_UNION)
    for item in (family, union):
        assert tuple(item[key] for key in release_text_tables.COUNT_FIELDS) == (1, 3, 1)


def test_unresolved_rows_without_inventory_or_pool_family():
    template = provenance.replace(entry("Please keep going."), id="continue", kind="collision_train_continue",
                                  author_class=provenance.CODEX)
    matcher = provenance.Matcher([template])
    fields = {"user": ["Unresolved wording."]}
    plain = direction.Row("B3", "plain", "", "", "", 3, False, fields, [], "corpus", ())
    covered = provenance.replace(plain, key="covered", fields={"user": [*fields["user"], template.text]})
    data = direction.final_tables({"B3": [plain, covered]}, matcher, [],
                                  unresolved_rows={"B3": {"plain", "covered"}})["B3"]
    assert data["counts"]["unresolved_rows_without_family"] == 1


def test_regenerate_release_tables_from_provenance(tmp_path):
    counts = dict(distinct_rows=1234, mix_rows=2468, eval_specs=9)
    aggregate = dict(origin="Fixture origin", side="eval_rubric", **counts)
    family = dict(aggregate, label="Fixture wording", family="fixture", source_file=["words.py:FORMS"],
                  evidence=["Source receipt | reviewed"])
    data = dict(final=[aggregate, dict(aggregate, side="all")], release_families=[family],
                ambiguous_generic_forms=[], ambiguous_generic_form_union=counts)
    datasets = ("B3", "BT", "N1d160", "Guard")
    cleanup = dict(side="assistant", site="clean.py:trim", evidence="Compared rows",
                   release_cleanup=dict(label="Trimmed", id="trim"),
                   counts={dataset: counts if dataset == "B3" else None for dataset in datasets})
    source = tmp_path / "provenance.json"
    source.write_text(json.dumps(dict(datasets=dict.fromkeys(datasets, data), insertion_sites=[cleanup])))
    actual = tmp_path / "release_tables.md"
    release_text_tables.write_release_tables(source, actual)

    expected = (
        "# Experiment 02 release text provenance\n\n"
        "Training counts use distinct frozen rows and their mix multiplicities. Evaluation counts "
        "deduplicate the released specs, contexts and windows. Families, sides and origins can overlap. "
        "Union rows deduplicate training rows and evaluation specs.\n\n"
        "A wording source must be readable by the row's builder and available before that stage's build. "
        "An assignment in a receipt takes priority. Shared forms with several eligible sources go to the "
        "earliest source and also appear under ambiguous generic forms.\n\n"
        "Assistant counts use spoken cross-entropy target spans. Thinking counts include retained model "
        "context. Cleanup counts are lower bounds from matched cleanup receipts and token comparisons. "
        "Cleanup operations can overlap. A dash in a count column indicates missing evidence.\n\n"
    )
    for dataset in datasets:
        cleanup_counts = "1,234 | 2,468 | 9" if dataset == "B3" else "— | — | —"
        expected += (
            f"## {dataset}\n\n"
            "| Origin | Side | Wording family | Source file | Evidence | Distinct rows | Mix rows | Eval specs |\n"
            "|---|---|---|---|---|---:|---:|---:|\n"
            "| Fixture origin | eval rubric | All families | — | — | 1,234 | 2,468 | 9 |\n"
            "| Fixture origin | eval rubric | Fixture wording (`fixture`) | `words.py:FORMS` | "
            "Source receipt &#124; reviewed | 1,234 | 2,468 | 9 |\n"
            "| Ambiguous generic form | user | Union | — | Deduplicated across candidate sets | 1,234 | 2,468 | 9 |\n"
            f"| Rule-based cleanup (lower bound) | assistant | Trimmed (`trim`) | `clean.py:trim` | "
            f"Compared rows | {cleanup_counts} |\n"
            "| Union | all | Fixture origin | — | — | 1,234 | 2,468 | 9 |\n\n"
        )
    assert actual.read_bytes() == expected.removesuffix("\n").encode()


def test_archived_rollout_receipts_resolve_under_storage_root(tmp_path):
    root = tmp_path / "relocated"
    timing = root / "runs/timing"
    dump = timing / "rollout.jsonl"
    dump.parent.mkdir(parents=True)
    dump.write_text(json.dumps(dict(spec={"id": "sample"}, ids=[7], roles=["model"])) + "\n")
    for relative, sources in (("b34/collect.json", {"/previous/root/runs/timing/rollout.jsonl": provenance.digest(dump)}),
                              ("b35/roll/collect.json", {})):
        receipt = timing / relative
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(dict(source_dumps=sources)))
    assert direction.rollout_writers(root, {"sample"}) == (
        {"sample": ([7], ["model"], None, "b34", {})}, ["runs/timing/rollout.jsonl"],
    )
    assert provenance.run_path(root, "runs/timing/rollout.jsonl") == dump
    with pytest.raises(ValueError, match="receipt path under runs"):
        provenance.run_path(root, "runs/../outside")


def test_git_literal_scan_uses_the_experiment_subdirectory(tmp_path, monkeypatch):
    root = tmp_path / "experiments/exp02"
    root.mkdir(parents=True)
    (root / "words.py").write_text('FORMS = ("Frozen fixture sentence.",)\n')
    (tmp_path / "outside.md").write_text("Outside fixture sentence.\n")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture")
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    tree = subprocess.check_output([*git, "write-tree"], text=True).strip()
    commit = subprocess.check_output([*git, "commit-tree", tree, "-m", "Fixture"], text=True).strip()
    subprocess.run([*git, "update-ref", "HEAD", commit], check=True)
    monkeypatch.setattr(provenance, "ROOT", root)
    (root / "words.py").write_text('FORMS = ("Current fixture sentence.",)\n')
    texts = {"Frozen fixture sentence.", "Current fixture sentence.", "Outside fixture sentence."}
    frozen, receipt = provenance.repo_literals(texts, "HEAD")
    current, _ = provenance.repo_literals(texts)
    assert frozen.keys() == {"Frozen fixture sentence."}
    assert current.keys() == {"Current fixture sentence."}
    assert receipt["tracked_files"] == 1
    hit = next(provenance.repo_evidence(frozen["Frozen fixture sentence."], "HEAD"))
    assert hit["source"].startswith("words.py:")
    assert hit["commit"] == provenance.git("rev-parse", "HEAD").strip()[:12]


def test_lineage_requires_both_a_reader_and_an_earlier_source():
    from analysis.exp02 import release_text_lineage as lineage

    old = provenance.replace(entry("Okay."), id="old", source="old.py:FORMS")
    shared = provenance.replace(old, id="shared", source="shared.py:FORMS")
    later = provenance.replace(old, id="later", source="later.py:FORMS")
    unrelated = provenance.replace(old, id="unrelated", source="unrelated.py:FORMS")
    gate = object.__new__(lineage.Gate)
    gate.entries = {e.id: e for e in (old, shared, later, unrelated)}
    gate.entry_info = {"old": (1, ""), "shared": (2, ""), "later": (3, ""), "unrelated": (0, "")}
    gate.stages = {"stage": lineage.Stage("stage", 3, "receipt.json", ())}
    gate.reads = {"stage": ("old.py:", "shared.py:", "later.py:")}
    group = ("user", "okay")
    gate.groups = dict.fromkeys(gate.entries, group)
    gate.duplicates = {group}
    hits, conflicts = gate.choose(gate.entries, ("stage",), ())
    assert hits == {"old"}
    assert conflicts == {("user", ("old.py:FORMS", "shared.py:FORMS"), "old.py:FORMS")}
    hits, conflicts = gate.choose(gate.entries, ("stage",), [("user", "okay", ("shared.py:",))])
    assert hits == {"shared"}
    assert not conflicts


def test_lineage_scans_nested_and_transitive_imports(tmp_path):
    from analysis.exp02 import release_text_lineage as lineage

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "builder.py").write_text("from pkg import middle as m\n\ndef build():\n    return m.choose()\n")
    (pkg / "middle.py").write_text(
        "from . import builder\n"
        "def choose():\n    from .words import FORMS as forms\n    return forms[0]\n"
        "def unused():\n    from .words import OTHER\n    return OTHER[0]\n"
    )
    (pkg / "words.py").write_text("FORMS = ('A sample',)\nOTHER = ('A different sample',)\n")
    reader = "pkg/builder.py:build"
    gate = object.__new__(lineage.Gate)
    gate.imports = lineage.BuilderImports(tmp_path)
    form, other = (provenance.replace(entry("A sample"), id=symbol, source=f"pkg/words.py:{symbol}")
                   for symbol in ("FORMS", "OTHER"))
    gate.entries = {e.id: e for e in (form, other)}
    gate.importable_sources = {e.source for e in (form, other)}
    gate.entry_info = {form.id: (1, ""), other.id: (1, "")}
    gate.stages, gate.reads = {}, {}
    gate.add("stage", 2, "receipt.json", (reader,))
    gate.add("earlier", 1, "earlier.json", (reader,))

    archived = "pkg/archived.py:build"
    graph = gate.imports.graph([reader, archived])
    assert gate.imports.missing_builders([reader, archived]) == {archived}
    assert gate.imported_reads(archived) == ()
    assert "pkg/archived.py" not in graph
    assert graph["pkg/builder.py"] == [dict(line=1, target="pkg/middle.py", symbol=None)]
    assert graph["pkg/middle.py"] == [
        dict(line=1, target="pkg/builder.py", symbol=None),
        dict(line=3, target="pkg/words.py", symbol="FORMS"),
        dict(line=6, target="pkg/words.py", symbol="OTHER"),
    ]
    assert gate.imported_reads(reader) == (form.source,)
    assert gate.allowed(form.id, ("stage",))
    assert not gate.allowed(form.id, ("earlier",))
    assert not gate.allowed(other.id, ("stage",))


def test_collision_plan_reads_detail_via_collision_specs():
    from analysis.exp02 import release_text_lineage as lineage

    imports = lineage.BuilderImports(provenance.ROOT)
    graph = imports.graph([lineage.COLLISION_PLAN_BUILDER])
    assert any(edge["target"] == "analysis/exp02/collision_panel.py" and edge["symbol"] == "DETAIL"
               for edge in graph["analysis/exp02/collision_specs.py"])
    assert lineage.PANEL + "DETAIL" in imports.references(lineage.COLLISION_PLAN_BUILDER)


def test_dictated_wording_credits_the_brief_and_keeps_other_forms_codex():
    from analysis.exp02 import release_text_lineage as lineage

    lexicon = provenance.replace(entry("okay"), source=lineage.PANEL + "LEXICON",
                                 commit="d044992", author_class=provenance.CODEX)
    written = provenance.replace(lexicon, text="please keep going", source=lineage.PANEL + "CONTINUE")
    revised, _, evidence, _ = lineage.source_evidence(lexicon)
    assert revised.author_class == provenance.CLAUDE
    assert "Claude (commit trailer 6303de2)" in evidence
    revised, _, evidence, _ = lineage.source_evidence(written)
    assert revised.author_class == provenance.CODEX
    assert "merge d044992" in evidence
