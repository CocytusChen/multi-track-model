"""Review new HF loads before a 5.19 checkpoint reaches the 4.57 trainer."""
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = Path(__file__).with_name("loader_lint_allowlist.json")
LOADERS = {"load_hf", "load_single_model", "load_ms_model", "from_pretrained"}
GUIDANCE = (
    "Route the call through p4_grpo.checkpoint_options / load_tokenizer / load_policy, "
    "or add a reviewed allowlist entry with a reason."
)


class LoaderCalls(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.calls = []

    def visit_FunctionDef(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_Call(self, node):
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in LOADERS:
            self.calls.append((".".join(self.scope) or "<module>", ast.unparse(node)))
        self.generic_visit(node)


def tracked_calls():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "*.py", ":!tests/", ":!vendor/", ":!docs/"],
        cwd=ROOT,
    )
    for path in paths.decode().split("\0"):
        if path:
            visitor = LoaderCalls()
            visitor.visit(ast.parse((ROOT / path).read_bytes(), filename=path))
            for function, snippet in visitor.calls:
                yield path, function, snippet


def key(entry):
    return entry["file"], entry["function"], entry["snippet"]


ENTRIES = json.loads(ALLOWLIST.read_text())


def test_loader_inventory():
    for entry in ENTRIES:
        assert entry["venv"] in {"trainer", "vllm", "both", "unknown"}, entry
        assert entry["can_receive_519"] in {"yes", "no", "unknown"}, entry
        assert entry["status"] in {"blessed", "legacy_safe", "review"}, entry
        assert entry["reason"].strip(), entry
        if entry["status"] == "legacy_safe":
            assert entry["can_receive_519"] == "no", entry

    # A second identical load in the same function needs its own review.
    actual = Counter(tracked_calls())
    allowed = Counter(map(key, ENTRIES))
    errors = [
        f"{label} {path}:{function}  {snippet}"
        for label, diff in (("Unreviewed", actual - allowed), ("Stale", allowed - actual))
        for path, function, snippet in diff.elements()
    ]
    assert not errors, "\n".join([GUIDANCE, *errors])


# Keep exceptions specific to the reviewed expression, independent of JSON edits.
FINDINGS = {
    ("rtstream/checkpoint.py", "load_hf", "cls.from_pretrained(path, **kwargs)"): "LL-001",
    ("smodel/model.py", "load_single_model",
     "load_hf(AutoModelForCausalLM, path, torch_dtype=dtype)"): "LL-002",
}


def trainer_cases():
    remaining = FINDINGS.copy()
    for entry in ENTRIES:
        if entry["can_receive_519"] == "yes" and entry["venv"] in {"trainer", "both"}:
            finding = remaining.pop(key(entry), None)
            marks = [pytest.mark.xfail(reason=finding, strict=True)] if finding else []
            yield pytest.param(entry, marks=marks, id=f"{entry['file']}:{entry['function']}")


@pytest.mark.parametrize("entry", list(trainer_cases()))
def test_trainer_519_loader(entry):
    assert entry["status"] == "blessed", f"{entry}\n{GUIDANCE}"
