"""Paths, the base model and environment settings (one place for every site-specific value).

TURNSTREAM_ROOT (required, no default): the work directory for generated data, runs and temporary files:
  $TURNSTREAM_ROOT/data/...   generated data and the released data (docs/data.md), in the layout the builders,
                              trainers and evals read
  $TURNSTREAM_ROOT/runs/...   SFT / GRPO runs and eval outputs
  $TURNSTREAM_ROOT/raw/...    raw inputs that are not on the Hugging Face hub (Dolly jsonl, AMI annotations and audio)
  $TURNSTREAM_ROOT/tmp/...    scratch
TURNSTREAM_BASE_MODEL (default Qwen/Qwen3-1.7B) and TURNSTREAM_BASE_REVISION (default the pinned hub revision below,
  used when the model is the default hub id): the base model of every generation step, SFT run and base eval.
Small files shipped in the source tree (exclusion manifests, AMI pause pmfs) are read from the experiment folder's
data/ directory (an editable install keeps it next to the package).
"""

from __future__ import annotations

import os

DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXPERIMENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def root() -> str:
    """$TURNSTREAM_ROOT; raises if it is not set (there is no default location)."""
    r = os.environ.get("TURNSTREAM_ROOT", "")
    if not r:
        raise SystemExit("TURNSTREAM_ROOT is not set: export TURNSTREAM_ROOT=/path/to/a/work/dir (generated data, runs "
                         "and temporary files go there; see scripts/env.example.sh)")
    return r


class LazyPath(os.PathLike):
    """A path under $TURNSTREAM_ROOT that is resolved when used (str(), f-strings, open(), os.path.join), so that
    modules can define their data directories at import time without requiring TURNSTREAM_ROOT to be set then."""

    def __init__(self, *parts: str):
        self.parts = parts

    def __fspath__(self) -> str:
        return os.path.join(root(), *self.parts)

    __str__ = __fspath__

    def __format__(self, spec: str) -> str:
        return format(self.__fspath__(), spec)

    def __add__(self, other: str) -> str:
        return self.__fspath__() + other

    def __radd__(self, other: str) -> str:
        return other + self.__fspath__()

    def __repr__(self) -> str:
        return "LazyPath($TURNSTREAM_ROOT/" + "/".join(self.parts) + ")"


ROOT = LazyPath()


def lazy(*parts: str) -> LazyPath:
    return LazyPath(*parts)


def data(*parts: str) -> str:
    return os.path.join(root(), "data", *parts)


def runs(*parts: str) -> str:
    return os.path.join(root(), "runs", *parts)


def raw(*parts: str) -> str:
    return os.path.join(root(), "raw", *parts)


def tmp(*parts: str) -> str:
    return os.path.join(root(), "tmp", *parts)


def tree_data(*parts: str) -> str:
    """Small data files shipped in the source tree (the experiment folder's data/ directory)."""
    return os.path.join(EXPERIMENT_DIR, "data", *parts)


def manifest(subset: str, name: str) -> str:
    """A shipped manifest: data/<subset>/manifests/<name> in the source tree."""
    return tree_data(subset, "manifests", name)


def base_model() -> str:
    return os.environ.get("TURNSTREAM_BASE_MODEL") or DEFAULT_BASE_MODEL


def revision(model: str | None) -> str | None:
    """The pinned hub revision when `model` is the default base model id; None for local paths and other ids."""
    if model == DEFAULT_BASE_MODEL:
        return os.environ.get("TURNSTREAM_BASE_REVISION") or DEFAULT_BASE_REVISION
    return None


def hf_kw(model: str | None) -> dict:
    """Keyword arguments for transformers from_pretrained (the pinned revision of the base model id)."""
    r = revision(model)
    return {"revision": r} if r else {}


def vllm_kw(model: str | None) -> dict:
    """Keyword arguments for vllm.LLM (the pinned model and tokenizer revision of the base model id)."""
    r = revision(model)
    return {"revision": r, "tokenizer_revision": r} if r else {}


def env_flag(name: str, default: str = "") -> str:
    """A TURNSTREAM_* setting (e.g. TURNSTREAM_PAUSE_PMF, TURNSTREAM_PAUSE_INDEX, TURNSTREAM_STRIP_WAIT)."""
    return os.environ.get(name, default)
