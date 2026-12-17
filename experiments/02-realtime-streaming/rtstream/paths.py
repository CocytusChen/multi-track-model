"""Work directories and model defaults for experiment 02."""

from __future__ import annotations

import os
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TEACHERS = {
    "8B": "Qwen/Qwen3-8B",
    "32B": "Qwen/Qwen3-32B",
    "FP8": "Qwen/Qwen3.8-27B-FP8",
}
DEFAULT_TEACHER_8B_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def root() -> str:
    location = os.environ.get("RTSTREAM_ROOT")
    if not location:
        raise SystemExit("Set RTSTREAM_ROOT to the work directory (see scripts/env.example.sh)")
    return os.path.abspath(os.path.expanduser(location))


def data(*parts: str) -> str:
    return os.path.join(root(), "data", *parts)


def runs(*parts: str) -> str:
    return os.path.join(root(), "runs", *parts)


def raw(*parts: str) -> str:
    return os.path.join(root(), "raw", *parts)


def tmp(*parts: str) -> str:
    return os.path.join(root(), "tmp", *parts)


def transport() -> Path:
    return Path(os.environ.get("RTSTREAM_TRANSPORT") or tmp("sm_p4"))


def train_python() -> str:
    return os.environ.get("TRAIN_PYTHON") or sys.executable


def vllm_python() -> str:
    return os.environ.get("VLLM_PYTHON") or sys.executable


def base_model() -> str:
    return os.environ.get("RTSTREAM_BASE_MODEL") or DEFAULT_BASE_MODEL


def teacher_model(size: str = "8B") -> str:
    return os.environ.get(f"RTSTREAM_TEACHER_{size}") or TEACHERS[size]


def revision(model: str | os.PathLike) -> str | None:
    model = os.fspath(model)
    if os.path.isabs(model) or Path(model).exists():
        return None
    if model == base_model():
        return os.environ.get("RTSTREAM_BASE_REVISION") or (
            DEFAULT_BASE_REVISION if model == DEFAULT_BASE_MODEL else None
        )
    if model == teacher_model():
        return os.environ.get("RTSTREAM_TEACHER_8B_REVISION") or (
            DEFAULT_TEACHER_8B_REVISION if model == TEACHERS["8B"] else None
        )
    return None


def hf_kwargs(model: str | os.PathLike) -> dict:
    pin = revision(model)
    if not pin:
        return {}
    options = {"revision": pin}
    if cache := os.environ.get("RTSTREAM_HUB_CACHE"):
        options["cache_dir"] = cache
    return options


def model_snapshot(model: str | os.PathLike, *, cache_dir: str | None = None) -> str:
    """Resolve local weights for readers that hash or inspect checkpoint files."""
    path = Path(model).expanduser()
    if path.is_dir() or path.is_absolute():
        return str(path)
    from huggingface_hub import snapshot_download

    model_cache = cache_dir or os.environ.get("RTSTREAM_HUB_CACHE")
    return snapshot_download(os.fspath(model), revision=revision(model), cache_dir=model_cache)


def snapshot_path(storage: str | os.PathLike | None = None) -> Path:
    """Code snapshot used for comparisons with the original training run."""
    return Path(os.environ.get("RTSTREAM_REFERENCE_CODE") or Path(storage or root()) / "code/ab28365")


def datasets_cache(storage: str | os.PathLike | None = None) -> Path:
    override = os.environ.get("RTSTREAM_DATASETS_CACHE") or os.environ.get("HF_DATASETS_CACHE")
    if override:
        return Path(override)
    hf_home = os.environ.get("HF_HOME")
    return Path(hf_home) / "datasets" if hf_home else Path(storage or root()) / "cache/huggingface/datasets"


def hub_cache() -> Path:
    override = os.environ.get("RTSTREAM_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    if override:
        return Path(override)
    hf_home = os.environ.get("HF_HOME")
    return Path(hf_home) / "hub" if hf_home else Path(root()) / "cache/huggingface/hub"


def wordlist() -> Path:
    return Path(os.environ.get("RTSTREAM_WORDLIST") or raw("american-english"))
