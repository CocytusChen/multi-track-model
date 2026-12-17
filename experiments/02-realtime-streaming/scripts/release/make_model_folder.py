#!/usr/bin/env python3
"""Prepare a report checkpoint for release on Hugging Face."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile


ROPE_THETA = 1_000_000
WEIGHTS = "model.safetensors"
CONFIG_DTYPE_KEYS = ("dtype", "torch_dtype")
COPIED_FILES = ("chat_template.jinja", "generation_config.json", "tokenizer.json")
LOAD_TIME_KEYS = {"local_files_only", "is_local", "cache_dir", "token", "use_auth_token", "_commit_hash"}
MODEL_PATH_KEYS = {"name_or_path", "_name_or_path"}
TOKENIZER_TEXT_KEYS = {
    "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "chat_template",
}
BASE_PROVENANCE = {
    "base_model_id": "Qwen/Qwen3-1.7B",
    "base_model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
ROLE_PROVENANCE = {
    "final": {
        "source_checkpoint": "B3_final",
        "code_commit": "e6f8799549a2cc27095b842016d77520d408b168",
    },
    "init": {
        "source_checkpoint": "BT",
        "role": "init",
        "training_stage": "Supervised fine-tuning (BT, seed 0)",
        "report_use": "Initializer for Build 3 training",
    },
    "reference": {
        "source_checkpoint": "N1d160",
        "role": "reference",
        "training_stage": "Native joint-loss training from BT (N1d recipe, step 160)",
        "report_use": "Reference model for all report gates",
    },
}


def patch_config(config):
    rope = config.get("rope_parameters")
    theta = config.get("rope_theta")
    if config.get("model_type") != "qwen3" or config.get("rope_scaling") is not None:
        raise ValueError("Expected a Qwen3 config with default RoPE")
    if rope is None:
        # Transformers 4.57 saves the base at the top level and omits rope_parameters.
        rope = {"rope_theta": theta, "rope_type": "default"}
    if not isinstance(rope, dict) or rope.get("rope_type") != "default":
        raise ValueError("Expected a Qwen3 config with default RoPE")
    if rope.get("rope_theta") != ROPE_THETA or theta not in (None, ROPE_THETA):
        raise ValueError("Expected a consistent RoPE base of 1000000")
    return {**config, "rope_parameters": rope, "rope_theta": ROPE_THETA}


def patch_config_dtype(config, weights):
    with weights.open("rb") as stream:
        raw_size = stream.read(8)
        size = int.from_bytes(raw_size, "little")
        # Safetensors limits its JSON header to 100 MB.
        if len(raw_size) != 8 or not 0 < size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header size in {weights.name}")
        raw_header = stream.read(size)
        if len(raw_header) != size:
            raise ValueError(f"Truncated safetensors header in {weights.name}")
    try:
        header = json.loads(raw_header)
        dtypes = {tensor["dtype"] for name, tensor in header.items() if name != "__metadata__"}
        # Floating dtype names start with F (F16, F8_E4M3, etc.) or BF.
        floating_dtypes = {dtype for dtype in dtypes if dtype.startswith(("F", "BF"))}
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid safetensors dtype metadata in {weights.name}") from exc

    if len(floating_dtypes) > 1:
        raise ValueError(f"Mixed floating dtypes in {weights.name}: {', '.join(sorted(floating_dtypes))}")
    edits = []
    if floating_dtypes == {"BF16"}:
        for key in CONFIG_DTYPE_KEYS:
            if key in config and config[key] != "bfloat16":
                edits.append({
                    "file": "config.json",
                    "key": key,
                    "old": config[key],
                    "new": "bfloat16",
                    "reason": "All floating tensors in the safetensors header are BF16.",
                })
                config[key] = "bfloat16"
    return edits


def patch_tokenizer_config(config):
    config = config.copy()
    extra = config.get("extra_special_tokens")
    if isinstance(extra, list):
        if config.get("additional_special_tokens", extra) != extra:
            raise ValueError("Conflicting lists of additional special tokens")
        # Transformers 4.57 expects this field, and 5.19 accepts it as an alias.
        config["additional_special_tokens"] = config.pop("extra_special_tokens")
    return config


def is_site_path(key, value):
    if value.startswith("/") or PureWindowsPath(value).is_absolute():
        return True
    if key not in MODEL_PATH_KEYS or not value:
        return False
    if value.startswith("file:"):
        return True
    if "://" in value:
        return False
    # A bare name or org/name can be a Hub ID. Strip relative values with evidence of a local path.
    return (
        value.startswith((".", "~")) or value.endswith("/")
        or "\\" in value or value.count("/") > 1 or Path(value).exists()
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_model_folder(src, out, *, role="final", copy_weights=False):
    if role not in ROLE_PROVENANCE:
        raise ValueError(f"Unknown model role: {role}")
    src = src.resolve(strict=True)
    if out.is_symlink():
        raise ValueError("OUT must be a directory path")
    out = out.resolve()
    if out.is_relative_to(src):
        raise ValueError("OUT must be outside SRC")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("OUT must be absent or an empty directory")

    files = ("config.json", "tokenizer_config.json", *COPIED_FILES, WEIGHTS)
    for name in files:
        if not (src / name).is_file():
            raise FileNotFoundError(f"SRC is missing {name}")

    configs = {}
    removed_config_keys = {}
    for name, patch in (("config.json", patch_config), ("tokenizer_config.json", patch_tokenizer_config)):
        config = json.loads((src / name).read_text(encoding="utf-8"))
        # A leading slash can be literal token or template text.
        text_keys = TOKENIZER_TEXT_KEYS if name == "tokenizer_config.json" else ()
        removed = sorted(
            key for key, value in config.items()
            if key in LOAD_TIME_KEYS or (key not in text_keys and isinstance(value, str) and is_site_path(key, value))
        )
        for key in removed:
            del config[key]
        removed_config_keys[name] = removed
        configs[name] = patch(config)

    config_edits = patch_config_dtype(configs["config.json"], src / WEIGHTS)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-folder-", dir=out.parent) as temp:
        stage = Path(temp)
        for name, config in configs.items():
            write_json(stage / name, config)
        for name in COPIED_FILES:
            shutil.copyfile(src / name, stage / name)
        if copy_weights:
            shutil.copyfile(src / WEIGHTS, stage / WEIGHTS)
        else:
            # The staging directory and OUT are siblings, so the link survives the rename.
            (stage / WEIGHTS).symlink_to(os.path.relpath(src / WEIGHTS, start=out))

        checksums = {name: sha256(stage / name) for name in files}
        provenance = {
            **BASE_PROVENANCE,
            **ROLE_PROVENANCE[role],
            "weights_sha256": checksums[WEIGHTS],
            "removed_config_keys": removed_config_keys,
        }
        if config_edits:
            provenance["config_edits"] = config_edits
        write_json(stage / "provenance.json", provenance)
        checksums["provenance.json"] = sha256(stage / "provenance.json")
        manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
        (stage / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", choices=ROLE_PROVENANCE, default="final", help="checkpoint role (default: final)")
    parser.add_argument("--copy", action="store_true", help="copy the weights instead of linking them")
    args = parser.parse_args()
    try:
        make_model_folder(args.src, args.out, role=args.role, copy_weights=args.copy)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
