#!/usr/bin/env python3
"""Load a release folder with stock Transformers and run one CPU forward pass."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROPE_THETA = 1_000_000
PROMPT = "What is the capital of France?"


def check_rope_theta(config, transformers_version):
    # In 4.57, rope_parameters can survive as metadata while rope_theta drives Qwen3.
    theta = getattr(config, "rope_theta", None)
    if transformers_version.startswith("5."):
        theta = (getattr(config, "rope_parameters", None) or {}).get("rope_theta", theta)
    if theta != ROPE_THETA:
        raise ValueError(f"Transformers {transformers_version} selected rope_theta={theta}. Expected {ROPE_THETA}.")
    return theta


def token_id_maps(tokenizer, folder):
    special = {token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.all_special_tokens}
    added = tokenizer.get_added_vocab()
    decoder = tokenizer.added_tokens_decoder
    saved = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]
    for record in saved:
        token, token_id = record["content"], record["id"]
        loaded = decoder.get(token_id)
        if added.get(token) != token_id or loaded is None or loaded.special != record["special"]:
            raise ValueError(f"Tokenizer changed the ID or special status of {token!r}")
        if record["special"] and special.get(token) != token_id:
            raise ValueError(f"Tokenizer did not register special token {token!r} with ID {token_id}")
    return {"special_token_ids": special, "added_token_ids": added}


def map_sha256(mapping):
    canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_check(folder, *, dtype="float32"):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_ENABLE_PARALLEL_LOADING="false",
        HF_DEACTIVATE_ASYNC_LOAD="1",
    )
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    theta = check_rope_theta(config, transformers.__version__)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError("The tokenizer is missing its chat template")
    maps = token_id_maps(tokenizer, folder)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")

    if dtype == "config":
        expected_dtype = config.dtype
        # Transformers 4.57 defaults to FP32 unless asked to honor the config.
        dtype_kwargs = {"dtype": "auto"} if transformers.__version__.startswith("4.") else {}
    else:
        expected_dtype = getattr(torch, dtype)
        dtype_kwargs = {"dtype": expected_dtype}
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, attn_implementation="eager", **dtype_kwargs
    )
    check_rope_theta(model.config, transformers.__version__)
    if model.device.type != "cpu" or (expected_dtype is not None and model.dtype != expected_dtype):
        raise ValueError(f"Expected a CPU model with dtype {expected_dtype}, got {model.device} and {model.dtype}")
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits[0, -1].float()
        top5 = logits.topk(5)

    return {
        "python": sys.version.split()[0],
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": model.device.type,
        "dtype": str(model.dtype).removeprefix("torch."),
        "rope_theta": theta,
        "chat_template": True,
        "special_token_ids_sha256": map_sha256(maps["special_token_ids"]),
        "added_token_ids_sha256": map_sha256(maps["added_token_ids"]),
        "special_token_count": len(maps["special_token_ids"]),
        "added_token_count": len(maps["added_token_ids"]),
        "rt_marker_count": sum(token.startswith("<|rt_") for token in maps["added_token_ids"]),
        "prompt_ids": inputs["input_ids"][0].tolist(),
        "top5_ids": top5.indices.tolist(),
        "top5_logits": top5.values.tolist(),
    }, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--outdir", type=Path, help="save the JSON result and full token ID maps here")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "config"), default="float32",
                        help="CPU load dtype (default: float32; config uses the saved dtype)")
    args = parser.parse_args()
    try:
        result, maps = load_check(args.folder.resolve(strict=True), dtype=args.dtype)
        line = json.dumps(result, allow_nan=False)
        if args.outdir is None:
            print(json.dumps(maps, sort_keys=True), file=sys.stderr)
        else:
            args.outdir.mkdir(parents=True, exist_ok=True)
            (args.outdir / "token_id_maps.json").write_text(
                json.dumps(maps, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (args.outdir / "load_check.json").write_text(line + "\n", encoding="utf-8")
        print(line)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
