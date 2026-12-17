"""Packaging and isolated Transformers checks for the report models."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.release import compare_load_checks, load_check, make_model_folder


SOURCE_CONFIG = {
    "model_type": "qwen3",
    "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000},
    "max_position_embeddings": 128,
    "transformers_version": "5.19.0",
}
LEGACY_CONFIG = {
    "model_type": "qwen3",
    "max_position_embeddings": 128,
    "rope_scaling": None,
    "rope_theta": 1_000_000,
    "transformers_version": "4.57.1",
}


def write_safetensors(path, *dtypes):
    sizes = {"BF16": 2, "F32": 4, "I64": 8}
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for i, dtype in enumerate(dtypes):
        end = offset + sizes[dtype]
        header[f"weight_{i}"] = {"dtype": dtype, "shape": [1], "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + bytes(offset))


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(SOURCE_CONFIG))
    (src / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": "[PAD]",
        "unk_token": "[UNK]",
        "extra_special_tokens": ["<|rt_t|>"],
    }))
    (src / "tokenizer.json").write_text('{"added_tokens": []}')
    (src / "chat_template.jinja").write_text("{{ messages[0].content }}")
    (src / "generation_config.json").write_text("{}")
    write_safetensors(src / "model.safetensors", "F32")
    (src / "DONE").write_text("training marker")
    return src


@pytest.mark.parametrize("config", [SOURCE_CONFIG, LEGACY_CONFIG])
def test_config_patch_preserves_all_keys_and_is_idempotent(config):
    original = json.loads(json.dumps(config))
    patched = make_model_folder.patch_config(original)
    assert patched == {**config, "rope_parameters": SOURCE_CONFIG["rope_parameters"], "rope_theta": 1_000_000}
    assert original == config
    assert make_model_folder.patch_config(patched) == patched


@pytest.mark.parametrize("config", [
    {**LEGACY_CONFIG, "rope_theta": 10_000},
    {**SOURCE_CONFIG, "rope_theta": 10_000},
    {**LEGACY_CONFIG, "rope_scaling": {"rope_type": "linear", "factor": 2.0}},
    {**SOURCE_CONFIG, "rope_parameters": {"rope_type": "linear", "rope_theta": 1_000_000}},
])
def test_config_patch_rejects_incompatible_rope(config):
    with pytest.raises(ValueError, match="RoPE"):
        make_model_folder.patch_config(config)


@pytest.mark.parametrize("dtype_fields", [
    {"dtype": "float32"},
    {"torch_dtype": "float32"},
    {"dtype": "float32", "torch_dtype": "float32"},
])
def test_release_config_dtype_is_bfloat16_for_bf16_weights(source, tmp_path, dtype_fields):
    config = {**LEGACY_CONFIG, **dtype_fields}
    (source / "config.json").write_text(json.dumps(config))
    write_safetensors(source / "model.safetensors", "BF16", "BF16", "I64")
    out = tmp_path / "release"

    make_model_folder.make_model_folder(source, out, role="init")

    expected = {**make_model_folder.patch_config(config), **dict.fromkeys(dtype_fields, "bfloat16")}
    assert json.loads((out / "config.json").read_text()) == expected
    edits = json.loads((out / "provenance.json").read_text())["config_edits"]
    assert [(edit["file"], edit["key"], edit["old"], edit["new"]) for edit in edits] == [
        ("config.json", key, old, "bfloat16") for key, old in dtype_fields.items()
    ]
    assert all("safetensors" in edit["reason"] for edit in edits)


def test_release_rejects_mixed_floating_dtypes(source, tmp_path):
    write_safetensors(source / "model.safetensors", "BF16", "F32")
    out = tmp_path / "release"

    with pytest.raises(ValueError, match="Mixed floating dtypes.*BF16, F32"):
        make_model_folder.make_model_folder(source, out, role="init")
    assert not out.exists()


@pytest.mark.parametrize(("weight_dtype", "config_dtype"), [("BF16", "bfloat16"), ("F32", "float32")])
def test_release_preserves_matching_dtype(source, tmp_path, weight_dtype, config_dtype):
    config = {**make_model_folder.patch_config(SOURCE_CONFIG), "dtype": config_dtype, "torch_dtype": config_dtype}
    config_path = source / "config.json"
    make_model_folder.write_json(config_path, config)
    write_safetensors(source / "model.safetensors", weight_dtype)
    out = tmp_path / "release"

    make_model_folder.make_model_folder(source, out)

    assert (out / "config.json").read_bytes() == config_path.read_bytes()
    assert "config_edits" not in json.loads((out / "provenance.json").read_text())


@pytest.mark.parametrize("copy_weights", [False, True])
def test_make_model_folder(source, tmp_path, copy_weights):
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    out = tmp_path / "release" / "B3_final"
    if copy_weights:
        out.mkdir(parents=True)
    make_model_folder.make_model_folder(source, out, copy_weights=copy_weights)

    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    assert not (out / "DONE").exists()
    assert json.loads((out / "config.json").read_text()) == {**SOURCE_CONFIG, "rope_theta": 1_000_000}
    source_tokenizer = json.loads(before["tokenizer_config.json"])
    source_tokenizer["additional_special_tokens"] = source_tokenizer.pop("extra_special_tokens")
    assert json.loads((out / "tokenizer_config.json").read_text()) == source_tokenizer
    for name in make_model_folder.COPIED_FILES:
        assert (out / name).read_bytes() == before[name]
    weights = out / "model.safetensors"
    assert weights.read_bytes() == before[weights.name]
    assert weights.is_symlink() == (not copy_weights)
    if weights.is_symlink():
        assert not weights.readlink().is_absolute()
        assert weights.resolve() == source / weights.name
    manifest = (out / "MANIFEST.sha256").read_text().splitlines()
    assert manifest == [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(out.iterdir()) if path.name != "MANIFEST.sha256"
    ]
    assert json.loads((out / "provenance.json").read_text()) == {
        "base_model_id": "Qwen/Qwen3-1.7B",
        "base_model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "source_checkpoint": "B3_final",
        "code_commit": "e6f8799549a2cc27095b842016d77520d408b168",
        "weights_sha256": hashlib.sha256(before[weights.name]).hexdigest(),
        "removed_config_keys": {"config.json": [], "tokenizer_config.json": []},
    }
    for path in out.glob("*.json"):
        assert str(tmp_path) not in path.read_text()


@pytest.mark.parametrize(("role", "checkpoint", "config"), [
    ("init", "BT", LEGACY_CONFIG),
    ("reference", "N1d160", SOURCE_CONFIG),
])
def test_cli_model_roles(source, tmp_path, role, checkpoint, config):
    (source / "config.json").write_text(json.dumps(config))
    tokenizer_path = source / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text())
    if role == "init":
        tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens")
        tokenizer["extra_special_tokens"] = {}
        tokenizer_path.write_text(json.dumps(tokenizer))
        (source / "tokenizer.json").write_text(
            '{"added_tokens": [{"id": 2, "content": "<|rt_t|>", "special": true}]}'
        )
        (source / "added_tokens.json").write_text('{"<|rt_t|>": 2}')
        (source / "special_tokens_map.json").write_text('{"additional_special_tokens": ["<|rt_t|>"]}')

    out = tmp_path / "release"
    run = subprocess.run(
        [sys.executable, "-IB", str(make_model_folder.__file__), "--role", role, str(source), str(out)],
        capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["role"] == role
    assert provenance["source_checkpoint"] == checkpoint
    assert provenance["training_stage"] and provenance["report_use"]
    assert provenance["weights_sha256"] == hashlib.sha256((source / "model.safetensors").read_bytes()).hexdigest()
    assert (out / "model.safetensors").resolve() == source / "model.safetensors"
    assert json.loads((out / "config.json").read_text()) == make_model_folder.patch_config(config)
    assert json.loads((out / "tokenizer_config.json").read_text())["additional_special_tokens"] == ["<|rt_t|>"]
    assert (out / "tokenizer.json").read_bytes() == (source / "tokenizer.json").read_bytes()
    assert not (out / "added_tokens.json").exists()
    assert not (out / "special_tokens_map.json").exists()


@pytest.mark.parametrize("local_name", [
    "/checkpoint", "./checkpoint", "export/", "source", "source/config.json", "file:///checkpoint",
])
def test_release_strips_site_keys_from_both_configs(source, tmp_path, monkeypatch, local_name):
    monkeypatch.chdir(tmp_path)
    site_keys = {
        "local_files_only": True,
        "is_local": False,
        "cache_dir": "relative-cache",
        "token": "test-credential",
        "use_auth_token": None,
        "_commit_hash": "test-revision",
        "source_file": str(source / "model.safetensors"),
        "vocab_file": r"C:\checkpoints\vocab.json",
    }
    expected_removed = {}
    for name, local_key, repo_key in (
        ("config.json", "_name_or_path", "name_or_path"),
        ("tokenizer_config.json", "name_or_path", "_name_or_path"),
    ):
        path = source / name
        config = json.loads(path.read_text())
        config.update(site_keys)
        config[local_key] = local_name
        config[repo_key] = "org/model"
        if name == "tokenizer_config.json":
            config["unk_token"] = "/UNK"
            config["chat_template"] = "/{{ messages[0].content }}"
        path.write_text(json.dumps(config))
        expected_removed[name] = sorted([*site_keys, local_key])

    out = tmp_path / "release"
    make_model_folder.make_model_folder(source, out)

    for name, keys in expected_removed.items():
        released = json.loads((out / name).read_text())
        assert released.keys().isdisjoint(keys)
    assert json.loads((out / "config.json").read_text())["name_or_path"] == "org/model"
    tokenizer = json.loads((out / "tokenizer_config.json").read_text())
    assert tokenizer["_name_or_path"] == "org/model"
    assert tokenizer["unk_token"] == "/UNK"
    assert tokenizer["chat_template"] == "/{{ messages[0].content }}"
    provenance = (out / "provenance.json").read_text()
    assert json.loads(provenance)["removed_config_keys"] == expected_removed
    assert str(tmp_path) not in provenance
    assert "test-credential" not in provenance


def test_make_model_folder_rejects_unknown_role(source, tmp_path):
    with pytest.raises(ValueError, match="Unknown model role"):
        make_model_folder.make_model_folder(source, tmp_path / "release", role="control")
    assert not (tmp_path / "release").exists()


def test_output_cannot_be_inside_source(source):
    with pytest.raises(ValueError, match="outside SRC"):
        make_model_folder.make_model_folder(source, source / "subdir" / "release")
    assert not (source / "subdir").exists()


def run_load_check(folder, outdir):
    return subprocess.run(
        [sys.executable, "-IB", str(Path(load_check.__file__).resolve()), str(folder), "--outdir", str(outdir)],
        capture_output=True, text=True,
    )


def test_tiny_model_load_cpu(source, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    vocab = {token: idx for idx, token in enumerate(("[UNK]", "[PAD]", "<|rt_t|>", "What", "is", "the"))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["[UNK]", "[PAD]", "<|rt_t|>"])
    tokenizer.add_tokens(["extra"])
    tokenizer.save(str(source / "tokenizer.json"))
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    ))
    model.save_pretrained(source, safe_serialization=True)
    config_path = source / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("rope_theta", None)
    config["rope_parameters"] = SOURCE_CONFIG["rope_parameters"]
    config_path.write_text(json.dumps(config))

    folder, outdir = tmp_path / "release", tmp_path / "result"
    make_model_folder.make_model_folder(source, folder)
    run = run_load_check(folder, outdir)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert json.loads((outdir / "load_check.json").read_text()) == result
    maps = json.loads((outdir / "token_id_maps.json").read_text())
    assert maps["special_token_ids"] == {"[UNK]": 0, "[PAD]": 1, "<|rt_t|>": 2}
    assert maps["added_token_ids"] == {**maps["special_token_ids"], "extra": 6}
    assert result["special_token_ids_sha256"] == load_check.map_sha256(maps["special_token_ids"])
    assert result["added_token_ids_sha256"] == load_check.map_sha256(maps["added_token_ids"])
    assert result["device"] == "cpu"
    assert result["chat_template"]
    assert result["rope_theta"] == 1_000_000
    assert result["prompt_ids"] == [3, 4, 5, 0, 0, 0]
    assert len(result["top5_ids"]) == len(result["top5_logits"]) == 5


def test_cli_refuses_incorrect_rope(source, tmp_path):
    config = {**SOURCE_CONFIG, "rope_theta": 10_000}
    config["rope_parameters"] = {"rope_type": "default", "rope_theta": 10_000}
    (source / "config.json").write_text(json.dumps(config))
    outdir = tmp_path / "result"
    run = run_load_check(source, outdir)
    assert run.returncode != 0
    assert "selected rope_theta=10000" in run.stderr
    assert not outdir.exists()


def test_effective_rope_uses_version_specific_field():
    config = SimpleNamespace(rope_theta=10_000, rope_parameters={"rope_theta": 1_000_000})
    assert load_check.check_rope_theta(config, "5.19.0") == 1_000_000
    with pytest.raises(ValueError, match="selected rope_theta=10000"):
        load_check.check_rope_theta(config, "4.57.1")


def test_compare_load_checks():
    result = {
        "rope_theta": 1_000_000,
        "special_token_ids_sha256": "special",
        "added_token_ids_sha256": "added",
        "prompt_ids": [1, 2],
        "top5_ids": [0, 1, 2, 3, 4],
        "top5_logits": [5.0, 4.0, 3.0, 2.0, 1.0],
    }
    assert compare_load_checks.compare(result, result) == 0
    with pytest.raises(ValueError, match="special_token_ids_sha256"):
        compare_load_checks.compare(result, {**result, "special_token_ids_sha256": "different"})
    with pytest.raises(ValueError, match="exceeds"):
        compare_load_checks.compare(result, {**result, "top5_logits": [5.1, 4.0, 3.0, 2.0, 1.0]})
