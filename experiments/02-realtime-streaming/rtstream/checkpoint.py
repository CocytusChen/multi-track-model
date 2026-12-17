"""Verify the RoPE base actually selected by a checkpoint loader."""

import json
from pathlib import Path

from rtstream import paths as rtpaths


def checkpoint_options(path, *, tokenizer=False):
    """Read Transformers 5 Qwen3 checkpoints in Transformers 4."""
    import transformers

    file = Path(path) / ("tokenizer_config.json" if tokenizer else "config.json")
    if not transformers.__version__.startswith("4.") or not file.is_file():
        return {}
    saved = json.loads(file.read_text())
    if tokenizer:
        extra = saved.get("extra_special_tokens")
        return dict(extra_special_tokens={}, additional_special_tokens=extra) if isinstance(extra, list) else {}
    rope = saved.get("rope_parameters")
    if saved.get("model_type") == "qwen3" and rope and saved.get("rope_theta") is None:
        if rope.get("rope_type") != "default":
            raise ValueError(f"Unsupported Qwen3 RoPE parameters at {path}")
        return dict(rope_theta=rope["rope_theta"])
    return {}


def check_rope_theta(path, config, *, revision=None, cache_dir=None):
    """Return the verified effective RoPE base when the saved config declares it."""
    source = Path(path) / "config.json"
    if not source.is_file():
        # A Hub ID may have been resolved by the loader. Never fetch a second revision.
        if Path(path).is_absolute() or Path(path).exists():
            return
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(str(path), "config.json",
                                        cache_dir=cache_dir,
                                        revision=getattr(config, "_commit_hash", None) or revision)
        if not isinstance(cached, str):
            return
        source = Path(cached)
    saved = json.loads(source.read_text())
    expected = saved.get("rope_theta")
    for field in ("rope_parameters", "rope_scaling"):
        if expected is None:
            expected = (saved.get(field) or {}).get("rope_theta")
    if expected is None:
        return
    # In 4.x rope_parameters may survive as inert metadata alongside the wrong default.
    import transformers

    actual = getattr(config, "rope_theta", None)
    if transformers.__version__.startswith("5."):
        actual = (getattr(config, "rope_parameters", None) or {}).get("rope_theta", actual)
    if actual != expected:
        raise ValueError(f"{source}: checkpoint rope_theta={expected}, effective rope_theta={actual} "
                         f"under transformers {transformers.__version__}")
    return actual


def load_hf(cls, path, **kwargs):
    kwargs = {**rtpaths.hf_kwargs(path), **kwargs}
    loaded = cls.from_pretrained(path, **kwargs)
    check_rope_theta(path, getattr(loaded, "config", loaded), revision=kwargs.get("revision"),
                     cache_dir=kwargs.get("cache_dir"))
    return loaded


def vllm_hf_config(engine):
    """Return the Hugging Face config selected by a vLLM engine."""
    vllm_config = getattr(engine, "vllm_config", None)
    config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    if config is None:
        config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    return config


def _shutdown_vllm_engine(engine):
    shutdown = getattr(engine, "shutdown", None)
    if shutdown is not None:
        shutdown()
        return

    # The synchronous vLLM v1 engine owns a renderer and an engine-core client.
    renderer = getattr(engine, "renderer", None)
    core = getattr(engine, "engine_core", None)
    try:
        if renderer is not None:
            renderer.shutdown()
    finally:
        if core is not None:
            core.shutdown()


def load_vllm(cls, *args, **kwargs):
    model = args[0] if args else kwargs["model"]
    pin = rtpaths.revision(model)
    if pin:
        kwargs.setdefault("revision", pin)
        kwargs.setdefault("tokenizer_revision", pin)
    cache = rtpaths.hf_kwargs(model).get("cache_dir")
    if cache:
        kwargs.setdefault("download_dir", cache)
    llm = cls(*args, **kwargs)
    engine = getattr(llm, "llm_engine", llm)
    try:
        check_rope_theta(model, vllm_hf_config(engine), revision=kwargs.get("revision"),
                         cache_dir=kwargs.get("download_dir"))
    except Exception as error:
        try:
            _shutdown_vllm_engine(engine)
        except Exception as shutdown_error:
            error.add_note(f"vLLM shutdown also failed with {shutdown_error!r}")
        raise
    return llm
