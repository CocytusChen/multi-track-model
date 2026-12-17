"""smodel.train.check_dataset : a max_len that drops the data fails by name right after loading."""
import pytest

from smodel.train import DatasetFilterError, check_dataset


def test_empty_dataset_fails(capsys):
    with pytest.raises(DatasetFilterError, match="empty dataset"):
        check_dataset(0, 64, 2048)
    assert "0 kept, 64 dropped over max_len 2048" in capsys.readouterr().out


def test_drop_fraction():
    check_dataset(21987, 0, 4096)
    check_dataset(990, 10, 4096)                       # 1.0%: at the threshold, passes
    with pytest.raises(DatasetFilterError, match="above --max_drop_frac"):
        check_dataset(980, 20, 4096)
    check_dataset(980, 20, 4096, max_drop_frac=0.05)


def test_head_lr_tied():
    """Review D1: a head_lr that cannot reach a tied lm_head fails loudly."""
    from smodel.train import check_head_lr
    tied_names = ["model.embed_tokens.weight", "model.layers.0.mlp.up_proj.weight", "model.norm.weight"]
    check_head_lr(tied_names, True, 1e-5, 1e-5)
    with pytest.raises(ValueError, match="ties lm_head"):
        check_head_lr(tied_names, True, 1e-4, 1e-5)
    check_head_lr(tied_names + ["lm_head.weight"], False, 1e-4, 1e-5)


def test_tied_named_parameters_list_embed_only():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, tie_word_embeddings=True)
    with torch.device("meta"):
        m = Qwen3ForCausalLM(cfg)
    names = [n for n, _ in m.named_parameters()]
    assert "model.embed_tokens.weight" in names and not any("lm_head" in n for n in names)
