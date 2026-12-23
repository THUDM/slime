"""Unit tests for megatron_to_hf padding_remover."""

import torch

from slime.backends.megatron_utils.megatron_to_hf.processors.padding_remover import remove_padding


def test_remove_padding_strips_vocab_padding_for_llm_and_vlm_weights():
    """remove_padding must crop padded vocab rows for both LLM and VLM language_model.* weights."""
    weight = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    for name in (
        "module.module.embedding.word_embeddings.weight",
        "module.module.output_layer.weight",
        "module.module.language_model.embedding.word_embeddings.weight",
        "module.module.language_model.output_layer.weight",
        "language_model.embedding.word_embeddings.weight",
        "language_model.output_layer.weight",
    ):
        cropped = remove_padding(name, weight, vocab_size=12)
        assert cropped.shape == (12, 4), f"Unremoved padding for {name}: {cropped.shape}"
        assert torch.equal(cropped, weight[:12])

    # Non-embedding/output layers must remain untouched
    other = remove_padding("module.module.language_model.decoder.layers.0.mlp.weight", weight, vocab_size=12)
    assert other.shape == (16, 4)
    assert torch.equal(other, weight)
