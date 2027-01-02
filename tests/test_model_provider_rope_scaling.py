import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

NUM_GPUS = 0


def _load_model_provider(monkeypatch):
    modules = {
        "megatron": types.ModuleType("megatron"),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.models": types.ModuleType("megatron.core.models"),
        "megatron.core.models.gpt": types.ModuleType("megatron.core.models.gpt"),
        "megatron.core.models.gpt.gpt_layer_specs": types.ModuleType("megatron.core.models.gpt.gpt_layer_specs"),
        "megatron.core.transformer": types.ModuleType("megatron.core.transformer"),
        "megatron.core.transformer.multi_latent_attention": types.ModuleType(
            "megatron.core.transformer.multi_latent_attention"
        ),
        "megatron.core.transformer.spec_utils": types.ModuleType("megatron.core.transformer.spec_utils"),
        "megatron.core.transformer.transformer_config": types.ModuleType(
            "megatron.core.transformer.transformer_config"
        ),
        "megatron.training": types.ModuleType("megatron.training"),
        "megatron.training.arguments": types.ModuleType("megatron.training.arguments"),
        "slime.utils.misc": types.ModuleType("slime.utils.misc"),
    }
    modules["megatron.core"].tensor_parallel = types.SimpleNamespace()
    modules["megatron.core.models.gpt"].GPTModel = torch.nn.Module

    class NativeMLASelfAttention(torch.nn.Module):
        pass

    modules["megatron.core.transformer.multi_latent_attention"].MLASelfAttention = NativeMLASelfAttention
    layer_specs = modules["megatron.core.models.gpt.gpt_layer_specs"]
    layer_specs.get_gpt_decoder_block_spec = lambda *args, **kwargs: None
    layer_specs.get_gpt_layer_local_spec = lambda *args, **kwargs: None
    layer_specs.get_gpt_layer_with_transformer_engine_spec = lambda *args, **kwargs: None
    modules["megatron.core.transformer.spec_utils"].import_module = lambda value: value
    modules["megatron.core.transformer.transformer_config"].TransformerConfig = object
    modules["megatron.training.arguments"].core_transformer_config_from_args = lambda args: types.SimpleNamespace()
    modules["slime.utils.misc"].load_function = lambda value: value
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_path = Path(__file__).resolve().parents[1] / "slime" / "backends" / "megatron_utils" / "model_provider.py"
    module_name = "test_model_provider_rope_scaling_module"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_provider_forwards_rope_scaling_factor(monkeypatch):
    module = _load_model_provider(monkeypatch)
    captured = {}

    def fake_gpt_model(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(**kwargs)

    monkeypatch.setattr(module, "GPTModel", fake_gpt_model)
    args = types.SimpleNamespace(
        transformer_impl="local",
        spec=None,
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        multi_latent_attention=False,
        moe_use_legacy_grouped_gemm=False,
        fp8_param_gather=False,
        padded_vocab_size=128256,
        max_position_embeddings=131072,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=False,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=500000,
        use_rope_scaling=True,
        rope_scaling_factor=32.0,
        mtp_num_layers=None,
    )

    module._get_model_provider_func(args)()

    assert captured["rope_scaling"] is True
    assert captured["rope_scaling_factor"] == pytest.approx(32.0)


@pytest.mark.unit
def test_llama32_presets_set_rope_scaling_factor():
    root = Path(__file__).resolve().parents[1]
    for name in ("llama3.2-3B-Instruct.sh", "llama3.2-3B-Instruct-amd.sh"):
        preset = (root / "scripts" / "models" / name).read_text(encoding="utf-8")
        assert "--rope-scaling-factor 32.0" in preset, name
        assert "--rotary-scaling-factor" not in preset, name
