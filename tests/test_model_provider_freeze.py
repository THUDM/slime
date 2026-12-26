import copy
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.utils.checkpoint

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
    modules["megatron.training.arguments"].core_transformer_config_from_args = lambda args: object()
    modules["slime.utils.misc"].load_function = lambda value: value
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_path = Path(__file__).resolve().parents[1] / "slime" / "backends" / "megatron_utils" / "model_provider.py"
    module_name = "test_model_provider_freeze_module"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _GLMIndexerAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_b = torch.nn.Linear(2, 2, bias=False)
        self.wk = torch.nn.Linear(2, 2, bias=False)
        self.k_norm = torch.nn.LayerNorm(2)
        self.weights_proj = torch.nn.Linear(2, 2, bias=False)
        self.linear_q_down_proj = torch.nn.Linear(2, 2, bias=False)


class _UpstreamDSAAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core_attention = torch.nn.Module()
        self.core_attention.indexer = torch.nn.Module()
        self.core_attention.indexer.linear_wq_b = torch.nn.Linear(2, 2, bias=False)
        self.core_attention.indexer.linear_wk = torch.nn.Linear(2, 2, bias=False)
        self.core_attention.indexer.k_norm = torch.nn.LayerNorm(2)
        self.core_attention.indexer.linear_weights_proj = torch.nn.Linear(2, 2, bias=False)
        self.core_attention.regular_projection = torch.nn.Linear(2, 2, bias=False)


class _Layer(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.self_attention = attention
        self.mlp = torch.nn.Linear(2, 2, bias=False)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(_GLMIndexerAttention()), _Layer(_UpstreamDSAAttention())])
        self.output_layer = torch.nn.Linear(2, 2, bias=False)


@pytest.mark.unit
def test_freeze_indexer_covers_glm_and_upstream_dsa_names(monkeypatch):
    model_provider = _load_model_provider(monkeypatch)
    model = _Model()
    args = types.SimpleNamespace(
        only_train_params_name_list=None,
        freeze_params_name_list=None,
        freeze_indexer=True,
    )

    model_provider.freeze_model_params(model, args)

    frozen = set(model._slime_frozen_indexer_param_names)
    assert frozen
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert not parameter.requires_grad, name
        else:
            assert parameter.requires_grad, name
    assert "layers.0.self_attention.linear_q_down_proj.weight" not in frozen
    assert "layers.1.self_attention.core_attention.regular_projection.weight" not in frozen
    assert "layers.0.mlp.weight" not in frozen
    assert "output_layer.weight" not in frozen


@pytest.mark.unit
def test_freeze_indexer_rejects_unrecognized_attention(monkeypatch):
    model_provider = _load_model_provider(monkeypatch)
    model = _Layer(torch.nn.MultiheadAttention(2, 1))
    args = types.SimpleNamespace(
        only_train_params_name_list=None,
        freeze_params_name_list=None,
        freeze_indexer=True,
    )

    with pytest.raises(RuntimeError, match="no recognized DSA indexer"):
        model_provider.freeze_model_params(model, args)


@pytest.mark.parametrize("legacy_spec", [False, True])
@pytest.mark.parametrize("mla", [False, True])
@pytest.mark.parametrize("legacy_mla", [False, True])
@pytest.mark.parametrize("num_experts", [None, 4])
def test_provider_supports_old_and_new_te_spec_signatures(monkeypatch, legacy_spec, mla, legacy_mla, num_experts):
    from types import SimpleNamespace

    module = _load_model_provider(monkeypatch)
    config = SimpleNamespace(q_lora_rank=None, qk_layernorm=mla)
    monkeypatch.setattr(module, "core_transformer_config_from_args", lambda args: config)
    calls = []
    if not legacy_mla:
        monkeypatch.setattr(module.MegatronMLASelfAttention, "_resolve_qk_norm_config", lambda *a: {}, raising=False)
    layer_spec = SimpleNamespace(
        submodules=SimpleNamespace(self_attention=SimpleNamespace(module=module.MegatronMLASelfAttention))
    )
    transformer_spec = SimpleNamespace(layer_specs=[layer_spec]) if num_experts else layer_spec
    monkeypatch.setattr(module, "get_gpt_decoder_block_spec", lambda *a, **kw: transformer_spec)

    if legacy_spec:

        def build_spec(
            num_experts, moe_grouped_gemm, qk_layernorm, multi_latent_attention, moe_use_legacy_grouped_gemm
        ):
            assert moe_use_legacy_grouped_gemm is True
            calls.append((num_experts, moe_grouped_gemm, qk_layernorm, multi_latent_attention))
            return layer_spec

    else:

        def build_spec(num_experts, moe_grouped_gemm, qk_layernorm, multi_latent_attention):
            calls.append((num_experts, moe_grouped_gemm, qk_layernorm, multi_latent_attention))
            return layer_spec

    monkeypatch.setattr(module, "get_gpt_layer_with_transformer_engine_spec", build_spec)
    monkeypatch.setattr(module, "GPTModel", lambda **kwargs: SimpleNamespace(**kwargs))
    args = SimpleNamespace(
        transformer_impl="transformer_engine",
        spec=None,
        num_experts=num_experts,
        moe_grouped_gemm=False,
        qk_layernorm=mla,
        multi_latent_attention=mla,
        moe_use_legacy_grouped_gemm=True,
        fp8_param_gather=False,
        padded_vocab_size=128,
        max_position_embeddings=64,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=True,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=10000,
        use_rope_scaling=False,
        mtp_num_layers=None,
    )
    model = module._get_model_provider_func(args)()
    assert model.transformer_layer_spec is transformer_spec
    assert model.config is config
    assert calls == ([] if num_experts else [(None, False, mla, mla)])
    expected_attention = module.MLASelfAttention if mla and not legacy_mla else module.MegatronMLASelfAttention
    assert layer_spec.submodules.self_attention.module is expected_attention


@pytest.mark.parametrize("q_lora_rank", [None, 16])
def test_mla_q_norm_requires_q_lora(monkeypatch, q_lora_rank):
    module = _load_model_provider(monkeypatch)
    q_projection, fused_q_projection, kv_projection = object(), object(), object()
    monkeypatch.setattr(
        module.MegatronMLASelfAttention,
        "_resolve_qk_norm_config",
        lambda *args: {"linear_q_proj": fused_q_projection, "linear_kv_up_proj": kv_projection},
        raising=False,
    )
    attention = module.MLASelfAttention()
    attention.config = types.SimpleNamespace(q_lora_rank=q_lora_rank)
    resolved = attention._resolve_qk_norm_config(types.SimpleNamespace(linear_q_proj=q_projection))
    assert resolved["linear_q_proj"] is (q_projection if q_lora_rank is None else fused_q_projection)
    assert resolved["linear_kv_up_proj"] is kv_projection


class _RecomputedDecoder(torch.nn.Module):
    """Three layers behind a re-entrant checkpoint, as in Megatron's TransformerBlock."""

    def __init__(self, recompute_granularity):
        super().__init__()
        self.config = types.SimpleNamespace(recompute_granularity=recompute_granularity)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
        self.final_layernorm = torch.nn.LayerNorm(4)

    def forward(self, hidden_states):
        for layer in self.layers:
            if self.config.recompute_granularity == "full":
                hidden_states = torch.utils.checkpoint.checkpoint(layer, hidden_states, use_reentrant=True)
            else:
                hidden_states = layer(hidden_states)
        return self.final_layernorm(hidden_states)


class _RecomputedModel(torch.nn.Module):
    def __init__(self, recompute_granularity):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.decoder = _RecomputedDecoder(recompute_granularity)

    def forward(self, tokens):
        return self.decoder(hidden_states=self.embedding(tokens))


@pytest.mark.unit
@pytest.mark.parametrize("recompute_granularity", [None, "full"])
@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad")
def test_frozen_embedding_keeps_recomputed_layers_trainable(monkeypatch, recompute_granularity):
    model_provider = _load_model_provider(monkeypatch)
    torch.manual_seed(0)
    model = _RecomputedModel(recompute_granularity)
    reference = copy.deepcopy(model)
    reference.decoder.config.recompute_granularity = None
    reference.embedding.weight.requires_grad = False
    args = types.SimpleNamespace(
        only_train_params_name_list=None,
        freeze_params_name_list=["embedding"],
        freeze_indexer=False,
    )

    model_provider.freeze_model_params(model, args)

    tokens = torch.tensor([[1, 2, 3]])
    model(tokens)[..., 0].square().sum().backward()
    reference(tokens)[..., 0].square().sum().backward()
    assert model.embedding.weight.grad is None
    for (name, param), expected in zip(model.decoder.named_parameters(), reference.decoder.parameters(), strict=True):
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, expected.grad)


@pytest.mark.unit
def test_recompute_accepts_decoder_input_from_inference_mode(monkeypatch):
    model_provider = _load_model_provider(monkeypatch)
    model = _RecomputedModel("full")
    args = types.SimpleNamespace(
        only_train_params_name_list=None, freeze_params_name_list=["embedding"], freeze_indexer=False
    )
    model_provider.freeze_model_params(model, args)
    with torch.inference_mode():
        hidden_states = model.embedding(torch.tensor([[1, 2, 3]]))

    model.decoder(hidden_states=hidden_states)[..., 0].square().sum().backward()

    assert all(param.grad is not None for param in model.decoder.parameters())


@pytest.mark.unit
@pytest.mark.parametrize(
    "recompute_granularity, freeze, only_train",
    [
        ("full", None, None),
        ("full", None, ["final_layernorm"]),
        (None, ["embedding"], None),
        ("selective", ["embedding"], None),
    ],
)
def test_no_recompute_hook_without_need(monkeypatch, recompute_granularity, freeze, only_train):
    """Nothing frozen, no trainable layer, or no full recomputation: the decoder input stays as it is."""
    model_provider = _load_model_provider(monkeypatch)
    model = _RecomputedModel(recompute_granularity)
    args = types.SimpleNamespace(
        only_train_params_name_list=only_train, freeze_params_name_list=freeze, freeze_indexer=False
    )

    model_provider.freeze_model_params(model, args)

    assert not model.decoder._forward_pre_hooks


@pytest.mark.unit
@pytest.mark.parametrize("custom", ["no config", "layers in a list", "not a module"])
def test_freeze_accepts_custom_decoder(monkeypatch, custom):
    model_provider = _load_model_provider(monkeypatch)
    model = _RecomputedModel("full")
    if custom == "no config":
        del model.decoder.config
    elif custom == "not a module":
        decoder = model.decoder
        del model.decoder
        model.decoder = types.SimpleNamespace(
            config=decoder.config, layers=decoder.layers, _forward_pre_hooks=decoder._forward_pre_hooks
        )
    else:
        layers = list(model.decoder.layers)
        del model.decoder.layers
        model.decoder.layers = layers
    args = types.SimpleNamespace(
        only_train_params_name_list=None, freeze_params_name_list=["embedding"], freeze_indexer=False
    )

    model_provider.freeze_model_params(model, args)

    assert not model.embedding.weight.requires_grad
    assert not model.decoder._forward_pre_hooks


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
