import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

NUM_GPUS = 0

REPO_ROOT = Path(__file__).resolve().parents[1]
HIDDEN, VOCAB = 4, 16

_MODEL_PARAM_NAMES = (
    "config",
    "transformer_layer_spec",
    "hybrid_stack_spec",
    "vocab_size",
    "max_sequence_length",
    "hybrid_override_pattern",
    "pre_process",
    "post_process",
    "fp16_lm_cross_entropy",
    "logit_dtype",
    "parallel_output",
    "share_embeddings_and_output_weights",
    "position_embedding_type",
    "rotary_percent",
    "rotary_base",
    "rope_scaling",
    "scatter_embedding_sequence_parallel",
    "mtp_block_spec",
    "vp_stage",
)


class _MegatronModule(torch.nn.Module):
    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.config = config


class _ModelStub(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.config = kwargs.get("config")
        self.logit_dtype = kwargs.get("logit_dtype")
        self.share_embeddings_and_output_weights = kwargs.get("share_embeddings_and_output_weights", False)
        self.output_layer = torch.nn.Linear(HIDDEN, kwargs.get("vocab_size", VOCAB))

    def forward(self, hidden):
        out = self.output_layer(hidden)
        return out[0] if isinstance(out, tuple) else out


def _make_model_cls(*, supports_logit_dtype: bool, calls: list[dict]):
    names = [n for n in _MODEL_PARAM_NAMES if supports_logit_dtype or n != "logit_dtype"]
    signature = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None) for name in names]
    )

    class _Recorder:
        def __call__(self, **kwargs):
            if not supports_logit_dtype and "logit_dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'logit_dtype'")
            calls.append(dict(kwargs))
            return _ModelStub(**kwargs)

    recorder = _Recorder()
    recorder.__signature__ = signature
    return recorder


def _load_file_module(monkeypatch, module_name: str, relative_path: str):
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _install_megatron_stubs(monkeypatch, model_cls):
    config = types.SimpleNamespace(
        hidden_size=HIDDEN,
        sequence_parallel=False,
        init_method_std=0.02,
        q_lora_rank=None,
        qk_layernorm=False,
        kv_channels=2,
        rotary_interleaved=False,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
    )

    class _DummyMultimodalRotaryEmbedding(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    modules = {
        "megatron": types.ModuleType("megatron"),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.models": types.ModuleType("megatron.core.models"),
        "megatron.core.models.common": types.ModuleType("megatron.core.models.common"),
        "megatron.core.models.common.embeddings": types.ModuleType("megatron.core.models.common.embeddings"),
        "megatron.core.models.common.embeddings.rotary_pos_embedding": types.ModuleType(
            "megatron.core.models.common.embeddings.rotary_pos_embedding"
        ),
        "megatron.core.models.gpt": types.ModuleType("megatron.core.models.gpt"),
        "megatron.core.models.gpt.gpt_layer_specs": types.ModuleType("megatron.core.models.gpt.gpt_layer_specs"),
        "megatron.core.models.hybrid": types.ModuleType("megatron.core.models.hybrid"),
        "megatron.core.models.hybrid.hybrid_layer_specs": types.ModuleType(
            "megatron.core.models.hybrid.hybrid_layer_specs"
        ),
        "megatron.core.models.hybrid.hybrid_model": types.ModuleType("megatron.core.models.hybrid.hybrid_model"),
        "megatron.core.packed_seq_params": types.ModuleType("megatron.core.packed_seq_params"),
        "megatron.core.tensor_parallel": types.ModuleType("megatron.core.tensor_parallel"),
        "megatron.core.tensor_parallel.mappings": types.ModuleType("megatron.core.tensor_parallel.mappings"),
        "megatron.core.transformer": types.ModuleType("megatron.core.transformer"),
        "megatron.core.transformer.module": types.ModuleType("megatron.core.transformer.module"),
        "megatron.core.transformer.multi_latent_attention": types.ModuleType(
            "megatron.core.transformer.multi_latent_attention"
        ),
        "megatron.core.transformer.spec_utils": types.ModuleType("megatron.core.transformer.spec_utils"),
        "megatron.core.transformer.transformer_config": types.ModuleType(
            "megatron.core.transformer.transformer_config"
        ),
        "megatron.training": types.ModuleType("megatron.training"),
        "megatron.training.arguments": types.ModuleType("megatron.training.arguments"),
        "transformers": types.ModuleType("transformers"),
        "slime.utils.misc": types.ModuleType("slime.utils.misc"),
        "slime.utils.model_config": types.ModuleType("slime.utils.model_config"),
    }

    modules["megatron.core"].mpu = types.SimpleNamespace(
        get_tensor_model_parallel_world_size=lambda: 1,
        get_expert_tensor_parallel_world_size=lambda: 1,
    )
    modules["megatron.core"].tensor_parallel = modules["megatron.core.tensor_parallel"]
    modules["megatron.core.tensor_parallel.mappings"].gather_from_sequence_parallel_region = lambda x, **kw: x
    modules["megatron.core.models.common.embeddings.rotary_pos_embedding"].MultimodalRotaryEmbedding = (
        _DummyMultimodalRotaryEmbedding
    )
    modules["megatron.core.models.gpt"].GPTModel = model_cls
    layer_specs = modules["megatron.core.models.gpt.gpt_layer_specs"]
    layer_specs.get_gpt_decoder_block_spec = lambda *args, **kwargs: "decoder_spec"
    layer_specs.get_gpt_layer_local_spec = lambda *args, **kwargs: "local_spec"
    layer_specs.get_gpt_layer_with_transformer_engine_spec = lambda *args, **kwargs: "te_spec"
    layer_specs.get_gpt_mtp_block_spec = lambda *args, **kwargs: "mtp_spec"
    modules["megatron.core.models.hybrid.hybrid_layer_specs"].hybrid_stack_spec = "hybrid_spec"
    modules["megatron.core.models.hybrid.hybrid_model"].HybridModel = model_cls
    modules["megatron.core.packed_seq_params"].PackedSeqParams = object
    modules["megatron.core.transformer.module"].MegatronModule = _MegatronModule
    modules["megatron.core.transformer.multi_latent_attention"].MLASelfAttention = torch.nn.Module
    modules["megatron.core.transformer.spec_utils"].import_module = lambda value: value
    modules["megatron.core.transformer.transformer_config"].TransformerConfig = object
    modules["megatron.training.arguments"].core_transformer_config_from_args = lambda args: config
    modules["transformers"].AutoConfig = types.SimpleNamespace(from_pretrained=lambda *a, **kw: None)
    modules["slime.utils.misc"].load_function = lambda value: value
    modules["slime.utils.model_config"].load_hf_config = lambda *a, **kw: None

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return config


def _base_args(**overrides):
    fields = dict(
        transformer_impl="local",
        spec=None,
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        multi_latent_attention=False,
        moe_use_legacy_grouped_gemm=False,
        fp8_param_gather=False,
        padded_vocab_size=VOCAB,
        max_position_embeddings=64,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=True,
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=10000,
        use_rope_scaling=False,
        mtp_num_layers=None,
        freeze_indexer=False,
        hybrid_override_pattern="M*E",
        num_layers=3,
        hf_checkpoint="dummy",
        use_cpu_initialization=True,
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


@pytest.mark.unit
@pytest.mark.parametrize(
    "supports_logit_dtype,logit_dtype,expected_present",
    [
        (True, torch.float32, True),
        (True, torch.bfloat16, True),
        (True, None, False),
        (False, torch.float32, False),
        (False, None, False),
    ],
)
def test_gpt_model_provider_logit_dtype_forwarding(monkeypatch, supports_logit_dtype, logit_dtype, expected_present):
    calls = []
    model_cls = _make_model_cls(supports_logit_dtype=supports_logit_dtype, calls=calls)
    _install_megatron_stubs(monkeypatch, model_cls)
    model_provider = _load_file_module(
        monkeypatch,
        "_test_model_provider_logit_dtype",
        "slime/backends/megatron_utils/model_provider.py",
    )

    args = _base_args(logit_dtype=logit_dtype)
    model_provider._get_model_provider_func(args)()

    assert len(calls) == 1
    if expected_present:
        assert calls[0]["logit_dtype"] is logit_dtype
    else:
        assert "logit_dtype" not in calls[0]


@pytest.mark.unit
def test_gpt_model_provider_omits_logit_dtype_when_attr_missing(monkeypatch):
    calls = []
    model_cls = _make_model_cls(supports_logit_dtype=True, calls=calls)
    _install_megatron_stubs(monkeypatch, model_cls)
    model_provider = _load_file_module(
        monkeypatch,
        "_test_model_provider_missing_attr",
        "slime/backends/megatron_utils/model_provider.py",
    )

    args = _base_args()
    assert not hasattr(args, "logit_dtype")
    model_provider._get_model_provider_func(args)()

    assert len(calls) == 1
    assert "logit_dtype" not in calls[0]


@pytest.mark.unit
@pytest.mark.parametrize("vlm_wrapper", [False, True])
def test_critic_replaces_value_head_with_logit_dtype_enabled(monkeypatch, vlm_wrapper):
    calls = []
    model_cls = _make_model_cls(supports_logit_dtype=True, calls=calls)
    config = _install_megatron_stubs(monkeypatch, model_cls)
    model_provider = _load_file_module(
        monkeypatch,
        "_test_model_provider_critic_logit_dtype",
        "slime/backends/megatron_utils/model_provider.py",
    )

    if vlm_wrapper:

        class _Wrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = model_cls(config=config, logit_dtype=torch.float32)

            def forward(self, hidden):
                return self.language_model(hidden)

        def spec(args, cfg, vp_stage):
            def provider(pre_process=True, post_process=True, vp_stage=None):
                return _Wrapper()

            return provider

        args = _base_args(spec=spec, logit_dtype=torch.float32)
        model = model_provider._get_model_provider_func(args, role="critic")()
        head = model.language_model.output_layer
    else:
        args = _base_args(logit_dtype=torch.float32)
        model = model_provider._get_model_provider_func(args, role="critic")()
        head = model.output_layer

    assert calls and calls[0]["logit_dtype"] is torch.float32
    assert isinstance(head, model_provider.LinearForLastLayer)
    assert head.out_features == 1
    out = model(torch.zeros(3, HIDDEN))
    assert out.shape == (3, 1)
    assert out.dtype == torch.float32


def _build_plugin_model(monkeypatch, plugin_kind: str, model_cls, config, args):
    plugins_pkg = types.ModuleType("slime_plugins")
    plugins_pkg.__path__ = [str(REPO_ROOT / "slime_plugins")]
    models_pkg = types.ModuleType("slime_plugins.models")
    models_pkg.__path__ = [str(REPO_ROOT / "slime_plugins" / "models")]
    monkeypatch.setitem(sys.modules, "slime_plugins", plugins_pkg)
    monkeypatch.setitem(sys.modules, "slime_plugins.models", models_pkg)

    vl_utils = types.ModuleType("slime_plugins.models.qwen3_5_vl_utils")
    vl_utils.build_packed_mrope_position_ids = lambda *a, **kw: None
    vl_utils.gather_packed_input_ids = lambda *a, **kw: None
    vl_utils.get_packed_cp_local_indices = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "slime_plugins.models.qwen3_5_vl_utils", vl_utils)

    if plugin_kind == "qwen3_5_vl":
        qwen3_5_mod = types.ModuleType("slime_plugins.models.qwen3_5")
        qwen3_5_mod.get_qwen3_5_spec = lambda *a, **kw: "qwen3_5_spec"
        monkeypatch.setitem(sys.modules, "slime_plugins.models.qwen3_5", qwen3_5_mod)
        mod = _load_file_module(monkeypatch, "slime_plugins.models.qwen3_5_vl", "slime_plugins/models/qwen3_5_vl.py")
        hf_config = types.SimpleNamespace(
            image_token_id=10,
            video_token_id=11,
            vision_start_token_id=12,
            vision_config=types.SimpleNamespace(spatial_merge_size=2),
            text_config=types.SimpleNamespace(rope_parameters={"mrope_section": [1, 1, 1]}),
        )
        return mod.Qwen3_5VLModel(
            config, "qwen3_5_spec", hf_config, args, pre_process=False, post_process=True, vp_stage=None
        )

    if plugin_kind == "glm5_next":
        glm_pkg = types.ModuleType("slime_plugins.models.glm5_next")
        glm_pkg.__path__ = [str(REPO_ROOT / "slime_plugins" / "models" / "glm5_next")]
        glm_spec_mod = types.ModuleType("slime_plugins.models.glm5_next.glm5_next")
        glm_spec_mod.get_glm5_next_spec = lambda *a, **kw: "glm5_next_spec"
        glm_vision_mod = types.ModuleType("slime_plugins.models.glm5_next.vision")
        glm_vision_mod.Glm5NextVisionModel = object
        monkeypatch.setitem(sys.modules, "slime_plugins.models.glm5_next", glm_pkg)
        monkeypatch.setitem(sys.modules, "slime_plugins.models.glm5_next.glm5_next", glm_spec_mod)
        monkeypatch.setitem(sys.modules, "slime_plugins.models.glm5_next.vision", glm_vision_mod)
        mod = _load_file_module(
            monkeypatch, "slime_plugins.models.glm5_next.model", "slime_plugins/models/glm5_next/model.py"
        )
        hf_config = types.SimpleNamespace(image_token_id=10, video_token_id=11)
        return mod.Glm5NextModel(
            config, "glm5_next_spec", hf_config, args, pre_process=False, post_process=True, vp_stage=None
        )

    nemotron_mod = _load_file_module(
        monkeypatch, "slime_plugins.models.nemotron_h", "slime_plugins/models/nemotron_h.py"
    )
    if plugin_kind == "nemotron_h":
        provider = nemotron_mod.get_nemotron_h_model_provider(args, config, vp_stage=None)
        return provider(pre_process=False, post_process=True, vp_stage=None)

    if plugin_kind == "nemotron_h_vl":
        mod = _load_file_module(
            monkeypatch, "slime_plugins.models.nemotron_h_vl", "slime_plugins/models/nemotron_h_vl.py"
        )
        hf_config = types.SimpleNamespace(
            img_context_token_id=7,
            llm_config=types.SimpleNamespace(hybrid_override_pattern="M*E"),
        )
        return mod.NemotronHVLModel(config, hf_config, args, pre_process=False, post_process=True, vp_stage=None)

    raise AssertionError(f"Unknown plugin_kind: {plugin_kind}")


@pytest.mark.unit
@pytest.mark.parametrize("plugin_kind", ["qwen3_5_vl", "glm5_next", "nemotron_h", "nemotron_h_vl"])
@pytest.mark.parametrize(
    "supports_logit_dtype,logit_dtype,expected_present",
    [
        (True, torch.float32, True),
        (True, None, False),
        (False, torch.float32, False),
    ],
)
def test_plugin_models_logit_dtype_forwarding(
    monkeypatch, plugin_kind, supports_logit_dtype, logit_dtype, expected_present
):
    calls = []
    model_cls = _make_model_cls(supports_logit_dtype=supports_logit_dtype, calls=calls)
    config = _install_megatron_stubs(monkeypatch, model_cls)
    args = _base_args(logit_dtype=logit_dtype)

    _build_plugin_model(monkeypatch, plugin_kind, model_cls, config, args)

    assert len(calls) == 1
    if expected_present:
        assert calls[0]["logit_dtype"] is logit_dtype
    else:
        assert "logit_dtype" not in calls[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
