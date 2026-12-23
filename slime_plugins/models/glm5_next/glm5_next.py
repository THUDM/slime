"""GLM-5.3 Flash spec for upstream Megatron, following the GLM5 plugin API."""

from dataclasses import replace

import torch
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec, get_mlp_module_spec_for_backend
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, get_transformer_layer_offset

from slime.utils.model_config import load_hf_config

from .attention import KimiDeltaAttention, NopeDSAttention
from .ops import ClampedSwiGLU, mhc_post, mhc_pre
from .parity import final_mean


class _AscendSwiGLU(ClampedSwiGLU):
    def forward(self, x):
        from sglang.srt.hardware_backend.npu.glm5_next import clipped_swiglu

        return clipped_swiglu(x, self.limit)


class Glm5NextSpecProvider(TESpecProvider):
    ascend_parity = False

    def activation_func(self):
        return _AscendSwiGLU if self.ascend_parity else ClampedSwiGLU


class Glm5NextLayer(TransformerLayer):
    def __init__(self, *args, hf_config, ascend_parity=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.hf_config = hf_config
        self.ascend_parity = ascend_parity
        self.accepts_checkpoint_values = ascend_parity and not (
            self.config.hidden_dropout or self.config.attention_dropout
        )
        n = hf_config.hc_mult
        for kind in ("attn", "ffn"):
            self.register_parameter(
                f"hc_{kind}_fn", torch.nn.Parameter(torch.zeros(n * (n + 2), n * self.config.hidden_size))
            )
            self.register_parameter(
                f"hc_{kind}_scale", torch.nn.Parameter(torch.full((3,), 0.01, dtype=torch.float32))
            )
            self.register_parameter(
                f"hc_{kind}_base", torch.nn.Parameter(torch.zeros(n * (n + 2), dtype=torch.float32))
            )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for kind in ("attn", "ffn"):
            for suffix in ("scale", "base"):
                parameter = getattr(self, f"hc_{kind}_{suffix}")
                parameter.data = parameter.data.float()
        return self

    def forward(
        self, hidden_states, attention_mask=None, context=None, packed_seq_params=None, padding_mask=None, **kwargs
    ):
        config = self.hf_config
        cache = kwargs.get("checkpoint_values") if self.accepts_checkpoint_values else None
        pre, post_op = mhc_pre, mhc_post
        if self.ascend_parity:
            from .ascend_mhc import mhc_post_ascendc, mhc_pre_ascendc

            pre, post_op = mhc_pre_ascendc, mhc_post_ascendc
        if self.layer_number == 1:
            hidden_states = (
                hidden_states.unsqueeze(-2)
                .expand(*hidden_states.shape[:-1], config.hc_mult, hidden_states.shape[-1])
                .flatten(-2)
                .contiguous()
            )
        for kind, norm, module in (
            ("attn", self.input_layernorm, self.self_attention),
            ("ffn", self.pre_mlp_layernorm, self.mlp),
        ):
            x, post, residual = pre(
                hidden_states,
                getattr(self, f"hc_{kind}_fn"),
                getattr(self, f"hc_{kind}_scale"),
                getattr(self, f"hc_{kind}_base"),
                config.hc_mult,
                config.rms_norm_eps,
                config.hc_eps,
                config.hc_sinkhorn_iters,
            )
            x = norm(x)
            if kind == "attn":
                output, bias = module(x, packed_seq_params=packed_seq_params, checkpoint_values=cache)
            elif self.ascend_parity and hasattr(module, "experts"):
                from .ascend_moe import moe_forward

                output, bias = moe_forward(module, x, padding_mask, cache), None
            else:
                output, bias = module(x, padding_mask=padding_mask)
            if bias is not None:
                output = output + bias
            hidden_states = post_op(output, hidden_states, post, residual)
        if self.layer_number == self.config.num_layers:
            streams = hidden_states.unflatten(-1, (config.hc_mult, -1))
            hidden_states = (
                final_mean(streams) if self.ascend_parity else streams.float().mean(-2).to(hidden_states.dtype)
            )
        return hidden_states, context


def get_glm5_next_spec(args, config, vp_stage):
    hf_config = load_hf_config(args.hf_checkpoint, trust_remote_code=True).text_config
    if config.tensor_model_parallel_size != 1:
        raise ValueError("GLM5-next native attention requires TP=1; use CP, PP and EP to shard the 300B model")
    if config.context_parallel_size > 1 and not args.allgather_cp:
        raise ValueError("GLM5-next CP>1 requires --allgather-cp for contiguous KDA sequence partitions")
    parity = getattr(args, "glm5_next_ascend_parity", False)
    if parity:
        from slime.utils import accelerator

        if accelerator.device_type() != "npu" or config.params_dtype != torch.bfloat16:
            raise ValueError("GLM-5.3 Ascend parity requires BF16 NPU training")
        if (
            config.context_parallel_size != 1
            or config.expert_model_parallel_size != 16
            or (config.expert_tensor_parallel_size or 1) != 1
            or config.num_moe_experts != 288
            or not config.moe_grouped_gemm
        ):
            raise ValueError("GLM-5.3 Ascend parity requires CP1, EP16, ETP1 and 288 grouped experts")
        import torch_npu

        torch_npu.npu.set_deterministic_level(3)
    config.activation_func_clamp_value = hf_config.swiglu_limit
    config.bias_activation_fusion = False
    config.use_te_activation_func = True
    config.variable_seq_lengths = True  # Pipeline payloads carry all mHC streams.
    spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
    kda_layers = set(hf_config.linear_attn_config["kda_layers"])
    backend = Glm5NextSpecProvider()
    backend.ascend_parity = parity
    for index, layer in enumerate(spec.layer_specs):
        layer_id = index + offset
        attention = ModuleSpec(
            module=KimiDeltaAttention if layer_id in kda_layers else NopeDSAttention,
            params={"hf_config": hf_config, "ascend_parity": parity},
        )
        mlp = get_mlp_module_spec_for_backend(
            backend,
            num_experts=None if layer_id < hf_config.first_k_dense_replace else config.num_moe_experts,
            moe_grouped_gemm=config.moe_grouped_gemm,
            use_te_activation_func=True,
        )
        # Dense/MoE layers share templates. Replace only the builders that
        # vary by layer, without deep-copying backend callables.
        spec.layer_specs[index] = replace(
            layer,
            module=Glm5NextLayer,
            params={**(layer.params or {}), "hf_config": hf_config, "ascend_parity": parity},
            submodules=replace(
                layer.submodules, input_layernorm=backend.layer_norm(), self_attention=attention, mlp=mlp
            ),
        )
    return spec
