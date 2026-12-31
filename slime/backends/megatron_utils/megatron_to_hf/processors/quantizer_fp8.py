import json
import re
from functools import lru_cache
from pathlib import Path

import torch

from slime.backends.megatron_utils.kernels.fp8_kernel import blockwise_cast_to_fp8_triton

from ...sglang import quant_weight_ue8m0, should_deepgemm_weight_requant_ue8m0, transform_scale_ue8m0


@lru_cache(maxsize=4)
def _glm53_scaled_weights(checkpoint):
    """Read the HF scale map once per local checkpoint in each worker."""
    index = Path(checkpoint) / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
    else:
        # Single-file checkpoints may omit the index. Inspect headers without loading tensors.
        from ...hf_to_megatron.common import SafetensorReader

        weight_map = SafetensorReader(checkpoint).weight_map
    return frozenset(name.removesuffix("_scale_inv") for name in weight_map if name.endswith(".weight_scale_inv"))


def quantize_params_fp8(
    args, megatron_name, converted_named_params, quantization_config, transform_ue8m0=True, *, model_name=None
):
    assert quantization_config["quant_method"] == "fp8"
    fmt = quantization_config.get("fmt", "e4m3")
    assert fmt == "e4m3", f"Unsupported FP8 format: {fmt}"
    assert quantization_config["activation_scheme"] == "dynamic"
    weight_block_size = quantization_config.get("weight_block_size", None)
    force_ue8m0_scale = getattr(args, "force_fp8_ue8m0_scale", False)
    # The actor can infer the name from the HF config without setting args.model_name.
    model = (model_name or getattr(args, "model_name", None) or "").lower().replace("_", "").replace("-", "")

    if ("glm5next" in model or "glm53" in model) and weight_block_size is not None:
        # Q and KV can be emitted together. KDA also has o_proj, but keeps it in BF16.
        projection = (
            r"model\.language_model\.layers\.\d+\.self_attn\."
            r"(?:q_a_proj|kv_a_proj_with_mqa|q_b_proj|o_proj)\.weight"
        )
        checkpoint = getattr(args, "hf_checkpoint", None)
        if (
            checkpoint
            and converted_named_params
            and all(re.fullmatch(projection, name) for name, _ in converted_named_params)
        ):
            scaled = _glm53_scaled_weights(str(checkpoint))
            payload = []
            for name, param in converted_named_params:
                if name not in scaled:
                    payload.append((name, param))
                    continue
                payload.extend(
                    _quantize_param(
                        name, param, weight_block_size, transform_ue8m0, force_ue8m0_scale=force_ue8m0_scale
                    )
                )
            return payload

        # Normalize the GLM wrapper for the existing dense and expert dispatch below.
        megatron_name = re.sub(r"^module\.module\.language_model\.", "module.module.", megatron_name)

    decoder_layers_pattern = r"module\.module\.decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, megatron_name)

    if not match:
        # check mtp layers
        mtp_layer_pattern = r"module\.module\.mtp\.layers\.(\d+)\.(.+)"
        match = re.match(mtp_layer_pattern, megatron_name)
        if not match:
            return converted_named_params
        layer_idx, rest = match.groups()
        rest = rest.replace("transformer_layer.", "")
    else:
        layer_idx, rest = match.groups()

    # experts
    expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
    match = re.match(expert_pattern, rest)
    if match:
        rest, expert_idx = match.groups()
        if rest in [
            "linear_fc1",
            "linear_fc2",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                # skip bf16 weight_scale and input_scale
                # TODO: find a clearer way.
                if converted_name.endswith("_scale"):
                    continue
                quantize_named_params.extend(
                    _quantize_param(
                        converted_name,
                        param,
                        weight_block_size,
                        transform_ue8m0,
                        force_ue8m0_scale=force_ue8m0_scale,
                    )
                )

            return quantize_named_params

    # shared expert
    shared_expert_pattern = r"mlp.shared_experts\.(.+)"
    match = re.match(shared_expert_pattern, rest)
    if match:
        rest = match.groups()[0]
        if rest in [
            "linear_fc1.weight",
            "linear_fc2.weight",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                quantize_named_params.extend(
                    _quantize_param(
                        converted_name,
                        param,
                        weight_block_size,
                        transform_ue8m0,
                        force_ue8m0_scale=force_ue8m0_scale,
                    )
                )

            return quantize_named_params

    if rest in [
        "self_attention.linear_proj.weight",
        "self_attention.linear_qkv.weight",
        "mlp.linear_fc1.weight",
        "mlp.linear_fc2.weight",
        # mla
        "self_attention.linear_q_proj.weight",
        "self_attention.linear_q_down_proj.weight",
        "self_attention.linear_q_up_proj.weight",
        "self_attention.linear_kv_down_proj.weight",
        "self_attention.linear_kv_up_proj.weight",
        # indexer
        "self_attention.wq_b.weight",
        "self_attention.wk.weight",
        # linear attention
        "self_attention.linear_attn.in_proj_qkv.weight",
        "self_attention.linear_attn.in_proj_z.weight",
        "self_attention.linear_attn.out_proj.weight",
    ]:
        quantize_named_params = []
        for converted_name, param in converted_named_params:
            quantize_named_params.extend(
                _quantize_param(
                    converted_name,
                    param,
                    weight_block_size,
                    transform_ue8m0,
                    force_ue8m0_scale=force_ue8m0_scale,
                )
            )

        return quantize_named_params

    # for other parameters, we just return the original converted_named_params
    return converted_named_params


def _quantize_param(
    name,
    weight,
    weight_block_size,
    transform_ue8m0=True,
    force_ue8m0_scale=False,
):
    assert name.endswith(".weight"), f"Expected weight parameter, got {name}"
    FP8_MIN = torch.finfo(torch.float8_e4m3fn).min
    FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
    if weight_block_size is not None:
        runtime_requires_ue8m0 = bool(
            should_deepgemm_weight_requant_ue8m0
            and should_deepgemm_weight_requant_ue8m0(weight_block_size=weight_block_size)
        )
        if force_ue8m0_scale or runtime_requires_ue8m0:
            qweight, scale = quant_weight_ue8m0(weight, weight_block_size=weight_block_size)
            # Hopper keeps the power-of-two scales in the canonical FP32 block
            # layout. Only the Blackwell DeepGEMM runtime consumes packed UE8M0.
            if runtime_requires_ue8m0 and transform_ue8m0:
                scale = transform_scale_ue8m0(scale, mn=qweight.shape[-2])
        else:
            qweight, scale = blockwise_cast_to_fp8_triton(weight, weight_block_size)
        scale_name = name.replace(".weight", ".weight_scale_inv")
    else:
        # per tensor quant
        scale = weight.abs().max().clamp(min=1e-12).to(torch.float32) / FP8_MAX
        qweight = (weight / scale).clamp(min=FP8_MIN, max=FP8_MAX).to(torch.float8_e4m3fn)
        scale = scale.view(1)
        scale_name = name.replace(".weight", ".weight_scale")
    return [(name, qweight), (scale_name, scale)]
