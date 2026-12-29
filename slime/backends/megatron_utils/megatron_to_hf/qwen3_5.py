import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch

_DECODER_ROUTED_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_EXPERT_PROJECTION_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "gate_proj": ("gate_up_proj", ("gate_proj", "up_proj")),
    "up_proj": ("gate_up_proj", ("gate_proj", "up_proj")),
    "down_proj": ("down_proj", ("down_proj",)),
}


def _is_qwen3_5_model_name(model_name: str) -> bool:
    normalized = model_name.lower().replace("_", "").replace("-", "").replace(".", "")
    return "qwen35" in normalized and "qwen3next" not in normalized


def should_pack_qwen3_5_routed_experts(args, model_name: str, quantization_config) -> bool:
    num_experts = getattr(args, "num_experts", None) or 0
    if num_experts <= 0 or not _is_qwen3_5_model_name(model_name):
        return False
    if quantization_config is None:
        return True
    quant_method = (
        quantization_config.get("quant_method")
        if isinstance(quantization_config, dict)
        else getattr(quantization_config, "quant_method", None)
    )
    return quant_method not in {"fp8", "compressed-tensors"}


@dataclass
class _PendingExpertTensor:
    buf: torch.Tensor | None
    slice_shape: tuple[int, int]
    dtype: torch.dtype
    seen: dict[str, set[int]] = field(default_factory=dict)


class Qwen3_5RoutedExpertPacker:
    """Stateful packer from 2D decoder routed-expert weights to 3D HF expert tensors.

    Decoder routed experts match `model.language_model.layers.{L}.mlp.experts.{e}.*`
    and are fused into 3D `gate_up_proj` (`[E, 2 * I, H]`) and `down_proj`
    (`[E, H, I]`) tensors once all `E` experts arrive across chunks. Non-matching
    keys (including `mtp.layers.*` routed experts, which stay 2D in HuggingFace
    checkpoints) pass through unchanged. When `owns_tensor` returns False for a
    `(layer_idx, fused_name)` pair, the packer validates shapes, dtypes, duplicates,
    and completeness without allocating the CPU buffer.
    """

    def __init__(
        self,
        num_experts: int,
        *,
        owns_tensor: Callable[[int, str], bool] | None = None,
    ) -> None:
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        self.num_experts = int(num_experts)
        self._owns_tensor = owns_tensor
        self._pending: dict[tuple[str, str], _PendingExpertTensor] = {}
        self._completed: set[tuple[str, str]] = set()

    def pack(self, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        packed: list[tuple[str, torch.Tensor]] = []

        for name, tensor in named_tensors:
            match = _DECODER_ROUTED_EXPERT_RE.match(name)
            if match is None:
                packed.append((name, tensor))
                continue

            layer_str, expert_str, proj = match.groups()
            expert_idx = int(expert_str)
            if not 0 <= expert_idx < self.num_experts:
                raise ValueError(f"Expert index {expert_idx} out of range [0, {self.num_experts}) for {name}")
            if tensor.ndim != 2:
                raise ValueError(f"Expected 2D expert weight for {name}, got shape {tuple(tensor.shape)}")

            fused_name, required_parts = _EXPERT_PROJECTION_SPECS[proj]
            key = (layer_str, fused_name)
            if key in self._completed:
                raise ValueError(f"Duplicate Qwen3.5 routed expert weight while saving: {name}")

            rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
            slice_shape = (rows, cols)
            entry = self._pending.get(key)
            if entry is None:
                owns = True if self._owns_tensor is None else self._owns_tensor(int(layer_str), fused_name)
                fused_rows = 2 * rows if fused_name == "gate_up_proj" else rows
                buf = (
                    torch.empty((self.num_experts, fused_rows, cols), dtype=tensor.dtype, device="cpu")
                    if owns
                    else None
                )
                entry = _PendingExpertTensor(
                    buf=buf,
                    slice_shape=slice_shape,
                    dtype=tensor.dtype,
                    seen={part: set() for part in required_parts},
                )
                self._pending[key] = entry

            if entry.slice_shape != slice_shape:
                raise ValueError(
                    f"Inconsistent {fused_name} expert shape for layer {layer_str}: "
                    f"expected {entry.slice_shape}, got {slice_shape}"
                )
            if entry.dtype != tensor.dtype:
                raise ValueError(
                    f"Inconsistent {fused_name} expert dtype for layer {layer_str}: "
                    f"expected {entry.dtype}, got {tensor.dtype}"
                )
            seen_part = entry.seen[proj]
            if expert_idx in seen_part:
                raise ValueError(f"Duplicate Qwen3.5 routed expert weight while saving: {name}")
            seen_part.add(expert_idx)

            if entry.buf is not None:
                row_slice = slice(rows, 2 * rows) if proj == "up_proj" else slice(0, rows)
                entry.buf[expert_idx, row_slice].copy_(tensor.detach())

            if all(len(part_seen) == self.num_experts for part_seen in entry.seen.values()):
                del self._pending[key]
                self._completed.add(key)
                if entry.buf is not None:
                    packed.append((f"model.language_model.layers.{layer_str}.mlp.experts.{fused_name}", entry.buf))

        return packed

    def verify_complete(self) -> None:
        if not self._pending:
            return
        (layer_str, fused_name), entry = next(iter(self._pending.items()))
        if fused_name == "gate_up_proj":
            raise ValueError(
                f"Incomplete Qwen3.5 gate_up_proj experts for layer {layer_str}: "
                f"got {len(entry.seen['gate_proj'])} gate and {len(entry.seen['up_proj'])} up out of {self.num_experts}"
            )
        raise ValueError(
            f"Incomplete Qwen3.5 down_proj experts for layer {layer_str}: "
            f"got {len(entry.seen['down_proj'])} out of {self.num_experts}"
        )


def _convert_mtp_layer(args, name, param, layer_idx):
    """Convert MTP layer parameters from Megatron to HuggingFace format."""
    if "enorm.weight" in name:
        return [("mtp.pre_fc_norm_embedding.weight", param)]
    if "hnorm.weight" in name:
        return [("mtp.pre_fc_norm_hidden.weight", param)]
    if "final_layernorm.weight" in name:
        return [("mtp.norm.weight", param)]
    if "eh_proj.weight" in name:
        return [("mtp.fc.weight", param)]

    if "transformer_layer" in name:
        proxy_name = name.replace(f"mtp.layers.{layer_idx}.transformer_layer", f"decoder.layers.{layer_idx}")
        mapped_params = convert_qwen3_5_to_hf(args, proxy_name, param)

        final_params = []
        for hf_name, tensor in mapped_params:
            target_prefix = f"mtp.layers.{layer_idx}"
            if f"model.language_model.layers.{layer_idx}" in hf_name:
                new_hf_name = hf_name.replace(f"model.language_model.layers.{layer_idx}", target_prefix)
                final_params.append((new_hf_name, tensor))
            else:
                final_params.append((hf_name, tensor))
        return final_params

    return None


def convert_qwen3_5_to_hf(args, name, param):
    """Convert Qwen3.5 model parameters from Megatron to HuggingFace format.

    Qwen3.5 uses model.language_model.layers prefix and has separate
    in_proj_qkv, in_proj_z, in_proj_b, in_proj_a for linear attention.
    """
    if name.startswith("module.module.language_model."):
        name = "module.module." + name.removeprefix("module.module.language_model.")

    # Handle MTP layers
    if "mtp.layers" in name:
        parts = name.split(".")
        try:
            layer_idx_loc = parts.index("layers") + 1
            layer_idx = parts[layer_idx_loc]
        except (ValueError, IndexError) as e:
            raise ValueError(f"Invalid MTP layer name format: {name}") from e

        result = _convert_mtp_layer(args, name, param, layer_idx)
        if result is not None:
            return result

    if name == "module.module.embedding.word_embeddings.weight":
        return [("model.language_model.embed_tokens.weight", param)]
    if name == "module.module.output_layer.weight":
        return [("lm_head.weight", param)]
    if name == "module.module.decoder.final_layernorm.weight":
        return [("model.language_model.norm.weight", param)]

    try:
        head_dim = args.kv_channels if args.kv_channels is not None else args.hidden_size // args.num_attention_heads
    except AttributeError:
        head_dim = args.hidden_size // args.num_attention_heads
    value_num_per_group = args.num_attention_heads // args.num_query_groups

    decoder_layers_pattern = r"module\.module\.decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, name)
    if match:
        layer_idx, rest = match.groups()
        prefix = f"model.language_model.layers.{layer_idx}"

        if rest == "self_attention.in_proj.weight":
            sections = getattr(param, "partition_sections", None)
            if sections is None or len(sections) != 6:
                raise ValueError("Native Qwen GDN projection is missing its six partition sections")
            q, k, v, z, beta, alpha = param.split(sections, dim=0)
            return [
                (f"{prefix}.linear_attn.in_proj_qkv.weight", torch.cat((q, k, v), dim=0)),
                (f"{prefix}.linear_attn.in_proj_z.weight", z),
                (f"{prefix}.linear_attn.in_proj_b.weight", beta),
                (f"{prefix}.linear_attn.in_proj_a.weight", alpha),
            ]
        if rest == "self_attention.in_proj.layer_norm_weight":
            return [(f"{prefix}.input_layernorm.weight", param)]
        native_mapping = {
            "self_attention.A_log": "A_log",
            "self_attention.dt_bias": "dt_bias",
            "self_attention.conv1d.weight": "conv1d.weight",
            "self_attention.out_norm.weight": "norm.weight",
            "self_attention.out_proj.weight": "out_proj.weight",
        }
        if rest in native_mapping:
            return [(f"{prefix}.linear_attn.{native_mapping[rest]}", param)]

        # experts (grouped gemm - fused format)
        if rest == "mlp.experts.linear_fc1":
            return [(f"{prefix}.mlp.experts.gate_up_proj", param)]
        elif rest == "mlp.experts.linear_fc2":
            return [(f"{prefix}.mlp.experts.down_proj", param)]

        # experts (ungrouped - individual expert format)
        expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
        match = re.match(expert_pattern, rest)
        if match:
            rest, expert_idx = match.groups()
            if rest == "linear_fc1":
                gate_weight, up_weight = param.chunk(2, dim=0)
                return [
                    (f"{prefix}.mlp.experts.{expert_idx}.gate_proj.weight", gate_weight),
                    (f"{prefix}.mlp.experts.{expert_idx}.up_proj.weight", up_weight),
                ]
            elif rest == "linear_fc2":
                return [(f"{prefix}.mlp.experts.{expert_idx}.down_proj.weight", param)]
            else:
                raise ValueError(f"Unknown expert parameter name: {name}")

        # shared expert
        shared_expert_pattern = r"mlp.shared_experts\.(.+)"
        match = re.match(shared_expert_pattern, rest)
        if match:
            rest = match.groups()[0]
            if rest == "linear_fc1.weight":
                gate_weight, up_weight = param.chunk(2, dim=0)
                return [
                    (f"{prefix}.mlp.shared_expert.gate_proj.weight", gate_weight),
                    (f"{prefix}.mlp.shared_expert.up_proj.weight", up_weight),
                ]
            elif rest == "linear_fc2.weight":
                return [(f"{prefix}.mlp.shared_expert.down_proj.weight", param)]
            elif rest == "gate_weight":
                return [(f"{prefix}.mlp.shared_expert_gate.weight", param)]
            else:
                raise ValueError(f"Unknown shared expert parameter name: {name}")

        if rest == "self_attention.linear_proj.weight":
            return [(f"{prefix}.self_attn.o_proj.weight", param)]
        elif rest == "self_attention.linear_qkv.weight":
            param = param.view(args.num_query_groups, -1, head_dim, args.hidden_size)
            q_param, k_param, v_param = torch.split(
                param, split_size_or_sections=[2 * value_num_per_group, 1, 1], dim=1
            )
            q_param = (
                q_param.reshape(args.num_query_groups, 2, value_num_per_group, head_dim, args.hidden_size)
                .transpose(1, 2)
                .reshape(-1, args.hidden_size)
            )
            k_param = k_param.reshape(-1, args.hidden_size)
            v_param = v_param.reshape(-1, args.hidden_size)
            return [
                (f"{prefix}.self_attn.q_proj.weight", q_param),
                (f"{prefix}.self_attn.k_proj.weight", k_param),
                (f"{prefix}.self_attn.v_proj.weight", v_param),
            ]
        elif rest == "self_attention.linear_qkv.bias":
            param = param.view(args.num_query_groups, -1)
            q_bias, k_bias, v_bias = torch.split(
                param,
                split_size_or_sections=[value_num_per_group * head_dim, head_dim, head_dim],
                dim=1,
            )
            q_bias = q_bias.contiguous().flatten()
            k_bias = k_bias.contiguous().flatten()
            v_bias = v_bias.contiguous().flatten()
            return [
                (f"{prefix}.self_attn.q_proj.bias", q_bias),
                (f"{prefix}.self_attn.k_proj.bias", k_bias),
                (f"{prefix}.self_attn.v_proj.bias", v_bias),
            ]
        elif rest == "mlp.linear_fc1.weight":
            gate_weight, up_weight = param.chunk(2, dim=0)
            return [
                (f"{prefix}.mlp.gate_proj.weight", gate_weight),
                (f"{prefix}.mlp.up_proj.weight", up_weight),
            ]
        elif rest == "mlp.linear_fc2.weight":
            return [(f"{prefix}.mlp.down_proj.weight", param)]
        elif rest == "self_attention.linear_qkv.layer_norm_weight":
            return [(f"{prefix}.input_layernorm.weight", param)]
        elif rest == "mlp.linear_fc1.layer_norm_weight":
            return [(f"{prefix}.post_attention_layernorm.weight", param)]
        elif rest == "pre_mlp_layernorm.weight":
            return [(f"{prefix}.post_attention_layernorm.weight", param)]
        elif rest == "mlp.router.weight":
            return [(f"{prefix}.mlp.gate.weight", param)]
        elif rest == "mlp.router.expert_bias":
            return [(f"{prefix}.mlp.gate.e_score_correction_bias", param)]

        # qk norm
        elif rest == "self_attention.q_layernorm.weight":
            return [(f"{prefix}.self_attn.q_norm.weight", param)]
        elif rest == "self_attention.k_layernorm.weight":
            return [(f"{prefix}.self_attn.k_norm.weight", param)]
        elif rest.startswith("self_attention.") and rest[len("self_attention.") :] in [
            "input_layernorm.weight",
            # linear attn (Qwen3.5 uses separate in_proj_b/in_proj_a)
            "linear_attn.A_log",
            "linear_attn.conv1d.weight",
            "linear_attn.dt_bias",
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.norm.weight",
            "linear_attn.out_proj.weight",
            # gated attn (full attention layers)
            "self_attn.k_norm.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.q_proj.weight",
            "self_attn.v_proj.weight",
        ]:
            rest = rest[len("self_attention.") :]
            return [(f"{prefix}.{rest}", param)]

    raise ValueError(f"Unknown parameter name: {name}")
