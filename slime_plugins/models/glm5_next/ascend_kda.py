"""GLM-5.3 packed KDA for Ascend with a recurrent forward and chunked training gradients."""

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .parity import packed_boundaries, replay_value


def short_conv(x, weight, bounds):
    """Use one BF16 rounding boundary between the depthwise convolution and SiLU."""
    outputs = []
    for start, end in pairwise(bounds):
        if start < end:
            row = F.pad(x[:, start:end].transpose(1, 2), (weight.shape[-1] - 1, 0))
            outputs.append(F.silu(F.conv1d(row.contiguous(), weight.to(x.dtype), groups=x.shape[-1])))
    return torch.cat(outputs, -1).transpose(1, 2).contiguous() if outputs else x


def _recurrent(layer, q, k, v, gate, beta, bounds):
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

    kernel = TritonKDAKernel()
    state = v.new_empty((1, layer.heads, layer.head_dim, layer.head_dim), dtype=torch.float32)
    slot = v.new_zeros(1, dtype=torch.int32)
    result = torch.empty_like(v)
    for begin, end in pairwise(bounds):
        if begin == end:
            continue
        state.zero_()
        result[:, begin:end] = kernel.decode(
            q=q[:, begin:end].contiguous(),
            k=k[:, begin:end].contiguous(),
            v=v[:, begin:end].contiguous(),
            a=gate[:, begin:end].contiguous(),
            b=beta[:, begin:end].contiguous(),
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
            ssm_states=state,
            cache_indices=slot,
            query_start_loc=slot.new_tensor([0, end - begin]),
        )
    return result


def _normalize(x):
    inv = torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
    return (x.float() * inv).to(x.dtype), inv


def _norm_grad(grad, value, inv):
    grad, value = grad.float(), value.float()
    return (grad - (value * grad).sum(-1, keepdim=True) * value) * inv


def _head_gradients(q, k, v, gate, beta, a_log, bias, dy, bounds, lower_bound):
    from fla_npu.ops.ascendc import chunk_kda_bwd, chunk_kda_fwd

    q, iq = _normalize(q)
    k, ik = _normalize(k)
    scale = q.shape[-1] ** -0.5
    options = dict(
        initial_state=None,
        cu_seqlens=list(bounds),
        chunk_indices=None,
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        A_log=a_log,
        disable_recompute=True,
        state_v_first=False,
    )
    # The native adjoint consumes head-major intermediates from its own forward.
    _, _, g, aqk, akk, w, _, qg, kg, v_new, h, _ = chunk_kda_fwd(
        q,
        k,
        v,
        gate,
        beta,
        scale,
        64,
        layout="BSND",
        dt_bias=bias.flatten(),
        output_final_state=False,
        return_intermediate_states=False,
        **options,
    )

    def packed(x):
        return x[0].transpose(0, 1).contiguous()

    dq, dk, dv, db, dg, _, da, dbias, *_ = chunk_kda_bwd(
        packed(q),
        packed(k),
        packed(v),
        packed(beta),
        g[0],
        aqk[0],
        akk[0],
        w[0],
        qg[0],
        kg[0],
        v_new[0],
        h[0],
        packed(dy),
        scale,
        raw_g=packed(gate),
        dt_bias=bias,
        dht=None,
        chunk_size=64,
        use_exp2=True,
        **options,
    )
    dq, dk, dv, dg, db = (t.transpose(0, 1).unsqueeze(0) for t in (dq, dk, dv, dg, db))
    return _norm_grad(dq, q, iq), _norm_grad(dk, k, ik), dv, dg, db, da.reshape_as(a_log), dbias.reshape_as(bias)


class _KDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, serving, q, k, v, gate, beta, a_log, bias, bounds, lower_bound):
        ctx.save_for_backward(q, k, v, gate, beta, a_log, bias)
        ctx.bounds, ctx.lower_bound = bounds, lower_bound
        return serving

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        inputs = ctx.saved_tensors
        # Bound AscendC workspace by independent heads, keeping every document intact.
        grads = [torch.empty_like(t) for t in inputs]
        axes = (2, 2, 2, 2, 2, 0, 0)
        heads = inputs[0].size(2)
        for start in range(0, heads, 4):
            width = min(4, heads - start)
            part = [t.narrow(axis, start, width).contiguous() for t, axis in zip(inputs, axes, strict=True)]
            values = _head_gradients(*part, dy.narrow(2, start, width), ctx.bounds, ctx.lower_bound)
            for dst, axis, src in zip(grads, axes, values, strict=True):
                dst.narrow(axis, start, width).copy_(src)
        return None, *grads, None, None


def kda(layer, x, packed, cache):
    bounds = packed_boundaries(packed, x.shape[1])
    if x.shape[0] != 1 or x.dtype != torch.bfloat16 or layer.head_dim != 128 or layer.lower_bound is None:
        raise ValueError("Ascend GLM-5.3 requires a packed BF16 batch, 128-wide heads and a bounded gate")
    projections = [getattr(layer, f"{name}_proj")(x) for name in ("q", "k", "v")]
    weights = [getattr(layer, f"{name}_conv1d").weight for name in ("q", "k", "v")]
    mixed = short_conv(torch.cat(projections, dim=-1), torch.cat(weights), bounds)
    q, k, v = (t.unflatten(-1, (layer.heads, layer.head_dim)) for t in mixed.chunk(3, dim=-1))
    gate = layer.f_b_proj(layer.f_a_proj(x)).reshape_as(q)
    beta = layer.b_proj(x)
    signature = (bounds, q.shape, q.device, q.dtype)
    serving = replay_value(cache, "kda", signature, lambda: _recurrent(layer, q, k, v, gate, beta, bounds))
    if not torch.is_grad_enabled():
        return serving
    nonempty = tuple(dict.fromkeys(bounds))
    return _KDA.apply(
        serving,
        q,
        k,
        v,
        gate,
        beta.float().sigmoid(),
        layer.A_log,
        layer.dt_bias.view(layer.heads, -1),
        nonempty,
        layer.lower_bound,
    )


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        from sglang.kernels.ops.attention.fla.fused_norm_gate import layer_norm_gated_fwd

        if x.shape != gate.shape or weight.shape != (x.shape[-1],):
            raise ValueError("Gated RMSNorm requires matching x/gate and one weight per channel")
        shape = x.shape
        xx = x.reshape(-1, shape[-1]).contiguous()
        gg = gate.reshape_as(xx).contiguous()
        # Passing out_dtype allocates a separate output. The inference default
        # aliases x, which would corrupt saved inputs and checkpoint recomputation.
        y, _, rstd, _ = layer_norm_gated_fwd(
            xx,
            gg,
            weight,
            None,
            activation="sigmoid",
            eps=eps,
            out_dtype=x.dtype,
            is_rms_norm=True,
        )
        ctx.save_for_backward(xx, gg, weight, rstd)
        ctx.shape = shape
        return y.reshape(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, gate, weight, rstd = ctx.saved_tensors
        xhat = x.float() * rstd[:, None]
        sigmoid = gate.float().sigmoid()
        dy = grad_output.reshape_as(x).float()
        weighted_dy = dy * weight.float() * sigmoid
        dx = (weighted_dy - xhat * (weighted_dy * xhat).mean(-1, keepdim=True)) * rstd[:, None]
        dgate = dy * xhat * weight.float() * sigmoid * (1.0 - sigmoid)
        dweight = (dy * xhat * sigmoid).sum(dim=0)
        return (
            dx.to(x.dtype).reshape(ctx.shape),
            dgate.to(gate.dtype).reshape(ctx.shape),
            dweight.to(weight.dtype),
            None,
        )


class FusedRMSNormGated(torch.nn.Module):
    """NPU fused sigmoid-gated RMSNorm with first-order training gradients."""

    def __init__(self, hidden_size, eps, activation="sigmoid"):
        super().__init__()
        if activation != "sigmoid":
            raise ValueError("GLM5-next gated norm expects sigmoid")
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x, gate):
        return _GatedRMSNorm.apply(x, gate, self.weight, self.eps)
