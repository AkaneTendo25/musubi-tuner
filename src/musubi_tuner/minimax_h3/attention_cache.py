"""Checkpoint-owned native SDPA output/LSE cache, independent of weight storage.

Each checkpoint closure owns one instance. No module/global tensor cache survives
the graph. The opaque call is intentional: Dynamo compiles the surrounding block
fragments while the checkpoint lifecycle and native autograd run eagerly.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch


class AttentionCache:
    def __init__(self):
        self.state = None


_active_cache = ContextVar("h3_attention_cache", default=None)


@contextmanager
def attention_cache_context(cache):
    token = _active_cache.set(cache)
    try:
        yield
    finally:
        _active_cache.reset(token)


class _CachedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, cache):
        if cache.state is None:
            # Ask the same selector as SDPA. Never silently force another backend.
            backend = torch.ops.aten._fused_sdp_choice.default(query, key, value)
            if backend != 1:
                raise RuntimeError(
                    f"H3 attention side-cache requires native flash SDPA; selected backend={backend}. "
                    "Disable --h3_attention_cache_blocks for this workload."
                )
            if query.device.type == "cpu":
                output, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(query, key, value)
                metadata = ()
            else:
                output, lse, *metadata = torch.ops.aten._scaled_dot_product_flash_attention.default(query, key, value)
                # The debug mask is unused (dropout=0); retain only native backward metadata.
                metadata = tuple(metadata[:6])
            cache.state = (output, lse, metadata)
        output, lse, ctx.native_metadata = cache.state
        ctx.cache = cache
        ctx.save_for_backward(query, key, value, output, lse)
        # A fresh view avoids returning the exact same autograd wrapper on replay.
        return output.view_as(output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        try:
            query, key, value, output, lse = ctx.saved_tensors
            if query.device.type == "cpu":
                grads = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default(
                    grad_output, query, key, value, output, lse, 0.0, False
                )
            else:
                cum_q, cum_k, max_q, max_k, seed, offset = ctx.native_metadata
                grads = torch.ops.aten._scaled_dot_product_flash_attention_backward.default(
                    grad_output, query, key, value, output, lse, cum_q, cum_k, max_q, max_k, 0.0, False, seed, offset
                )
            return (*grads, None)
        finally:
            ctx.cache.state = None


class _CachedVarlenAttention(torch.autograd.Function):
    """Checkpoint-owned O+LSE cache for packed-clip varlen attention (_ClipSegments)."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens, max_seqlen, cache):
        if query.ndim != 4 or query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
            raise ValueError(
                "H3 varlen attention side-cache expects packed batch size 1 with 4D (1, seq, heads, dim) tensors; "
                f"got query={tuple(query.shape)}, key={tuple(key.shape)}, value={tuple(value.shape)}"
            )
        if query.device.type == "cpu":
            if cache.state is None:
                bounds = cu_seqlens.tolist()
                segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
                cached_segments = []
                outputs = []
                for start, end in segments:
                    q_seg = query[:, start:end].transpose(1, 2)
                    k_seg = key[:, start:end].transpose(1, 2)
                    v_seg = value[:, start:end].transpose(1, 2)
                    backend = torch.ops.aten._fused_sdp_choice.default(q_seg, k_seg, v_seg)
                    if backend != 1:
                        raise RuntimeError(
                            f"H3 varlen attention side-cache requires native flash SDPA; selected backend={backend}. "
                            "Disable --h3_attention_cache_blocks for this workload."
                        )
                    seg_out, seg_lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(q_seg, k_seg, v_seg)
                    cached_segments.append((start, end, seg_out, seg_lse))
                    outputs.append(seg_out.transpose(1, 2))
                output = torch.cat(outputs, dim=1) if outputs else query.new_empty(query.shape)
                cache.state = ("cpu_varlen", output, tuple(cached_segments))
            mode, output, cached_segments = cache.state
            if mode != "cpu_varlen":
                raise RuntimeError(f"H3 attention side-cache mode mismatch: expected cpu_varlen, got {mode}")
            ctx.mode = mode
            ctx.segments = tuple((start, end) for start, end, _, _ in cached_segments)
            ctx.cache = cache
            flat_saved = [query, key, value]
            for _, _, seg_out, seg_lse in cached_segments:
                flat_saved.extend((seg_out, seg_lse))
            ctx.save_for_backward(*flat_saved)
            return output.view_as(output)

        q0 = query[0].contiguous()
        k0 = key[0].contiguous()
        v0 = value[0].contiguous()
        if cache.state is None:
            output, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                q0,
                k0,
                v0,
                cu_seqlens,
                cu_seqlens,
                int(max_seqlen),
                int(max_seqlen),
                0.0,
                False,
                return_debug_mask=False,
            )
            cache.state = ("cuda_varlen", output, lse, rng_state, unused)
        mode, output, lse, rng_state, unused = cache.state
        if mode != "cuda_varlen":
            raise RuntimeError(f"H3 attention side-cache mode mismatch: expected cuda_varlen, got {mode}")
        ctx.mode = mode
        ctx.max_seqlen = int(max_seqlen)
        ctx.cache = cache
        ctx.save_for_backward(q0, k0, v0, output, lse, cu_seqlens, rng_state, unused)
        return output.view_as(output).unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        try:
            if ctx.mode == "cpu_varlen":
                saved = ctx.saved_tensors
                query, key, value = saved[0], saved[1], saved[2]
                dq = torch.zeros_like(query)
                dk = torch.zeros_like(key)
                dv = torch.zeros_like(value)
                for idx, (start, end) in enumerate(ctx.segments):
                    seg_out = saved[3 + 2 * idx]
                    seg_lse = saved[4 + 2 * idx]
                    g_seg = grad_output[:, start:end].transpose(1, 2)
                    q_seg = query[:, start:end].transpose(1, 2)
                    k_seg = key[:, start:end].transpose(1, 2)
                    v_seg = value[:, start:end].transpose(1, 2)
                    g_q, g_k, g_v = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default(
                        g_seg, q_seg, k_seg, v_seg, seg_out, seg_lse, 0.0, False
                    )
                    dq[:, start:end] = g_q.transpose(1, 2)
                    dk[:, start:end] = g_k.transpose(1, 2)
                    dv[:, start:end] = g_v.transpose(1, 2)
                return dq, dk, dv, None, None, None

            q0, k0, v0, output, lse, cu_seqlens, rng_state, unused = ctx.saved_tensors
            grad_out = grad_output[0].contiguous()
            dq0, dk0, dv0 = torch.ops.aten._flash_attention_backward(
                grad_out,
                q0,
                k0,
                v0,
                output,
                lse,
                cu_seqlens,
                cu_seqlens,
                ctx.max_seqlen,
                ctx.max_seqlen,
                0.0,
                False,
                rng_state,
                unused,
            )
            return dq0.unsqueeze(0), dk0.unsqueeze(0), dv0.unsqueeze(0), None, None, None
        finally:
            ctx.cache.state = None


def _is_clip_segments(varlen_metadata) -> bool:
    return (
        varlen_metadata is not None
        and hasattr(varlen_metadata, "offsets")
        and hasattr(varlen_metadata, "maximum")
        and hasattr(varlen_metadata, "mask")
    )


@torch.compiler.disable
def cached_attention(
    attention,
    query,
    key,
    value,
    attention_mask,
    attention_mask_is_padding: bool = False,
    varlen_metadata=None,
):
    cache = _active_cache.get()
    if cache is None or attention_mask is not None:
        return attention._attention_core(query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
    if varlen_metadata is not None and not _is_clip_segments(varlen_metadata):
        return attention._attention_core(query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
    if (
        attention.attention_mode != "torch"
        or attention.int8_attention
        or attention.attn_autotune
        or attention.block_sparse_config is not None
        or attention.miowtion_bundle is not None
        or attention.reference_sparse_layout is not None
    ):
        raise ValueError("H3 attention side-cache requires dense native SDPA without autotune")
    fp8_kernel = getattr(attention, "fp8_attention_kernel", "default")
    if varlen_metadata is not None:
        if fp8_kernel != "default":
            if query.device.type == "cpu":
                raise ValueError("H3 SM120 FP8 attention side-cache requires CUDA")
            if varlen_metadata.mask is not None or not getattr(varlen_metadata, "lengths", ()):
                return attention._attention_core(query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
            from .fp8_sm120_attention import sm120_fp8_attention_packed_cached

            return sm120_fp8_attention_packed_cached(
                query,
                key,
                value,
                varlen_metadata.lengths,
                cache,
                pad=varlen_metadata.pad,
                hadamard=fp8_kernel == "sm120_fp8_hadamard",
            ).flatten(2, 3)
        if query.device.type != "cpu" and varlen_metadata.mask is not None:
            return attention._attention_core(query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
        output = _CachedVarlenAttention.apply(query, key, value, varlen_metadata.offsets, varlen_metadata.maximum, cache)
        return output.flatten(2, 3)
    if fp8_kernel != "default":
        from musubi_tuner.minimax_h3.fp8_sm120_attention import sm120_fp8_attention_cached

        output = sm120_fp8_attention_cached(
            query,
            key,
            value,
            cache,
            hadamard=(fp8_kernel == "sm120_fp8_hadamard"),
        )
        return output.flatten(2, 3)
    q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
    output = _CachedAttention.apply(q, k, v, cache)
    return output.transpose(1, 2).flatten(2, 3)
