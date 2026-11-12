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


@torch.compiler.disable
def cached_attention(attention, query, key, value, attention_mask):
    cache = _active_cache.get()
    if cache is None:
        return attention._attention_core(query, key, value, attention_mask)
    if attention_mask is not None:
        raise ValueError("H3 attention side-cache does not support attention masks")
    if (
        attention.attention_mode != "torch"
        or attention.int8_attention
        or attention.attn_autotune
        or attention.block_sparse_config is not None
        or attention.miowtion_bundle is not None
        or attention.reference_sparse_layout is not None
    ):
        raise ValueError("H3 attention side-cache requires dense native SDPA without autotune")
    from musubi_tuner.minimax_h3.model import _use_cudnn_auto_dispatch, _CUDNN_SDPA_ORDER, sdpa_kernel

    q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
    if attention.auto_dispatch and _use_cudnn_auto_dispatch(q, k, v, None):
        with sdpa_kernel(_CUDNN_SDPA_ORDER, set_priority=True):
            output = _CachedAttention.apply(q, k, v, cache)
    else:
        output = _CachedAttention.apply(q, k, v, cache)
    return output.transpose(1, 2).flatten(2, 3)
