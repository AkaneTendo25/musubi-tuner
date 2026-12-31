# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native MiniMax H3 transformer.

The implementation follows the released Diffusers H3 port at revision
``abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc`` while retaining the original
checkpoint module names and fused projections. This keeps H3 independent of
Diffusers model APIs and lets Musubi load the Comfy BF16 repack directly.
"""

from __future__ import annotations

import inspect
import logging
import os
import types
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
from diffusers.models.embeddings import get_timestep_embedding
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from musubi_tuner.minimax_h3.attention_cache import AttentionCache, attention_cache_context, cached_attention
from musubi_tuner.minimax_h3.lora_triton_up_add import LoraLxCache, lora_lx_cache_context
from musubi_tuner.minimax_h3.linear_cache import (
    LINEAR_CACHE_TAGS,
    LinearOutputOffloader,
    linear_cache_context,
    validate_linear_cache_dtype,
    validate_linear_cache_mode,
    wrap_cached_linear,
)
from musubi_tuner.minimax_h3.mxfp8_attention import (
    mxfp8_replay_scope_context,
    mxfp8_weight_cache_enabled,
    new_mxfp8_replay_scope,
)

from musubi_tuner.minimax_h3.activation_offload import ReusableActivationOffloader
from musubi_tuner.minimax_h3.adaln_indexing import gather_adaln
from musubi_tuner.minimax_h3.block_sparse_attention import BlockSparseConfig, SequencePlan, block_sparse_attention, build_plan
from musubi_tuner.minimax_h3.fp8_sm120_attention import (
    VALID_ATTENTION_KERNELS,
    sm120_fp8_attention,
    sm120_fp8_attention_available,
)
from musubi_tuner.minimax_h3.int8_attention import HAS_TRITON, int8_attention
from musubi_tuner.minimax_h3.residual_norm_native import try_residual_norm_adaln_gated
from musubi_tuner.minimax_h3.sparse_attention import (
    H3ReferenceSparseConfig,
    H3ReferenceSparseLayout,
    H3UniversalSparseRouter,
    reference_sparse_attention,
)
from musubi_tuner.minimax_h3.selective_checkpoint import (
    SavedActivations,
    adaln_projection_region,
    attention_kernel_is_visible,
    checkpoint_context_fn,
    mlp_projection_region,
    projection_region,
    validate_checkpoint_keep,
)
from musubi_tuner.minimax_h3.fused_qkv_norm_rope import try_fused_qkv_norm_rope
from musubi_tuner.minimax_h3.trainable_adaln import try_trainable_adaln
from musubi_tuner.minimax_h3.triton_kernels import (
    indexed_adaln_fallback_reason,
    try_fused_indexed_adaln_rmsnorm,
    try_fused_qk_norm_rope,
    try_fused_swiglu,
)
from musubi_tuner.modules.attention import AttentionParams
from musubi_tuner.modules.attention import attention as musubi_attention
from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig, create_offloader

logger = logging.getLogger(__name__)

MINIMAX_H3_MODALITY_COUNT = 3
_CUDNN_AUTO_WORK_THRESHOLD = 1 << 28
_CUDNN_AUTO_MIN_SEQUENCE = 1024


_H3_NULL_PROFILE_SCOPE = nullcontext()


def _bf16_rms_norm(norm: nn.RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.dtype == torch.bfloat16 and (norm.weight is None or norm.weight.dtype == torch.bfloat16):
        with torch.amp.autocast(hidden_states.device.type, enabled=False):
            return norm(hidden_states)
    return norm(hidden_states)


def _use_native_residual_boundary(
    fused_elementwise, fused_indexed_adaln, adaln_indices, weight=None, shift=None, scale=None, hidden_states=None
) -> bool:
    if not fused_elementwise or torch.compiler.is_compiling():
        return False
    if not fused_indexed_adaln or adaln_indices.ndim != 1:
        return True
    if hidden_states is None:
        return any(t is not None and t.requires_grad for t in (weight, shift, scale))
    return indexed_adaln_fallback_reason(hidden_states, weight, shift, scale, adaln_indices) is not None


def h3_profile_scope(name: str) -> AbstractContextManager:
    """A ``torch.profiler.record_function`` label while a profiler is collecting, else a no-op.

    Outside profiling this returns a shared ``nullcontext``, so a block pays a flag read and a null
    context enter per label -- negligible next to its compute. Inside a ``torch.compile``
    region Dynamo treats both as null contexts, and a checkpointed block simply re-enters the
    label on recompute."""
    if not torch.compiler.is_compiling() and getattr(torch.autograd.profiler, "_is_profiler_enabled", False):
        return torch.profiler.record_function(name)
    return _H3_NULL_PROFILE_SCOPE


try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _CUDNN_SDPA_ORDER = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    _SDPA_HAS_SET_PRIORITY = "set_priority" in inspect.signature(sdpa_kernel).parameters
except (ImportError, AttributeError, TypeError, ValueError):
    SDPBackend = None
    sdpa_kernel = None
    _CUDNN_SDPA_ORDER = None
    _SDPA_HAS_SET_PRIORITY = False

try:
    from flash_attn import flash_attn_varlen_func
except (ImportError, AttributeError):
    flash_attn_varlen_func = None


try:
    from torch.nn.attention.varlen import varlen_attn as _torch_varlen
except ImportError:
    _torch_varlen = None


def _flash_varlen_supported(query: torch.Tensor) -> bool:
    return query.is_cuda and query.dtype in (torch.float16, torch.bfloat16)


def _cudnn_auto_workload_is_large(query_length: int, key_length: int, head_dim: int) -> bool:
    return (
        min(query_length, key_length) >= _CUDNN_AUTO_MIN_SEQUENCE
        and query_length * key_length * head_dim >= _CUDNN_AUTO_WORK_THRESHOLD
    )


def _use_cudnn_auto_dispatch(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask) -> bool:
    return (
        attention_mask is None
        and SDPBackend is not None
        and _SDPA_HAS_SET_PRIORITY
        and query.device.type == "cuda"
        and query.dtype in {torch.float16, torch.bfloat16}
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and _cudnn_auto_workload_is_large(query.shape[-2], key.shape[-2], query.shape[-1])
    )


# Cache only exact workloads; backend support and speed vary with batch and sequence size.
_ATTN_AUTOTUNE_CACHE: dict[tuple, str] = {}
_ATTN_AUTOTUNE_REPS = 3


def _attention_autotune_key(query: torch.Tensor, key: torch.Tensor) -> tuple:
    return (
        query.shape[0],
        query.shape[1],
        key.shape[1],
        query.shape[2],
        query.shape[3],
        str(query.dtype),
        query.device.type,
        query.device.index,
    )


def _attention_backend_rejected(error: RuntimeError) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in ("not supported", "unsupported", "no available kernel", "invalid configuration", "requires cuda")
    )


def _autotune_attention_choice(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> str:
    """Time each runnable unmasked attention backend on the real Q/K/V once per shape, return the winner."""
    if query.device.type != "cuda" or query.dtype not in {torch.float16, torch.bfloat16}:
        return "torch"
    cache_key = _attention_autotune_key(query, key)
    cached = _ATTN_AUTOTUNE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def sdpa_call() -> torch.Tensor:
        return F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=0.0, is_causal=False
        )

    candidates: list[tuple[str, Callable[[], torch.Tensor]]] = [("torch", sdpa_call)]
    if sdpa_kernel is not None and _SDPA_HAS_SET_PRIORITY:

        def cudnn_call() -> torch.Tensor:
            with sdpa_kernel(_CUDNN_SDPA_ORDER, set_priority=True):
                return sdpa_call()

        candidates.append(("cudnn", cudnn_call))
    import musubi_tuner.modules.attention as _attention_module

    flash_funcs = {
        "flash": _attention_module.flash_attn_func,
        "flash3": _attention_module.flash_attn_3_func,
        "flash4": _attention_module.flash_attn_4_func,
    }
    for mode, func in flash_funcs.items():
        if func is None:
            continue

        def flash_call(mode: str = mode) -> torch.Tensor:
            return musubi_attention([query, key, value], attn_params=AttentionParams.create_attention_params(mode, False))

        candidates.append((mode, flash_call))

    timings: dict[str, float] = {}
    with torch.no_grad():
        for name, call in candidates:
            try:
                call()  # warmup; also the validity probe -- a backend that rejects the shape is simply skipped
            except Exception:
                logger.debug("H3 attention autotune: %s rejected this call", name)
                continue
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(query.device)  # perf-lint-ok: one-time attention autotune per cache key
            start.record()
            for _ in range(_ATTN_AUTOTUNE_REPS):
                call()
            end.record()
            torch.cuda.synchronize(query.device)  # perf-lint-ok: one-time attention autotune per cache key
            timings[name] = start.elapsed_time(end)
    if not timings:
        _ATTN_AUTOTUNE_CACHE[cache_key] = "torch"
        return "torch"
    winner = min(timings, key=timings.get)
    logger.info(
        "H3 attention autotune: q~%d kv~%d rows, %d heads, dim %d, %s -> %s (%s)",
        query.shape[1],
        key.shape[1],
        query.shape[2],
        query.shape[3],
        str(query.dtype).removeprefix("torch."),
        winner,
        ", ".join(f"{name} {ms / _ATTN_AUTOTUNE_REPS:.2f} ms" for name, ms in sorted(timings.items(), key=lambda item: item[1])),
    )
    _ATTN_AUTOTUNE_CACHE[cache_key] = winner
    return winner


SDPA_INT32_EXTENT = 2**31


def view_element_extent(tensor: torch.Tensor) -> int:
    """Indexing bound of a view: the largest ``size * stride`` over its dimensions.

    Not the exact storage span of an arbitrary view (that sums ``(size - 1) * stride``);
    for the fused-QKV value view it is ``batch * rows * 3 * inner_dim``, the address
    range the memory-efficient SDPA backend computes in int32, and it can only err on
    the side of copying slightly early.
    """
    if tensor.numel() == 0:
        return 0
    return max(size * stride for size, stride in zip(tensor.shape, tensor.stride()))


def materialize_wide_view(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a strided view whose storage extent exceeds the int32 range.

    ``value`` reaches attention as a view into the fused QKV buffer (sequence stride
    ``3 * inner_dim``), while Q and K come back fresh from their norms. The
    memory-efficient SDPA backend computes KV block addresses in int32, so once the
    view spans more than 2^31 elements (about 99.9k packed rows for H3) it reads
    wrapped memory and the sample degrades to noise. Ordinary sizes pay nothing;
    the copy only happens past that extent (kohya-ss/musubi-tuner#1089).
    """
    if tensor.is_contiguous() or view_element_extent(tensor) <= SDPA_INT32_EXTENT:
        return tensor
    return tensor.contiguous()


class MiniMaxH3TokenTag(IntEnum):
    VIDEO = 0
    TEXT = 1
    AUDIO = 2


@dataclass(frozen=True)
class MiniMaxH3TransformerConfig:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    adaln_t_table_size: int | None = None
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, value: dict) -> MiniMaxH3TransformerConfig:
        fields = cls.__dataclass_fields__
        kwargs = {key: value[key] for key in fields if key in value}
        if "patch_size" in kwargs:
            kwargs["patch_size"] = tuple(kwargs["patch_size"])
        return cls(**kwargs)


@dataclass
class MiniMaxH3TransformerOutput:
    video: torch.Tensor
    audio: torch.Tensor


@dataclass(frozen=True)
class _VarlenMetadata:
    flat_index: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int


_text_padding_counts: ContextVar[tuple[int, ...] | None] = ContextVar("h3_text_padding_counts", default=None)


@contextmanager
def batched_text_padding(counts: tuple[int, ...]):
    """Carry host-known padding through the backend's batched transformer call."""
    token = _text_padding_counts.set(counts)
    try:
        yield
    finally:
        _text_padding_counts.reset(token)


def _varlen_metadata(key_valid: torch.Tensor, padding: tuple[int, ...] | None = None) -> _VarlenMetadata:
    if padding is not None and len(padding) == key_valid.shape[0] and hasattr(torch, "nonzero_static"):
        # Only text is padded. Its rows need not be at the end of the sequence.
        # The host knows the output size, so compaction never reads a CUDA scalar.
        lengths = [key_valid.shape[1] - count for count in padding]
        flat_index = torch.nonzero_static(key_valid.reshape(-1), size=sum(lengths)).flatten()
        offsets = torch.tensor([0, *lengths], dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
        return _VarlenMetadata(flat_index, offsets.to(key_valid.device, non_blocking=True), max(lengths))

    flat_index = key_valid.reshape(-1).nonzero(as_tuple=True)[0]
    counts = key_valid.sum(dim=1, dtype=torch.int32)
    cu_seqlens = counts.new_zeros(counts.shape[0] + 1)
    cu_seqlens[1:] = counts.cumsum(0, dtype=torch.int32)
    return _VarlenMetadata(flat_index, cu_seqlens, int(counts.max()))


@dataclass
class _ClipSegments:
    offsets: torch.Tensor
    maximum: int
    mask: torch.Tensor | None
    lengths: tuple[int, ...] = ()
    pad: int = 0


@torch.compiler.disable
def _packed_fp8_core(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, segments: _ClipSegments, hadamard: bool
) -> torch.Tensor | None:
    # Unpack CPU metadata here so Dynamo does not specialize a fixed bucket on each clip length.
    if not segments.lengths:
        return None
    from .fp8_sm120_attention import sm120_fp8_attention_packed

    return sm120_fp8_attention_packed(query, key, value, segments.lengths, pad=segments.pad, hadamard=hadamard).flatten(2, 3)


@dataclass
class MiniMaxH3PackedState:
    """One embedded packed sequence, as the block loop reads and rewrites it.

    Everything here is per-sequence: the row-indexed AdaLN selector, the RoPE
    tables cut for this sequence's positions, and whatever pairwise mask its
    padding produced. Two states therefore share nothing but the weights, which
    is what lets several of them ride one pass over the blocks.
    """

    hidden_states: torch.Tensor
    timestep_embedding: torch.Tensor
    adaln_indices: torch.Tensor
    rotary_emb: tuple[torch.Tensor, torch.Tensor]
    attention_mask: torch.Tensor | None
    timestep_indices: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    reference_sparse_layout: H3ReferenceSparseLayout | None = None
    attention_mask_is_padding: bool = False
    varlen_metadata: _VarlenMetadata | _ClipSegments | None = None


def _needs_packed_attention_mask(hidden: torch.Tensor, *, fp8_packed: bool = False) -> bool:
    if fp8_packed and hidden.is_cuda:
        return False
    return (flash_attn_varlen_func is None and _torch_varlen is None) or not (
        _flash_varlen_supported(hidden) or (hidden.is_cuda and torch.is_autocast_enabled("cuda"))
    )


def _pack_clip_states(states: Sequence[MiniMaxH3PackedState], bucket: int, *, fp8_packed: bool = False) -> MiniMaxH3PackedState:
    """Join independently refined clips for the transformer stack only."""
    from dataclasses import replace

    if any(s.hidden_states.size(0) != 1 or s.attention_mask is not None or s.reference_sparse_layout is not None for s in states):
        raise ValueError("Clip packing requires unpadded single clips without custom attention masks")
    lengths = [s.hidden_states.size(1) for s in states]
    total = sum(lengths)
    pad = (bucket or total) - total
    if pad < 0:
        raise ValueError(f"--h3_pack_tokens={bucket} cannot fit {total} tokens")
    indices = []
    offset = 0
    for state in states:
        indices.append(state.adaln_indices.reshape(-1) + offset)
        offset += state.timestep_embedding.size(0) * MINIMAX_H3_MODALITY_COUNT
    hidden = torch.cat([s.hidden_states for s in states], dim=1)
    rotary = tuple(F.pad(torch.cat(parts), (0, 0, 0, pad)) for parts in zip(*(s.rotary_emb for s in states)))
    # Keep the offset tensor shape constant even for an exactly full bucket.
    offsets = torch.tensor([0, *lengths, *([pad] if bucket else [])], dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
    offsets = offsets.to(hidden.device, non_blocking=True)
    mask = None
    if _needs_packed_attention_mask(hidden, fp8_packed=fp8_packed):
        rows = torch.arange(total + pad, device=hidden.device)
        segment = torch.bucketize(rows, offsets[1:], right=True)
        mask = segment[:, None] == segment[None, :]
    return replace(
        states[0],
        hidden_states=F.pad(hidden, (0, 0, 0, pad)),
        timestep_embedding=torch.cat([s.timestep_embedding for s in states]),
        adaln_indices=F.pad(torch.cat(indices), (0, pad)),
        rotary_emb=rotary,
        varlen_metadata=_ClipSegments(offsets, bucket or max(lengths), mask, lengths=tuple(int(x) for x in lengths), pad=int(pad)),
    )


def _apply_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the released H3 RoPE formula without changing its operation order."""
    rotary_dim = cos.shape[-1]
    rotary, passthrough = hidden_states[..., :rotary_dim], hidden_states[..., rotary_dim:]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((rotary * cos + rotated * sin, passthrough), dim=-1)


class MiniMaxH3RotaryPosEmbed(nn.Module):
    def __init__(self, rope_freq_dim: int, rope_theta: float):
        super().__init__()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim)))
        # The released checkpoint contains this value even though it is fully
        # determined by the config. Keeping it persistent gives strict 535-key loading.
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        time, height, width = frequencies.unbind(dim=1)
        frequencies = torch.cat((time, height, width), dim=-1)
        frequencies = torch.cat((frequencies, frequencies), dim=-1)
        return frequencies.cos(), frequencies.sin()


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(self, freq_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = nn.Linear(freq_dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        embedding = get_timestep_embedding(
            timestep,
            self.freq_dim,
            flip_sin_to_cos=True,
            downscale_freq_shift=0,
        )
        embedding = embedding.to(self.proj_in.weight.dtype)
        return self.proj_out(F.silu(self.proj_in(embedding)))


class MiniMaxH3AdaLNProjection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, *, apply_silu: bool = True):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.apply_silu = apply_silu
        # Set by ``MiniMaxH3Transformer.set_checkpoint_keep("adaln")``; gates the
        # region ``install_adaln_region`` wraps around the modulation matmul.
        self.checkpoint_keep_adaln = False

    def install_adaln_region(self) -> None:
        """Wrap the modulation Linear's forward in the ``adaln`` checkpoint region, once."""
        linear = self.linear
        if getattr(linear, "_h3_adaln_region", False):
            return
        base_forward = linear.forward
        projection = self

        def forward(module: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            if not projection.checkpoint_keep_adaln:
                return base_forward(*args, **kwargs)
            with adaln_projection_region(module.in_features, module.out_features):
                return base_forward(*args, **kwargs)

        linear.forward = types.MethodType(forward, linear)
        linear._h3_adaln_region = True

    def forward(self, timestep_embedding: torch.Tensor) -> torch.Tensor:
        # Scaled FP8 stores the frozen weight in E4M3 but dequantizes it to the
        # scale buffer's dtype for the matmul. Casting the activation to the
        # storage dtype would bypass that compute contract and make F.linear see
        # mismatched FP8/BF16 operands.
        compute_dtype = getattr(self.linear, "scale_weight", self.linear.weight).dtype
        activated = F.silu(timestep_embedding) if self.apply_silu else timestep_embedding
        activated = activated.to(compute_dtype)
        return self.linear(activated)


def _quartet2_input(hidden_states: torch.Tensor, label: str) -> torch.Tensor:
    device_type = hidden_states.device.type
    if device_type not in ("cpu", "cuda"):
        raise RuntimeError(f"Quartet-II {label} requires CUDA")
    autocast = torch.is_autocast_enabled(device_type)
    if autocast and torch.get_autocast_dtype(device_type) != torch.bfloat16:
        raise RuntimeError(f"Quartet-II {label} requires BF16 autocast")
    if hidden_states.dtype == torch.float32:
        if not autocast:
            raise RuntimeError(f"Quartet-II {label} accepts FP32 inputs only under BF16 autocast")
        hidden_bf16 = hidden_states.to(torch.bfloat16)
    elif hidden_states.dtype == torch.bfloat16:
        hidden_bf16 = hidden_states
    else:
        raise RuntimeError(f"Quartet-II {label} requires BF16 input, or FP32 with BF16 autocast")

    return hidden_bf16


class MiniMaxH3Attention(nn.Module):
    _masked_fallback_warned = False

    def __init__(self, hidden_size: int, heads: int, head_dim: int, qk_norm_eps: float, attention_mode: str = "torch"):
        super().__init__()
        if attention_mode not in {"torch", "flash", "flash3", "flash4"}:
            raise ValueError(f"unsupported MiniMax H3 attention mode: {attention_mode}")
        self.heads = heads
        self.head_dim = head_dim
        self.attention_mode = attention_mode
        self.auto_dispatch = False
        self.attn_autotune = False
        self.varlen_padding = False
        self.warn_on_masked_fallback = True
        self.int8_attention = False
        self.fp8_attention_kernel = "default"
        self.block_sparse_config: BlockSparseConfig | None = None
        self.block_sparse_plan: SequencePlan | None = None
        self.miowtion_bundle = None
        self.miowtion_plan = None
        self.miowtion_layer_index = None
        self.miowtion_keep_fraction = None
        self.miowtion_backend = "flex"
        self.fused_qk_norm_rope = False
        self.reference_sparse_config: H3ReferenceSparseConfig | None = None
        self.reference_sparse_layout: H3ReferenceSparseLayout | None = None
        self.reference_sparse_layer_index = -1
        object.__setattr__(self, "_reference_sparse_router", None)
        object.__setattr__(self, "_reference_router_teacher", None)
        # Set by ``MiniMaxH3Transformer.set_checkpoint_keep("qkv")``; gates the
        # region ``install_projection_region`` wraps around the base projection.
        self.checkpoint_keep_qkv = False
        # Route the attention kernel through ``_attention_core_opaque`` (see there); a no-op
        # outside torch.compile, where both are the same eager code.
        self.opaque_attention = False
        self.attention_cache_enabled = False
        self._quartet2_engine = None
        self.inner_dim = heads * head_dim
        self.qkv_proj = nn.Linear(hidden_size, 3 * self.inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        self.out_proj = nn.Linear(self.inner_dim, hidden_size, bias=False)

    def set_reference_router_teacher(self, teacher) -> None:
        """Attach an optional normalized/rotated Q/K observer without model state."""
        object.__setattr__(self, "_reference_router_teacher", teacher)

    def configure_reference_sparse_attention(
        self,
        config: H3ReferenceSparseConfig | None,
        router: H3UniversalSparseRouter | None,
        layer_index: int,
    ) -> None:
        self.reference_sparse_config = config
        self.reference_sparse_layer_index = layer_index
        object.__setattr__(self, "_reference_sparse_router", router)

    def _apply_reference_sparse_attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        layout = self.reference_sparse_layout
        config = self.reference_sparse_config
        if layout is None or config is None:
            raise RuntimeError("H3 sparse attention context requested before configuration")
        inverse_permutation = layout.inverse_permutation
        if layout.permutation is not None:
            permutation = layout.permutation.to(query.device)
            query = query.index_select(1, permutation)
            key = key.index_select(1, permutation)
            value = value.index_select(1, permutation)
        router = self._reference_sparse_router
        routing_scores = None
        if router is not None:
            start = layout.reference_start
            stop = start + layout.reference_rows
            routing_scores = router.score_summaries(
                router.summarize(query[:, start:stop]),
                router.summarize(key[:, start:stop]),
                self.reference_sparse_layer_index,
            )
        output = reference_sparse_attention(query, key, value, layout, config, routing_scores=routing_scores)
        if inverse_permutation is not None:
            output = output.index_select(1, inverse_permutation.to(output.device))
        return output

    def install_projection_region(self) -> None:
        """Wrap the base projection's own ``forward`` in the ``qkv`` checkpoint region, once.

        Wrapping the module's forward rather than the call site is what keeps
        adapters out of the region: a LoRA applied afterwards captures this
        wrapper as its ``org_forward`` and runs its own down/up matmuls around
        it, so only the frozen projection (plain, scaled FP8 or ConvRot INT8)
        is inside. Installed permanently and gated by ``checkpoint_keep_qkv``,
        because an adapter may already hold a reference to it.
        """
        projection = self.qkv_proj
        if getattr(projection, "_h3_projection_region", False):
            return
        base_forward = projection.forward
        attention = self

        def forward(module: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            if not attention.checkpoint_keep_qkv:
                return base_forward(*args, **kwargs)
            with projection_region(module.in_features, module.out_features):
                return base_forward(*args, **kwargs)

        projection.forward = types.MethodType(forward, projection)
        projection._h3_projection_region = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        attention_mask_is_padding: bool = False,
        varlen_metadata: _VarlenMetadata | _ClipSegments | None = None,
    ) -> torch.Tensor:
        query, key, value = self.project_qkv(hidden_states, rotary_emb)
        if self.attention_cache_enabled:
            hidden_states = cached_attention(self, query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
        else:
            core = self._attention_core_opaque if self.opaque_attention else self._attention_core
            hidden_states = core(query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata)
        with h3_profile_scope("h3.out"):
            return self.project_out(hidden_states)

    def _project_quartet2(self, x: torch.Tensor, layer: nn.Linear, projection: int) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-1] != layer.in_features:
            raise ValueError("Quartet-II attention received an incompatible input shape")
        flat = _quartet2_input(x, "attention").contiguous().view(-1, layer.in_features)
        rows = flat.shape[0]
        if rows == 0:
            raise ValueError("Quartet-II attention does not support zero rows")
        out = self._quartet2_engine.project(flat, layer.weight, projection, output_rows=rows)
        return out.reshape(*x.shape[:-1], layer.out_features)

    def project_out(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._quartet2_engine is not None and self.training and torch.is_grad_enabled():
            return self._project_quartet2(hidden_states, self.out_proj, 3)
        return self.out_proj(hidden_states)

    def project_qkv(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projected, normalised and rotated ``[B, S, heads, head_dim]`` Q/K plus V."""
        with h3_profile_scope("h3.qkv"):
            if self._quartet2_engine is not None and self.training and torch.is_grad_enabled():
                qkv = self._project_quartet2(hidden_states, self.qkv_proj, 2)
            else:
                qkv = self.qkv_proj(hidden_states)
        tried_fused_qkv = False
        if (
            self.fused_qk_norm_rope
            and rotary_emb is not None
            and isinstance(self.q_norm, nn.RMSNorm)
            and isinstance(self.k_norm, nn.RMSNorm)
            and self.q_norm.weight is not None
            and self.k_norm.weight is not None
            and self.q_norm.eps is not None
            and self.q_norm.eps == self.k_norm.eps
        ):
            tried_fused_qkv = True
            with h3_profile_scope("h3.rope"):
                fused_qkv = try_fused_qkv_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    rotary_emb[0],
                    rotary_emb[1],
                    self.heads,
                    self.head_dim,
                    self.q_norm.eps,
                )
            if fused_qkv is not None:
                query, key, value = fused_qkv
                teacher = self._reference_router_teacher
                if teacher is not None and self.reference_sparse_layout is not None:
                    teacher(query, key, self.reference_sparse_layout, self.reference_sparse_layer_index)
                return query, key, value
        with h3_profile_scope("h3.qkv"):
            query, key, value = qkv.chunk(3, dim=-1)
        query = query.unflatten(-1, (self.heads, self.head_dim))
        key = key.unflatten(-1, (self.heads, self.head_dim))
        value = materialize_wide_view(value).unflatten(-1, (self.heads, self.head_dim))
        with h3_profile_scope("h3.rope"):
            query, key = self._norm_and_rotate(query, key, rotary_emb, skip_legacy_fused=tried_fused_qkv)
        query = query.to(value)
        key = key.to(value)
        teacher = self._reference_router_teacher
        if teacher is not None and self.reference_sparse_layout is not None:
            teacher(query, key, self.reference_sparse_layout, self.reference_sparse_layer_index)
        return query, key, value

    def _norm_and_rotate(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        skip_legacy_fused: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused_qk = None
        if self.fused_qk_norm_rope and not skip_legacy_fused and rotary_emb is not None:
            fused_qk = try_fused_qk_norm_rope(
                query,
                key,
                self.q_norm.weight,
                self.k_norm.weight,
                rotary_emb[0],
                rotary_emb[1],
                self.q_norm.eps,
            )
        if fused_qk is not None:
            return fused_qk
        query = self.q_norm(query)
        key = self.k_norm(key)
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)
        return query, key

    def _attention_core(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        attention_mask_is_padding: bool = False,
        varlen_metadata: _VarlenMetadata | _ClipSegments | None = None,
    ) -> torch.Tensor:
        """``[B, S, heads, head_dim]`` Q/K/V to the ``[B, S, heads * head_dim]`` attention output."""
        if isinstance(varlen_metadata, _ClipSegments):
            # Handle boundaries before any unmasked backend (including flash3/4).
            if varlen_metadata.mask is not None:
                return (
                    F.scaled_dot_product_attention(
                        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=varlen_metadata.mask
                    )
                    .transpose(1, 2)
                    .flatten(2, 3)
                )
            if self.fp8_attention_kernel != "default" and query.is_cuda:
                packed = _packed_fp8_core(query, key, value, varlen_metadata, self.fp8_attention_kernel == "sm120_fp8_hadamard")
                if packed is not None:
                    return packed
            cu, maximum = varlen_metadata.offsets, varlen_metadata.maximum
            varlen = flash_attn_varlen_func or _torch_varlen
            return varlen(query[0], key[0], value[0], cu, cu, maximum, maximum).unsqueeze(0).flatten(2, 3)
        if self.reference_sparse_config is not None and self.reference_sparse_layout is not None:
            if attention_mask is not None:
                raise ValueError("H3 sparse reference attention does not support a caller attention mask")
            hidden_states = self._apply_reference_sparse_attention(query, key, value)
        elif self.miowtion_bundle is not None and attention_mask is None:
            from musubi_tuner.minimax_h3.block_sparse_attention import miowtion_block_sparse_attention

            hidden_states = (
                miowtion_block_sparse_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    bundle=self.miowtion_bundle,
                    plan=self.miowtion_plan,
                    layer_index=self.miowtion_layer_index,
                    keep_fraction=self.miowtion_keep_fraction,
                    backend=self.miowtion_backend,
                )
                .transpose(1, 2)
                .flatten(2, 3)
            )
        elif self.block_sparse_config is not None and attention_mask is None:
            # A padding mask is a pairwise condition block selection cannot
            # express, so masked calls fall through to the dense path.
            hidden_states = block_sparse_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), self.block_sparse_config, self.block_sparse_plan
            )
            hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        elif self.int8_attention and attention_mask is None:
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            hidden_states = int8_attention(query, key, value).transpose(1, 2).flatten(2, 3)
        elif self.fp8_attention_kernel != "default" and attention_mask is None:
            hidden_states = sm120_fp8_attention(
                query,
                key,
                value,
                hadamard=self.fp8_attention_kernel == "sm120_fp8_hadamard",
            ).flatten(2, 3)
        elif self.attn_autotune and attention_mask is None:
            choice = _autotune_attention_choice(query, key, value)
            try:
                if choice in {"flash", "flash3", "flash4"}:
                    hidden_states = musubi_attention(
                        [query, key, value],
                        attn_params=AttentionParams.create_attention_params(choice, False),
                    )
                else:
                    sdpa_query = query.transpose(1, 2)
                    sdpa_key = key.transpose(1, 2)
                    sdpa_value = value.transpose(1, 2)
                    if choice == "cudnn":
                        with sdpa_kernel(_CUDNN_SDPA_ORDER, set_priority=True):
                            hidden_states = F.scaled_dot_product_attention(
                                sdpa_query, sdpa_key, sdpa_value, attn_mask=None, dropout_p=0.0, is_causal=False
                            )
                    else:
                        hidden_states = F.scaled_dot_product_attention(
                            sdpa_query, sdpa_key, sdpa_value, attn_mask=None, dropout_p=0.0, is_causal=False
                        )
                    hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
            except RuntimeError as error:
                if choice == "torch" or not _attention_backend_rejected(error):
                    raise
                cache_key = _attention_autotune_key(query, key)
                _ATTN_AUTOTUNE_CACHE[cache_key] = "torch"
                logger.warning("H3 attention autotune: cached %s backend rejected the exact workload; using SDPA", choice)
                hidden_states = (
                    F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        dropout_p=0.0,
                        is_causal=False,
                    )
                    .transpose(1, 2)
                    .flatten(2, 3)
                )
        elif self.attention_mode in {"flash", "flash3", "flash4"} and attention_mask is None:
            hidden_states = musubi_attention(
                [query, key, value],
                attn_params=AttentionParams.create_attention_params(self.attention_mode, False),
            )
        elif (
            self.varlen_padding
            and attention_mask_is_padding
            and flash_attn_varlen_func is not None
            and _flash_varlen_supported(query)
            and attention_mask is not None
            and attention_mask.dtype == torch.bool
            and attention_mask.shape == (query.shape[0], 1, query.shape[1])
        ):
            # The [B, 1, S] key-validity padding mask is exactly a per-row
            # sequence-length restriction: compact each row's valid tokens into
            # one flat varlen call instead of paying the O(S^2) masked SDPA.
            # Pad-row outputs are discarded downstream either way.
            batch, seq_len = query.shape[0], query.shape[1]
            if varlen_metadata is None:
                varlen_metadata = _varlen_metadata(attention_mask[:, 0, :].to(query.device))
            flat_index = varlen_metadata.flat_index
            cu_seqlens = varlen_metadata.cu_seqlens
            max_seqlen = varlen_metadata.max_seqlen
            flat = lambda t: t.reshape(batch * seq_len, self.heads, self.head_dim).index_select(0, flat_index)
            attended = flash_attn_varlen_func(flat(query), flat(key), flat(value), cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
            hidden_states = (
                query.new_zeros((batch * seq_len, self.heads * self.head_dim))
                .index_copy(0, flat_index, attended.flatten(1, 2))
                .reshape(batch, seq_len, self.heads * self.head_dim)
            )
        else:
            # Caller masks can exclude keys while retaining every query.
            if (
                attention_mask is not None
                and self.warn_on_masked_fallback
                and not MiniMaxH3Attention._masked_fallback_warned
                and (
                    self.block_sparse_config is not None
                    or self.int8_attention
                    or self.fp8_attention_kernel != "default"
                    or self.attention_mode in {"flash", "flash3", "flash4"}
                )
            ):
                MiniMaxH3Attention._masked_fallback_warned = True
                logger.warning(
                    "H3 attention: an attention mask bypassed the configured fast attention "
                    "(mode=%s); this forward runs masked SDPA on every block",
                    self.attention_mode,
                )
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            if attention_mask is not None:
                # [S, S] broadcasts over the batch; a [B, S, S] per-item mask
                # becomes [B, 1, S, S] so each item's isolation applies to its
                # own queries only.
                attention_mask = attention_mask[:, None, :, :] if attention_mask.ndim == 3 else attention_mask[None, None, :, :]
            if self.auto_dispatch and _use_cudnn_auto_dispatch(query, key, value, attention_mask):
                with sdpa_kernel(_CUDNN_SDPA_ORDER, set_priority=True):
                    hidden_states = F.scaled_dot_product_attention(
                        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
            else:
                hidden_states = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
            hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        return hidden_states

    # The same core, invisible to Dynamo. A kernel binding Dynamo cannot trace (a FlashAttention
    # build without ``torch.library`` fake kernels, the Triton INT8 path) breaks the graph *inside*
    # the attention call, and the breaks cascade: the call site is split, the transposes and
    # reshapes around the kernel are stranded in fragments of a few ops, and the norm, modulation,
    # gating and residual elementwise chain of the block is cut in the middle instead of fusing
    # on each side of the kernel. Disabling this one function makes it a single break at the
    # call, with one fused graph before it and one after; it runs eagerly, autograd included,
    # so numerics are the eager ones. SDPA traces natively and stays in the graph.
    _attention_core_opaque = torch.compiler.disable(_attention_core, recursive=True)


def _resolve_ffn_chunk_recompute(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE", "").strip().lower()
    if not raw or raw in ("0", "off", "false", "none"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"Invalid MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE={raw!r}")


class MiniMaxH3FeedForward(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, hidden_size, bias=False)
        self.fused_swiglu = False
        self.chunk_rows = 0
        self.chunk_recompute: bool | None = None
        # Set by ``MiniMaxH3Transformer.set_checkpoint_keep("mlp")``; gates the
        # region ``install_mlp_region`` wraps around the input projection.
        self.checkpoint_keep_mlp = False
        # Plain Python state only: the Linear modules and their parameters stay unchanged.
        self._quartet2_engine = None

    def install_mlp_region(self) -> None:
        """Wrap the input projection's own ``forward`` in the ``mlp`` checkpoint region, once.

        Same wrapping discipline as ``install_projection_region``: the region
        covers only the frozen ``fc1`` call, so adapter terms run outside it and
        are recomputed; inside it the matmul is recognised by its weight shape.
        """
        projection = self.fc1
        if getattr(projection, "_h3_mlp_region", False):
            return
        base_forward = projection.forward
        feed_forward = self

        def forward(module: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            if not feed_forward.checkpoint_keep_mlp:
                return base_forward(*args, **kwargs)
            with mlp_projection_region(module.in_features, module.out_features):
                return base_forward(*args, **kwargs)

        projection.forward = types.MethodType(forward, projection)
        projection._h3_mlp_region = True

    def _forward_rows(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = self.fc1(hidden_states)
        with h3_profile_scope("h3.swiglu"):
            activated = None
            if self.fused_swiglu:
                activated = try_fused_swiglu(projected)
            if activated is None:
                gate, value = projected.chunk(2, dim=-1)
                activated = F.silu(gate) * value
        return self.fc2(activated)

    def _forward_quartet2(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.chunk_rows or self.checkpoint_keep_mlp:
            raise RuntimeError("Quartet-II FFN cannot use chunking or checkpoint keep=mlp")
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.fc1.in_features:
            raise ValueError("Quartet-II FFN received an incompatible input shape")
        hidden_bf16 = _quartet2_input(hidden_states, "FFN")

        # FC1 returns padded rows so FC2 and both backwards stay aligned.
        flat = hidden_bf16.contiguous().view(-1, self.fc1.in_features)
        rows = flat.shape[0]
        if rows == 0:
            raise ValueError("Quartet-II FFN does not support zero rows")
        projected = self._quartet2_engine.project(flat, self.fc1.weight, 0)
        with h3_profile_scope("h3.swiglu"):
            activated = None
            if self.fused_swiglu and not torch.compiler.is_compiling():
                activated = try_fused_swiglu(projected)
            if activated is None:
                gate, value = projected.chunk(2, dim=-1)
                activated = F.silu(gate) * value
        output = self._quartet2_engine.project(activated.contiguous(), self.fc2.weight, 1, output_rows=rows)
        return output.reshape(*hidden_states.shape[:-1], self.fc2.out_features)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Inference and no-grad teacher arms retain the ordinary BF16 path.
        if self._quartet2_engine is not None and self.training and torch.is_grad_enabled():
            return self._forward_quartet2(hidden_states)
        if self.chunk_rows <= 0 or hidden_states.shape[-2] <= self.chunk_rows:
            return self._forward_rows(hidden_states)
        if torch.is_grad_enabled() and not torch.compiler.is_compiling() and _resolve_ffn_chunk_recompute(self.chunk_recompute):
            return torch.cat(
                tuple(
                    checkpoint(self._forward_rows, chunk, use_reentrant=False)
                    for chunk in hidden_states.split(self.chunk_rows, dim=-2)
                ),
                dim=-2,
            )
        return torch.cat(
            tuple(self._forward_rows(chunk) for chunk in hidden_states.split(self.chunk_rows, dim=-2)),
            dim=-2,
        )


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(self, config: MiniMaxH3TransformerConfig, attention_mode: str = "torch"):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = MiniMaxH3Attention(
            config.hidden_size,
            config.num_attention_heads,
            config.attention_head_dim,
            config.qk_norm_eps,
            attention_mode,
        )
        # Token refiner only runs on the short text prefix, where a boolean
        # padding mask uses SDPA directly without bypassing the main DiT path.
        self.attn.warn_on_masked_fallback = False
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = MiniMaxH3FeedForward(config.hidden_size, config.ffn_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        attention_mask_is_padding: bool = False,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            attention_mask=attention_mask,
            attention_mask_is_padding=attention_mask_is_padding,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(self, config: MiniMaxH3TransformerConfig, attention_mode: str = "torch"):
        super().__init__()
        self.blocks = nn.ModuleList([MiniMaxH3TokenRefinerBlock(config, attention_mode) for _ in range(config.num_refiner_layers)])
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)
        self.bf16_residual = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        gradient_checkpointing: bool = False,
        attention_mask: torch.Tensor | None = None,
        attention_mask_is_padding: bool = False,
    ) -> torch.Tensor:
        for block in self.blocks:
            if torch.is_grad_enabled() and gradient_checkpointing:
                if attention_mask is None:
                    hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
                else:
                    hidden_states = checkpoint(block, hidden_states, attention_mask, attention_mask_is_padding, use_reentrant=False)
            else:
                if attention_mask is None:
                    hidden_states = block(hidden_states)
                else:
                    hidden_states = block(hidden_states, attention_mask, attention_mask_is_padding)
        if self.bf16_residual:
            return _bf16_rms_norm(self.final_norm, hidden_states)
        return self.final_norm(hidden_states)


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(self, config: MiniMaxH3TransformerConfig, attention_mode: str = "torch"):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = MiniMaxH3Attention(
            config.hidden_size,
            config.num_attention_heads,
            config.attention_head_dim,
            config.qk_norm_eps,
            attention_mode,
        )
        # Token refiner only runs on the short text prefix, where a boolean
        # padding mask uses SDPA directly without bypassing the main DiT path.
        self.attn.warn_on_masked_fallback = False
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = MiniMaxH3FeedForward(config.hidden_size, config.ffn_dim)
        self.adaln_proj = MiniMaxH3AdaLNProjection(
            config.time_embed_dim,
            6 * config.hidden_size * MINIMAX_H3_MODALITY_COUNT,
            apply_silu=config.adaln_t_table_size is None,
        )
        self.hidden_size = config.hidden_size
        self.fused_indexed_adaln = False
        self.fused_trainable_adaln = False
        self.fused_elementwise = False
        self.bf16_residual = False

    def _norm_and_modulate(
        self,
        norm: nn.RMSNorm,
        hidden_states: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        adaln_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.fused_trainable_adaln:
            fused = try_trainable_adaln(
                hidden_states, norm.weight, shift, scale, adaln_indices, norm.eps, fma=self.fused_elementwise
            )
            if fused is not None:
                return fused
        if self.fused_indexed_adaln:
            fused = try_fused_indexed_adaln_rmsnorm(
                hidden_states,
                norm.weight,
                shift,
                scale,
                adaln_indices,
                norm.eps,
            )
            if fused is not None:
                return fused
        normalized = _bf16_rms_norm(norm, hidden_states) if self.bf16_residual else norm(hidden_states)
        # Advanced indexing, not index_select: it gathers with the same values
        # for the shared [sequence] indices and additionally accepts the
        # per-item [batch, sequence] indices a layout-homogeneous batch builds.
        selected_shift = gather_adaln(shift, adaln_indices)
        selected_scale = gather_adaln(scale, adaln_indices)
        if self.fused_elementwise:
            # shift + normalized * (1 + scale) with the product kept in the fp32 accumulator and
            # rounded once: 2 kernels and 6 tensor passes instead of 3 and 8.
            return torch.addcmul(selected_shift, normalized, 1.0 + selected_scale)
        normalized = normalized * (1.0 + selected_scale)
        return normalized + selected_shift

    def _gated_residual(self, hidden_states: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        if self.fused_elementwise:
            # One kernel, 4 tensor passes, the product rounded once (the default rounds it twice).
            return torch.addcmul(hidden_states, gate, branch)
        return hidden_states + gate * branch

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        attention_mask_is_padding: bool = False,
        varlen_metadata: _VarlenMetadata | _ClipSegments | None = None,
    ) -> torch.Tensor:
        # Written out in this one frame on purpose: under torch.compile a graph break inside an
        # inlined callee is replayed at every frame level above it (nested graph breaks), so the
        # opaque attention kernel is called from here, not from ``self.attn.forward``, and a block
        # compiles to exactly one graph before the kernel and one after.
        with h3_profile_scope("h3.block"):
            with h3_profile_scope("h3.adaln"):
                modulation = self.adaln_proj(timestep_embedding).view(-1, 6 * self.hidden_size).to(hidden_states.dtype)
            shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)

            with h3_profile_scope("h3.norm"):
                norm_hidden_states = self._norm_and_modulate(self.norm1, hidden_states, shift_attn, scale_attn, adaln_indices)
            with h3_profile_scope("h3.attn"):
                attn = self.attn
                if attn.attention_cache_enabled or attn.opaque_attention:
                    query, key, value = attn.project_qkv(norm_hidden_states, rotary_emb)
                    if attn.attention_cache_enabled:
                        attention = cached_attention(
                            attn, query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata
                        )
                    else:
                        attention = attn._attention_core_opaque(
                            query, key, value, attention_mask, attention_mask_is_padding, varlen_metadata
                        )
                    with h3_profile_scope("h3.out"):
                        attention = attn.project_out(attention)
                else:
                    attention = attn(norm_hidden_states, rotary_emb, attention_mask, attention_mask_is_padding, varlen_metadata)
            with h3_profile_scope("h3.gate"):
                fused_residual_norm = None
                if self.fused_trainable_adaln:
                    fused_residual_norm = try_trainable_adaln(
                        hidden_states,
                        self.norm2.weight,
                        shift_mlp,
                        scale_mlp,
                        adaln_indices,
                        self.norm2.eps,
                        branch=attention,
                        gate=gate_attn,
                        fma=self.fused_elementwise,
                    )
                if fused_residual_norm is None and _use_native_residual_boundary(
                    self.fused_elementwise,
                    self.fused_indexed_adaln,
                    adaln_indices,
                    self.norm2.weight,
                    shift_mlp,
                    scale_mlp,
                    hidden_states,
                ):
                    fused_residual_norm = try_residual_norm_adaln_gated(
                        hidden_states,
                        attention,
                        gate_attn,
                        self.norm2.weight,
                        shift_mlp,
                        scale_mlp,
                        adaln_indices,
                        self.norm2.eps,
                    )
                if fused_residual_norm is None:
                    hidden_states = self._gated_residual(hidden_states, gather_adaln(gate_attn, adaln_indices), attention)

            with h3_profile_scope("h3.norm"):
                if fused_residual_norm is None:
                    norm_hidden_states = self._norm_and_modulate(self.norm2, hidden_states, shift_mlp, scale_mlp, adaln_indices)
                else:
                    hidden_states, norm_hidden_states = fused_residual_norm
            with h3_profile_scope("h3.mlp"):
                feed_forward = self.mlp(norm_hidden_states)
            with h3_profile_scope("h3.gate"):
                return self._gated_residual(hidden_states, gather_adaln(gate_mlp, adaln_indices), feed_forward)


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(self, config: MiniMaxH3TransformerConfig):
        super().__init__()
        video_patch_dim = config.in_channels * torch.Size(config.patch_size).numel()
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)
        self.adaln_proj = MiniMaxH3AdaLNProjection(
            config.time_embed_dim,
            2 * config.hidden_size,
            apply_silu=config.adaln_t_table_size is None,
        )
        self.video_out = nn.Linear(config.hidden_size, video_patch_dim)
        self.audio_out = nn.Linear(config.hidden_size, config.audio_in_channels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        timestep_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
    ) -> MiniMaxH3TransformerOutput:
        shift, scale = self.adaln_proj(timestep_embedding).to(hidden_states.dtype).chunk(2, dim=-1)
        media_indices = torch.cat((video_indices, audio_indices))
        media_timestep_indices = timestep_indices.index_select(-1, media_indices)
        media = self.norm(hidden_states.index_select(1, media_indices))
        media = media * (1.0 + gather_adaln(scale, media_timestep_indices))
        media = media + gather_adaln(shift, media_timestep_indices)
        video_hidden, audio_hidden = media.split((video_indices.numel(), audio_indices.numel()), dim=1)
        video_dtype = self.video_out.weight.dtype
        audio_dtype = self.audio_out.weight.dtype
        video = self.video_out(video_hidden.to(video_dtype))
        audio = self.audio_out(audio_hidden.to(audio_dtype))
        return MiniMaxH3TransformerOutput(video=video, audio=audio)


class MiniMaxH3Transformer(nn.Module):
    """Single-stream MiniMax H3 video-audio transformer in the released key layout."""

    def __init__(self, config: MiniMaxH3TransformerConfig | None = None, *, attention_mode: str = "torch"):
        super().__init__()
        self.config = config or MiniMaxH3TransformerConfig()
        config = self.config
        rotary_dim = 2 * 3 * config.rope_freq_dim
        if rotary_dim > config.attention_head_dim:
            raise ValueError(f"H3 rotary width {rotary_dim} exceeds attention head width {config.attention_head_dim}")

        video_patch_dim = config.in_channels * torch.Size(config.patch_size).numel()
        self.video_patch_proj = nn.Linear(video_patch_dim, config.hidden_size)
        self.audio_patch_proj = nn.Linear(config.audio_in_channels, config.hidden_size)
        self.condition_proj = nn.Linear(config.text_dim, config.hidden_size)
        if config.adaln_t_table_size is None:
            self.time_embedder = MiniMaxH3TimeEmbedder(
                config.freq_dim,
                config.time_embed_hidden_dim,
                config.time_embed_dim,
            )
        else:
            if config.adaln_t_table_size < 2:
                raise ValueError("H3 AdaLN timestep table must contain at least two rows")
            self.time_embedder = None
            self.register_buffer(
                "adaln_t_table",
                torch.zeros(config.adaln_t_table_size, config.time_embed_dim),
                persistent=True,
            )
        self.rope = MiniMaxH3RotaryPosEmbed(config.rope_freq_dim, config.rope_theta)
        self.token_refiner = MiniMaxH3TokenRefiner(config, attention_mode)
        self.blocks = nn.ModuleList([MiniMaxH3TransformerBlock(config, attention_mode) for _ in range(config.num_layers)])
        self.final_layer = MiniMaxH3FinalLayer(config)
        self.gradient_checkpointing = False
        self.gradient_checkpointing_blocks: int | None = None
        self.gradient_checkpointing_swapped = False
        self._swapped_block_set_cache: frozenset[int] | None = None
        self.checkpoint_keep = "none"
        self.attention_cache_blocks = 0
        self.linear_cache_blocks = 0
        self.linear_cache_mode = "ffn_out"
        self.linear_cache_dtype = "bf16"
        self.linear_cache_max_ram_gib = 0.0
        self.linear_cache_offloader: LinearOutputOffloader | None = None
        self._linear_cache_enabled_blocks: set[int] = set()
        self.bf16_tma_dw = False
        self.bf16_residual = False
        self._checkpoint_saved = SavedActivations()
        self._checkpointed_blocks = 0
        self.activation_cpu_offloading = False
        self.activation_cpu_offload_pin_memory = False
        self.reusable_activation_offloader: ReusableActivationOffloader | None = None
        self.blocks_to_swap = 0
        self.offloader = None
        self.layer_streaming = False
        self.int8_attention_mode = "off"
        self.attention_kernel = "default"
        self.reference_sparse_config: H3ReferenceSparseConfig | None = None
        self.reference_sparse_router: H3UniversalSparseRouter | None = None
        self._refiner_cache: tuple[torch.Tensor, tuple, torch.Tensor] | None = None
        self._quartet2_engine = None

    def enable_reference_sparse_attention(
        self,
        config: H3ReferenceSparseConfig,
        router: H3UniversalSparseRouter | None = None,
    ) -> None:
        config.validate()
        if self.int8_attention_mode != "off":
            raise ValueError("H3 reference-sparse attention cannot be combined with INT8 attention")
        if self.attention_kernel != "default":
            raise ValueError("H3 reference-sparse attention cannot be combined with custom attention kernels")
        if getattr(self, "block_sparse_config", None) is not None:
            raise ValueError("H3 reference-sparse and mean-scored block-sparse attention are mutually exclusive")
        if getattr(self, "miowtion_bundle", None) is not None:
            raise ValueError("H3 reference-sparse attention and Miowtion are mutually exclusive")
        if router is not None:
            if router.num_layers != len(self.blocks):
                raise ValueError(f"H3 sparse router has {router.num_layers} layers; model has {len(self.blocks)}")
            first_attention = next(module for module in self.blocks[0].modules() if isinstance(module, MiniMaxH3Attention))
            if (router.num_heads, router.head_dim, router.block_size) != (
                first_attention.heads,
                first_attention.head_dim,
                config.router_block_size,
            ):
                raise ValueError("H3 sparse router checkpoint does not match the model attention geometry")
            router.requires_grad_(False).eval()
        self.reference_sparse_config = config
        self.reference_sparse_router = router
        for layer_index, block in enumerate(self.blocks):
            layer_config = config if config.applies_to_layer(layer_index) else None
            block.attn.configure_reference_sparse_attention(layer_config, router, layer_index)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def enable_gradient_checkpointing(self, activation_cpu_offloading: bool = False) -> None:
        self._validate_checkpoint_keep(activation_cpu_offloading=activation_cpu_offloading)
        self.gradient_checkpointing = True
        self.activation_cpu_offloading = activation_cpu_offloading

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False

    def set_activation_cpu_offload_pin_memory(self, enabled: bool) -> None:
        self.activation_cpu_offload_pin_memory = bool(enabled)

    def enable_reusable_activation_offload(self, growth_mib: int = 0, max_pinned_bytes: int | None = None) -> None:
        options = {} if max_pinned_bytes is None else {"max_pinned_bytes": max_pinned_bytes}
        self.reusable_activation_offloader = ReusableActivationOffloader(growth_mib=growth_mib, **options)

    def set_gradient_checkpointing_blocks(self, blocks: int | None) -> None:
        if blocks is not None and not 0 <= blocks <= len(self.blocks):
            raise ValueError(f"H3 gradient checkpoint block count must be in [0, {len(self.blocks)}], got {blocks}")
        self.gradient_checkpointing_blocks = blocks

    def set_gradient_checkpointing_swapped(self, enabled: bool) -> None:
        self.gradient_checkpointing_swapped = bool(enabled)
        self._swapped_block_set_cache = None

    def _swapped_block_set(self) -> frozenset[int]:
        """The blocks whose weights block-swap streams and repoints.

        Those are the only blocks an eager call cannot safely save for backward:
        a swapped block's saved weight view is repointed to a reused ring slot or
        a CPU master once its forward is consumed, while a resident block's
        weights are never touched. Resolved once from the configured offloader.
        """
        if self._swapped_block_set_cache is None:
            offloader = self.offloader
            if offloader is None or not self.blocks_to_swap:
                raise RuntimeError("H3 swapped-block checkpointing requires block swap")
            is_stream = getattr(offloader, "is_stream", None)
            if is_stream is not None:
                indices = {i for i, streamed in enumerate(is_stream) if streamed}
            else:
                indices = getattr(offloader, "stream_idx", None) or getattr(offloader, "stream_blocks", None)
                if indices is None:
                    # ModelOffloader evicts the first S blocks as forward
                    # consumes them and streams the last S in from the CPU.
                    num_blocks, swapped = len(self.blocks), self.blocks_to_swap
                    indices = list(range(swapped)) + list(range(num_blocks - swapped, num_blocks))
                indices = frozenset(indices)
            self._swapped_block_set_cache = frozenset(indices)
        return self._swapped_block_set_cache

    def set_checkpoint_keep(self, keep: str) -> None:
        """Choose what block checkpointing keeps instead of recomputing.

        ``none`` is plain checkpointing. ``attention`` keeps each block's fused
        attention output (and logsumexp), so recomputation skips the attention
        forward; ``qkv`` also keeps the QKV projection's matmul output; ``adaln``
        additionally keeps each block's AdaLN modulation output. Weights
        are never kept, so block swap streams them for the recompute exactly as
        before; only activations change.
        """
        keep = validate_checkpoint_keep(keep)
        if self._quartet2_engine is not None and self._quartet2_engine._attention_enabled and keep not in {"none", "attention"}:
            raise ValueError("Quartet-II attention cannot use checkpoint keep=qkv/adaln/mlp")
        if keep == "mlp" and self._quartet2_engine is not None:
            raise ValueError("Quartet-II FFN cannot use checkpoint keep=mlp")
        attention_modes = {
            module.attention_mode for block in self.blocks for module in block.modules() if isinstance(module, MiniMaxH3Attention)
        }
        if keep != "none":
            for attention_mode in sorted(attention_modes):
                if not attention_kernel_is_visible(attention_mode):
                    raise ValueError(
                        f"H3 checkpoint keep={keep!r} cannot see the {attention_mode!r} attention kernel: the installed "
                        "package does not register its torch.library ops, so nothing would be kept; use --sdpa or "
                        "a flash-attn build with registered ops"
                    )
        self._validate_checkpoint_keep(keep=keep)
        self.checkpoint_keep = keep
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, MiniMaxH3Attention):
                    module.checkpoint_keep_qkv = keep in ("qkv", "adaln", "mlp")
                    if module.checkpoint_keep_qkv:
                        module.install_projection_region()
                elif isinstance(module, MiniMaxH3AdaLNProjection):
                    module.checkpoint_keep_adaln = keep in ("adaln", "mlp")
                    if module.checkpoint_keep_adaln:
                        module.install_adaln_region()
                elif isinstance(module, MiniMaxH3FeedForward):
                    module.checkpoint_keep_mlp = keep == "mlp"
                    if module.checkpoint_keep_mlp:
                        module.install_mlp_region()

    def set_attention_cache_blocks(self, blocks: int) -> None:
        if blocks < 0 or blocks > len(self.blocks):
            raise ValueError("H3 attention cache block count must be between zero and the number of main blocks")
        self.attention_cache_blocks = blocks

    def set_linear_cache(self, blocks: int, mode: str = "ffn_out", max_ram_gib: float = 0.0, dtype: str = "bf16") -> None:
        if blocks < 0 or blocks > len(self.blocks):
            raise ValueError("H3 linear cache block count must be between zero and the number of main blocks")
        mode = validate_linear_cache_mode(mode)
        dtype = validate_linear_cache_dtype(dtype)
        if dtype == "fp8" and not blocks:
            raise ValueError("fp8 linear cache requires positive blocks")
        if max_ram_gib < 0.0:
            raise ValueError("H3 linear cache max_ram_gib must be non-negative")
        self.linear_cache_blocks = blocks
        self.linear_cache_mode = mode
        self.linear_cache_dtype = dtype
        self.linear_cache_max_ram_gib = float(max_ram_gib)
        if blocks == 0:
            if self.linear_cache_offloader is not None:
                self.linear_cache_offloader.release_gpu_staging()
            self.linear_cache_offloader = None
            self._linear_cache_enabled_blocks.clear()
            return
        self.linear_cache_offloader = LinearOutputOffloader(max_ram_gib=self.linear_cache_max_ram_gib, dtype_mode=dtype)
        active_tags = set(LINEAR_CACHE_TAGS[self.linear_cache_mode])
        for block in self.blocks:
            if "qkv" in active_tags:
                wrap_cached_linear(block.attn.qkv_proj, "qkv")
            if "out" in active_tags:
                wrap_cached_linear(block.attn.out_proj, "out")
            if "fc1" in active_tags:
                wrap_cached_linear(block.mlp.fc1, "fc1")
            if "fc2" in active_tags:
                wrap_cached_linear(block.mlp.fc2, "fc2")

    def set_bf16_tma_dw(self, enabled: bool) -> int:
        from musubi_tuner.minimax_h3.tma_qkv_dw import wrap_bf16_tma_dw_linear

        self.bf16_tma_dw = bool(enabled)
        count = 0
        for block in self.blocks:
            for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
                if wrap_bf16_tma_dw_linear(layer, enabled=self.bf16_tma_dw):
                    count += 1
        return count

    def _begin_checkpoint_pass(self) -> None:
        remaining = self.attention_cache_blocks
        if remaining and (self.checkpoint_keep != "none" or self.activation_cpu_offloading):
            raise ValueError("H3 attention side-cache cannot be combined with SAC or activation CPU offload")
        linear_remaining = self.linear_cache_blocks
        if linear_remaining and (self.checkpoint_keep != "none" or self.activation_cpu_offloading):
            raise ValueError("H3 linear output cache cannot be combined with SAC or activation CPU offload")
        self._linear_cache_enabled_blocks.clear()
        for index, block in enumerate(self.blocks):
            is_ckpt = self._is_checkpointed(index)
            enabled = remaining > 0 and is_ckpt
            block.attn.attention_cache_enabled = enabled
            remaining -= int(enabled)
            if linear_remaining > 0 and is_ckpt:
                self._linear_cache_enabled_blocks.add(index)
                linear_remaining -= 1
        if self.linear_cache_offloader is not None and torch.is_grad_enabled():
            self.linear_cache_offloader.begin_forward()
        self._checkpoint_saved.reset()
        self._checkpointed_blocks = 0

    def _verify_checkpoint_pass(self) -> None:
        """Refuse to run on with a keep mode that kept nothing.

        Whether SDPA takes a fused backend is decided per batch from the mask,
        dtype and head width; the math backend is a composite of ordinary ops
        the policy cannot save. The projection matmul can likewise be hidden by
        a fused adapter kernel. Silently degrading to plain checkpointing would
        be worse than stopping, so a pass whose checkpointed blocks saved fewer
        outputs than there were blocks is an error.
        """
        blocks = self._checkpointed_blocks
        if self.checkpoint_keep == "none" or not blocks:
            return
        saved = self._checkpoint_saved
        if saved.attention < blocks:
            raise RuntimeError(
                f"H3 checkpoint keep={self.checkpoint_keep!r} saved {saved.attention} fused attention outputs for {blocks} "
                "checkpointed block calls: SDPA resolved to the math backend for this batch (mask, dtype or head width), "
                "which the policy cannot keep. Drop --h3_checkpoint_keep or make the batch eligible for a fused backend"
            )
        if self.checkpoint_keep in ("qkv", "adaln", "mlp") and saved.projection < blocks:
            raise RuntimeError(
                f"H3 checkpoint keep={self.checkpoint_keep!r} saved {saved.projection} QKV projection outputs for {blocks} "
                "checkpointed block calls: the base projection ran outside the dispatcher (a fused adapter kernel or a "
                "non-Linear path). Use --h3_checkpoint_keep attention"
            )
        if self.checkpoint_keep in ("adaln", "mlp") and saved.adaln < blocks:
            raise RuntimeError(
                f"H3 checkpoint keep={self.checkpoint_keep!r} saved {saved.adaln} AdaLN modulation outputs for {blocks} "
                "checkpointed block calls: the modulation projection ran outside the dispatcher. Use --h3_checkpoint_keep qkv"
            )
        if self.checkpoint_keep == "mlp" and saved.mlp < blocks:
            raise RuntimeError(
                f"H3 checkpoint keep='mlp' saved {saved.mlp} SwiGLU input projection outputs for {blocks} checkpointed "
                "block calls: the feed-forward projection ran outside the dispatcher (a fused adapter kernel or a "
                "non-Linear path). Use --h3_checkpoint_keep adaln"
            )

    def _validate_checkpoint_keep(self, *, keep: str | None = None, activation_cpu_offloading: bool | None = None) -> None:
        """Reject a keep mode the other memory options cannot serve; called before each of them changes."""
        keep = self.checkpoint_keep if keep is None else keep
        if keep == "none":
            return
        offloading = self.activation_cpu_offloading if activation_cpu_offloading is None else activation_cpu_offloading
        if offloading:
            raise ValueError(
                "H3 checkpoint keep cannot be combined with CPU offload of checkpoint activations: the kept tensors "
                "live in the selective checkpoint cache, which the offload hooks never see"
            )
        if self.blocks_to_swap and (self.layer_streaming or getattr(self.offloader, "recompute_requires_wait", False)):
            raise ValueError(
                "H3 checkpoint keep requires whole-block H2D-only block swap: layer streaming and the trainable ring "
                "transfer weights inside the checkpointed region, which the selective checkpoint cache cannot replay"
            )

    def enable_attention_auto_dispatch(self) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                if module.attention_mode != "torch":
                    raise ValueError("MiniMax H3 attention auto-dispatch requires SDPA attention")
                module.auto_dispatch = True

    def enable_attention_autotune(self) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                if module.attention_mode != "torch":
                    raise ValueError("MiniMax H3 attention autotune requires SDPA attention")
                module.attn_autotune = True

    def enable_varlen_padding(self) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.varlen_padding = True

    def enable_fused_qk_norm_rope(self) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.fused_qk_norm_rope = True

    def enable_fused_indexed_adaln(self) -> None:
        for module in self.blocks:
            module.fused_indexed_adaln = True

    def enable_fused_trainable_adaln(self) -> None:
        for block in self.blocks:
            block.fused_trainable_adaln = True

    def enable_fused_elementwise(self) -> None:
        """AdaLN modulation and gated residuals as ``addcmul`` (one rounding instead of two)."""
        for block in self.blocks:
            block.fused_elementwise = True

    def enable_bf16_residual(self) -> None:
        """Keep the packed residual stream and main-block RMSNorm outputs in BF16 under BF16 autocast."""
        self.bf16_residual = True
        self.token_refiner.bf16_residual = True
        for block in self.blocks:
            block.bf16_residual = True
        self.clear_refiner_cache()

    def set_compile_opaque_attention(self, enabled: bool) -> None:
        """Hide the attention kernel call from Dynamo (see ``MiniMaxH3Attention._attention_core_opaque``)."""
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.opaque_attention = bool(enabled)

    def enable_fused_swiglu(self) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3FeedForward):
                module.fused_swiglu = True

    def enable_quartet2_ffn(self, backend, *, attention: bool = False, replay_cache: dict[int, int] | None = None) -> None:
        """Install one shared training engine on main blocks only."""
        if attention and self.checkpoint_keep not in {"none", "attention"}:
            raise ValueError("Quartet-II attention cannot use checkpoint keep=qkv/adaln/mlp")
        if self._quartet2_engine is not None:
            raise ValueError("Quartet-II FFN is already enabled")
        if self.checkpoint_keep == "mlp":
            raise ValueError("Quartet-II FFN cannot use checkpoint keep=mlp")
        from musubi_tuner.minimax_h3.quartet2_ffn import install_quartet2_ffns

        self._quartet2_engine = install_quartet2_ffns(
            [block.mlp for block in self.blocks],
            backend,
            attns=[block.attn for block in self.blocks] if attention else None,
            replay_cache=replay_cache,
        )

    def set_swiglu_chunk_rows(self, rows: int) -> None:
        if rows < 0:
            raise ValueError("H3 SwiGLU chunk rows must be non-negative")
        if rows and self._quartet2_engine is not None:
            raise ValueError("Quartet-II FFN cannot use chunked feed-forward layers")
        for block in self.blocks:
            block.mlp.chunk_rows = rows

    def set_int8_attention_mode(self, mode: str) -> None:
        if mode not in {"off", "aux", "train"}:
            raise ValueError(f"unsupported H3 INT8 attention mode: {mode}")
        if mode != "off" and self.reference_sparse_config is not None:
            raise ValueError("H3 INT8 attention cannot be combined with reference-sparse attention")
        if mode != "off" and self.attention_kernel != "default":
            raise ValueError("H3 INT8 attention cannot be combined with --h3_attention_kernel")
        if mode != "off" and not HAS_TRITON:
            raise RuntimeError("H3 INT8 attention requires Triton")
        self.int8_attention_mode = mode
        enabled = mode == "train"
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.int8_attention = enabled

    def set_attention_kernel(self, mode: str) -> None:
        mode = mode or "default"
        if mode not in VALID_ATTENTION_KERNELS:
            raise ValueError(f"unsupported H3 attention kernel: {mode}")
        if mode != "default":
            if self.int8_attention_mode != "off":
                raise ValueError("H3 SM120 FP8 attention cannot be combined with INT8 attention")
            if self.reference_sparse_config is not None:
                raise ValueError("H3 SM120 FP8 attention cannot be combined with reference-sparse attention")
            if getattr(self, "block_sparse_config", None) is not None:
                raise ValueError("H3 SM120 FP8 attention cannot be combined with block-sparse attention")
            if getattr(self, "miowtion_bundle", None) is not None:
                raise ValueError("H3 SM120 FP8 attention cannot be combined with Miowtion sparse attention")
            if not HAS_TRITON:
                raise RuntimeError("H3 SM120 FP8 attention requires Triton")
            first_param = next(self.parameters(), None)
            if first_param is not None and first_param.device.type == "cuda":
                ok, reason = sm120_fp8_attention_available(first_param.device)
                if not ok:
                    raise RuntimeError(f"H3 SM120 FP8 attention unavailable: {reason}")
        self.attention_kernel = mode
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.fp8_attention_kernel = mode

    def set_block_sparse_attention(self, config: BlockSparseConfig | None, *, start_block: int = 0) -> None:
        """Enable block-sparse attention from ``start_block`` onwards.

        Every block sees the same packed sequence, so this is a quality knob,
        not a cost one: blocks before ``start_block`` keep exact full attention.
        """
        if config is not None:
            config.validate()
            if self.reference_sparse_config is not None:
                raise ValueError("H3 mean-scored block-sparse and reference-sparse attention are mutually exclusive")
        self.block_sparse_config = config
        self.block_sparse_modules = []
        for index, block in enumerate(self.blocks):
            for module in block.modules():
                if isinstance(module, MiniMaxH3Attention):
                    module.block_sparse_config = config if index >= start_block else None
                    module.block_sparse_plan = None
                    if index >= start_block:
                        self.block_sparse_modules.append(module)

    def set_miowtion_sparse_attention(
        self, bundle, *, start_block: int = 0, keep_fraction: float | None = None, backend: str = "flex"
    ) -> None:
        """Use a frozen Miowtion predictor bundle for sparse H3 attention."""
        from musubi_tuner.minimax_h3.block_sparse_attention import prepare_flex_attention
        from musubi_tuner.minimax_h3.miowtion_fa4_backend import normalize_miowtion_backend

        backend = normalize_miowtion_backend(backend)
        if backend != "fa4":
            prepare_flex_attention()
        if self.reference_sparse_config is not None:
            raise ValueError("H3 Miowtion and reference-sparse attention are mutually exclusive")
        if getattr(self, "block_sparse_config", None) is not None:
            raise ValueError("Miowtion predictor and mean-scored block sparse attention are mutually exclusive")
        if keep_fraction is not None and not 0 < keep_fraction <= 1:
            raise ValueError("Miowtion keep fraction must be in (0, 1]")
        if bundle.num_layers != len(self.blocks):
            raise ValueError(f"Miowtion bundle has {bundle.num_layers} layers; H3 has {len(self.blocks)}")
        first_attention = next(module for module in self.blocks[0].modules() if isinstance(module, MiniMaxH3Attention))
        if bundle.num_heads != first_attention.heads or bundle.head_dim != first_attention.head_dim:
            raise ValueError(
                f"Miowtion bundle has {bundle.num_heads} heads of width {bundle.head_dim}; "
                f"H3 has {first_attention.heads} heads of width {first_attention.head_dim}"
            )
        self.miowtion_backend = backend
        self.miowtion_bundle = bundle
        self.miowtion_modules = []
        for index, block in enumerate(self.blocks):
            for module in block.modules():
                if isinstance(module, MiniMaxH3Attention):
                    # The predictor is frozen and supplied as a separate bundle;
                    # it must not enter the transformer or LoRA state dict.
                    object.__setattr__(module, "miowtion_bundle", bundle if index >= start_block else None)
                    module.miowtion_backend = backend
                    module.miowtion_layer_index = index
                    module.miowtion_keep_fraction = keep_fraction
                    module.miowtion_plan = None
                    if index >= start_block:
                        self.miowtion_modules.append(module)

    def _refresh_block_sparse_plan(self, position_ids: torch.Tensor, token_tags: torch.Tensor) -> None:
        """Build the packed-sequence tile order once for each forward."""
        bundle = getattr(self, "miowtion_bundle", None)
        if bundle is not None:
            from musubi_tuner.minimax_h3.miowtion_predictor import build_miowtion_plan

            if token_tags.ndim != 1:
                raise ValueError("Miowtion sparse attention requires one shared, unpadded token layout")
            not_video = torch.nonzero(token_tags != int(MiniMaxH3TokenTag.VIDEO)).flatten()
            target_start = int(not_video[-1]) + 1 if not_video.numel() else 0
            plan = build_miowtion_plan(bundle, position_ids.to(device=token_tags.device), target_start)
            for module in self.miowtion_modules:
                module.miowtion_plan = plan
        config = getattr(self, "block_sparse_config", None)
        if config is None or config.block_shape is None or not self.block_sparse_modules:
            return
        not_video = torch.nonzero(token_tags != int(MiniMaxH3TokenTag.VIDEO)).flatten()
        target_start = int(not_video[-1]) + 1 if not_video.numel() else 0
        plan = build_plan(position_ids.to(device=token_tags.device), target_start, config)
        for module in self.block_sparse_modules:
            module.block_sparse_plan = plan

    @contextmanager
    def int8_attention_context(self, *, auxiliary: bool):
        enabled = self.int8_attention_mode == "train" or (auxiliary and self.int8_attention_mode == "aux")
        modules = getattr(self, "_int8_attention_modules", None)
        if modules is None:
            # The attention-module set is fixed at construction, and a fused
            # forward re-enters this context once per stage of every auxiliary
            # arm, so the module-tree walk happens once, not per entry.
            modules = [module for module in self.modules() if isinstance(module, MiniMaxH3Attention)]
            self._int8_attention_modules = modules
        previous = [module.int8_attention for module in modules]
        try:
            for module in modules:
                module.int8_attention = enabled
            yield
        finally:
            for module, was_enabled in zip(modules, previous):
                module.int8_attention = was_enabled

    def enable_block_swap(self, blocks_to_swap: int, config: BlockSwapConfig) -> None:
        num_blocks = len(self.blocks)
        if blocks_to_swap <= 0:
            raise ValueError("MiniMax H3 blocks_to_swap must be positive")
        # Whole-block rings retain two blocks to preserve overlap headroom.
        # Layer streaming owns an independent, smaller ring and can therefore
        # offload the Linear weights from every transformer block.
        layer_streaming = config.h2d_only and config.granularity == "layer"
        max_blocks_to_swap = num_blocks if layer_streaming else num_blocks - 2
        if blocks_to_swap > max_blocks_to_swap:
            raise ValueError(
                f"MiniMax H3 cannot swap more than {max_blocks_to_swap} of {num_blocks} blocks; requested {blocks_to_swap}"
            )
        self.blocks_to_swap = blocks_to_swap
        self.layer_streaming = layer_streaming
        self.offloader = create_offloader(
            "minimax-h3-block",
            self.blocks,
            num_blocks,
            blocks_to_swap,
            config,
        )
        self._validate_checkpoint_keep()

    def move_to_device_except_swap_blocks(self, device: torch.device) -> None:
        if not self.blocks_to_swap:
            self.to(device)
            return
        saved_blocks = self.blocks
        self.blocks = nn.ModuleList()
        try:
            self.to(device)
        finally:
            self.blocks = saved_blocks
        if self.layer_streaming:
            self._move_layer_streaming_non_linears(device)

    def _move_layer_streaming_non_linears(self, device: torch.device) -> None:
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    continue
                for parameter in module.parameters(recurse=False):
                    parameter.data = parameter.data.to(device)
                for name, buffer in module.named_buffers(recurse=False):
                    setattr(module, name, buffer.to(device))

    def offload_block_swap_to_cpu(self) -> None:
        """Evacuate the transformer, including the active swap ring, between sequential inference stages."""
        if self.linear_cache_offloader is not None:
            self.linear_cache_offloader.release_gpu_staging()
        if not self.blocks_to_swap:
            self.to("cpu")
            return
        if self.offloader is None:
            raise RuntimeError("MiniMax H3 block swap is enabled without an offloader")
        self.offloader.offload_to_cpu(self.blocks)
        self.move_to_device_except_swap_blocks(torch.device("cpu"))

    def prepare_block_swap_before_forward(self) -> None:
        if not self.blocks_to_swap:
            return
        if self.offloader is None:
            raise RuntimeError("MiniMax H3 block swap is enabled without an offloader")
        self.offloader.prepare_block_devices_before_forward(self.blocks)
        if self.layer_streaming:
            self._move_layer_streaming_non_linears(self.offloader.device)

    def switch_block_swap_for_inference(self) -> None:
        if self.linear_cache_offloader is not None:
            self.linear_cache_offloader.release_gpu_staging()
        if self.blocks_to_swap:
            if self.offloader is None:
                raise RuntimeError("MiniMax H3 block swap is enabled without an offloader")
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self) -> None:
        if self.blocks_to_swap:
            if self.offloader is None:
                raise RuntimeError("MiniMax H3 block swap is enabled without an offloader")
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    def _quartet2_block_scope(self, token: tuple[int, int, int] | None, maxima=None):
        if token is None:
            return nullcontext()
        if self._quartet2_engine is None:
            raise RuntimeError("Quartet-II block token without an engine")
        return self._quartet2_engine.block_scope(token, maxima)

    def _checkpointed_block(
        self,
        block: MiniMaxH3TransformerBlock,
        block_index: int,
        hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        attention_mask_is_padding: bool,
        varlen_metadata: _VarlenMetadata | _ClipSegments | None,
        reference_sparse_layout: H3ReferenceSparseLayout | None,
        quartet_token: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        # This invocation (including a fused arm) owns its cache. The closure
        # outlives forward until backward/graph disposal, independently of ring slots.
        maxima = {} if quartet_token is not None else None
        cache = AttentionCache() if block.attn.attention_cache_enabled else None
        mx_scope = new_mxfp8_replay_scope() if mxfp8_weight_cache_enabled() else None
        lin_cache = None
        if self.linear_cache_offloader is not None and block_index in self._linear_cache_enabled_blocks:
            lin_cache = self.linear_cache_offloader.make_block_cache(
                block_index,
                frozenset(LINEAR_CACHE_TAGS[self.linear_cache_mode]),
            )
        lx_cache = None if self.activation_cpu_offloading else LoraLxCache()

        def forward(value: torch.Tensor) -> torch.Tensor:
            # The dense trainable ring advances from forward order to reverse
            # order during checkpoint recomputation. Classic block swap uses
            # module backward hooks and does not need this second wait.
            if self.blocks_to_swap and getattr(self.offloader, "recompute_requires_wait", False):
                getattr(self.offloader, "wait_for_checkpoint", self.offloader.wait_for_block)(block_index)
            if lin_cache is not None and lin_cache.has_pending_recompute():
                lin_cache.on_recompute_enter()
            block.attn.reference_sparse_layout = reference_sparse_layout
            with (
                self._quartet2_block_scope(quartet_token, maxima),
                attention_cache_context(cache),
                linear_cache_context(lin_cache),
                lora_lx_cache_context(lx_cache),
                mxfp8_replay_scope_context(mx_scope),
            ):
                return block(
                    value, timestep_embedding, adaln_indices, rotary_emb, attention_mask, attention_mask_is_padding, varlen_metadata
                )

        if self.activation_cpu_offloading:
            # Let checkpoint keep its saved input on CPU while the live block
            # output stays on CUDA for the next block. Wrapping ``forward`` and
            # returning a CPU output would immediately copy that tensor back to
            # CUDA in the following block, adding a full D2H+H2D round trip per
            # layer without reducing the tensors retained for backward.
            if self.reusable_activation_offloader is not None:
                with self.reusable_activation_offloader.context(block_index):
                    return checkpoint(forward, hidden_states, use_reentrant=False)
            with torch.autograd.graph.save_on_cpu(pin_memory=self.activation_cpu_offload_pin_memory):
                return checkpoint(forward, hidden_states, use_reentrant=False)
        if self.checkpoint_keep != "none":
            # The policy keeps the fused attention output (and at ``qkv`` the
            # projection matmul) in the selective checkpoint cache; every other
            # op, weights included, is re-run by the recompute as before.
            self._checkpointed_blocks += 1
            context_fn = checkpoint_context_fn(self.checkpoint_keep, self._checkpoint_saved)
            return checkpoint(forward, hidden_states, use_reentrant=False, context_fn=context_fn)
        result = checkpoint(forward, hidden_states, use_reentrant=False)
        if lin_cache is not None and self.linear_cache_offloader is not None:
            self.linear_cache_offloader.note_block_forward_done(lin_cache.block_key, hidden_states.device)
        return result

    def _time_embedding(self, timestep: torch.Tensor) -> torch.Tensor:
        if self.time_embedder is not None:
            return self.time_embedder(timestep)
        table = self.adaln_t_table.float()
        position = timestep.to(device=table.device, dtype=torch.float32).clamp(0.0, 1.0) * (table.shape[0] - 1)
        lower = position.floor().long()
        upper = (lower + 1).clamp(max=table.shape[0] - 1)
        fraction = (position - lower.float()).unsqueeze(1)
        embedding = table.index_select(0, lower) * (1.0 - fraction) + table.index_select(0, upper) * fraction
        return embedding.to(timestep.device)

    @property
    def _checkpoint_start(self) -> int:
        return 0 if self.gradient_checkpointing_blocks is None else len(self.blocks) - self.gradient_checkpointing_blocks

    def _is_checkpointed(self, block_index: int) -> bool:
        if self.gradient_checkpointing_swapped:
            return block_index in self._swapped_block_set()
        return block_index >= self._checkpoint_start

    def _run_block(
        self,
        block: MiniMaxH3TransformerBlock,
        block_index: int,
        state: MiniMaxH3PackedState,
        quartet_token: tuple[int, int, int] | None = None,
    ) -> torch.Tensor:
        """One block applied to one packed sequence, checkpointed or not.

        The checkpoint decision reads ``torch.is_grad_enabled()``, which is what
        separates a graph-carrying arm from a no-grad one when several arms share
        a single pass over the blocks.
        """
        if torch.is_grad_enabled() and self.gradient_checkpointing and self._is_checkpointed(block_index):
            return self._checkpointed_block(
                block,
                block_index,
                state.hidden_states,
                state.timestep_embedding,
                state.adaln_indices,
                state.rotary_emb,
                state.attention_mask,
                state.attention_mask_is_padding,
                state.varlen_metadata,
                state.reference_sparse_layout,
                quartet_token,
            )
        block.attn.reference_sparse_layout = state.reference_sparse_layout
        with self._quartet2_block_scope(quartet_token):
            return block(
                state.hidden_states,
                state.timestep_embedding,
                state.adaln_indices,
                state.rotary_emb,
                state.attention_mask,
                state.attention_mask_is_padding,
                state.varlen_metadata,
            )

    def _finalize(self, state: MiniMaxH3PackedState) -> MiniMaxH3TransformerOutput:
        hidden_states = state.hidden_states
        if self.activation_cpu_offloading:
            hidden_states = hidden_states.to(self.final_layer.norm.weight.device)
        with h3_profile_scope("h3.final"):
            return self.final_layer(
                hidden_states,
                state.timestep_embedding,
                state.timestep_indices,
                state.video_indices,
                state.audio_indices,
            )

    def _begin_backward_arms(self) -> Callable[[int], None] | None:
        """Open this traversal's announcement group, and return the announcer.

        Every graph-carrying pass over the blocks opens a group, fused or not: a
        step may traverse the blocks several times before its single backward,
        autograd unwinds those traversals newest-first, and a pass that announced
        nothing would otherwise have its hook firings consume an older pass's
        announcements and be suppressed -- ring scheduling and all.
        """
        if not self.blocks_to_swap:
            return None
        if getattr(self.offloader, "recompute_requires_wait", False):
            # With no resident prefix, a new forward at rank zero can look
            # exactly like the next replay of a truncated dense backward.
            self.offloader.finish_truncated_backward(self.blocks)
        begin = getattr(self.offloader, "begin_backward_arms", None)
        if begin is not None:
            begin()
        return getattr(self.offloader, "note_backward_arm", None)

    def forward_fused(
        self,
        arms: Sequence[tuple[dict[str, Any], Callable[[], AbstractContextManager] | None]],
        *,
        pack_tokens: int | None = None,
    ) -> list[MiniMaxH3TransformerOutput]:
        """Run several packed sequences through ONE pass over the blocks.

        Each arm is ``(forward kwargs, context factory)``: the kwargs are exactly
        what :meth:`forward` accepts, and the context -- re-entered around the
        arm's embedding stage, around every one of its block calls, and around its
        final layer -- is where a caller expresses what makes that arm different
        from the others. A frozen teacher arm passes ``torch.no_grad()`` with its
        adapter disabled; the trainable arm passes nothing.

        The arms do not share a tensor, only the weights: two packed sequences of
        different lengths -- which is what a privileged teacher presentation
        always is -- cannot be stacked on the batch axis, and concatenating them
        into one sequence would need a pairwise mask that costs quadratically and
        forecloses the flash and INT8 kernels. Interleaving instead keeps every
        arm's attention exactly the attention it would have had on its own, and
        isolation between arms is structural: an arm's rows never enter another
        arm's tensor at all.

        What it buys is the streaming: under ``--blocks_to_swap`` each swapped
        block is waited for once and released once per fused call, so N arms cost
        one block-ring traversal instead of N.
        """
        if not arms:
            raise ValueError("MiniMax H3 fused forward needs at least one arm")
        if pack_tokens is not None:
            if any(context is not None for _, context in arms):
                raise ValueError("Clip packing requires ordinary training arms without custom contexts")
        contexts = [context if context is not None else nullcontext for _, context in arms]
        states = []
        for (kwargs, _), context in zip(arms, contexts):
            with context():
                states.append(self._prepare(**kwargs))
        if pack_tokens is not None:
            clips = states
            states = [_pack_clip_states(clips, pack_tokens, fp8_packed=self.attention_kernel != "default")]
        if self.reusable_activation_offloader is not None and torch.is_grad_enabled():
            self.reusable_activation_offloader.begin_forward()
        # An offloader that retires a swapped block from a backward hook counts
        # one firing per block per pass, because that is what a non-fused forward
        # produces. Here each block is invoked once per arm, so every arm that
        # builds a graph adds a firing, and the block must not be retired until
        # the last of them has run -- under gradient checkpointing the others have
        # not even re-run its forward yet. Announced per invocation rather than
        # from an arm count, so an arm whose output carries no graph (a frozen
        # teacher, or a pass with nothing trainable upstream) is not counted:
        # such an arm registers no backward node and fires no hook.
        note_backward_arm = self._begin_backward_arms()
        self._begin_checkpoint_pass()
        quartet_call = self._quartet2_engine.next_invocation() if self._quartet2_engine is not None and self.training else None
        for block_index, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(block_index)
            for arm_index, (state, context) in enumerate(zip(states, contexts)):
                with context():
                    token = None if quartet_call is None else (quartet_call, block_index, arm_index)
                    hidden_states = self._run_block(block, block_index, state, token)
                    if note_backward_arm is not None and hidden_states.requires_grad:
                        note_backward_arm(block_index)
                    state.hidden_states = hidden_states
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(self.blocks, block_index)
        self._verify_checkpoint_pass()
        if self.linear_cache_offloader is not None and torch.is_grad_enabled():
            self.linear_cache_offloader.prefetch_last_block()
        if pack_tokens is not None:
            packed = states[0].hidden_states
            start = 0
            for clip in clips:
                end = start + clip.hidden_states.size(1)
                clip.hidden_states = packed[:, start:end]
                start = end
            states = clips
        outputs = []
        for state, context in zip(states, contexts):
            with context():
                outputs.append(self._finalize(state))
        return outputs

    def forward(
        self,
        video_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_tags_have_padding: bool | None = None,
        reference_sparse_layout: H3ReferenceSparseLayout | None = None,
    ) -> MiniMaxH3TransformerOutput:
        state = self._prepare(
            video_hidden_states=video_hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            attention_mask=attention_mask,
            token_tags_have_padding=token_tags_have_padding,
            reference_sparse_layout=reference_sparse_layout,
        )
        if self.reusable_activation_offloader is not None and torch.is_grad_enabled():
            self.reusable_activation_offloader.begin_forward()
        note_backward_arm = self._begin_backward_arms()
        self._begin_checkpoint_pass()
        quartet_call = self._quartet2_engine.next_invocation() if self._quartet2_engine is not None and self.training else None
        for block_index, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(block_index)
            token = None if quartet_call is None else (quartet_call, block_index, 0)
            state.hidden_states = self._run_block(block, block_index, state, token)
            if note_backward_arm is not None and state.hidden_states.requires_grad:
                note_backward_arm(block_index)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(self.blocks, block_index)
        self._verify_checkpoint_pass()
        if self.linear_cache_offloader is not None and torch.is_grad_enabled():
            self.linear_cache_offloader.prefetch_last_block()
        return self._finalize(state)

    def _prepare(
        self,
        video_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_tags_have_padding: bool | None = None,
        reference_sparse_layout: H3ReferenceSparseLayout | None = None,
    ) -> MiniMaxH3PackedState:
        """Embed one packed sequence into the state the block loop advances."""
        with h3_profile_scope("h3.pack"):
            return self._prepare_packed(
                video_hidden_states,
                audio_hidden_states,
                encoder_hidden_states,
                timestep,
                timestep_indices,
                token_tags,
                position_ids,
                video_indices,
                audio_indices,
                text_indices,
                attention_mask,
                token_tags_have_padding,
                reference_sparse_layout,
            )

    def clear_refiner_cache(self) -> None:
        self._refiner_cache = None

    def _refiner_cache_key(self, text: torch.Tensor) -> tuple | None:
        if text.requires_grad or text.is_inference():
            return None
        modes = []
        versions = []
        for root in (self.condition_proj, self.token_refiner):
            for module in root.modules():
                # LoRA replaces forward with an external module's bound method.
                # Neither its weights nor mutable multipliers belong to this tree.
                if "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks:
                    return None
                modes.append((id(module), module.training))
            for tensor in (*root.parameters(), *root.buffers()):
                if tensor.requires_grad or tensor.is_inference():
                    return None
                versions.append((id(tensor), tensor._version, tensor.device, tensor.dtype))
        device = text.device.type
        return (
            text._version,
            torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None,
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
            self.training,
            bool(getattr(self.token_refiner, "bf16_residual", False)),
            tuple(modes),
            tuple(versions),
        )

    def _refined_text(
        self,
        encoder_hidden_states: torch.Tensor,
        text_is_padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reuse only graph-free results of an unchanged frozen refiner."""
        if text_is_padding is not None:
            self.clear_refiner_cache()
            # Padded rows (tag == -1) must never attend to or dilute live text
            # tokens inside the token refiner. Zeroing inputs and outputs around
            # a [B, 1, N] key-validity mask keeps forward values and parameter
            # gradients identical to an unpadded forward with zero host syncs.
            pad_2d = (
                text_is_padding[None, :].expand(encoder_hidden_states.shape[0], -1)
                if text_is_padding.ndim == 1
                else text_is_padding
            )
            clean_input = encoder_hidden_states.masked_fill(pad_2d.unsqueeze(-1), 0)
            text = self.condition_proj(clean_input.to(self.condition_proj.weight.dtype))
            refiner_mask = ~pad_2d[:, None, :]
            with h3_profile_scope("h3.refiner"):
                text = self.token_refiner(
                    text,
                    self.gradient_checkpointing,
                    attention_mask=refiner_mask,
                )
            return text.masked_fill(pad_2d.unsqueeze(-1), 0)
        key = self._refiner_cache_key(encoder_hidden_states)
        cached = self._refiner_cache
        if key is not None and cached is not None and cached[0] is encoder_hidden_states and cached[1] == key:
            if not cached[2].requires_grad:
                return cached[2]
        self.clear_refiner_cache()
        text = self.condition_proj(encoder_hidden_states.to(self.condition_proj.weight.dtype))
        with h3_profile_scope("h3.refiner"):
            text = self.token_refiner(text, self.gradient_checkpointing)
        if key is not None and not text.requires_grad:
            self._refiner_cache = (encoder_hidden_states, key, text)
        return text

    def _prepare_packed(
        self,
        video_hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_tags_have_padding: bool | None = None,
        reference_sparse_layout: H3ReferenceSparseLayout | None = None,
    ) -> MiniMaxH3PackedState:
        sequence_length = position_ids.shape[0]
        if position_ids.shape != (sequence_length, 3):
            raise ValueError(f"position_ids must have shape (sequence_length, 3), got {tuple(position_ids.shape)}")
        if timestep_indices.shape != (sequence_length,) and timestep_indices.shape != (
            video_hidden_states.shape[0],
            sequence_length,
        ):
            raise ValueError("H3 timestep_indices must match the packed sequence and optional batch axis")
        if token_tags.ndim not in (1, 2) or token_tags.shape[-1] != sequence_length:
            raise ValueError(f"H3 token_tags must have shape (sequence,) or (batch, sequence), got {tuple(token_tags.shape)}")
        if reference_sparse_layout is not None:
            if self.reference_sparse_config is None:
                raise ValueError("H3 received a sparse reference layout without sparse attention being enabled")
            if attention_mask is not None or token_tags.ndim != 1 or (token_tags_have_padding is True):
                raise ValueError("H3 reference-sparse attention requires one unpadded, unmasked sequence")
            reference_sparse_layout.validate(sequence_length)

        if token_tags_have_padding is None:
            # No host-side knowledge of the tags: read the predicate from the
            # device (one round-trip per forward). The in-repo packer passes
            # the flag computed from its CPU-side tensor, so training skips this.
            has_padding = bool((token_tags < 0).any())
        else:
            has_padding = token_tags_have_padding

        # A pairwise attention mask or padding mask forces blocks off the
        # block-sparse path, so skip its host syncs (nonzero/unique) in that case.
        if attention_mask is None and not has_padding:
            self._refresh_block_sparse_plan(position_ids, token_tags)
        rotary_emb = self.rope(position_ids)
        video = self.video_patch_proj(video_hidden_states.to(self.video_patch_proj.weight.dtype))
        audio = self.audio_patch_proj(audio_hidden_states.to(self.audio_patch_proj.weight.dtype))
        text_is_padding = (token_tags[..., text_indices] < 0) if has_padding else None
        text = self._refined_text(encoder_hidden_states, text_is_padding=text_is_padding)

        hidden_states = text.new_zeros((text.shape[0], sequence_length, text.shape[-1]))
        hidden_states.index_copy_(1, text_indices, text)
        hidden_states.index_copy_(1, video_indices, video.to(text.dtype))
        hidden_states.index_copy_(1, audio_indices, audio.to(text.dtype))
        self._last_video_indices = video_indices
        self._last_text_indices = text_indices
        self._last_text_is_padding = text_is_padding
        self._last_seq_len = int(sequence_length)
        # RoPE is shared by all 50 blocks. Cast it once here instead of casting
        # cos/sin independently for Q and K inside every attention call. Under
        # BF16 residual mode keep cos/sin in FP32 to preserve rotary precision.
        if not (self.bf16_residual and hidden_states.dtype == torch.bfloat16):
            rotary_emb = tuple(component.to(hidden_states.dtype) for component in rotary_emb)

        timestep_embedding = self._time_embedding(timestep)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_COUNT + token_tags.clamp(min=0)
        # A caller-supplied topology narrows attention further; the padding mask
        # is always applied on top so a custom mask cannot re-expose padding.
        # ``True`` means the pair may attend, matching SDPA's boolean contract.
        # A batched key-validity mask [batch, 1, S] is also accepted: padded rows
        # are hidden as keys, their query outputs are garbage but every consumer
        # reads only the media indices, so key-side validity is the whole
        # requirement -- and it costs O(S) memory against the pairwise form's
        # O(S^2), which on long packed sequences dominates the attention call.
        if attention_mask is not None:
            if attention_mask.dtype is not torch.bool:
                raise ValueError(f"H3 attention mask must be boolean, got {attention_mask.dtype}")
            mask_batch = token_tags.shape[0] if token_tags.ndim == 2 else 1
            allowed_shapes = (
                (
                    (sequence_length, sequence_length),
                    (mask_batch, sequence_length, sequence_length),
                    (mask_batch, 1, sequence_length),
                )
                if mask_batch > 1
                else ((sequence_length, sequence_length),)
            )
            if attention_mask.shape not in allowed_shapes:
                raise ValueError(f"H3 attention mask must be one of {allowed_shapes}, got {tuple(attention_mask.shape)}")
            attention_mask = attention_mask.to(device=hidden_states.device)
        attention_mask_is_padding = has_padding and attention_mask is None
        if has_padding:
            is_padding = token_tags < 0
            if attention_mask is None:
                # Key-side validity per item [B, 1, S]: padded rows cannot be
                # attended to; their own outputs are discarded by every decoder
                # downstream. Uniform [B, 1, S] keeps O(S) mask memory and
                # enables flash_attn_varlen_func for both B=1 and B>1.
                is_padding_2d = is_padding[None, :].expand(hidden_states.shape[0], -1) if is_padding.ndim == 1 else is_padding
                attention_mask = ~is_padding_2d[:, None, :]
            else:
                padding_mask = ~is_padding[:, None, :] if is_padding.ndim == 2 else ~is_padding[None, :]
                attention_mask = attention_mask & padding_mask

        # Only the packer's padding mask permits dropping the same rows from
        # Q, K and V. Share this compact layout across blocks and their replays.
        varlen_metadata = None
        if (
            attention_mask_is_padding
            and self.blocks
            and self.blocks[0].attn.varlen_padding
            and flash_attn_varlen_func is not None
            and (_flash_varlen_supported(hidden_states) or torch.is_autocast_enabled("cuda"))
        ):
            varlen_metadata = _varlen_metadata(attention_mask[:, 0, :], _text_padding_counts.get())

        return MiniMaxH3PackedState(
            hidden_states=hidden_states,
            timestep_embedding=timestep_embedding,
            adaln_indices=adaln_indices,
            rotary_emb=rotary_emb,
            attention_mask=attention_mask,
            attention_mask_is_padding=attention_mask_is_padding,
            varlen_metadata=varlen_metadata,
            timestep_indices=timestep_indices,
            video_indices=video_indices,
            audio_indices=audio_indices,
            reference_sparse_layout=reference_sparse_layout,
        )
