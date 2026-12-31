"""Self-contained SM120 (Blackwell GB202) FP8 E4M3 attention with FP16-accumulated MMA.

Exploits RTX 5090 (sm_120) hardware throughput:
  - FP8xFP8 -> FP16-acc tensor cores (`mma.sync.aligned.m16n8k32`): 838 TFLOPS (4x BF16 FP32-acc).
  - TMA bulk tensor loads (`tl.make_tensor_descriptor`) and hardware BF16 TMA atomic reductions
    (`dq_desc.atomic_add`, `cp.reduce.async.bulk.tensor.add.bf16`) for fused 5-GEMM backward.
  - Direct `[B, S, H, D]` layout ingestion and output (eliminates `.transpose(1, 2).contiguous()`).
  - Mathematically overflow-proof FP16-acc scaling:
      * Q/K quantized per 128-token block with `FP8_MAX=16.0` (128 * 16 * 16 = 32768 < 65504),
        with per-head K-mean smoothing (`K - mean(K)`).
      * V quantized per head with `FP8_MAX=16.0` (keeps `vs_head` outside inner loops).
      * Forward `P_SCALE=24.0` (`128 * 24 * 16 = 49152 < 65504`).
      * Backward `P_SCALE=120.0`, `dO_MAX=8.0` (`64 * 120 * 8 = 61440 < 65504`) and dynamic
        per-tile `dS` scaling (`FP8_MAX=16.0`).
  - Optional fused orthogonal Walsh-Hadamard `H_128` rotation (`H @ H^T = I`) in quantization
    and output epilogues for channel-outlier immunity.
  - Full `torch.compile` compatibility via `@torch.library.custom_op` (integer views for saved
    auxiliary buffers so AOTAutograd differentiates only `output`), plus native `AttentionCache`
    integration reusing bit-identical 128-block Q/K/V quantization across forward and backward.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - runtime dependent
    triton = None
    tl = None
    HAS_TRITON = False

VALID_ATTENTION_KERNELS = ("default", "sm120_fp8", "sm120_fp8_hadamard")

_HEAD_DIM = 128
_FWD_P_SCALE = 24.0
_BWD_P_SCALE = 120.0  # Safe against FP16-acc overflow (64 * 120 * 8 = 61440 < 65504) and E4M3 underflow up to S <= ~60k
_BWD_DO_MAX = 8.0
_QK_FP8_MAX = 16.0
_V_FP8_MAX = 16.0
_DS_FP8_MAX = 16.0

_HADAMARD_CACHE: dict[tuple[int, torch.dtype], Tensor] = {}


def _triton_cuda_allocator(size: int, alignment: int, stream: int | None) -> Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_triton_allocator() -> None:
    if not HAS_TRITON or triton is None:
        return
    # Triton stores its TMA runtime allocator in a ContextVar, so autograd
    # worker threads start with _NULL_ALLOCATOR even if the main thread set one.
    alloc_mod = getattr(getattr(triton, "runtime", None), "_allocation", None)
    if alloc_mod is not None:
        alloc_var = getattr(alloc_mod, "_allocator", None)
        null_alloc = getattr(alloc_mod, "_NULL_ALLOCATOR", None)
        if alloc_var is not None and null_alloc is not None and alloc_var.get() is not null_alloc:
            return
    set_alloc = getattr(triton, "set_allocator", None)
    if callable(set_alloc):
        set_alloc(_triton_cuda_allocator)


def _has_tma_descriptor_api() -> bool:
    if not HAS_TRITON or tl is None:
        return False
    return callable(getattr(tl, "make_tensor_descriptor", None))


def sm120_fp8_attention_available(device: torch.device | str | None = None) -> tuple[bool, str]:
    """Return ``(available, reason)`` for the SM120 FP8 attention kernel."""
    if not HAS_TRITON:
        return False, "Triton is not installed"
    if not _has_tma_descriptor_api():
        return False, "Triton version lacks tl.make_tensor_descriptor (TMA)"
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    target = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if target.type != "cuda":
        return False, f"expected CUDA device, got {target.type}"
    major, minor = torch.cuda.get_device_capability(target)
    if major < 12:
        return False, f"requires SM120+ (Blackwell), got sm_{major}{minor}"
    return True, "ok"


def _get_hadamard_matrix(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    key = (device.index if device.index is not None else torch.cuda.current_device(), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None and cached.device == device:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < _HEAD_DIM:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(_HEAD_DIM)).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _validate_inputs(query: Tensor, key: Tensor, value: Tensor) -> None:
    if not HAS_TRITON:
        raise RuntimeError("H3 SM120 FP8 attention requires Triton")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "H3 SM120 FP8 attention expects 4D [B, S, H, D] tensors; "
            f"got Q={tuple(query.shape)}, K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError(
            f"H3 SM120 FP8 attention requires matching Q/K/V shapes; got Q={tuple(query.shape)}, K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if query.shape[-1] != _HEAD_DIM:
        raise ValueError(f"H3 SM120 FP8 attention requires head_dim={_HEAD_DIM}, got {query.shape[-1]}")
    if query.device.type != "cuda" or key.device != query.device or value.device != query.device:
        raise ValueError("H3 SM120 FP8 attention requires Q, K, and V on the same CUDA device")
    if query.dtype not in (torch.bfloat16, torch.float16) or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            f"H3 SM120 FP8 attention requires matching BF16 or FP16 Q/K/V, got {query.dtype}/{key.dtype}/{value.dtype}"
        )
    ok, reason = sm120_fp8_attention_available(query.device)
    if not ok:
        raise RuntimeError(f"H3 SM120 FP8 attention unavailable: {reason}")


def _ensure_last_dim_contiguous(tensor: Tensor) -> Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


if HAS_TRITON:

    @triton.jit
    def _k_mean_bshd_stage1_kernel(
        k_ptr,
        part_ptr,
        seq_len,
        num_heads,
        stride_b,
        stride_s,
        stride_h,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < seq_len
        base = b * stride_b + h * stride_h
        k = tl.load(
            k_ptr + base + offs_m[:, None] * stride_s + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tl.store(part_ptr + (pid_bh * tl.num_programs(0) + pid_m) * D + offs_d, tl.sum(k, axis=0))

    @triton.jit
    def _k_mean_stage2_kernel(
        part_ptr,
        mean_ptr,
        seq_len,
        n_parts,
        D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_p = tl.arange(0, BLOCK_P)
        offs_d = tl.arange(0, D)
        mask_p = offs_p < n_parts
        part = tl.load(
            part_ptr + (pid_bh * n_parts + offs_p[:, None]) * D + offs_d[None, :],
            mask=mask_p[:, None],
            other=0.0,
        )
        tl.store(mean_ptr + pid_bh * D + offs_d, tl.sum(part, axis=0) / seq_len)

    @triton.jit
    def _quant_bshd_to_fp8_pad_kernel(
        x_ptr,
        q_ptr,
        qt_ptr,
        s_ptr,
        h_ptr,
        seq_len,
        m_pad,
        num_heads,
        stride_b,
        stride_s,
        stride_h,
        stride_bh_out,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SMOOTH_MEAN: tl.constexpr,
        mean_ptr,
        USE_HADAMARD: tl.constexpr,
        WRITE_NORMAL: tl.constexpr,
        WRITE_TRANS: tl.constexpr,
        amax_ptr,
        SAVE_AMAX: tl.constexpr,
        PRECOMPUTED_AMAX: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < seq_len
        base_in = b * stride_b + h * stride_h
        x = tl.load(
            x_ptr + base_in + offs_m[:, None] * stride_s + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        if SMOOTH_MEAN:
            mu = tl.load(mean_ptr + pid_bh * D + offs_d)
            x = tl.where(mask_m[:, None], x - mu[None, :], 0.0)
        if USE_HADAMARD:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            x = tl.dot(x.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        tile_idx = pid_bh * tl.num_programs(0) + pid_m
        if PRECOMPUTED_AMAX:
            amax = tl.load(amax_ptr + tile_idx)
        else:
            amax = tl.maximum(tl.max(tl.abs(x)), 1e-8)
            if SAVE_AMAX:
                tl.store(amax_ptr + tile_idx, amax)
        scale = amax / FP8_MAX
        # Exact FP32 multiplier FP8_MAX / amax (NOT 1.0 / scale) for bitwise parity with forward.
        q = (x * (FP8_MAX / amax)).to(tl.float8e4nv)
        if WRITE_NORMAL:
            tl.store(q_ptr + pid_bh * stride_bh_out + offs_m[:, None] * D + offs_d[None, :], q)
        if WRITE_TRANS:
            tl.store(qt_ptr + pid_bh * stride_bh_out + offs_d[:, None] * m_pad + offs_m[None, :], tl.trans(q))
        if not PRECOMPUTED_AMAX:
            tl.store(s_ptr + tile_idx, scale)

    @triton.jit
    def _head_amax_bshd_stage1_kernel(
        x_ptr,
        part_ptr,
        h_ptr,
        seq_len,
        num_heads,
        stride_b,
        stride_s,
        stride_h,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_HADAMARD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < seq_len
        base = b * stride_b + h * stride_h
        x = tl.load(
            x_ptr + base + offs_m[:, None] * stride_s + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if USE_HADAMARD:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            xf = tl.dot(x.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        else:
            xf = x.to(tl.float32)
        tl.store(part_ptr + pid_bh * tl.num_programs(0) + pid_m, tl.max(tl.abs(xf)))

    @triton.jit
    def _head_amax_stage2_kernel(
        part_ptr,
        scale_ptr,
        n_parts,
        FP8_MAX: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_p = tl.arange(0, BLOCK_P)
        part = tl.load(part_ptr + pid_bh * n_parts + offs_p, mask=offs_p < n_parts, other=0.0)
        amax = tl.maximum(tl.max(part, axis=0), 1e-8)
        tl.store(scale_ptr + pid_bh, amax / FP8_MAX)

    @triton.jit
    def _quant_bshd_head_pad_kernel(
        x_ptr,
        q_ptr,
        qt_ptr,
        scale_ptr,
        h_ptr,
        seq_len,
        m_pad,
        num_heads,
        stride_b,
        stride_s,
        stride_h,
        stride_bh_out,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_HADAMARD: tl.constexpr,
        WRITE_NORMAL: tl.constexpr,
        WRITE_TRANS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < seq_len
        base = b * stride_b + h * stride_h
        x = tl.load(
            x_ptr + base + offs_m[:, None] * stride_s + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if USE_HADAMARD:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            xf = tl.dot(x.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        else:
            xf = x.to(tl.float32)
        inv_scale = 1.0 / tl.load(scale_ptr + pid_bh)
        q = (xf * inv_scale).to(tl.float8e4nv)
        if WRITE_NORMAL:
            tl.store(q_ptr + pid_bh * stride_bh_out + offs_m[:, None] * D + offs_d[None, :], q)
        if WRITE_TRANS:
            tl.store(qt_ptr + pid_bh * stride_bh_out + offs_d[:, None] * m_pad + offs_m[None, :], tl.trans(q))

    @triton.jit
    def _fwd_fp8_bshd_kernel(
        q_ptr,
        k_ptr,
        vt_ptr,
        qs_ptr,
        ks_ptr,
        vs_head_ptr,
        h_ptr,
        out_bshd_ptr,
        lse_ptr,
        seq_len,
        m_pad,
        num_heads,
        stride_bh_pad,
        out_sb,
        out_ss,
        out_sh,
        n_blocks_m,
        n_blocks_n,
        sm_scale_log2: tl.constexpr,
        P_SCALE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        UNROT_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        base_pad = pid_bh * stride_bh_pad
        start_m = pid_m * BLOCK_M

        q_desc = tl.make_tensor_descriptor(q_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_M, D])
        k_desc = tl.make_tensor_descriptor(k_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_N, D])
        v_desc = tl.make_tensor_descriptor(vt_ptr + base_pad, shape=[D, m_pad], strides=[m_pad, 1], block_shape=[D, BLOCK_N])

        q = q_desc.load([start_m, 0])
        qs_sm = tl.load(qs_ptr + pid_bh * n_blocks_m + pid_m) * sm_scale_log2
        vs_head = tl.load(vs_head_ptr + pid_bh)
        m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, D), tl.float32)

        for blk_n in tl.range(0, n_blocks_n - 1):
            start_n = blk_n * BLOCK_N
            k = k_desc.load([start_n, 0])
            ks = tl.load(ks_ptr + pid_bh * n_blocks_n + blk_n)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32) * (qs_sm * ks)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp2(qk - m_ij[:, None])
            alpha = tl.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_fp8 = (p * P_SCALE).to(tl.float8e4nv)
            vt = v_desc.load([0, start_n])
            acc = acc * alpha[:, None] + tl.dot(p_fp8, tl.trans(vt), out_dtype=tl.float16).to(tl.float32)
            m_i = m_ij

        last_n = n_blocks_n - 1
        start_n = last_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = k_desc.load([start_n, 0])
        ks = tl.load(ks_ptr + pid_bh * n_blocks_n + last_n)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32) * (qs_sm * ks)
        qk = tl.where(offs_n[None, :] < seq_len, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_fp8 = (p * P_SCALE).to(tl.float8e4nv)
        vt = v_desc.load([0, start_n])
        acc = acc * alpha[:, None] + tl.dot(p_fp8, tl.trans(vt), out_dtype=tl.float16).to(tl.float32)
        m_i = m_ij

        out_f = acc * (vs_head * (1.0 / P_SCALE)) / l_i[:, None]
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        if UNROT_H:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            out_f = tl.dot(out_f.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        mask_m = offs_m < seq_len
        tl.store(
            out_bshd_ptr + b * out_sb + h * out_sh + offs_m[:, None] * out_ss + offs_d[None, :],
            out_f.to(out_bshd_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        if SAVE_LSE:
            lse = (m_i + tl.log2(l_i)) * 0.6931471805599453
            tl.store(lse_ptr + pid_bh * m_pad + offs_m, tl.where(mask_m, lse, 1.0e10))

    @triton.jit
    def _bwd_delta_bshd_kernel(
        o_bshd_ptr,
        do_bshd_ptr,
        delta_ptr,
        seq_len,
        m_pad,
        num_heads,
        o_sb,
        o_ss,
        o_sh,
        do_sb,
        do_ss,
        do_sh,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < seq_len
        o = tl.load(
            o_bshd_ptr + b * o_sb + h * o_sh + offs_m[:, None] * o_ss + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_bshd_ptr + b * do_sb + h * do_sh + offs_m[:, None] * do_ss + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tl.store(delta_ptr + pid_bh * m_pad + offs_m, tl.where(mask_m, tl.sum(o * do, axis=1), 0.0))

    @triton.jit
    def _bwd_dkdv_tma_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        qt_ptr,
        dot_ptr,
        qs_ptr,
        ks_ptr,
        vs_head_ptr,
        dos_ptr,
        lse_ptr,
        delta_ptr,
        h_ptr,
        dk_bshd_ptr,
        dv_bshd_ptr,
        seq_len,
        m_pad,
        num_heads,
        stride_bh_pad,
        out_sb,
        out_ss,
        out_sh,
        n_blocks_m,
        n_blocks_n,
        sm_scale: tl.constexpr,
        sm_scale_log2: tl.constexpr,
        P_SCALE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SCALE_DIV_M: tl.constexpr,
        SCALE_DIV_N: tl.constexpr,
        UNROT_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        start_n = pid_n * BLOCK_N
        if start_n >= seq_len:
            return
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        base_pad = pid_bh * stride_bh_pad
        offs_d = tl.arange(0, D)

        q_desc = tl.make_tensor_descriptor(q_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_M, D])
        do_desc = tl.make_tensor_descriptor(do_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_M, D])
        k_desc = tl.make_tensor_descriptor(k_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_N, D])
        v_desc = tl.make_tensor_descriptor(v_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_N, D])
        qt_desc = tl.make_tensor_descriptor(qt_ptr + base_pad, shape=[D, m_pad], strides=[m_pad, 1], block_shape=[D, BLOCK_M])
        dot_desc = tl.make_tensor_descriptor(dot_ptr + base_pad, shape=[D, m_pad], strides=[m_pad, 1], block_shape=[D, BLOCK_M])

        k = k_desc.load([start_n, 0])
        v = v_desc.load([start_n, 0])
        n_ks = n_blocks_n // SCALE_DIV_N
        n_qs = n_blocks_m // SCALE_DIV_M
        ks = tl.load(ks_ptr + pid_bh * n_ks + (pid_n // SCALE_DIV_N))
        vs = tl.load(vs_head_ptr + pid_bh)
        ks_sm = ks * sm_scale_log2
        inv_p_scale = 1.0 / P_SCALE

        dk = tl.zeros((BLOCK_N, D), tl.float32)
        dv = tl.zeros((BLOCK_N, D), tl.float32)
        offs_m0 = tl.arange(0, BLOCK_M)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        is_tail_n = (start_n + BLOCK_N) > seq_len
        mask_n = offs_n < seq_len

        # Single loop preserves Triton TMA num_stages=3 pipelining without register spills.
        # Padding positions (qm >= seq_len) carry lse=1e10 and delta=0 from fwd/delta kernels,
        # so exp2(qk_t - lse) == 0.0 and padding contributes exact zeros to dk/dv.
        for blk_m in tl.range(0, n_blocks_m):
            start_m = blk_m * BLOCK_M
            qm = start_m + offs_m0
            q = q_desc.load([start_m, 0])
            do = do_desc.load([start_m, 0])
            qs = tl.load(qs_ptr + pid_bh * n_qs + (blk_m // SCALE_DIV_M))
            dos = tl.load(dos_ptr + pid_bh * n_qs + (blk_m // SCALE_DIV_M))
            lse = tl.load(lse_ptr + pid_bh * m_pad + qm) * 1.4426950408889634
            delta = tl.load(delta_ptr + pid_bh * m_pad + qm)

            qk_t = tl.dot(k, tl.trans(q), out_dtype=tl.float16).to(tl.float32) * (qs * ks_sm)
            dp_t = tl.dot(v, tl.trans(do), out_dtype=tl.float16).to(tl.float32) * (dos * vs)
            p_t = tl.exp2(qk_t - lse[None, :])
            if is_tail_n:
                p_t = tl.where(mask_n[:, None], p_t, 0.0)

            p_t_fp8 = (p_t * P_SCALE).to(tl.float8e4nv)
            ds_t = p_t * (dp_t - delta[None, :]) * sm_scale
            ds_max = tl.maximum(tl.max(tl.abs(ds_t)), 1e-12)
            ds_t_fp8 = (ds_t * (16.0 / ds_max)).to(tl.float8e4nv)

            dot = dot_desc.load([0, start_m])
            qt = qt_desc.load([0, start_m])
            dv += tl.dot(p_t_fp8, tl.trans(dot), out_dtype=tl.float16).to(tl.float32) * (dos * inv_p_scale)
            dk += tl.dot(ds_t_fp8, tl.trans(qt), out_dtype=tl.float16).to(tl.float32) * (qs * (ds_max * (1.0 / 16.0)))

        if UNROT_H:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            dk = tl.dot(dk.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
            dv = tl.dot(dv.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        base_out = b * out_sb + h * out_sh
        tl.store(
            dk_bshd_ptr + base_out + offs_n[:, None] * out_ss + offs_d[None, :],
            dk.to(dk_bshd_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_bshd_ptr + base_out + offs_n[:, None] * out_ss + offs_d[None, :],
            dv.to(dv_bshd_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )

    @triton.jit
    def _bwd_dq_tma_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        kt_ptr,
        qs_ptr,
        ks_ptr,
        vs_head_ptr,
        dos_ptr,
        lse_ptr,
        delta_ptr,
        h_ptr,
        dq_bshd_ptr,
        seq_len,
        m_pad,
        num_heads,
        stride_bh_pad,
        out_sb,
        out_ss,
        out_sh,
        n_blocks_m,
        n_blocks_n,
        sm_scale: tl.constexpr,
        sm_scale_log2: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SCALE_DIV_M: tl.constexpr,
        SCALE_DIV_N: tl.constexpr,
        UNROT_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        start_m = pid_m * BLOCK_M
        if start_m >= seq_len:
            return
        b = pid_bh // num_heads
        h = pid_bh % num_heads
        base_pad = pid_bh * stride_bh_pad
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)

        q_desc = tl.make_tensor_descriptor(q_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_M, D])
        do_desc = tl.make_tensor_descriptor(do_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_M, D])
        k_desc = tl.make_tensor_descriptor(k_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_N, D])
        v_desc = tl.make_tensor_descriptor(v_ptr + base_pad, shape=[m_pad, D], strides=[D, 1], block_shape=[BLOCK_N, D])
        kt_desc = tl.make_tensor_descriptor(kt_ptr + base_pad, shape=[D, m_pad], strides=[m_pad, 1], block_shape=[D, BLOCK_N])

        q = q_desc.load([start_m, 0])
        do = do_desc.load([start_m, 0])
        n_qs = n_blocks_m // SCALE_DIV_M
        n_ks = n_blocks_n // SCALE_DIV_N
        qs = tl.load(qs_ptr + pid_bh * n_qs + (pid_m // SCALE_DIV_M))
        dos = tl.load(dos_ptr + pid_bh * n_qs + (pid_m // SCALE_DIV_M))
        vs = tl.load(vs_head_ptr + pid_bh)
        lse = tl.load(lse_ptr + pid_bh * m_pad + offs_m) * 1.4426950408889634
        delta = tl.load(delta_ptr + pid_bh * m_pad + offs_m)
        qs_sm = qs * sm_scale_log2
        dos_vs = dos * vs

        dq = tl.zeros((BLOCK_M, D), tl.float32)
        last_n = n_blocks_n - 1
        for blk_n in tl.range(0, last_n):
            start_n = blk_n * BLOCK_N
            k = k_desc.load([start_n, 0])
            v = v_desc.load([start_n, 0])
            ks = tl.load(ks_ptr + pid_bh * n_ks + (blk_n // SCALE_DIV_N))
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32) * (qs_sm * ks)
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float16).to(tl.float32) * dos_vs
            p = tl.exp2(qk - lse[:, None])
            ds = p * (dp - delta[:, None]) * sm_scale
            ds_max = tl.maximum(tl.max(tl.abs(ds)), 1e-12)
            ds_fp8 = (ds * (16.0 / ds_max)).to(tl.float8e4nv)
            kt = kt_desc.load([0, start_n])
            dq += tl.dot(ds_fp8, tl.trans(kt), out_dtype=tl.float16).to(tl.float32) * (ks * (ds_max * (1.0 / 16.0)))

        start_n = last_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = k_desc.load([start_n, 0])
        v = v_desc.load([start_n, 0])
        ks = tl.load(ks_ptr + pid_bh * n_ks + (last_n // SCALE_DIV_N))
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32) * (qs_sm * ks)
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float16).to(tl.float32) * dos_vs
        p = tl.where((offs_n < seq_len)[None, :], tl.exp2(qk - lse[:, None]), 0.0)
        ds = p * (dp - delta[:, None]) * sm_scale
        ds_max = tl.maximum(tl.max(tl.abs(ds)), 1e-12)
        ds_fp8 = (ds * (16.0 / ds_max)).to(tl.float8e4nv)
        kt = kt_desc.load([0, start_n])
        dq += tl.dot(ds_fp8, tl.trans(kt), out_dtype=tl.float16).to(tl.float32) * (ks * (ds_max * (1.0 / 16.0)))

        if UNROT_H:
            h_mat = tl.load(h_ptr + offs_d[:, None] * D + offs_d[None, :])
            dq = tl.dot(dq.to(tl.bfloat16), h_mat, out_dtype=tl.float32)
        mask_m = offs_m < seq_len
        base_out = b * out_sb + h * out_sh
        tl.store(
            dq_bshd_ptr + base_out + offs_m[:, None] * out_ss + offs_d[None, :],
            dq.to(dq_bshd_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )


def _fast_k_mean_bshd(k_bshd: Tensor) -> Tensor:
    batch, seq_len, num_heads, head_dim = k_bshd.shape
    bh = batch * num_heads
    block_m = 256
    n_parts = (seq_len + block_m - 1) // block_m
    part = torch.empty((bh, n_parts, head_dim), device=k_bshd.device, dtype=torch.float32)
    mean = torch.empty((bh, head_dim), device=k_bshd.device, dtype=torch.float32)
    _k_mean_bshd_stage1_kernel[(n_parts, bh)](
        k_bshd,
        part,
        seq_len,
        num_heads,
        k_bshd.stride(0),
        k_bshd.stride(1),
        k_bshd.stride(2),
        D=head_dim,
        BLOCK_M=block_m,
        num_warps=4,
    )
    _k_mean_stage2_kernel[(bh,)](
        part,
        mean,
        seq_len,
        n_parts,
        D=head_dim,
        BLOCK_P=triton.next_power_of_2(n_parts),
        num_warps=4,
    )
    return mean


def _quant_bshd_fp8_pad_ex(
    x_bshd: Tensor,
    block_m: int,
    fp8_max: float,
    *,
    smooth_mean: Tensor | None = None,
    hadamard: Tensor | None = None,
    write_normal: bool = True,
    write_trans: bool = False,
    precomputed_amax: Tensor | None = None,
    precomputed_scales: Tensor | None = None,
    save_amax: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor, int, Tensor | None]:
    batch, seq_len, num_heads, head_dim = x_bshd.shape
    bh = batch * num_heads
    m_pad = ((seq_len + 127) // 128) * 128
    nb = m_pad // block_m
    dummy = torch.empty(1, device=x_bshd.device, dtype=torch.float8_e4m3fn)
    q = torch.empty((batch, num_heads, m_pad, head_dim), device=x_bshd.device, dtype=torch.float8_e4m3fn) if write_normal else dummy
    qt = torch.empty((batch, num_heads, head_dim, m_pad), device=x_bshd.device, dtype=torch.float8_e4m3fn) if write_trans else dummy
    if precomputed_amax is not None:
        assert precomputed_scales is not None
        scales = precomputed_scales
        amax_buf = precomputed_amax
    else:
        scales = torch.empty((batch, num_heads, nb), device=x_bshd.device, dtype=torch.float32)
        amax_buf = torch.empty((batch, num_heads, nb), device=x_bshd.device, dtype=torch.float32) if save_amax else scales
    _quant_bshd_to_fp8_pad_kernel[(nb, bh)](
        x_bshd,
        q,
        qt,
        scales,
        hadamard if hadamard is not None else x_bshd,
        seq_len,
        m_pad,
        num_heads,
        x_bshd.stride(0),
        x_bshd.stride(1),
        x_bshd.stride(2),
        m_pad * head_dim,
        D=head_dim,
        BLOCK_M=block_m,
        FP8_MAX=fp8_max,
        SMOOTH_MEAN=smooth_mean is not None,
        mean_ptr=smooth_mean if smooth_mean is not None else scales,
        USE_HADAMARD=hadamard is not None,
        WRITE_NORMAL=write_normal,
        WRITE_TRANS=write_trans,
        amax_ptr=amax_buf,
        SAVE_AMAX=save_amax and precomputed_amax is None,
        PRECOMPUTED_AMAX=precomputed_amax is not None,
        num_warps=4,
    )
    out_amax = amax_buf if (save_amax or precomputed_amax is not None) else None
    return (q if write_normal else None), (qt if write_trans else None), scales, m_pad, out_amax


def _quant_bshd_fp8_pad(
    x_bshd: Tensor,
    block_m: int,
    fp8_max: float,
    *,
    smooth_mean: Tensor | None = None,
    hadamard: Tensor | None = None,
    write_normal: bool = True,
    write_trans: bool = False,
    precomputed_amax: Tensor | None = None,
    precomputed_scales: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor, int]:
    q, qt, scales, m_pad, _ = _quant_bshd_fp8_pad_ex(
        x_bshd,
        block_m,
        fp8_max,
        smooth_mean=smooth_mean,
        hadamard=hadamard,
        write_normal=write_normal,
        write_trans=write_trans,
        precomputed_amax=precomputed_amax,
        precomputed_scales=precomputed_scales,
        save_amax=False,
    )
    return q, qt, scales, m_pad


def _quant_bshd_head_pad(
    x_bshd: Tensor,
    fp8_max: float,
    *,
    hadamard: Tensor | None = None,
    write_normal: bool = True,
    write_trans: bool = True,
    precomputed_scales: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor, int]:
    batch, seq_len, num_heads, head_dim = x_bshd.shape
    bh = batch * num_heads
    m_pad = ((seq_len + 127) // 128) * 128
    h_arg = hadamard if hadamard is not None else x_bshd
    if precomputed_scales is not None:
        scales = precomputed_scales
    else:
        block_red = 128 if hadamard is not None else 256
        n_parts = (seq_len + block_red - 1) // block_red
        part = torch.empty((bh, n_parts), device=x_bshd.device, dtype=torch.float32)
        scales = torch.empty((batch, num_heads), device=x_bshd.device, dtype=torch.float32)
        _head_amax_bshd_stage1_kernel[(n_parts, bh)](
            x_bshd,
            part,
            h_arg,
            seq_len,
            num_heads,
            x_bshd.stride(0),
            x_bshd.stride(1),
            x_bshd.stride(2),
            D=head_dim,
            BLOCK_M=block_red,
            USE_HADAMARD=hadamard is not None,
            num_warps=4,
        )
        _head_amax_stage2_kernel[(bh,)](
            part,
            scales,
            n_parts,
            FP8_MAX=fp8_max,
            BLOCK_P=triton.next_power_of_2(n_parts),
            num_warps=2,
        )
    dummy = torch.empty(1, device=x_bshd.device, dtype=torch.float8_e4m3fn)
    q = torch.empty((batch, num_heads, m_pad, head_dim), device=x_bshd.device, dtype=torch.float8_e4m3fn) if write_normal else dummy
    qt = torch.empty((batch, num_heads, head_dim, m_pad), device=x_bshd.device, dtype=torch.float8_e4m3fn) if write_trans else dummy
    _quant_bshd_head_pad_kernel[(m_pad // 128, bh)](
        x_bshd,
        q,
        qt,
        scales,
        h_arg,
        seq_len,
        m_pad,
        num_heads,
        x_bshd.stride(0),
        x_bshd.stride(1),
        x_bshd.stride(2),
        m_pad * head_dim,
        D=head_dim,
        BLOCK_M=128,
        USE_HADAMARD=hadamard is not None,
        WRITE_NORMAL=write_normal,
        WRITE_TRANS=write_trans,
        num_warps=4,
    )
    return (q if write_normal else None), (qt if write_trans else None), scales, m_pad


def _output_buffer(reference: Tensor, buf: Tensor | None) -> Tensor:
    if buf is None:
        return reference.new_empty(reference.shape)
    if buf.shape != reference.shape or buf.dtype != reference.dtype or buf.device != reference.device or buf.stride(-1) != 1:
        raise ValueError("Expected matching BSHD output buffer with unit last stride")
    return buf


def _launch_fwd(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    hadamard: bool,
    save_lse: bool,
    save_for_bwd: bool,
    cache_meta_out: dict[str, Tensor] | None = None,
    out_buf: Tensor | None = None,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    _validate_inputs(query, key, value)
    _ensure_triton_allocator()
    batch, seq_len, num_heads, head_dim = query.shape
    if seq_len == 0:
        empty_out = _output_buffer(query, out_buf)
        return empty_out, None, None, None, None, None, None, None, None, None

    q_in = _ensure_last_dim_contiguous(query)
    k_in = _ensure_last_dim_contiguous(key)
    v_in = _ensure_last_dim_contiguous(value)
    h_mat = _get_hadamard_matrix(q_in.device, torch.bfloat16) if hadamard else None
    h_arg = h_mat if h_mat is not None else q_in

    want_meta = cache_meta_out is not None
    k_mean = _fast_k_mean_bshd(k_in)
    q8, q8t, qs, m_pad, q_amax = _quant_bshd_fp8_pad_ex(
        q_in,
        128,
        _QK_FP8_MAX,
        hadamard=h_mat,
        write_normal=True,
        write_trans=save_for_bwd,
        save_amax=want_meta,
    )
    k8, k8t, ks, _, k_amax = _quant_bshd_fp8_pad_ex(
        k_in,
        128,
        _QK_FP8_MAX,
        smooth_mean=k_mean,
        hadamard=h_mat,
        write_normal=True,
        write_trans=save_for_bwd,
        save_amax=want_meta,
    )
    v8, v8t, vs, _ = _quant_bshd_head_pad(
        v_in,
        _V_FP8_MAX,
        hadamard=h_mat,
        write_normal=save_for_bwd,
        write_trans=True,
    )
    if want_meta:
        assert q_amax is not None and k_amax is not None
        cache_meta_out["k_mean"] = k_mean
        cache_meta_out["q_amax"] = q_amax
        cache_meta_out["k_amax"] = k_amax
        cache_meta_out["qs"] = qs
        cache_meta_out["ks"] = ks
        cache_meta_out["vs"] = vs
    assert q8 is not None and k8 is not None and v8t is not None

    out = _output_buffer(query, out_buf)
    lse = (
        torch.empty((batch, num_heads, m_pad), device=q_in.device, dtype=torch.float32)
        if (save_lse or save_for_bwd)
        else torch.empty(1, device=q_in.device, dtype=torch.float32)
    )
    nb128 = m_pad // 128
    sm_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634
    _fwd_fp8_bshd_kernel[(nb128, batch * num_heads)](
        q8,
        k8,
        v8t,
        qs,
        ks,
        vs,
        h_arg,
        out,
        lse,
        seq_len,
        m_pad,
        num_heads,
        m_pad * head_dim,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        nb128,
        nb128,
        sm_scale_log2=sm_scale_log2,
        P_SCALE=_FWD_P_SCALE,
        D=head_dim,
        BLOCK_M=128,
        BLOCK_N=128,
        SAVE_LSE=(save_lse or save_for_bwd),
        UNROT_H=hadamard,
        num_warps=8,
        num_stages=3,
    )
    return out, q8, q8t, k8, k8t, v8, qs, ks, vs, (lse if (save_lse or save_for_bwd) else None)


def _skip_native_trans_enabled() -> bool:
    return os.environ.get("H3_FP8_ATTN_SKIP_NATIVE_TRANS", "1") != "0"


def _meta_cache_enabled() -> bool:
    return os.environ.get("H3_FP8_ATTN_META_CACHE", "1") != "0"


def _launch_bwd_prequant(
    grad_output: Tensor,
    out: Tensor,
    q8: Tensor,
    q8t: Tensor | None,
    k8: Tensor,
    k8t: Tensor | None,
    v8: Tensor,
    qs: Tensor,
    ks: Tensor,
    vs: Tensor,
    lse: Tensor,
    *,
    hadamard: bool,
    dq_buf: Tensor | None = None,
    dk_buf: Tensor | None = None,
    dv_buf: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    _ensure_triton_allocator()
    batch, seq_len, num_heads, head_dim = out.shape
    dq, dk, dv = (_output_buffer(out, buf) for buf in (dq_buf, dk_buf, dv_buf))
    if dq.stride() != dk.stride() or dq.stride() != dv.stride():
        raise ValueError("Expected matching gradient strides")
    if seq_len == 0:
        return dq, dk, dv

    do_in = _ensure_last_dim_contiguous(grad_output)
    o_in = _ensure_last_dim_contiguous(out)
    m_pad = q8.shape[2]
    h_mat = _get_hadamard_matrix(do_in.device, torch.bfloat16) if hadamard else None
    h_arg = h_mat if h_mat is not None else do_in

    from .fp8_sm120_csrc import is_backward_available, try_backward

    use_native_skip = _skip_native_trans_enabled() and is_backward_available(do_in.device)
    do8, do8t, dos, _ = _quant_bshd_fp8_pad(
        do_in,
        128,
        _BWD_DO_MAX,
        hadamard=h_mat,
        write_normal=True,
        write_trans=not use_native_skip,
    )
    assert do8 is not None

    delta = torch.empty((batch, num_heads, m_pad), device=do_in.device, dtype=torch.float32)
    nb64 = m_pad // 64
    nb128 = m_pad // 128
    _bwd_delta_bshd_kernel[(nb64, batch * num_heads)](
        o_in,
        do_in,
        delta,
        seq_len,
        m_pad,
        num_heads,
        o_in.stride(0),
        o_in.stride(1),
        o_in.stride(2),
        do_in.stride(0),
        do_in.stride(1),
        do_in.stride(2),
        D=head_dim,
        BLOCK_M=64,
        num_warps=4,
    )

    if try_backward(q8, q8t, k8, k8t, v8, do8, do8t, qs, ks, vs, dos, lse, delta, dq, dk, dv, hadamard=hadamard):
        return dq, dk, dv

    # Runtime fallback to Triton: materialize any skipped transpose tensors safely.
    if q8t is None:
        q8t = q8.transpose(-1, -2).contiguous()
    if k8t is None:
        k8t = k8.transpose(-1, -2).contiguous()
    if do8t is None:
        do8t = do8.transpose(-1, -2).contiguous()

    sm_scale = 1.0 / math.sqrt(head_dim)
    sm_scale_log2 = sm_scale * 1.4426950408889634

    _bwd_dkdv_tma_kernel[(nb64, batch * num_heads)](
        q8,
        k8,
        v8,
        do8,
        q8t,
        do8t,
        qs,
        ks,
        vs,
        dos,
        lse,
        delta,
        h_arg,
        dk,
        dv,
        seq_len,
        m_pad,
        num_heads,
        m_pad * head_dim,
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        nb64,
        nb64,
        sm_scale=sm_scale,
        sm_scale_log2=sm_scale_log2,
        P_SCALE=_BWD_P_SCALE,
        D=head_dim,
        BLOCK_M=64,
        BLOCK_N=64,
        SCALE_DIV_M=2,
        SCALE_DIV_N=2,
        UNROT_H=hadamard,
        num_warps=4,
        num_stages=3,
    )

    _bwd_dq_tma_kernel[(nb128, batch * num_heads)](
        q8,
        k8,
        v8,
        do8,
        k8t,
        qs,
        ks,
        vs,
        dos,
        lse,
        delta,
        h_arg,
        dq,
        seq_len,
        m_pad,
        num_heads,
        m_pad * head_dim,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        nb128,
        nb128,
        sm_scale=sm_scale,
        sm_scale_log2=sm_scale_log2,
        D=head_dim,
        BLOCK_M=128,
        BLOCK_N=128,
        SCALE_DIV_M=1,
        SCALE_DIV_N=1,
        UNROT_H=hadamard,
        num_warps=8,
        num_stages=3,
    )
    return dq, dk, dv


# ---------------------------------------------------------------------------
# torch.library custom ops (zero graph breaks under torch.compile!)
# Auxiliary saved tensors are exposed as integer views (uint8 / int32) so
# AOTAutograd differentiates only `out` without allocating unused tangents.
# ---------------------------------------------------------------------------


@torch.library.custom_op("h3_fp8_attn::fwd_infer", mutates_args=())
def _op_fwd_infer(query: Tensor, key: Tensor, value: Tensor, hadamard: bool) -> Tensor:
    out, *_ = _launch_fwd(query, key, value, hadamard=hadamard, save_lse=False, save_for_bwd=False)
    return out


@_op_fwd_infer.register_fake
def _op_fwd_infer_fake(query: Tensor, key: Tensor, value: Tensor, hadamard: bool) -> Tensor:
    return query.new_empty(query.shape)


@torch.library.custom_op("h3_fp8_attn::fwd_train", mutates_args=())
def _op_fwd_train(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    hadamard: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    out, q8, q8t, k8, k8t, v8, qs, ks, vs, lse = _launch_fwd(query, key, value, hadamard=hadamard, save_lse=True, save_for_bwd=True)
    if query.shape[1] == 0:
        empty_u8 = torch.empty((0,), device=query.device, dtype=torch.uint8)
        empty_i32 = torch.empty((0,), device=query.device, dtype=torch.int32)
        return out, empty_u8, empty_u8, empty_u8, empty_u8, empty_u8, empty_i32, empty_i32, empty_i32, empty_i32
    assert (
        q8 is not None
        and q8t is not None
        and k8 is not None
        and k8t is not None
        and v8 is not None
        and qs is not None
        and ks is not None
        and vs is not None
        and lse is not None
    )
    return (
        out,
        q8.view(torch.uint8),
        q8t.view(torch.uint8),
        k8.view(torch.uint8),
        k8t.view(torch.uint8),
        v8.view(torch.uint8),
        qs.view(torch.int32),
        ks.view(torch.int32),
        vs.view(torch.int32),
        lse.view(torch.int32),
    )


@_op_fwd_train.register_fake
def _op_fwd_train_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    hadamard: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    batch, seq_len, num_heads, head_dim = query.shape
    out = query.new_empty(query.shape)
    if seq_len == 0:
        empty_u8 = query.new_empty((0,), dtype=torch.uint8)
        empty_i32 = query.new_empty((0,), dtype=torch.int32)
        return out, empty_u8, empty_u8, empty_u8, empty_u8, empty_u8, empty_i32, empty_i32, empty_i32, empty_i32
    m_pad = ((seq_len + 127) // 128) * 128
    nb128 = m_pad // 128
    q8 = query.new_empty((batch, num_heads, m_pad, head_dim), dtype=torch.uint8)
    q8t = query.new_empty((batch, num_heads, head_dim, m_pad), dtype=torch.uint8)
    k8 = query.new_empty((batch, num_heads, m_pad, head_dim), dtype=torch.uint8)
    k8t = query.new_empty((batch, num_heads, head_dim, m_pad), dtype=torch.uint8)
    v8 = query.new_empty((batch, num_heads, m_pad, head_dim), dtype=torch.uint8)
    qs = query.new_empty((batch, num_heads, nb128), dtype=torch.int32)
    ks = query.new_empty((batch, num_heads, nb128), dtype=torch.int32)
    vs = query.new_empty((batch, num_heads), dtype=torch.int32)
    lse = query.new_empty((batch, num_heads, m_pad), dtype=torch.int32)
    return out, q8, q8t, k8, k8t, v8, qs, ks, vs, lse


@torch.library.custom_op("h3_fp8_attn::bwd_prequant", mutates_args=())
def _op_bwd_prequant(
    grad_output: Tensor,
    out: Tensor,
    q8_u8: Tensor,
    q8t_u8: Tensor,
    k8_u8: Tensor,
    k8t_u8: Tensor,
    v8_u8: Tensor,
    qs_i32: Tensor,
    ks_i32: Tensor,
    vs_i32: Tensor,
    lse_i32: Tensor,
    hadamard: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return _launch_bwd_prequant(
        grad_output,
        out,
        q8_u8.view(torch.float8_e4m3fn),
        q8t_u8.view(torch.float8_e4m3fn),
        k8_u8.view(torch.float8_e4m3fn),
        k8t_u8.view(torch.float8_e4m3fn),
        v8_u8.view(torch.float8_e4m3fn),
        qs_i32.view(torch.float32),
        ks_i32.view(torch.float32),
        vs_i32.view(torch.float32),
        lse_i32.view(torch.float32),
        hadamard=hadamard,
    )


@_op_bwd_prequant.register_fake
def _op_bwd_prequant_fake(
    grad_output: Tensor,
    out: Tensor,
    q8_u8: Tensor,
    q8t_u8: Tensor,
    k8_u8: Tensor,
    k8t_u8: Tensor,
    v8_u8: Tensor,
    qs_i32: Tensor,
    ks_i32: Tensor,
    vs_i32: Tensor,
    lse_i32: Tensor,
    hadamard: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return out.new_empty(out.shape), out.new_empty(out.shape), out.new_empty(out.shape)


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]) -> None:
    _query, _key, _value, hadamard = inputs
    out, q8_u8, q8t_u8, k8_u8, k8t_u8, v8_u8, qs_i32, ks_i32, vs_i32, lse_i32 = output
    ctx.save_for_backward(out, q8_u8, q8t_u8, k8_u8, k8t_u8, v8_u8, qs_i32, ks_i32, vs_i32, lse_i32)
    ctx.hadamard = hadamard


def _backward(ctx: Any, grad_out: Tensor, *_unused: Any) -> tuple[Tensor, Tensor, Tensor, None]:
    out, q8_u8, q8t_u8, k8_u8, k8t_u8, v8_u8, qs_i32, ks_i32, vs_i32, lse_i32 = ctx.saved_tensors
    dq, dk, dv = _op_bwd_prequant(
        grad_out,
        out,
        q8_u8,
        q8t_u8,
        k8_u8,
        k8t_u8,
        v8_u8,
        qs_i32,
        ks_i32,
        vs_i32,
        lse_i32,
        ctx.hadamard,
    )
    return dq, dk, dv, None


_op_fwd_train.register_autograd(_backward, setup_context=_setup_context)


def sm120_fp8_attention(query: Tensor, key: Tensor, value: Tensor, *, hadamard: bool = False) -> Tensor:
    """Run SM120 FP8 attention on ``[B, S, H, D]`` tensors (fullgraph ``torch.compile`` safe)."""
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
        return _op_fwd_train(query, key, value, hadamard)[0]
    return _op_fwd_infer(query, key, value, hadamard)


# ---------------------------------------------------------------------------
# AttentionCache integration (--h3_attention_cache_blocks > 0):
# Caches only (output, lse) across checkpoint forward -> backward (zero extra
# VRAM vs FA2 AttentionCache), and re-quantizes Q/K/V deterministically with
# the exact same 128-block scales in backward so QK^T matches cached LSE bit-for-bit.
# ---------------------------------------------------------------------------


def _cached_backward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    out: Tensor,
    lse: Tensor,
    grad_output: Tensor,
    meta: dict[str, Tensor] | None,
    hadamard: bool,
    **buffers: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    from .fp8_sm120_csrc import is_backward_available

    q_in, k_in, v_in = map(_ensure_last_dim_contiguous, (query, key, value))
    h_mat = _get_hadamard_matrix(q_in.device, torch.bfloat16) if hadamard else None
    write_trans = not (_skip_native_trans_enabled() and is_backward_available(q_in.device))
    k_mean = meta["k_mean"] if meta is not None else _fast_k_mean_bshd(k_in)
    scales = meta or {}
    q8, q8t, qs, _ = _quant_bshd_fp8_pad(
        q_in,
        128,
        _QK_FP8_MAX,
        hadamard=h_mat,
        write_trans=write_trans,
        precomputed_amax=scales.get("q_amax"),
        precomputed_scales=scales.get("qs"),
    )
    k8, k8t, ks, _ = _quant_bshd_fp8_pad(
        k_in,
        128,
        _QK_FP8_MAX,
        smooth_mean=k_mean,
        hadamard=h_mat,
        write_trans=write_trans,
        precomputed_amax=scales.get("k_amax"),
        precomputed_scales=scales.get("ks"),
    )
    v8, _, vs, _ = _quant_bshd_head_pad(
        v_in,
        _V_FP8_MAX,
        hadamard=h_mat,
        write_trans=False,
        precomputed_scales=scales.get("vs"),
    )
    assert q8 is not None and k8 is not None and v8 is not None
    return _launch_bwd_prequant(grad_output, out, q8, q8t, k8, k8t, v8, qs, ks, vs, lse, hadamard=hadamard, **buffers)


class _CachedSM120FP8Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, query: Tensor, key: Tensor, value: Tensor, cache: Any, hadamard: bool) -> Tensor:
        if cache.state is None:
            meta: dict[str, Tensor] | None = {} if _meta_cache_enabled() else None
            out, *_rest, lse = _launch_fwd(
                query, key, value, hadamard=hadamard, save_lse=True, save_for_bwd=False, cache_meta_out=meta
            )
            cache.state = (out, lse, meta if (meta and "k_mean" in meta) else None)
        out, lse, meta = cache.state
        ctx.cache = cache
        ctx.hadamard = hadamard
        ctx.meta = meta
        ctx.save_for_backward(query, key, value, out, lse)
        return out.view_as(out)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_output: Tensor):
        try:
            query, key, value, out, lse = ctx.saved_tensors
            if query.shape[1] == 0:
                return (
                    query.new_empty(query.shape),
                    key.new_empty(key.shape),
                    value.new_empty(value.shape),
                    None,
                    None,
                )
            dq, dk, dv = _cached_backward(query, key, value, out, lse, grad_output, ctx.meta, ctx.hadamard)
            return dq, dk, dv, None, None
        finally:
            ctx.meta = None
            ctx.cache.state = None


def sm120_fp8_attention_cached(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cache: Any,
    *,
    hadamard: bool = False,
) -> Tensor:
    """Run SM120 FP8 attention backed by a checkpoint-owned ``AttentionCache``."""
    return _CachedSM120FP8Attention.apply(query, key, value, cache, hadamard)


def _packed_launches(query: Tensor, key: Tensor, value: Tensor, lengths: tuple[int, ...], pad: int) -> list[tuple[int, int, int]]:
    if query.ndim != 4 or query.shape[0] != 1 or key.shape != query.shape or value.shape != query.shape:
        raise ValueError("Packed FP8 attention requires matching [1, S, H, D] inputs")
    if pad < 0 or any(n < 0 for n in lengths) or sum(lengths) + pad != query.shape[1]:
        raise ValueError("Packed FP8 lengths and padding must be nonnegative and cover the sequence")
    # Each launch splits a contiguous range of token indices into independent batch rows.
    sizes = [n for n in lengths if n]
    if sizes and len(set(sizes)) == 1:
        return [(0, sum(sizes), len(sizes))]
    launches = []
    start = 0
    for n in sizes:
        launches.append((start, start + n, 1))
        start += n
    return launches


def _packed_view(x: Tensor, launch: tuple[int, int, int]) -> Tensor:
    start, end, batch = launch
    return x[:, start:end].view(batch, (end - start) // batch, *x.shape[2:])


def _packed_buffer(x: Tensor, pad: int) -> Tensor:
    buf = x.new_empty(x.shape)
    if pad:
        buf[:, -pad:].zero_()
    return buf


class _PackedSM120FP8Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, query: Tensor, key: Tensor, value: Tensor, launches, pad: int, hadamard: bool, cache: Any, training: bool
    ) -> Tensor:
        ctx.cache = cache
        ctx.launches = launches
        ctx.pad = pad
        ctx.hadamard = hadamard
        if cache is not None and cache.state is not None:
            out, saved, metas, layout, rotation = cache.state
            if (
                layout != launches
                or rotation != hadamard
                or out.shape != query.shape
                or out.device != query.device
                or out.dtype != query.dtype
            ):
                raise ValueError("Packed FP8 checkpoint replay requires the original clip layout, dtype, device and rotation")
        else:
            out = _packed_buffer(query, pad)
            saved, metas = [], []
            for launch in launches:
                meta = {} if cache is not None and _meta_cache_enabled() else None
                _, *quant, lse = _launch_fwd(
                    *(_packed_view(x, launch) for x in (query, key, value)),
                    hadamard=hadamard,
                    save_lse=training or cache is not None,
                    save_for_bwd=training and cache is None,
                    cache_meta_out=meta,
                    out_buf=_packed_view(out, launch),
                )
                if cache is not None:
                    metas.append(meta or None)
                    saved.append(lse)
                elif training:
                    saved.extend((*quant, lse))
                del quant
            if cache is not None:
                cache.state = out, saved, metas, launches, hadamard
        ctx.seg_metas = metas
        if cache is not None:
            ctx.save_for_backward(out, query, key, value, *saved)
        else:
            ctx.save_for_backward(out, *saved)
        return out.view_as(out)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_output: Tensor):
        try:
            out, *saved = ctx.saved_tensors
            grads = tuple(_packed_buffer(out, ctx.pad) for _ in range(3))
            for i, launch in enumerate(ctx.launches):
                g, o, dq, dk, dv = (_packed_view(x, launch) for x in (grad_output, out, *grads))
                if ctx.cache is not None:
                    _cached_backward(
                        *(_packed_view(x, launch) for x in saved[:3]),
                        o,
                        saved[3 + i],
                        g,
                        ctx.seg_metas[i],
                        ctx.hadamard,
                        dq_buf=dq,
                        dk_buf=dk,
                        dv_buf=dv,
                    )
                else:
                    # Each forward saves Q/K (both layouts), V, three scales and LSE.
                    _launch_bwd_prequant(g, o, *saved[9 * i : 9 * i + 9], hadamard=ctx.hadamard, dq_buf=dq, dk_buf=dk, dv_buf=dv)
            return *grads, None, None, None, None, None
        finally:
            ctx.seg_metas = None
            if ctx.cache is not None:
                ctx.cache.state = None


# Keep the variable launch count and native calls outside the compiled block.
@torch.compiler.disable
def sm120_fp8_attention_packed(
    query: Tensor, key: Tensor, value: Tensor, lengths: tuple[int, ...], *, pad: int = 0, hadamard: bool = False
) -> Tensor:
    """Attend independently within each real clip in a packed BSHD sequence."""
    launches = _packed_launches(query, key, value, lengths, pad)
    training = torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value))
    return _PackedSM120FP8Attention.apply(query, key, value, launches, pad, hadamard, None, training)


@torch.compiler.disable
def sm120_fp8_attention_packed_cached(
    query: Tensor, key: Tensor, value: Tensor, lengths: tuple[int, ...], cache: Any, *, pad: int = 0, hadamard: bool = False
) -> Tensor:
    """Reuse packed output and per-launch LSE across checkpoint replay."""
    launches = _packed_launches(query, key, value, lengths, pad)
    return _PackedSM120FP8Attention.apply(query, key, value, launches, pad, hadamard, cache, False)
