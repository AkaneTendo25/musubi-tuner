"""Triton fused LoRA up-projection + residual add (``org + (lx @ B^T) * scale``).

Fuses the memory-bound rank-``r`` up-projection and full-width addition into a single
HBM read+write pass over ``org``, cutting full-width HBM traffic in half while keeping
standard PyTorch backward and full ``torch.compile(fullgraph=True)`` compatibility.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU environments without Triton
    triton = None
    tl = None

MAX_TRITON_LORA_RANK = 256
# Above rank 32, SM120 register pressure (187+ regs at BR=64) and atomic_add contention on dLx
# make fused backward slower than two cuBLAS BF16 GEMMs; keep fused backward to rank <= 32.
MAX_FUSED_BWD_LORA_RANK = 32


def _is_finite_scale(scale: float) -> bool:
    """Dynamo/SymFloat-safe finiteness check (math.isfinite breaks fullgraph on SymFloat)."""
    return scale == scale and scale != float("inf") and scale != float("-inf")


if triton is not None and tl is not None:

    @triton.jit
    def _lora_up_add_kernel(
        org_ptr,
        out_ptr,
        lx_ptr,
        b_ptr,
        scale,
        M,
        N: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BR: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N, BN)
        pid_m = pid // num_n
        pid_n = pid % num_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, R, BR):
            rk = k0 + tl.arange(0, BR)
            k_mask = rk < R
            lx = tl.load(
                lx_ptr + rm[:, None].to(tl.int64) * R + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + rn[:, None].to(tl.int64) * R + rk[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(lx, tl.trans(b), acc)

        offs = rm[:, None].to(tl.int64) * N + rn[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        org_val = tl.load(org_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        res = (org_val + acc * scale).to(tl.bfloat16)
        tl.store(out_ptr + offs, res, mask=mask)

    @triton.jit
    def _lora_up_add_split_kernel(
        org_ptr,
        out_ptr,
        lx_ptr,
        b_ptr,
        scale,
        M,
        S: tl.constexpr,
        CHUNK_N: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BR: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(CHUNK_N, BN)
        sn = S * num_n
        pid_m = pid // sn
        rem = pid % sn
        s_idx = rem // num_n
        pid_n = rem % num_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < CHUNK_N

        # lx_ptr layout: [M, S, R]; b_ptr layout: [S, CHUNK_N, R]
        lx_row_stride = S * R
        lx_s_base = s_idx * R
        b_s_base = s_idx.to(tl.int64) * CHUNK_N * R

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, R, BR):
            rk = k0 + tl.arange(0, BR)
            k_mask = rk < R
            lx = tl.load(
                lx_ptr + rm[:, None].to(tl.int64) * lx_row_stride + lx_s_base + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + b_s_base + rn[:, None].to(tl.int64) * R + rk[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(lx, tl.trans(b), acc)

        full_n = S * CHUNK_N
        col = s_idx.to(tl.int64) * CHUNK_N + rn[None, :].to(tl.int64)
        offs = rm[:, None].to(tl.int64) * full_n + col
        mask = m_mask[:, None] & n_mask[None, :]
        org_val = tl.load(org_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        res = (org_val + acc * scale).to(tl.bfloat16)
        tl.store(out_ptr + offs, res, mask=mask)

    @triton.jit
    def _lora_up_bwd_dlx_db_kernel(
        g_ptr,
        lx_ptr,
        b_ptr,
        dlx_ptr,
        db_ptr,
        M,
        N,
        stride_gm,
        stride_lxm,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BR: tl.constexpr,
        SPLIT_M: tl.constexpr,
    ):
        """Fused backward over G: computes unscaled FP32 accumulators for dLx = G @ B and dB = G^T @ Lx.

        Reads G once for ranks R <= 64 (BR=64) and tiles in ceil(R / 64) rank chunks for
        64 < R <= 256 so per-CTA SMEM stays within SM120's 49.5 KiB 2-CTA/SM residency budget.
        Scaling and output-dtype casts happen outside the kernel at the exact same BF16
        rounding boundaries as the legacy cuBLAS fallback.
        """
        pid = tl.program_id(0)
        num_n = tl.cdiv(N, BN)
        pid_sm = pid // num_n
        pid_n = pid % num_n

        num_m_tiles = tl.cdiv(M, BM)
        tiles_per_split = tl.cdiv(num_m_tiles, SPLIT_M)
        m_tile_start = pid_sm * tiles_per_split
        m_tile_end = tl.minimum(m_tile_start + tiles_per_split, num_m_tiles)
        m_tiles_in_chunk = m_tile_end - m_tile_start

        if m_tiles_in_chunk <= 0:
            return

        rn = pid_n * BN + tl.arange(0, BN)
        n_mask = rn < N

        for r0 in range(0, R, BR):
            rk = r0 + tl.arange(0, BR)
            r_mask = rk < R

            # Load B[n:n+BN, r0:r0+BR] once and keep resident across the entire M strip.
            b_offs = rn[:, None].to(tl.int64) * R + rk[None, :]
            b_tile = tl.load(b_ptr + b_offs, mask=n_mask[:, None] & r_mask[None, :], other=0.0)
            acc_db = tl.zeros((BN, BR), dtype=tl.float32)

            for step in range(m_tiles_in_chunk):
                # Cyclic M-tile offset spreads atomic adds across L2 banks when many N-tiles run together.
                t = m_tile_start + ((step + pid_n) % m_tiles_in_chunk)
                rm = t * BM + tl.arange(0, BM)
                m_mask = rm < M

                g_offs = rm[:, None].to(tl.int64) * stride_gm + rn[None, :]
                g_tile = tl.load(g_ptr + g_offs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

                lx_offs = rm[:, None].to(tl.int64) * stride_lxm + rk[None, :]
                lx_tile = tl.load(lx_ptr + lx_offs, mask=m_mask[:, None] & r_mask[None, :], other=0.0)

                dlx_part = tl.dot(g_tile, b_tile)
                dlx_offs = rm[:, None].to(tl.int64) * R + rk[None, :]
                tl.atomic_add(dlx_ptr + dlx_offs, dlx_part, mask=m_mask[:, None] & r_mask[None, :])

                acc_db = tl.dot(tl.trans(g_tile), lx_tile, acc_db)

            tl.atomic_add(db_ptr + b_offs, acc_db, mask=n_mask[:, None] & r_mask[None, :])
else:  # pragma: no cover
    _lora_up_add_kernel = None
    _lora_up_add_split_kernel = None
    _lora_up_bwd_dlx_db_kernel = None


class LoraLxCache:
    """Checkpoint-closure-owned cache for LoRA down-projection outputs ``lx = x @ A^T``."""

    __slots__ = ("entries", "recorded", "_context_depth", "_cursor", "_invalidated", "recompute_hits", "invalidations")

    def __init__(self) -> None:
        self.entries: list[tuple[str, torch.Tensor]] = []
        self.recorded = False
        self._context_depth = 0
        self._cursor = 0
        self._invalidated = False
        self.recompute_hits = 0
        self.invalidations = 0

    def invalidate(self) -> None:
        if not self._invalidated:
            self._invalidated = True
            self.invalidations += 1
        self.entries.clear()
        self._cursor = 0


_active_lora_lx_cache: ContextVar[LoraLxCache | None] = ContextVar("h3_lora_lx_cache", default=None)


@contextmanager
def lora_lx_cache_context(cache: LoraLxCache | None):
    token = _active_lora_lx_cache.set(cache)
    if cache is not None:
        if cache._context_depth == 0 and cache.recorded:
            # Start each checkpoint replay (including retain_graph=True or after an aborted
            # partial replay) from a fresh cursor so stale suffixes can never be consumed.
            cache._cursor = 0
        cache._context_depth += 1
    try:
        yield
    except BaseException:
        if cache is not None:
            cache._context_depth -= 1
            if cache._context_depth == 0 and not cache.recorded:
                cache.entries.clear()
        _active_lora_lx_cache.reset(token)
        raise
    else:
        if cache is not None:
            cache._context_depth -= 1
            if cache._context_depth == 0:
                cache.recorded = True
        _active_lora_lx_cache.reset(token)


def can_triton_cached_down(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    autocast_bf16: bool,
) -> bool:
    """Return True when ``x @ down_weight.T`` can route through the checkpoint Lx cache op."""
    if (
        not isinstance(x, torch.Tensor)
        or not isinstance(down_weight, torch.Tensor)
        or not x.is_floating_point()
        or not down_weight.is_floating_point()
        or x.device != down_weight.device
        or x.layout != torch.strided
        or down_weight.layout != torch.strided
        or x.ndim < 2
        or down_weight.ndim != 2
        or x.shape[-1] != down_weight.shape[1]
        or x.numel() == 0
        or down_weight.shape[0] <= 0
        or down_weight.shape[0] > MAX_TRITON_LORA_RANK
    ):
        return False
    if autocast_bf16:
        # Under BF16 autocast, nn.Linear casts both FP32 (e.g. RMSNorm+modulate outputs feeding
        # qkv_proj / fc1) and BF16 inputs to BF16 before the GEMM.
        return x.dtype in (torch.bfloat16, torch.float32) and down_weight.dtype in (torch.bfloat16, torch.float32)
    return x.dtype == down_weight.dtype and x.dtype in (torch.bfloat16, torch.float32)


@torch.library.custom_op("h3_lora::cached_down", mutates_args=())
def _cached_down_op(x: torch.Tensor, down_weight: torch.Tensor, autocast_bf16: bool, cache_key: str) -> torch.Tensor:
    out_dtype = torch.bfloat16 if autocast_bf16 else x.dtype
    out_shape = (*x.shape[:-1], down_weight.shape[0])
    cache = _active_lora_lx_cache.get()
    if cache is not None and cache.recorded and not cache._invalidated:
        if cache._cursor < len(cache.entries):
            entry_key, cached = cache.entries[cache._cursor]
            if entry_key == cache_key and cached.shape == out_shape and cached.dtype == out_dtype and cached.device == x.device:
                cache._cursor += 1
                cache.recompute_hits += 1
                return cached.view_as(cached)
        # Fail closed on any key, metadata, or replay-length mismatch so no subsequent
        # projection can silently consume a misassociated activation.
        cache.invalidate()
    x_in = x.to(out_dtype) if x.dtype != out_dtype else x
    w_in = down_weight.to(out_dtype) if down_weight.dtype != out_dtype else down_weight
    lx = torch.mm(x_in.reshape(-1, x_in.shape[-1]), w_in.t()).view(out_shape)
    if cache is not None and not cache.recorded and not cache._invalidated and not torch.is_grad_enabled():
        cache.entries.append((cache_key, lx.detach()))
    return lx


@_cached_down_op.register_fake
def _cached_down_fake(x: torch.Tensor, down_weight: torch.Tensor, autocast_bf16: bool, cache_key: str) -> torch.Tensor:
    out_dtype = torch.bfloat16 if autocast_bf16 else x.dtype
    return x.new_empty((*x.shape[:-1], down_weight.shape[0]), dtype=out_dtype)


def _cached_down_setup(ctx, inputs, output):
    x, down_weight, autocast_bf16, _cache_key = inputs
    ctx.save_for_backward(x, down_weight)
    ctx.autocast_bf16 = bool(autocast_bf16)
    ctx.x_dtype = x.dtype
    ctx.w_dtype = down_weight.dtype


def _cached_down_backward(ctx, grad_lx: torch.Tensor):
    x, down_weight = ctx.saved_tensors
    compute_dtype = torch.bfloat16 if ctx.autocast_bf16 else ctx.x_dtype
    grad_x = None
    grad_w = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        dlx2 = (grad_lx.to(compute_dtype) if grad_lx.dtype != compute_dtype else grad_lx).reshape(-1, down_weight.shape[0])
        if ctx.needs_input_grad[0]:
            w_in = down_weight.to(compute_dtype) if down_weight.dtype != compute_dtype else down_weight
            dx = torch.mm(dlx2, w_in)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
            grad_x = dx.view(x.shape)
        if ctx.needs_input_grad[1]:
            x_in = x.to(compute_dtype) if x.dtype != compute_dtype else x
            dw = torch.mm(dlx2.t(), x_in.reshape(-1, x.shape[-1]))
            if dw.dtype != ctx.w_dtype:
                dw = dw.to(ctx.w_dtype)
            grad_w = dw
    return grad_x, grad_w, None, None


_cached_down_op.register_autograd(_cached_down_backward, setup_context=_cached_down_setup)


def triton_lora_cached_down(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    autocast_bf16: bool,
    cache_key: str = "",
) -> torch.Tensor:
    """Compute ``x @ down_weight.T`` while reusing forward ``lx`` across checkpoint recompute."""
    return _cached_down_op(x, down_weight, bool(autocast_bf16), cache_key)


@torch.library.custom_op("h3_lora::triton_up_bwd_dlx_db", mutates_args=())
def _triton_up_bwd_dlx_db_op(
    g2: torch.Tensor,
    lx2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if triton is None or _lora_up_bwd_dlx_db_kernel is None:
        raise RuntimeError("h3_lora::triton_up_bwd_dlx_db requires Triton on CUDA")
    m, n = g2.shape
    r = b2.shape[1]
    if g2.stride(1) != 1 or g2.is_neg():
        g2 = g2.resolve_neg().contiguous()
    if lx2.stride(1) != 1 or lx2.is_neg():
        lx2 = lx2.resolve_neg().contiguous()
    b2_c = b2.resolve_neg().contiguous()

    dlx_fp32 = torch.zeros((m, r), device=g2.device, dtype=torch.float32)
    db_fp32 = torch.zeros((n, r), device=g2.device, dtype=torch.float32)

    bm = 64
    br = 16 if r <= 16 else (32 if r <= 32 else 64)
    # Keep per-CTA SMEM <= 49.5 KiB on SM120 so 2 CTAs/SM remain resident across ranks 1..256.
    bn = 64 if br >= 64 else 128
    num_warps = 4 if br <= 32 else 8
    num_n = triton.cdiv(n, bn)
    num_m_tiles = triton.cdiv(m, bm)
    split_m = max(1, min(num_m_tiles, 16, triton.cdiv(384, max(1, num_n))))
    grid = (split_m * num_n,)
    with torch.cuda.device(g2.device):
        _lora_up_bwd_dlx_db_kernel[grid](
            g2,
            lx2,
            b2_c,
            dlx_fp32,
            db_fp32,
            m,
            n,
            g2.stride(0),
            lx2.stride(0),
            r,
            bm,
            bn,
            br,
            split_m,
            num_warps=num_warps,
            num_stages=2,
        )
    return dlx_fp32.to(torch.bfloat16), db_fp32.to(torch.bfloat16)


@_triton_up_bwd_dlx_db_op.register_fake
def _triton_up_bwd_dlx_db_fake(
    g2: torch.Tensor,
    lx2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = g2.shape
    r = b2.shape[1]
    return g2.new_empty((m, r), dtype=torch.bfloat16), g2.new_empty((n, r), dtype=torch.bfloat16)


def _can_fused_bwd_dlx_db(g2: torch.Tensor, rank: int, lx_dtype: torch.dtype, b_dtype: torch.dtype) -> bool:
    return (
        triton is not None
        and _lora_up_bwd_dlx_db_kernel is not None
        and g2.is_cuda
        and g2.dtype == torch.bfloat16
        and g2.numel() > 0
        and 0 < rank <= MAX_FUSED_BWD_LORA_RANK
        and lx_dtype in (torch.bfloat16, torch.float32)
        and b_dtype in (torch.bfloat16, torch.float32)
        and not torch.are_deterministic_algorithms_enabled()
    )


def can_triton_up_add(
    org: torch.Tensor,
    lx: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    autocast_bf16: bool,
    scale: float,
) -> bool:
    """Return True when ``org + (lx @ up_weight.T) * scale`` can dispatch to the Triton BF16 kernel."""
    if (
        triton is None
        or _lora_up_add_kernel is None
        or not isinstance(org, torch.Tensor)
        or not isinstance(lx, torch.Tensor)
        or not isinstance(up_weight, torch.Tensor)
        or not org.is_cuda
        or not lx.is_cuda
        or not up_weight.is_cuda
        or org.device != lx.device
        or org.device != up_weight.device
        or org.dtype != torch.bfloat16
        or lx.dtype != torch.bfloat16
        or not (up_weight.dtype == torch.bfloat16 or (up_weight.dtype == torch.float32 and autocast_bf16))
        or org.layout != torch.strided
        or lx.layout != torch.strided
        or up_weight.layout != torch.strided
        or org.ndim < 2
        or lx.ndim != org.ndim
        or up_weight.ndim != 2
        or org.shape[:-1] != lx.shape[:-1]
        or org.shape[-1] != up_weight.shape[0]
        or lx.shape[-1] != up_weight.shape[1]
        or org.numel() == 0
        or lx.shape[-1] <= 0
        or lx.shape[-1] > MAX_TRITON_LORA_RANK
        or not _is_finite_scale(scale)
    ):
        return False
    return True


@torch.library.custom_op("h3_lora::triton_up_add", mutates_args=())
def _triton_up_add_op(org: torch.Tensor, lx: torch.Tensor, up_weight: torch.Tensor, scale: float) -> torch.Tensor:
    if triton is None or _lora_up_add_kernel is None:
        raise RuntimeError("h3_lora::triton_up_add requires Triton on CUDA")
    n = org.shape[-1]
    r = lx.shape[-1]
    org2 = org.resolve_neg().contiguous().reshape(-1, n)
    lx2 = lx.resolve_neg().contiguous().reshape(-1, r)
    b2 = (
        up_weight.resolve_neg().to(torch.bfloat16).contiguous()
        if up_weight.dtype != torch.bfloat16
        else up_weight.resolve_neg().contiguous()
    )
    m = org2.shape[0]
    out = torch.empty_like(org2)
    bm = 64
    bn = 256 if n >= 1024 else 128
    br = 16 if r <= 16 else (32 if r <= 32 else 64)
    num_warps = 8 if bn == 256 else 4
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch.cuda.device(org2.device):
        _lora_up_add_kernel[grid](
            org2,
            out,
            lx2,
            b2,
            float(scale),
            m,
            n,
            r,
            bm,
            bn,
            br,
            num_warps=num_warps,
            num_stages=2,
        )
    return out.view(org.shape)


@_triton_up_add_op.register_fake
def _triton_up_add_fake(org: torch.Tensor, lx: torch.Tensor, up_weight: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(org)


def _triton_up_add_setup(ctx, inputs, output):
    _org, lx, up_weight, scale = inputs
    ctx.save_for_backward(lx, up_weight)
    ctx.scale = float(scale)
    ctx.lx_dtype = lx.dtype
    ctx.b_dtype = up_weight.dtype


def _triton_up_add_backward(ctx, grad_out: torch.Tensor):
    lx, up_weight = ctx.saved_tensors
    grad_org = grad_out if ctx.needs_input_grad[0] else None
    grad_lx = None
    grad_b = None
    if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
        g2 = (grad_out.to(torch.bfloat16) if grad_out.dtype != torch.bfloat16 else grad_out).reshape(-1, grad_out.shape[-1])
        if (
            ctx.needs_input_grad[1]
            and ctx.needs_input_grad[2]
            and _can_fused_bwd_dlx_db(g2, up_weight.shape[1], ctx.lx_dtype, ctx.b_dtype)
        ):
            b_c = up_weight.to(torch.bfloat16) if up_weight.dtype != torch.bfloat16 else up_weight
            lx2 = (lx.to(torch.bfloat16) if lx.dtype != torch.bfloat16 else lx).reshape(-1, lx.shape[-1])
            d_lx, d_b = _triton_up_bwd_dlx_db_op(g2, lx2, b_c)
            if ctx.scale != 1.0:
                d_lx = d_lx * ctx.scale
                d_b = d_b * ctx.scale
            if d_lx.dtype != ctx.lx_dtype:
                d_lx = d_lx.to(ctx.lx_dtype)
            if d_b.dtype != ctx.b_dtype:
                d_b = d_b.to(ctx.b_dtype)
            grad_lx = d_lx.view(lx.shape)
            grad_b = d_b
        else:
            if ctx.needs_input_grad[1]:
                b_c = up_weight.to(torch.bfloat16) if up_weight.dtype != torch.bfloat16 else up_weight
                d_lx = torch.mm(g2, b_c)
                if ctx.scale != 1.0:
                    d_lx = d_lx * ctx.scale
                if d_lx.dtype != ctx.lx_dtype:
                    d_lx = d_lx.to(ctx.lx_dtype)
                grad_lx = d_lx.view(lx.shape)
            if ctx.needs_input_grad[2]:
                lx2 = (lx.to(torch.bfloat16) if lx.dtype != torch.bfloat16 else lx).reshape(-1, lx.shape[-1])
                d_b = torch.mm(g2.t(), lx2)
                if ctx.scale != 1.0:
                    d_b = d_b * ctx.scale
                if d_b.dtype != ctx.b_dtype:
                    d_b = d_b.to(ctx.b_dtype)
                grad_b = d_b
    return grad_org, grad_lx, grad_b, None


_triton_up_add_op.register_autograd(_triton_up_add_backward, setup_context=_triton_up_add_setup)


def triton_lora_up_add(org: torch.Tensor, lx: torch.Tensor, up_weight: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute ``org + (lx @ up_weight.T) * scale`` via the compile-safe Triton custom op."""
    return _triton_up_add_op(org, lx, up_weight, float(scale))


def can_triton_up_add_split(
    org: torch.Tensor,
    lxs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    up_weights: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    autocast_bf16: bool,
    scale: float,
) -> bool:
    """Return True when equal-width split LoRA up-projections can fuse directly into ``org``."""
    if (
        triton is None
        or _lora_up_add_split_kernel is None
        or not isinstance(org, torch.Tensor)
        or not org.is_cuda
        or org.dtype != torch.bfloat16
        or org.layout != torch.strided
        or org.ndim < 2
        or org.numel() == 0
        or not _is_finite_scale(scale)
    ):
        return False
    num_splits = len(lxs)
    if num_splits < 2 or len(up_weights) != num_splits:
        return False
    if org.shape[-1] % num_splits != 0:
        return False
    chunk_n = org.shape[-1] // num_splits
    if chunk_n <= 0:
        return False
    first_lx = lxs[0]
    if not isinstance(first_lx, torch.Tensor) or first_lx.ndim != org.ndim:
        return False
    rank = first_lx.shape[-1]
    if rank <= 0 or rank > MAX_TRITON_LORA_RANK:
        return False
    for lx, w in zip(lxs, up_weights):
        if (
            not isinstance(lx, torch.Tensor)
            or not isinstance(w, torch.Tensor)
            or not lx.is_cuda
            or not w.is_cuda
            or lx.device != org.device
            or w.device != org.device
            or lx.dtype != torch.bfloat16
            or not (w.dtype == torch.bfloat16 or (w.dtype == torch.float32 and autocast_bf16))
            or lx.layout != torch.strided
            or w.layout != torch.strided
            or lx.ndim != org.ndim
            or w.ndim != 2
            or lx.shape[:-1] != org.shape[:-1]
            or lx.shape[-1] != rank
            or w.shape[0] != chunk_n
            or w.shape[1] != rank
        ):
            return False
    return True


@torch.library.custom_op("h3_lora::triton_up_add_split", mutates_args=())
def _triton_up_add_split_op(
    org: torch.Tensor,
    lx_stack: torch.Tensor,
    up_weights: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if triton is None or _lora_up_add_split_kernel is None:
        raise RuntimeError("h3_lora::triton_up_add_split requires Triton on CUDA")
    num_splits, chunk_n, rank = up_weights.shape
    full_n = num_splits * chunk_n
    org2 = org.resolve_neg().contiguous().reshape(-1, full_n)
    lx3 = lx_stack.resolve_neg().contiguous().reshape(-1, num_splits, rank)
    b3 = (
        up_weights.resolve_neg().to(torch.bfloat16).contiguous()
        if up_weights.dtype != torch.bfloat16
        else up_weights.resolve_neg().contiguous()
    )
    m = org2.shape[0]
    out = torch.empty_like(org2)
    bm = 64
    bn = 256 if chunk_n >= 1024 else 128
    br = 16 if rank <= 16 else (32 if rank <= 32 else 64)
    num_warps = 8 if bn == 256 else 4
    grid = (triton.cdiv(m, bm) * num_splits * triton.cdiv(chunk_n, bn),)
    with torch.cuda.device(org2.device):
        _lora_up_add_split_kernel[grid](
            org2,
            out,
            lx3,
            b3,
            float(scale),
            m,
            num_splits,
            chunk_n,
            rank,
            bm,
            bn,
            br,
            num_warps=num_warps,
            num_stages=2,
        )
    return out.view(org.shape)


@_triton_up_add_split_op.register_fake
def _triton_up_add_split_fake(
    org: torch.Tensor,
    lx_stack: torch.Tensor,
    up_weights: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return org.new_empty(org.shape)


def _triton_up_add_split_setup(ctx, inputs, output):
    _org, lx_stack, up_weights, scale = inputs
    ctx.save_for_backward(lx_stack, up_weights)
    ctx.scale = float(scale)
    ctx.lx_dtype = lx_stack.dtype
    ctx.b_dtype = up_weights.dtype


def _triton_up_add_split_backward(ctx, grad_out: torch.Tensor):
    lx_stack, up_weights = ctx.saved_tensors
    grad_org = grad_out if ctx.needs_input_grad[0] else None
    grad_lx = None
    grad_b = None
    if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
        num_splits, chunk_n, rank = up_weights.shape
        g2 = grad_out.reshape(-1, num_splits * chunk_n)
        if ctx.scale != 1.0:
            g2 = (g2.float() * ctx.scale).to(torch.bfloat16)
        elif g2.dtype != torch.bfloat16:
            g2 = g2.to(torch.bfloat16)
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2] and _can_fused_bwd_dlx_db(g2, rank, ctx.lx_dtype, ctx.b_dtype):
            b_c = up_weights.to(torch.bfloat16) if up_weights.dtype != torch.bfloat16 else up_weights
            lx3 = (lx_stack.to(torch.bfloat16) if lx_stack.dtype != torch.bfloat16 else lx_stack).reshape(-1, num_splits, rank)
            d_lxs = []
            d_bs = []
            for s_idx in range(num_splits):
                g_s = g2[:, s_idx * chunk_n : (s_idx + 1) * chunk_n]
                d_lx, d_b = _triton_up_bwd_dlx_db_op(g_s, lx3[:, s_idx, :], b_c[s_idx])
                if d_lx.dtype != ctx.lx_dtype:
                    d_lx = d_lx.to(ctx.lx_dtype)
                if d_b.dtype != ctx.b_dtype:
                    d_b = d_b.to(ctx.b_dtype)
                d_lxs.append(d_lx)
                d_bs.append(d_b)
            grad_lx = torch.stack(d_lxs, dim=-2).view(lx_stack.shape)
            grad_b = torch.stack(d_bs, dim=0)
        else:
            if ctx.needs_input_grad[1]:
                b_c = up_weights.to(torch.bfloat16) if up_weights.dtype != torch.bfloat16 else up_weights
                d_lxs = []
                for s_idx in range(num_splits):
                    g_s = g2[:, s_idx * chunk_n : (s_idx + 1) * chunk_n]
                    d_lx = torch.mm(g_s, b_c[s_idx])
                    if d_lx.dtype != ctx.lx_dtype:
                        d_lx = d_lx.to(ctx.lx_dtype)
                    d_lxs.append(d_lx)
                grad_lx = torch.stack(d_lxs, dim=-2).view(lx_stack.shape)
            if ctx.needs_input_grad[2]:
                lx3 = (lx_stack.to(torch.bfloat16) if lx_stack.dtype != torch.bfloat16 else lx_stack).reshape(-1, num_splits, rank)
                d_bs = []
                for s_idx in range(num_splits):
                    g_s = g2[:, s_idx * chunk_n : (s_idx + 1) * chunk_n]
                    d_b = torch.mm(g_s.t(), lx3[:, s_idx, :])
                    if d_b.dtype != ctx.b_dtype:
                        d_b = d_b.to(ctx.b_dtype)
                    d_bs.append(d_b)
                grad_b = torch.stack(d_bs, dim=0)
    return grad_org, grad_lx, grad_b, None


_triton_up_add_split_op.register_autograd(_triton_up_add_split_backward, setup_context=_triton_up_add_split_setup)


def triton_lora_up_add_split(
    org: torch.Tensor,
    lxs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    up_weights: list[torch.Tensor] | tuple[torch.Tensor, ...],
    scale: float,
) -> torch.Tensor:
    """Compute ``org + cat([lx_i @ W_i.T]) * scale`` in one fused Triton pass without ``torch.cat``."""
    lx_stack = torch.stack(list(lxs), dim=-2)
    b_stack = torch.stack(list(up_weights), dim=0)
    return _triton_up_add_split_op(org, lx_stack, b_stack, float(scale))
