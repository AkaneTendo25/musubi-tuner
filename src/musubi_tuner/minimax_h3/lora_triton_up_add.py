"""Triton fused LoRA up-projection + residual add (``org + (lx @ B^T) * scale``).

Fuses the memory-bound rank-``r`` up-projection and full-width addition into a single
HBM read+write pass over ``org``, cutting full-width HBM traffic in half while keeping
standard PyTorch backward and full ``torch.compile(fullgraph=True)`` compatibility.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU environments without Triton
    triton = None
    tl = None

MAX_TRITON_LORA_RANK = 256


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
else:  # pragma: no cover
    _lora_up_add_kernel = None
    _lora_up_add_split_kernel = None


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
