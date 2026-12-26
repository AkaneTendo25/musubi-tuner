"""Triton fused LoRA up-projection + residual add (``org + (lx @ B^T) * scale``).

Fuses the memory-bound rank-``r`` up-projection and full-width addition into a single
HBM read+write pass over ``org``, cutting full-width HBM traffic in half while keeping
standard PyTorch backward and full ``torch.compile(fullgraph=True)`` compatibility.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU environments without Triton
    triton = None
    tl = None

MAX_TRITON_LORA_RANK = 256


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
else:  # pragma: no cover
    _lora_up_add_kernel = None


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
        or not math.isfinite(scale)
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
