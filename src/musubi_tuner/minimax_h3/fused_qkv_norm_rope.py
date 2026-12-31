"""Fused trainable QKV unpack + Q/K RMSNorm + split RoPE for MiniMax H3.

Fuses contiguous QKV unpacking, Q/K head-wise RMSNorm, and split rotary embeddings into a
single Triton forward kernel and a single Triton backward kernel (producing contiguous
``dqkv`` and deterministic FP32 partial-summed ``dq_weight``/``dk_weight``). Registered via
``torch.library.custom_op`` so ``torch.compile(fullgraph=True)`` keeps zero graph breaks.
"""

from __future__ import annotations

import logging

import torch

from .perf_telemetry import record_fallback

logger = logging.getLogger(__name__)
_LOGGED = False
_CUDA_MAX_GRID_X = (1 << 31) - 1
_CUDA_MAX_GRID_Y = 65535
_CUDA_MAX_HEAD_DIM = 256
_CUDA_MAX_BWD_CHUNKS = 128


def _compute_block_h(heads: int) -> int:
    if heads >= 4:
        return 4
    n = max(1, heads)
    return 1 << (n - 1).bit_length()


def _validate_common_op_inputs(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
) -> tuple[int, int]:
    if heads <= 0 or head_dim <= 0:
        raise ValueError(f"heads and head_dim must be positive, got heads={heads}, head_dim={head_dim}")
    if qkv.ndim != 3:
        raise ValueError(f"qkv must be 3D (B, S, 3*H*D), got shape {tuple(qkv.shape)}")
    batch, seq, last_dim = qkv.shape
    if last_dim != 3 * heads * head_dim:
        raise ValueError(f"qkv last dim must equal 3*heads*head_dim ({3 * heads * head_dim}), got {last_dim}")
    if not qkv.is_floating_point():
        raise ValueError(f"qkv must be floating-point, got {qkv.dtype}")
    if qw.ndim != 1 or qw.shape[0] != head_dim or kw.ndim != 1 or kw.shape[0] != head_dim:
        raise ValueError(f"qw and kw must have shape ({head_dim},), got {tuple(qw.shape)} and {tuple(kw.shape)}")
    if not (qw.is_floating_point() and kw.is_floating_point()):
        raise ValueError(f"qw and kw must be floating-point, got {qw.dtype} and {kw.dtype}")
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape or cos.shape[0] != seq:
        raise ValueError(f"cos and sin must have matching 2D shape ({seq}, rot_dim), got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if not (cos.is_floating_point() and sin.is_floating_point()):
        raise ValueError(f"cos and sin must be floating-point, got {cos.dtype} and {sin.dtype}")
    rot_dim = cos.shape[-1]
    if rot_dim <= 0 or rot_dim > head_dim or (rot_dim % 2) != 0:
        raise ValueError(f"rot_dim must be even and in (0, {head_dim}], got {rot_dim}")
    dev = qkv.device
    if qw.device != dev or kw.device != dev or cos.device != dev or sin.device != dev:
        raise ValueError(
            f"all inputs must share device {dev}, got qw={qw.device}, kw={kw.device}, cos={cos.device}, sin={sin.device}"
        )
    return batch, seq


def _validate_cuda_launch_bounds(total_tokens: int, heads: int, head_dim: int) -> tuple[int, int]:
    if head_dim > _CUDA_MAX_HEAD_DIM:
        raise ValueError(f"CUDA kernel supports head_dim <= {_CUDA_MAX_HEAD_DIM}, got {head_dim}")
    block_h = _compute_block_h(heads)
    grid_h = (heads + block_h - 1) // block_h
    if total_tokens > _CUDA_MAX_GRID_X or grid_h > _CUDA_MAX_GRID_Y:
        raise ValueError(
            f"CUDA grid bounds exceeded: total_tokens={total_tokens} (max {_CUDA_MAX_GRID_X}), "
            f"grid_h={grid_h} (max {_CUDA_MAX_GRID_Y})"
        )
    return block_h, grid_h


try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit(do_not_specialize=["total_tokens", "sequence"])
    def _qkv_norm_rope_fwd_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        q_inv_ptr,
        k_inv_ptr,
        total_tokens,
        sequence,
        stride_cs,
        stride_cd,
        stride_ss,
        stride_sd,
        heads: tl.constexpr,
        dim: tl.constexpr,
        rotary_dim: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        s = pid_t % sequence

        h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        h_mask = h < heads
        d_mask = d < dim
        hd_mask = h_mask[:, None] & d_mask[None, :]

        half: tl.constexpr = rotary_dim // 2
        rot_mask_d = d < rotary_dim
        rot_mask_2d = h_mask[:, None] & rot_mask_d[None, :]
        partner_d = tl.where(rot_mask_d, tl.where(d < half, d + half, d - half), 0)

        h64 = h[:, None].to(tl.int64)
        d64 = d[None, :].to(tl.int64)
        pd64 = partner_d[None, :].to(tl.int64)
        row_stride: tl.constexpr = 3 * heads * dim
        qkv_base = pid_t * row_stride

        q_ptrs = qkv_ptr + qkv_base + h64 * dim + d64
        k_ptrs = qkv_ptr + qkv_base + (heads + h64) * dim + d64
        v_ptrs = qkv_ptr + qkv_base + (2 * heads + h64) * dim + d64

        qv = tl.load(q_ptrs, mask=hd_mask, other=0.0).to(tl.float32)
        kv = tl.load(k_ptrs, mask=hd_mask, other=0.0).to(tl.float32)
        vv = tl.load(v_ptrs, mask=hd_mask, other=0.0)

        qi = tl.rsqrt(tl.sum(qv * qv, axis=1) / dim + eps)
        ki = tl.rsqrt(tl.sum(kv * kv, axis=1) / dim + eps)

        qw = tl.load(qw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
        # Match nn.RMSNorm BF16/FP16 cast before FP32 RoPE.
        out_dtype = qkv_ptr.dtype.element_ty
        qn = (qv * qi[:, None] * qw[None, :]).to(out_dtype).to(tl.float32)
        kn = (kv * ki[:, None] * kw[None, :]).to(out_dtype).to(tl.float32)

        qp_ptrs = qkv_ptr + qkv_base + h64 * dim + pd64
        kp_ptrs = qkv_ptr + qkv_base + (heads + h64) * dim + pd64
        qp_raw = tl.load(qp_ptrs, mask=rot_mask_2d, other=0.0).to(tl.float32)
        kp_raw = tl.load(kp_ptrs, mask=rot_mask_2d, other=0.0).to(tl.float32)
        qpw = tl.load(qw_ptr + partner_d, mask=rot_mask_d, other=0.0).to(tl.float32)
        kpw = tl.load(kw_ptr + partner_d, mask=rot_mask_d, other=0.0).to(tl.float32)

        qp = (qp_raw * qi[:, None] * qpw[None, :]).to(out_dtype).to(tl.float32)
        kp = (kp_raw * ki[:, None] * kpw[None, :]).to(out_dtype).to(tl.float32)
        qr = tl.where(d[None, :] < half, -qp, qp)
        kr = tl.where(d[None, :] < half, -kp, kp)

        cv = tl.load(cos_ptr + s * stride_cs + d.to(tl.int64) * stride_cd, mask=rot_mask_d, other=1.0).to(tl.float32)
        sv = tl.load(sin_ptr + s * stride_ss + d.to(tl.int64) * stride_sd, mask=rot_mask_d, other=0.0).to(tl.float32)

        qo_val = tl.where(rot_mask_d[None, :], qn * cv[None, :] + qr * sv[None, :], qn).to(out_dtype)
        ko_val = tl.where(rot_mask_d[None, :], kn * cv[None, :] + kr * sv[None, :], kn).to(out_dtype)

        out_base = (pid_t * heads + h64) * dim + d64
        tl.store(q_out_ptr + out_base, qo_val, mask=hd_mask)
        tl.store(k_out_ptr + out_base, ko_val, mask=hd_mask)
        tl.store(v_out_ptr + out_base, vv, mask=hd_mask)

        inv_offs = pid_t * heads + h.to(tl.int64)
        tl.store(q_inv_ptr + inv_offs, qi, mask=h_mask)
        tl.store(k_inv_ptr + inv_offs, ki, mask=h_mask)

    @triton.jit(do_not_specialize=["total_tokens", "sequence", "num_chunks"])
    def _qkv_norm_rope_bwd_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_inv_ptr,
        k_inv_ptr,
        dqkv_ptr,
        part_qw_ptr,
        part_kw_ptr,
        total_tokens,
        sequence,
        num_chunks,
        stride_cs,
        stride_cd,
        stride_ss,
        stride_sd,
        heads: tl.constexpr,
        dim: tl.constexpr,
        rotary_dim: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NEED_QW: tl.constexpr,
        NEED_KW: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_c = tl.program_id(1).to(tl.int64)
        grid_h = tl.num_programs(0).to(tl.int64)

        h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        h_mask = h < heads
        d_mask = d < dim
        hd_mask = h_mask[:, None] & d_mask[None, :]

        half: tl.constexpr = rotary_dim // 2
        rot_mask_d = d < rotary_dim
        rot_mask_2d = h_mask[:, None] & rot_mask_d[None, :]
        partner_d = tl.where(rot_mask_d, tl.where(d < half, d + half, d - half), 0)

        h64 = h[:, None].to(tl.int64)
        d64 = d[None, :].to(tl.int64)
        pd64 = partner_d[None, :].to(tl.int64)
        row_stride: tl.constexpr = 3 * heads * dim
        out_dtype = dqkv_ptr.dtype.element_ty

        qw = tl.load(qw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)

        acc_dqw = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dkw = tl.zeros((BLOCK_D,), dtype=tl.float32)

        t_start = (pid_c * total_tokens) // num_chunks
        t_end = ((pid_c + 1) * total_tokens) // num_chunks

        t = t_start
        while t < t_end:
            s = t % sequence
            grad_base = (t * heads + h64) * dim
            qg = tl.load(dq_ptr + grad_base + d64, mask=hd_mask, other=0.0).to(tl.float32)
            kg = tl.load(dk_ptr + grad_base + d64, mask=hd_mask, other=0.0).to(tl.float32)
            vg = tl.load(dv_ptr + grad_base + d64, mask=hd_mask, other=0.0).to(out_dtype)

            qpg = tl.load(dq_ptr + grad_base + pd64, mask=rot_mask_2d, other=0.0).to(tl.float32)
            kpg = tl.load(dk_ptr + grad_base + pd64, mask=rot_mask_2d, other=0.0).to(tl.float32)

            cv = tl.load(cos_ptr + s * stride_cs + d.to(tl.int64) * stride_cd, mask=rot_mask_d, other=1.0).to(tl.float32)
            psv = tl.load(sin_ptr + s * stride_ss + partner_d.to(tl.int64) * stride_sd, mask=rot_mask_d, other=0.0).to(tl.float32)

            qrg = tl.where(d[None, :] < half, qg * cv[None, :] + qpg * psv[None, :], qg * cv[None, :] - qpg * psv[None, :])
            krg = tl.where(d[None, :] < half, kg * cv[None, :] + kpg * psv[None, :], kg * cv[None, :] - kpg * psv[None, :])
            qrg = tl.where(rot_mask_d[None, :], qrg, qg)
            krg = tl.where(rot_mask_d[None, :], krg, kg)

            qkv_base = t * row_stride
            q_ptrs = qkv_ptr + qkv_base + h64 * dim + d64
            k_ptrs = qkv_ptr + qkv_base + (heads + h64) * dim + d64
            qv = tl.load(q_ptrs, mask=hd_mask, other=0.0).to(tl.float32)
            kv = tl.load(k_ptrs, mask=hd_mask, other=0.0).to(tl.float32)

            inv_offs = t * heads + h.to(tl.int64)
            qi = tl.load(q_inv_ptr + inv_offs, mask=h_mask, other=0.0)
            ki = tl.load(k_inv_ptr + inv_offs, mask=h_mask, other=0.0)

            if NEED_QW:
                acc_dqw += tl.sum(tl.where(hd_mask, qrg * (qv * qi[:, None]), 0.0), axis=0)
            if NEED_KW:
                acc_dkw += tl.sum(tl.where(hd_mask, krg * (kv * ki[:, None]), 0.0), axis=0)

            qgn = qrg * qw[None, :]
            kgn = krg * kw[None, :]
            qdot = tl.sum(tl.where(hd_mask, qgn * qv, 0.0), axis=1)[:, None]
            kdot = tl.sum(tl.where(hd_mask, kgn * kv, 0.0), axis=1)[:, None]

            dq_raw = (qi[:, None] * qgn - qv * (qi[:, None] * qi[:, None] * qi[:, None] / dim) * qdot).to(out_dtype)
            dk_raw = (ki[:, None] * kgn - kv * (ki[:, None] * ki[:, None] * ki[:, None] / dim) * kdot).to(out_dtype)

            tl.store(dqkv_ptr + qkv_base + h64 * dim + d64, dq_raw, mask=hd_mask)
            tl.store(dqkv_ptr + qkv_base + (heads + h64) * dim + d64, dk_raw, mask=hd_mask)
            tl.store(dqkv_ptr + qkv_base + (2 * heads + h64) * dim + d64, vg, mask=hd_mask)
            t += 1

        cta_id = pid_c * grid_h + pid_h.to(tl.int64)
        if NEED_QW:
            tl.store(part_qw_ptr + cta_id * dim + d.to(tl.int64), acc_dqw, mask=d_mask)
        if NEED_KW:
            tl.store(part_kw_ptr + cta_id * dim + d.to(tl.int64), acc_dkw, mask=d_mask)


def _reference_qkv_norm_rope_fwd(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inner = heads * head_dim
    q_raw = qkv[..., :inner].unflatten(-1, (heads, head_dim))
    k_raw = qkv[..., inner : 2 * inner].unflatten(-1, (heads, head_dim))
    v_out = qkv[..., 2 * inner :].unflatten(-1, (heads, head_dim)).clone(memory_format=torch.contiguous_format)

    qf = q_raw.float()
    kf = k_raw.float()
    q_inv = torch.rsqrt((qf * qf).mean(dim=-1) + eps)
    k_inv = torch.rsqrt((kf * kf).mean(dim=-1) + eps)
    qn = (qf * q_inv.unsqueeze(-1) * qw.float()).to(qkv.dtype).float()
    kn = (kf * k_inv.unsqueeze(-1) * kw.float()).to(qkv.dtype).float()

    rot_dim = cos.shape[-1]
    cos_b = cos.float()[None, :, None, :]
    sin_b = sin.float()[None, :, None, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        r, p = x[..., :rot_dim], x[..., rot_dim:]
        first, second = r.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return torch.cat((r * cos_b + rotated * sin_b, p), dim=-1).to(qkv.dtype).contiguous()

    return _rot(qn), _rot(kn), v_out, q_inv.reshape(-1).contiguous(), k_inv.reshape(-1).contiguous()


def _reference_qkv_norm_rope_bwd(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_inv: torch.Tensor,
    k_inv: torch.Tensor,
    heads: int,
    head_dim: int,
    need_qw: bool,
    need_kw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq, _ = qkv.shape
    inner = heads * head_dim
    rot_dim = cos.shape[-1]
    half = rot_dim // 2
    cos_b = cos.float()[None, :, None, :]
    sin_b = sin.float()[None, :, None, :]

    def _rot_bwd(g: torch.Tensor) -> torch.Tensor:
        gf = g.float()
        gr, gp = gf[..., :rot_dim], gf[..., rot_dim:]
        g1, g2 = gr[..., :half], gr[..., half:]
        c1, c2 = cos_b[..., :half], cos_b[..., half:]
        s1, s2 = sin_b[..., :half], sin_b[..., half:]
        dx1 = g1 * c1 + g2 * s2
        dx2 = g2 * c2 - g1 * s1
        return torch.cat((dx1, dx2, gp), dim=-1)

    qrg = _rot_bwd(dq)
    krg = _rot_bwd(dk)

    qf = qkv[..., :inner].unflatten(-1, (heads, head_dim)).float()
    kf = qkv[..., inner : 2 * inner].unflatten(-1, (heads, head_dim)).float()
    qi = q_inv.view(batch, seq, heads, 1)
    ki = k_inv.view(batch, seq, heads, 1)

    qgn = qrg * qw.float()
    kgn = krg * kw.float()
    qdot = (qgn * qf).sum(dim=-1, keepdim=True)
    kdot = (kgn * kf).sum(dim=-1, keepdim=True)
    dq_raw = (qi * qgn - qf * (qi * qi * qi / head_dim) * qdot).to(qkv.dtype).flatten(-2, -1)
    dk_raw = (ki * kgn - kf * (ki * ki * ki / head_dim) * kdot).to(qkv.dtype).flatten(-2, -1)
    dv_flat = dv.to(qkv.dtype).flatten(-2, -1)
    dqkv = torch.cat((dq_raw, dk_raw, dv_flat), dim=-1).contiguous()

    dqw = (qrg * (qf * qi)).sum(dim=(0, 1, 2)).to(qw.dtype) if need_qw else qw.new_empty(0)
    dkw = (krg * (kf * ki)).sum(dim=(0, 1, 2)).to(kw.dtype) if need_kw else kw.new_empty(0)
    return dqkv, dqw, dkw


@torch.library.custom_op("h3_qkv_norm_rope::fwd", mutates_args=())
def _qkv_norm_rope_fwd_op(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq = _validate_common_op_inputs(qkv, qw, kw, cos, sin, heads, head_dim)
    total_tokens = batch * seq
    if not HAS_TRITON or qkv.device.type != "cuda" or total_tokens == 0:
        return _reference_qkv_norm_rope_fwd(qkv, qw, kw, cos, sin, heads, head_dim, eps)
    block_h, grid_h = _validate_cuda_launch_bounds(total_tokens, heads, head_dim)
    qkv_c = qkv.contiguous()
    qw_c = qw.contiguous()
    kw_c = kw.contiguous()
    cos_k = cos if cos.dtype in (torch.float32, torch.bfloat16, torch.float16) else cos.to(torch.float32)
    sin_k = sin if sin.dtype in (torch.float32, torch.bfloat16, torch.float16) else sin.to(torch.float32)

    q_out = torch.empty((batch, seq, heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    q_inv = torch.empty((total_tokens * heads,), device=qkv.device, dtype=torch.float32)
    k_inv = torch.empty_like(q_inv)

    block_d = triton.next_power_of_2(head_dim)
    grid = (total_tokens, grid_h)
    with torch.cuda.device(qkv.device):
        _qkv_norm_rope_fwd_kernel[grid](
            qkv_c,
            qw_c,
            kw_c,
            cos_k,
            sin_k,
            q_out,
            k_out,
            v_out,
            q_inv,
            k_inv,
            total_tokens,
            seq,
            cos_k.stride(0),
            cos_k.stride(1),
            sin_k.stride(0),
            sin_k.stride(1),
            heads=heads,
            dim=head_dim,
            rotary_dim=cos_k.shape[-1],
            eps=float(eps),
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return q_out, k_out, v_out, q_inv, k_inv


@_qkv_norm_rope_fwd_op.register_fake
def _qkv_norm_rope_fwd_fake(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq, _ = qkv.shape
    out_shape = (batch, seq, heads, head_dim)
    inv_shape = (batch * seq * heads,)
    return (
        qkv.new_empty(out_shape),
        qkv.new_empty(out_shape),
        qkv.new_empty(out_shape),
        qkv.new_empty(inv_shape, dtype=torch.float32),
        qkv.new_empty(inv_shape, dtype=torch.float32),
    )


@torch.library.custom_op("h3_qkv_norm_rope::bwd", mutates_args=())
def _qkv_norm_rope_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_inv: torch.Tensor,
    k_inv: torch.Tensor,
    heads: int,
    head_dim: int,
    need_qw: bool,
    need_kw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq = _validate_common_op_inputs(qkv, qw, kw, cos, sin, heads, head_dim)
    expected_grad = (batch, seq, heads, head_dim)
    for name, grad in (("dq", dq), ("dk", dk), ("dv", dv)):
        if grad.shape != expected_grad:
            raise ValueError(f"{name} must have shape {expected_grad}, got {tuple(grad.shape)}")
        if grad.device != qkv.device or not grad.is_floating_point():
            raise ValueError(f"{name} must be floating-point on {qkv.device}, got {grad.dtype} on {grad.device}")
    total_tokens = batch * seq
    expected_inv = (total_tokens * heads,)
    for name, inv in (("q_inv", q_inv), ("k_inv", k_inv)):
        if inv.shape != expected_inv:
            raise ValueError(f"{name} must have shape {expected_inv}, got {tuple(inv.shape)}")
        if inv.device != qkv.device or inv.dtype != torch.float32:
            raise ValueError(f"{name} must be float32 on {qkv.device}, got {inv.dtype} on {inv.device}")
    if not HAS_TRITON or qkv.device.type != "cuda" or total_tokens == 0:
        return _reference_qkv_norm_rope_bwd(dq, dk, dv, qkv, qw, kw, cos, sin, q_inv, k_inv, heads, head_dim, need_qw, need_kw)
    block_h, grid_h = _validate_cuda_launch_bounds(total_tokens, heads, head_dim)
    dq_c = dq.contiguous()
    dk_c = dk.contiguous()
    dv_c = dv.to(qkv.dtype).contiguous() if dv.dtype != qkv.dtype else dv.contiguous()
    qkv_c = qkv.contiguous()
    qw_c = qw.contiguous()
    kw_c = kw.contiguous()
    q_inv_c = q_inv.contiguous()
    k_inv_c = k_inv.contiguous()
    cos_k = cos if cos.dtype in (torch.float32, torch.bfloat16, torch.float16) else cos.to(torch.float32)
    sin_k = sin if sin.dtype in (torch.float32, torch.bfloat16, torch.float16) else sin.to(torch.float32)

    dqkv = torch.empty_like(qkv_c)
    block_d = triton.next_power_of_2(head_dim)
    num_chunks = min(total_tokens, _CUDA_MAX_BWD_CHUNKS)
    total_ctas = grid_h * num_chunks

    part_qw = (
        torch.empty((total_ctas, head_dim), device=qkv.device, dtype=torch.float32)
        if need_qw
        else qw.new_empty(1, dtype=torch.float32)
    )
    part_kw = (
        torch.empty((total_ctas, head_dim), device=qkv.device, dtype=torch.float32)
        if need_kw
        else kw.new_empty(1, dtype=torch.float32)
    )

    with torch.cuda.device(qkv.device):
        _qkv_norm_rope_bwd_kernel[(grid_h, num_chunks)](
            dq_c,
            dk_c,
            dv_c,
            qkv_c,
            qw_c,
            kw_c,
            cos_k,
            sin_k,
            q_inv_c,
            k_inv_c,
            dqkv,
            part_qw,
            part_kw,
            total_tokens,
            seq,
            num_chunks,
            cos_k.stride(0),
            cos_k.stride(1),
            sin_k.stride(0),
            sin_k.stride(1),
            heads=heads,
            dim=head_dim,
            rotary_dim=cos_k.shape[-1],
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            NEED_QW=need_qw,
            NEED_KW=need_kw,
            num_warps=4,
        )

    dqw = part_qw.sum(dim=0).to(qw.dtype) if need_qw else qw.new_empty(0)
    dkw = part_kw.sum(dim=0).to(kw.dtype) if need_kw else kw.new_empty(0)
    return dqkv, dqw, dkw


@_qkv_norm_rope_bwd_op.register_fake
def _qkv_norm_rope_bwd_fake(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_inv: torch.Tensor,
    k_inv: torch.Tensor,
    heads: int,
    head_dim: int,
    need_qw: bool,
    need_kw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dqw = qw.new_empty(qw.shape) if need_qw else qw.new_empty(0)
    dkw = kw.new_empty(kw.shape) if need_kw else kw.new_empty(0)
    return qkv.new_empty(qkv.shape), dqw, dkw


def _setup_context(ctx, inputs, output):
    qkv, qw, kw, cos, sin, heads, head_dim, _eps = inputs
    _q_out, _k_out, _v_out, q_inv, k_inv = output
    ctx.mark_non_differentiable(q_inv, k_inv)
    ctx.save_for_backward(qkv, qw, kw, cos, sin, q_inv, k_inv)
    ctx.heads = heads
    ctx.head_dim = head_dim


def _backward(ctx, dq, dk, dv, _dq_inv, _dk_inv):
    if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
        raise RuntimeError("h3_qkv_norm_rope::fwd does not support gradients for rotary cos/sin")
    qkv, qw, kw, cos, sin, q_inv, k_inv = ctx.saved_tensors
    batch, seq, _ = qkv.shape
    if dq is None:
        dq = qkv.new_zeros((batch, seq, ctx.heads, ctx.head_dim))
    if dk is None:
        dk = qkv.new_zeros((batch, seq, ctx.heads, ctx.head_dim))
    if dv is None:
        dv = qkv.new_zeros((batch, seq, ctx.heads, ctx.head_dim))
    need_qw = bool(ctx.needs_input_grad[1])
    need_kw = bool(ctx.needs_input_grad[2])
    dqkv, dqw, dkw = _qkv_norm_rope_bwd_op(
        dq, dk, dv, qkv, qw, kw, cos, sin, q_inv, k_inv, ctx.heads, ctx.head_dim, need_qw, need_kw
    )
    return (
        dqkv if ctx.needs_input_grad[0] else None,
        dqw if need_qw else None,
        dkw if need_kw else None,
        None,
        None,
        None,
        None,
        None,
    )


_qkv_norm_rope_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def try_fused_qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return contiguous ``(query, key, value)`` after fused Q/K RMSNorm + split RoPE, or ``None``."""
    global _LOGGED
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
    compiling = is_compiling()

    def _fallback(reason: str, *, unexpected: bool = False) -> None:
        if not compiling:
            record_fallback("qkv_norm_rope", reason, unexpected=unexpected)
        return None

    if not HAS_TRITON:
        return _fallback("no_triton", unexpected=qkv.device.type == "cuda")
    if qkv.device.type != "cuda":
        return _fallback("non_cuda")
    if qkv.ndim != 3 or qkv.shape[0] <= 0 or qkv.shape[1] <= 0 or heads <= 0:
        return _fallback("shape", unexpected=True)
    if qkv.shape[-1] != 3 * heads * head_dim:
        return _fallback("shape", unexpected=True)
    if qkv.dtype not in (torch.bfloat16, torch.float16):
        return _fallback("dtype", unexpected=True)
    if q_weight.dtype != qkv.dtype or k_weight.dtype != qkv.dtype:
        return _fallback("weight_dtype")
    if q_weight.ndim != 1 or k_weight.ndim != 1 or q_weight.shape[0] != head_dim or k_weight.shape[0] != head_dim:
        return _fallback("weight_shape", unexpected=True)
    if q_weight.device != qkv.device or k_weight.device != qkv.device:
        return _fallback("device", unexpected=True)
    if cos.device != qkv.device or sin.device != qkv.device:
        return _fallback("rope_device", unexpected=True)
    if not (cos.is_floating_point() and sin.is_floating_point()):
        return _fallback("rope_dtype", unexpected=True)
    if cos.requires_grad or sin.requires_grad:
        return _fallback("rope_grad")
    if head_dim <= 0 or head_dim > _CUDA_MAX_HEAD_DIM or (head_dim & (head_dim - 1)) != 0:
        return _fallback("head_dim", unexpected=True)
    total_tokens = qkv.shape[0] * qkv.shape[1]
    block_h = _compute_block_h(heads)
    grid_h = (heads + block_h - 1) // block_h
    if total_tokens > _CUDA_MAX_GRID_X or grid_h > _CUDA_MAX_GRID_Y:
        return _fallback("launch_bounds", unexpected=True)
    if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[0] != qkv.shape[1]:
        return _fallback("rope_shape", unexpected=True)
    rot_dim = cos.shape[-1]
    if rot_dim <= 0 or rot_dim > head_dim or (rot_dim % 2) != 0:
        return _fallback("rope_dim", unexpected=True)
    if cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return _fallback("rope_stride", unexpected=True)
    if not compiling and not _LOGGED:
        logger.info("MiniMax H3: using fused Triton QKV unpack + Q/K RMSNorm + split RoPE")
        _LOGGED = True
    q_out, k_out, v_out, _, _ = _qkv_norm_rope_fwd_op(qkv, q_weight, k_weight, cos, sin, heads, head_dim, float(eps))
    return q_out, k_out, v_out
