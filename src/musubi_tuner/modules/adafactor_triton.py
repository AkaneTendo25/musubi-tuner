"""Triton fast path for fused-backward Adafactor on dense BF16 matrices.

_row_col_sum_sq and _update_sum_sq use FP32 tl.atomic_add reductions.
Equal seeds reproduce stochastic rounding offsets, but floating-point
reduction order and therefore final weights need not be bit-exact.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from transformers import Adafactor

from musubi_tuner.modules.adafactor_fused import (
    adafactor_step_param,
    all_finite,
    canonical_counter,
    record_device_failure,
)


@triton.jit
def _finite(x):
    return tl.abs(x) < float("inf")


@triton.jit
def _row_col_sum_sq(
    grad_ptr,
    row_ptr,
    col_ptr,
    nonfinite_ptr,
    rows,
    cols,
    stride_row,
    stride_col,
    CHECK_FINITE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    if CHECK_FINITE:
        if tl.load(nonfinite_ptr) != 0:
            return
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    row_offsets = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_mask = row_offsets < rows
    col_mask = col_offsets < cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row_offsets[:, None] * stride_row + col_offsets[None, :] * stride_col
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad_sq = grad * grad
    row_part = tl.sum(grad_sq, axis=1)
    col_part = tl.sum(grad_sq, axis=0)
    if CHECK_FINITE:
        invalid = tl.sum((~(_finite(grad) & _finite(grad_sq))).to(tl.int32))
        invalid += tl.sum((~_finite(row_part)).to(tl.int32))
        invalid += tl.sum((~_finite(col_part)).to(tl.int32))
        if invalid > 0:
            tl.atomic_xchg(nonfinite_ptr, 1)
            return
    tl.atomic_add(row_ptr + row_offsets, row_part, mask=row_mask)
    tl.atomic_add(col_ptr + col_offsets, col_part, mask=col_mask)


@triton.jit
def _update_sum_sq(
    grad_ptr,
    row_factor_ptr,
    col_factor_ptr,
    update_sq_ptr,
    nonfinite_ptr,
    rows,
    cols,
    stride_row,
    stride_col,
    CHECK_FINITE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    if CHECK_FINITE:
        if tl.load(nonfinite_ptr) != 0:
            return
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    row_offsets = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_mask = row_offsets < rows
    col_mask = col_offsets < cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row_offsets[:, None] * stride_row + col_offsets[None, :] * stride_col
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    row_factor = tl.load(row_factor_ptr + row_offsets, mask=row_mask, other=0.0)
    col_factor = tl.load(col_factor_ptr + col_offsets, mask=col_mask, other=0.0)
    update = grad * row_factor[:, None] * col_factor[None, :]
    square = update * update
    partial = tl.sum(tl.where(mask, square, 0.0))
    if CHECK_FINITE:
        invalid = mask & ~(_finite(update) & _finite(square))
        if (tl.sum(invalid.to(tl.int32)) > 0) | (~_finite(partial)):
            tl.atomic_xchg(nonfinite_ptr, 1)
            return
    tl.atomic_add(update_sq_ptr, partial)


@triton.jit
def _apply_update(
    grad_ptr,
    param_ptr,
    row_factor_ptr,
    col_factor_ptr,
    clip_ptr,
    nonfinite_ptr,
    learning_rate,
    weight_decay_scale,
    seed_ptr,
    rows,
    cols,
    stride_row,
    stride_col,
    CHECK_FINITE: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    if CHECK_FINITE:
        if tl.load(nonfinite_ptr) != 0:
            return
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    row_offsets = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_mask = row_offsets < rows
    col_mask = col_offsets < cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row_offsets[:, None] * stride_row + col_offsets[None, :] * stride_col
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    param = tl.load(param_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    row_factor = tl.load(row_factor_ptr + row_offsets, mask=row_mask, other=0.0)
    col_factor = tl.load(col_factor_ptr + col_offsets, mask=col_mask, other=0.0)
    clip = tl.load(clip_ptr)
    update = grad * row_factor[:, None] * col_factor[None, :] / clip
    result = param - update * learning_rate - param * weight_decay_scale
    if CHECK_FINITE:
        valid = _finite(update) & _finite(result) & _finite(result.to(param_ptr.dtype.element_ty).to(tl.float32))
    if STOCHASTIC:
        if CHECK_FINITE:
            seed = tl.load(seed_ptr).to(tl.int32)
        else:
            seed = seed_ptr
        bits = result.to(tl.int32, bitcast=True)
        noise = (tl.randint(seed, offsets) & 0xFFFF).to(tl.int32)
        result = ((bits + noise) & -65536).to(tl.float32, bitcast=True)
    cast = result.to(param_ptr.dtype.element_ty)
    if CHECK_FINITE:
        valid = valid & _finite(result) & _finite(cast.to(tl.float32))
        if tl.sum((mask & ~valid).to(tl.int32)) > 0:
            tl.atomic_xchg(nonfinite_ptr, 1)
            return
    tl.store(param_ptr + offsets, cast, mask=mask)


@triton.jit
def _prepare_row_col_factors_kernel(
    row_state_ptr,
    col_state_ptr,
    row_sum_ptr,
    col_sum_ptr,
    next_row_ptr,
    next_col_ptr,
    row_factor_ptr,
    col_factor_ptr,
    update_sq_ptr,
    nonfinite_ptr,
    step_device_ptr,
    loss_finite_ptr,
    beta2_scalar,
    decay_rate,
    eps,
    rows,
    cols,
    CHECK_FINITE: tl.constexpr,
    USE_STEP_DEVICE: tl.constexpr,
    INPLACE_STATE: tl.constexpr,
    HAS_LOSS_FINITE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.store(update_sq_ptr, 0.0)
    if CHECK_FINITE:
        if HAS_LOSS_FINITE:
            if tl.load(loss_finite_ptr) == 0:
                tl.store(nonfinite_ptr, 1)
                return
        if tl.load(nonfinite_ptr) != 0:
            return
    if USE_STEP_DEVICE:
        step_f = tl.maximum(tl.load(step_device_ptr).to(tl.float32) + 1.0, 1.0)
        beta2 = 1.0 - tl.exp(decay_rate * tl.log(step_f))
    else:
        beta2 = beta2_scalar
    one_minus_beta2 = 1.0 - beta2
    inv_cols = 1.0 / cols
    inv_rows = 1.0 / rows
    lane = tl.arange(0, BLOCK)
    invalid = tl.zeros((), dtype=tl.int32)
    row_total = tl.zeros((), dtype=tl.float32)

    base = 0
    while base < rows:
        offs = base + lane
        mask = offs < rows
        rs = tl.load(row_state_ptr + offs, mask=mask, other=0.0)
        rsum = tl.load(row_sum_ptr + offs, mask=mask, other=0.0)
        nr = rs * beta2 + (rsum * inv_cols + eps) * one_minus_beta2
        if CHECK_FINITE:
            bad = mask & ~(_finite(rsum) & _finite(nr))
            invalid += tl.sum(bad.to(tl.int32))
        row_total += tl.sum(tl.where(mask, nr, 0.0))
        if INPLACE_STATE:
            tl.store(row_state_ptr + offs, nr, mask=mask)
        else:
            tl.store(next_row_ptr + offs, nr, mask=mask)
        base += BLOCK

    row_mean = row_total * inv_rows
    if CHECK_FINITE:
        invalid += (~_finite(row_mean) | (row_mean <= 0.0)).to(tl.int32)

    base = 0
    while base < rows:
        offs = base + lane
        mask = offs < rows
        if INPLACE_STATE:
            nr = tl.load(row_state_ptr + offs, mask=mask, other=1.0)
        else:
            nr = tl.load(next_row_ptr + offs, mask=mask, other=1.0)
        rf = tl.rsqrt(nr / row_mean)
        if CHECK_FINITE:
            bad = mask & ~_finite(rf)
            invalid += tl.sum(bad.to(tl.int32))
        tl.store(row_factor_ptr + offs, rf, mask=mask)
        base += BLOCK

    base = 0
    while base < cols:
        offs = base + lane
        mask = offs < cols
        cs = tl.load(col_state_ptr + offs, mask=mask, other=0.0)
        csum = tl.load(col_sum_ptr + offs, mask=mask, other=0.0)
        nc = cs * beta2 + (csum * inv_rows + eps) * one_minus_beta2
        cf = tl.rsqrt(nc)
        if CHECK_FINITE:
            bad = mask & ~(_finite(csum) & _finite(nc) & _finite(cf))
            invalid += tl.sum(bad.to(tl.int32))
        if INPLACE_STATE:
            tl.store(col_state_ptr + offs, nc, mask=mask)
        else:
            tl.store(next_col_ptr + offs, nc, mask=mask)
        tl.store(col_factor_ptr + offs, cf, mask=mask)
        base += BLOCK

    if CHECK_FINITE:
        if invalid > 0:
            tl.atomic_xchg(nonfinite_ptr, 1)


@triton.jit
def _apply_update_fused(
    grad_ptr,
    param_ptr,
    row_factor_ptr,
    col_factor_ptr,
    update_sq_ptr,
    nonfinite_ptr,
    inv_numel,
    inv_clip_threshold,
    learning_rate,
    weight_decay_scale,
    seed_ptr,
    rows,
    cols,
    stride_row,
    stride_col,
    CHECK_FINITE: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    SEED_IS_PTR: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    if CHECK_FINITE:
        if tl.load(nonfinite_ptr) != 0:
            return
    usq = tl.load(update_sq_ptr)
    clip = tl.maximum(tl.sqrt(usq * inv_numel) * inv_clip_threshold, 1.0)
    if CHECK_FINITE:
        if (~_finite(usq)) | (~_finite(clip)):
            tl.atomic_xchg(nonfinite_ptr, 1)
            return
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    row_offsets = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col_offsets = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_mask = row_offsets < rows
    col_mask = col_offsets < cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row_offsets[:, None] * stride_row + col_offsets[None, :] * stride_col
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    param = tl.load(param_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    row_factor = tl.load(row_factor_ptr + row_offsets, mask=row_mask, other=0.0)
    col_factor = tl.load(col_factor_ptr + col_offsets, mask=col_mask, other=0.0)
    update = grad * row_factor[:, None] * col_factor[None, :] / clip
    result = param - update * learning_rate - param * weight_decay_scale
    if CHECK_FINITE:
        valid = _finite(update) & _finite(result) & _finite(result.to(param_ptr.dtype.element_ty).to(tl.float32))
    if STOCHASTIC:
        if SEED_IS_PTR:
            seed = ((tl.load(seed_ptr) + 1) & 0x7FFFFFFF).to(tl.int32)
        else:
            seed = seed_ptr
        bits = result.to(tl.int32, bitcast=True)
        noise = (tl.randint(seed, offsets) & 0xFFFF).to(tl.int32)
        result = ((bits + noise) & -65536).to(tl.float32, bitcast=True)
    cast = result.to(param_ptr.dtype.element_ty)
    if CHECK_FINITE:
        valid = valid & _finite(result) & _finite(cast.to(tl.float32))
        if tl.sum((mask & ~valid).to(tl.int32)) > 0:
            tl.atomic_xchg(nonfinite_ptr, 1)
            return
    tl.store(param_ptr + offsets, cast, mask=mask)


@triton.jit
def _commit_2d_state_kernel(
    row_state_ptr,
    next_row_ptr,
    col_state_ptr,
    next_col_ptr,
    nonfinite_ptr,
    step_device_ptr,
    seed_device_ptr,
    skips_total_ptr,
    skips_step_ptr,
    failed_flag_ptr,
    rows,
    cols,
    HAS_STEP_DEVICE: tl.constexpr,
    HAS_SEED_DEVICE: tl.constexpr,
    HAS_FAILURE_BUFFERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(nonfinite_ptr) != 0:
        if HAS_FAILURE_BUFFERS:
            tl.store(skips_total_ptr, tl.load(skips_total_ptr) + 1)
            tl.store(skips_step_ptr, tl.load(skips_step_ptr) + 1)
            tl.store(failed_flag_ptr, tl.full((), 1, dtype=tl.uint8))
        return
    lane = tl.arange(0, BLOCK)
    base = 0
    while base < rows:
        offs = base + lane
        mask = offs < rows
        tl.store(row_state_ptr + offs, tl.load(next_row_ptr + offs, mask=mask, other=0.0), mask=mask)
        base += BLOCK
    base = 0
    while base < cols:
        offs = base + lane
        mask = offs < cols
        tl.store(col_state_ptr + offs, tl.load(next_col_ptr + offs, mask=mask, other=0.0), mask=mask)
        base += BLOCK
    if HAS_STEP_DEVICE:
        tl.store(step_device_ptr, tl.load(step_device_ptr) + 1)
    if HAS_SEED_DEVICE:
        tl.store(seed_device_ptr, (tl.load(seed_device_ptr) + 1) & 0x7FFFFFFF)


@triton.jit
def _adafactor_1d_step_kernel(
    param_ptr,
    grad_ptr,
    exp_avg_sq_ptr,
    step_device_ptr,
    seed_device_ptr,
    loss_finite_ptr,
    skips_total_ptr,
    skips_step_ptr,
    failed_flag_ptr,
    beta2_scalar,
    decay_rate,
    eps,
    inv_clip_threshold,
    learning_rate,
    weight_decay_scale,
    seed_scalar,
    numel,
    CHECK_FINITE: tl.constexpr,
    USE_STEP_DEVICE: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    HAS_LOSS_FINITE: tl.constexpr,
    HAS_SEED_DEVICE: tl.constexpr,
    HAS_FAILURE_BUFFERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if CHECK_FINITE and HAS_LOSS_FINITE:
        if tl.load(loss_finite_ptr) == 0:
            if HAS_FAILURE_BUFFERS:
                tl.store(skips_total_ptr, tl.load(skips_total_ptr) + 1)
                tl.store(skips_step_ptr, tl.load(skips_step_ptr) + 1)
                tl.store(failed_flag_ptr, tl.full((), 1, dtype=tl.uint8))
            return

    if USE_STEP_DEVICE:
        step_f = tl.maximum(tl.load(step_device_ptr).to(tl.float32) + 1.0, 1.0)
        beta2 = 1.0 - tl.exp(decay_rate * tl.log(step_f))
    else:
        beta2 = beta2_scalar
    one_minus_beta2 = 1.0 - beta2
    lane = tl.arange(0, BLOCK)
    invalid = tl.zeros((), dtype=tl.int32)
    upd_sq_sum = tl.zeros((), dtype=tl.float32)

    base = 0
    while base < numel:
        offs = base + lane
        mask = offs < numel
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(exp_avg_sq_ptr + offs, mask=mask, other=0.0)
        g_sq = g * g
        u_sq = g_sq + eps
        next_v = v * beta2 + u_sq * one_minus_beta2
        upd = g * tl.rsqrt(next_v)
        upd_sq = upd * upd
        upd_sq_sum += tl.sum(tl.where(mask, upd_sq, 0.0))
        if CHECK_FINITE:
            bad = mask & ~(_finite(g) & _finite(g_sq) & _finite(u_sq) & _finite(next_v) & _finite(upd) & _finite(upd_sq))
            invalid += tl.sum(bad.to(tl.int32))
        base += BLOCK

    clip = tl.maximum(tl.sqrt(upd_sq_sum / numel) * inv_clip_threshold, 1.0)
    if CHECK_FINITE:
        invalid += (~_finite(upd_sq_sum) | ~_finite(clip)).to(tl.int32)
        if invalid > 0:
            if HAS_FAILURE_BUFFERS:
                tl.store(skips_total_ptr, tl.load(skips_total_ptr) + 1)
                tl.store(skips_step_ptr, tl.load(skips_step_ptr) + 1)
                tl.store(failed_flag_ptr, tl.full((), 1, dtype=tl.uint8))
            return

    if STOCHASTIC:
        if HAS_SEED_DEVICE:
            seed = ((tl.load(seed_device_ptr) + 1) & 0x7FFFFFFF).to(tl.int32)
        else:
            seed = seed_scalar
    else:
        seed = 0

    if CHECK_FINITE:
        base = 0
        while base < numel:
            offs = base + lane
            mask = offs < numel
            g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(exp_avg_sq_ptr + offs, mask=mask, other=0.0)
            p = tl.load(param_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            next_v = v * beta2 + (g * g + eps) * one_minus_beta2
            upd = g * tl.rsqrt(next_v) / clip
            res = p - upd * learning_rate - p * weight_decay_scale
            valid = _finite(upd) & _finite(res) & _finite(res.to(param_ptr.dtype.element_ty).to(tl.float32))
            if STOCHASTIC:
                bits = res.to(tl.int32, bitcast=True)
                noise = (tl.randint(seed, offs) & 0xFFFF).to(tl.int32)
                res = ((bits + noise) & -65536).to(tl.float32, bitcast=True)
            cast = res.to(param_ptr.dtype.element_ty)
            valid = valid & _finite(res) & _finite(cast.to(tl.float32))
            invalid += tl.sum((mask & ~valid).to(tl.int32))
            base += BLOCK
        if invalid > 0:
            if HAS_FAILURE_BUFFERS:
                tl.store(skips_total_ptr, tl.load(skips_total_ptr) + 1)
                tl.store(skips_step_ptr, tl.load(skips_step_ptr) + 1)
                tl.store(failed_flag_ptr, tl.full((), 1, dtype=tl.uint8))
            return

    base = 0
    while base < numel:
        offs = base + lane
        mask = offs < numel
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(exp_avg_sq_ptr + offs, mask=mask, other=0.0)
        p = tl.load(param_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        next_v = v * beta2 + (g * g + eps) * one_minus_beta2
        upd = g * tl.rsqrt(next_v) / clip
        res = p - upd * learning_rate - p * weight_decay_scale
        if STOCHASTIC:
            bits = res.to(tl.int32, bitcast=True)
            noise = (tl.randint(seed, offs) & 0xFFFF).to(tl.int32)
            res = ((bits + noise) & -65536).to(tl.float32, bitcast=True)
        cast = res.to(param_ptr.dtype.element_ty)
        tl.store(exp_avg_sq_ptr + offs, next_v, mask=mask)
        tl.store(param_ptr + offs, cast, mask=mask)
        base += BLOCK

    if USE_STEP_DEVICE:
        tl.store(step_device_ptr, tl.load(step_device_ptr) + 1)
    if HAS_SEED_DEVICE:
        tl.store(seed_device_ptr, (tl.load(seed_device_ptr) + 1) & 0x7FFFFFFF)


_DUMMY_SCALARS: dict[tuple[int | None, torch.dtype], Tensor] = {}


def _dummy_scalar(device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (device.index, dtype)
    tensor = _DUMMY_SCALARS.get(key)
    if tensor is None or tensor.device != device:
        tensor = torch.empty((), device=device, dtype=dtype)
        _DUMMY_SCALARS[key] = tensor
    return tensor


def _ensure_device_failure_buffers(optimizer: Adafactor, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    skips_total = getattr(optimizer, "_h3_nonfinite_grad_skips_device", None)
    if skips_total is None or skips_total.device != device:
        skips_total = torch.zeros((), device=device, dtype=torch.int64)
        optimizer._h3_nonfinite_grad_skips_device = skips_total
    skips_step = getattr(optimizer, "_h3_step_nonfinite_skips_device", None)
    if skips_step is None or skips_step.device != device:
        skips_step = torch.zeros((), device=device, dtype=torch.int64)
        optimizer._h3_step_nonfinite_skips_device = skips_step
    failed_flag = getattr(optimizer, "_h3_step_failed_device", None)
    if failed_flag is None or failed_flag.device != device:
        failed_flag = torch.zeros((), device=device, dtype=torch.bool)
        optimizer._h3_step_failed_device = failed_flag
    return skips_total, skips_step, failed_flag


def _normalize_loss_finite_u8(loss_finite: Tensor | None, device: torch.device) -> Tensor | None:
    if not isinstance(loss_finite, Tensor):
        return None
    if loss_finite.device == device and loss_finite.dtype == torch.bool and loss_finite.ndim == 0:
        return loss_finite.view(torch.uint8)
    return loss_finite.to(device=device, dtype=torch.bool).all().reshape(()).view(torch.uint8)


@torch.no_grad()
def _triton_matrix_step_cuda(
    param: Tensor,
    grad: Tensor,
    row_state: Tensor,
    col_state: Tensor,
    *,
    beta2: float | None = None,
    eps: float,
    clip_threshold: float,
    learning_rate: float,
    weight_decay: float,
    seed: int | Tensor,
    check_finite: bool = True,
    step_device: Tensor | None = None,
    decay_rate: float = -0.8,
    loss_finite: Tensor | None = None,
    failure_buffers: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    rows, cols = param.shape
    stride_row, stride_col = param.stride()
    block_rows, block_cols = 32, 128
    grid = (triton.cdiv(rows, block_rows), triton.cdiv(cols, block_cols))
    row_sum = torch.zeros_like(row_state)
    col_sum = torch.zeros_like(col_state)
    nonfinite_flag = torch.zeros((), device=param.device, dtype=torch.int32)
    _row_col_sum_sq[grid](
        grad,
        row_sum,
        col_sum,
        nonfinite_flag,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    use_step_device = check_finite and step_device is not None
    inplace_state = not check_finite
    next_row = row_state if inplace_state else torch.empty_like(row_state)
    next_col = col_state if inplace_state else torch.empty_like(col_state)
    row_factor = torch.empty_like(row_state)
    col_factor = torch.empty_like(col_state)
    update_sq = torch.empty((), device=param.device, dtype=torch.float32)
    loss_u8 = _normalize_loss_finite_u8(loss_finite, param.device) if check_finite else None
    dummy_i64 = _dummy_scalar(param.device, torch.int64)
    dummy_u8 = _dummy_scalar(param.device, torch.uint8)
    _prepare_row_col_factors_kernel[(1,)](
        row_state,
        col_state,
        row_sum,
        col_sum,
        next_row,
        next_col,
        row_factor,
        col_factor,
        update_sq,
        nonfinite_flag,
        step_device if use_step_device else dummy_i64,
        loss_u8 if loss_u8 is not None else dummy_u8,
        0.0 if beta2 is None else float(beta2),
        float(decay_rate),
        float(eps),
        rows,
        cols,
        CHECK_FINITE=check_finite,
        USE_STEP_DEVICE=use_step_device,
        INPLACE_STATE=inplace_state,
        HAS_LOSS_FINITE=loss_u8 is not None,
        BLOCK=1024,
        num_warps=4,
    )
    _update_sum_sq[grid](
        grad,
        row_factor,
        col_factor,
        update_sq,
        nonfinite_flag,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    seed_is_ptr = isinstance(seed, Tensor)
    _apply_update_fused[grid](
        grad,
        param,
        row_factor,
        col_factor,
        update_sq,
        nonfinite_flag,
        1.0 / float(param.numel()),
        1.0 / float(clip_threshold),
        float(learning_rate),
        float(learning_rate * weight_decay),
        seed,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        STOCHASTIC=param.dtype == torch.bfloat16,
        SEED_IS_PTR=seed_is_ptr,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    if check_finite:
        has_fb = failure_buffers is not None
        skips_total = failure_buffers[0] if has_fb else dummy_i64
        skips_step = failure_buffers[1] if has_fb else dummy_i64
        failed_flag = failure_buffers[2].view(torch.uint8) if has_fb else dummy_u8
        _commit_2d_state_kernel[(1,)](
            row_state,
            next_row,
            col_state,
            next_col,
            nonfinite_flag,
            step_device if step_device is not None else dummy_i64,
            seed if seed_is_ptr else dummy_i64,
            skips_total,
            skips_step,
            failed_flag,
            rows,
            cols,
            HAS_STEP_DEVICE=step_device is not None,
            HAS_SEED_DEVICE=seed_is_ptr,
            HAS_FAILURE_BUFFERS=has_fb,
            BLOCK=1024,
            num_warps=4,
        )
    return nonfinite_flag


@torch.no_grad()
def _triton_matrix_step(
    param: Tensor,
    grad: Tensor,
    row_state: Tensor,
    col_state: Tensor,
    *,
    beta2: float | Tensor | None = None,
    eps: float,
    clip_threshold: float,
    learning_rate: float,
    weight_decay: float,
    seed: int | Tensor,
    check_finite: bool = True,
    step_device: Tensor | None = None,
    decay_rate: float = -0.8,
    loss_finite: Tensor | None = None,
) -> Tensor:
    rows, cols = param.shape
    stride_row, stride_col = param.stride()
    block_rows, block_cols = 32, 128
    grid = (triton.cdiv(rows, block_rows), triton.cdiv(cols, block_cols))
    row_sum = torch.zeros_like(row_state)
    col_sum = torch.zeros_like(col_state)
    if check_finite and loss_finite is not None:
        nonfinite_flag = (~loss_finite.to(device=param.device, dtype=torch.bool).reshape(())).to(torch.int32)
    else:
        nonfinite_flag = torch.zeros((), device=param.device, dtype=torch.int32)
    _row_col_sum_sq[grid](
        grad,
        row_sum,
        col_sum,
        nonfinite_flag,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    if check_finite:
        if step_device is not None:
            beta2 = 1.0 - (step_device + 1).clamp_min(1).float().pow(decay_rate)
        assert beta2 is not None
        next_row = row_state * beta2 + (row_sum / cols + eps) * (1.0 - beta2)
        next_col = col_state * beta2 + (col_sum / rows + eps) * (1.0 - beta2)
        if not isinstance(seed, Tensor):
            seed = torch.full((), seed, device=param.device, dtype=torch.int64)
    else:
        assert beta2 is not None
        next_row = row_state.mul_(beta2).add_(row_sum / cols + eps, alpha=1.0 - beta2)
        next_col = col_state.mul_(beta2).add_(col_sum / rows + eps, alpha=1.0 - beta2)
    row_mean = next_row.mean()
    row_factor = (next_row / row_mean).rsqrt()
    col_factor = next_col.rsqrt()
    if check_finite:
        valid = all_finite(row_sum, col_sum, next_row, next_col, row_mean, row_factor, col_factor)
        nonfinite_flag.bitwise_or_((~valid | (row_mean <= 0)).int())
    update_sq = torch.zeros((), device=param.device, dtype=torch.float32)
    _update_sum_sq[grid](
        grad,
        row_factor,
        col_factor,
        update_sq,
        nonfinite_flag,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    clip = torch.clamp((update_sq / param.numel()).sqrt() / clip_threshold, min=1.0)
    if check_finite:
        nonfinite_flag.bitwise_or_((~all_finite(update_sq, clip)).int())
    _apply_update[grid](
        grad,
        param,
        row_factor,
        col_factor,
        clip,
        nonfinite_flag,
        learning_rate,
        learning_rate * weight_decay,
        seed,
        rows,
        cols,
        stride_row,
        stride_col,
        CHECK_FINITE=check_finite,
        STOCHASTIC=param.dtype == torch.bfloat16,
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_cols,
    )
    if check_finite:
        accepted = nonfinite_flag == 0
        row_state.copy_(torch.where(accepted, next_row, row_state))
        col_state.copy_(torch.where(accepted, next_col, col_state))
        if step_device is not None:
            step_device.add_(accepted)
    return nonfinite_flag


def _triton_step_rejection_reason(param: Tensor, group: dict) -> str | None:
    grad = param.grad
    if grad is None:
        return "no_grad"
    if grad.is_sparse:
        return "sparse_grad"
    if param.numel() == 0:
        return "empty_param"
    if param.ndim not in (1, 2):
        return "not_2d"
    factored, use_first_moment = Adafactor._get_options(group, grad.shape)
    if param.ndim == 2 and not factored:
        return "not_factored"
    if param.ndim == 1 and factored:
        return "factored_1d"
    if use_first_moment:
        return "first_moment"
    if param.ndim == 2 and param.dtype != torch.bfloat16:
        return "not_bf16"
    if param.ndim == 1 and param.dtype not in (torch.bfloat16, torch.float32):
        return "not_bf16"
    if group.get("scale_parameter", True):
        return "scale_parameter"
    if group.get("relative_step", True):
        return "relative_step"
    if hasattr(param, "int_data"):
        return "quantized_param"
    if not param.is_contiguous():
        return "non_contiguous_param"
    if not grad.is_contiguous():
        return "non_contiguous_grad"
    if param.ndim == 2 and (grad.stride(0) != param.stride(0) or grad.stride(1) != param.stride(1)):
        return "stride_mismatch"
    if not param.is_cuda:
        return "not_cuda"
    return None


def _supports_triton_step(param: Tensor, group: dict) -> bool:
    return _triton_step_rejection_reason(param, group) is None


def triton_step_telemetry(optimizer, *, reset: bool = False) -> dict[str, object]:
    """Snapshot parameter dispatch counts, optionally starting a fresh interval."""
    reasons = dict(getattr(optimizer, "_adafactor_triton_fallback_reasons", {}))
    hits = getattr(optimizer, "_adafactor_triton_hits", 0)
    if reset:
        optimizer._adafactor_triton_hits = 0
        optimizer._adafactor_triton_fallback_reasons = {}
    return {"triton_hits": hits, "fallbacks": sum(reasons.values()), "fallback_reasons": reasons}


@torch.no_grad()
def _adafactor_step_1d_triton(self: Adafactor, param: Tensor, group: dict) -> None:
    state = self.state[param]
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg_sq"] = torch.zeros(param.shape, device=param.device, dtype=torch.float32)
        state["RMS"] = 0
    stochastic = param.dtype == torch.bfloat16
    if stochastic and "triton_sr_seed" not in state and "_h3_triton_sr_seed_device" not in state:
        parameter_index = self._adafactor_triton_parameter_indices[id(param)]
        state["triton_sr_seed"] = ((parameter_index + 1) * 2654435761) & 0x7FFFFFFF
    exp_avg_sq = state["exp_avg_sq"]
    if exp_avg_sq.device != param.device or exp_avg_sq.dtype != torch.float32:
        exp_avg_sq = exp_avg_sq.to(device=param.device, dtype=torch.float32)
        state["exp_avg_sq"] = exp_avg_sq
    guard_enabled = bool(getattr(self, "_h3_nonfinite_grad_guard", True))
    step_device = None
    seed_device = None
    seed_scalar = 0
    beta2 = 0.0
    if guard_enabled:
        step_device = canonical_counter(state, device=param.device, live=True)
        if stochastic:
            seed_device = canonical_counter(state, "triton_sr_seed", device=param.device, live=True)
    else:
        canonical_counter(state, "step", live=True)
        state.pop("_h3_step_device", None)
        state["step"] += 1
        beta2 = 1.0 - state["step"] ** group["decay_rate"]
        if stochastic:
            canonical_counter(state, "triton_sr_seed", live=True)
            state.pop("_h3_triton_sr_seed_device", None)
            seed_scalar = state["triton_sr_seed"] = (state["triton_sr_seed"] + 1) & 0x7FFFFFFF
    loss_u8 = _normalize_loss_finite_u8(getattr(self, "_h3_step_loss_finite", None), param.device) if guard_enabled else None
    failure_buffers = _ensure_device_failure_buffers(self, param.device) if guard_enabled else None
    dummy_i64 = _dummy_scalar(param.device, torch.int64)
    dummy_u8 = _dummy_scalar(param.device, torch.uint8)
    skips_total = failure_buffers[0] if failure_buffers is not None else dummy_i64
    skips_step = failure_buffers[1] if failure_buffers is not None else dummy_i64
    failed_flag = failure_buffers[2].view(torch.uint8) if failure_buffers is not None else dummy_u8
    lr = float(group["lr"])
    wd = float(group.get("weight_decay") or 0.0)
    with torch.cuda.device(param.device):
        _adafactor_1d_step_kernel[(1,)](
            param,
            param.grad,
            exp_avg_sq,
            step_device if step_device is not None else dummy_i64,
            seed_device if seed_device is not None else dummy_i64,
            loss_u8 if loss_u8 is not None else dummy_u8,
            skips_total,
            skips_step,
            failed_flag,
            float(beta2),
            float(group["decay_rate"]),
            float(group["eps"][0]),
            1.0 / float(group["clip_threshold"]),
            lr,
            lr * wd,
            int(seed_scalar),
            int(param.numel()),
            CHECK_FINITE=guard_enabled,
            USE_STEP_DEVICE=step_device is not None,
            STOCHASTIC=stochastic,
            HAS_LOSS_FINITE=loss_u8 is not None,
            HAS_SEED_DEVICE=seed_device is not None,
            HAS_FAILURE_BUFFERS=failure_buffers is not None,
            BLOCK=1024,
            num_warps=4,
        )
    self._adafactor_triton_hits = getattr(self, "_adafactor_triton_hits", 0) + 1
    if not guard_enabled:
        state["RMS"] = 0


@torch.no_grad()
def adafactor_step_param_triton(self: Adafactor, param: Tensor, group: dict) -> None:
    if not _supports_triton_step(param, group):
        reason = _triton_step_rejection_reason(param, group)
        counts = getattr(self, "_adafactor_triton_fallback_reasons", None)
        if counts is None:
            counts = self._adafactor_triton_fallback_reasons = {}
        counts[reason] = counts.get(reason, 0) + 1
        adafactor_step_param(self, param, group)
        return
    if param.ndim == 1:
        _adafactor_step_1d_triton(self, param, group)
        return
    state = self.state[param]
    if len(state) == 0:
        state["step"] = 0
        state["exp_avg_sq_row"] = torch.zeros(param.shape[0], device=param.device, dtype=torch.float32)
        state["exp_avg_sq_col"] = torch.zeros(param.shape[1], device=param.device, dtype=torch.float32)
        state["RMS"] = 0
    if "triton_sr_seed" not in state and "_h3_triton_sr_seed_device" not in state:
        parameter_index = self._adafactor_triton_parameter_indices[id(param)]
        state["triton_sr_seed"] = ((parameter_index + 1) * 2654435761) & 0x7FFFFFFF
    row_state = state["exp_avg_sq_row"]
    if row_state.device != param.device or row_state.dtype != torch.float32:
        row_state = row_state.to(device=param.device, dtype=torch.float32)
        state["exp_avg_sq_row"] = row_state
    col_state = state["exp_avg_sq_col"]
    if col_state.device != param.device or col_state.dtype != torch.float32:
        col_state = col_state.to(device=param.device, dtype=torch.float32)
        state["exp_avg_sq_col"] = col_state
    guard_enabled = bool(getattr(self, "_h3_nonfinite_grad_guard", True))
    step_device = None
    seed_device = None
    beta2 = None
    if guard_enabled:
        step_device = canonical_counter(state, device=param.device, live=True)
        seed_device = canonical_counter(state, "triton_sr_seed", device=param.device, live=True)
        seed = seed_device if param.is_cuda else (seed_device + 1) & 0x7FFFFFFF
    else:
        for key in ("step", "triton_sr_seed"):
            canonical_counter(state, key, live=True)
            state.pop(f"_h3_{key}_device", None)
        state["step"] += 1
        beta2 = 1.0 - state["step"] ** group["decay_rate"]
        seed = state["triton_sr_seed"] = (state["triton_sr_seed"] + 1) & 0x7FFFFFFF
    loss_finite = getattr(self, "_h3_step_loss_finite", None)
    if param.is_cuda:
        failure_buffers = _ensure_device_failure_buffers(self, param.device) if guard_enabled else None
        with torch.cuda.device(param.device):
            nonfinite_flag = _triton_matrix_step_cuda(
                param,
                param.grad,
                row_state,
                col_state,
                beta2=beta2,
                eps=float(group["eps"][0]),
                clip_threshold=float(group["clip_threshold"]),
                learning_rate=float(group["lr"]),
                weight_decay=float(group.get("weight_decay") or 0.0),
                seed=seed,
                check_finite=guard_enabled,
                step_device=step_device,
                decay_rate=float(group["decay_rate"]),
                loss_finite=loss_finite if isinstance(loss_finite, torch.Tensor) else None,
                failure_buffers=failure_buffers,
            )
        self._adafactor_triton_hits = getattr(self, "_adafactor_triton_hits", 0) + 1
        if guard_enabled:
            rms = state.get("RMS", 0)
            if isinstance(rms, torch.Tensor) or rms != 0:
                accepted = nonfinite_flag == 0
                rms = torch.as_tensor(rms, device=param.device)
                state["RMS"] = torch.where(accepted, torch.zeros_like(rms), rms)
        else:
            state["RMS"] = 0
        return
    nonfinite_flag = _triton_matrix_step(
        param,
        param.grad,
        row_state,
        col_state,
        beta2=beta2,
        eps=float(group["eps"][0]),
        clip_threshold=float(group["clip_threshold"]),
        learning_rate=float(group["lr"]),
        weight_decay=float(group.get("weight_decay") or 0.0),
        seed=seed,
        check_finite=guard_enabled,
        step_device=step_device,
        decay_rate=float(group["decay_rate"]),
        loss_finite=loss_finite if isinstance(loss_finite, torch.Tensor) else None,
    )
    self._adafactor_triton_hits = getattr(self, "_adafactor_triton_hits", 0) + 1
    if guard_enabled:
        accepted = nonfinite_flag == 0
        seed_device.copy_(torch.where(accepted, seed, seed_device))
        rms = state.get("RMS", 0)
        if isinstance(rms, torch.Tensor) or rms != 0:
            rms = torch.as_tensor(rms, device=param.device)
            state["RMS"] = torch.where(accepted, torch.zeros_like(rms), rms)
        record_device_failure(self, nonfinite_flag)
    else:
        state["RMS"] = 0


@torch.no_grad()
def adafactor_step_triton(self: Adafactor, closure=None):
    loss = closure() if closure is not None else None
    for group in self.param_groups:
        for param in group["params"]:
            adafactor_step_param_triton(self, param, group)
    return loss


def patch_adafactor_triton(optimizer: Adafactor) -> None:
    from musubi_tuner.training.h3_dense_state import install_adafactor_state_restore

    raw = getattr(optimizer, "optimizer", optimizer)
    install_adafactor_state_restore(raw)
    raw._adafactor_triton_hits = 0
    raw._adafactor_triton_fallback_reasons = {}
    parameter_indices = {}
    for group in raw.param_groups:
        for param in group["params"]:
            parameter_indices[id(param)] = len(parameter_indices)
    raw._adafactor_triton_parameter_indices = parameter_indices
    raw.step_param = adafactor_step_param_triton.__get__(raw)
    raw.step = adafactor_step_triton.__get__(raw)
    if optimizer is not raw:
        optimizer.step_param = raw.step_param
