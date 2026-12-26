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
    if param.ndim != 2:
        return "not_2d"
    factored, use_first_moment = Adafactor._get_options(group, grad.shape)
    if not factored:
        return "not_factored"
    if use_first_moment:
        return "first_moment"
    if param.dtype != torch.bfloat16:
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
    if grad.stride(0) != param.stride(0) or grad.stride(1) != param.stride(1):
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
def adafactor_step_param_triton(self: Adafactor, param: Tensor, group: dict) -> None:
    if not _supports_triton_step(param, group):
        reason = _triton_step_rejection_reason(param, group)
        counts = getattr(self, "_adafactor_triton_fallback_reasons", None)
        if counts is None:
            counts = self._adafactor_triton_fallback_reasons = {}
        counts[reason] = counts.get(reason, 0) + 1
        adafactor_step_param(self, param, group)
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
    state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(device=param.device, dtype=torch.float32)
    state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(device=param.device, dtype=torch.float32)
    guard_enabled = bool(getattr(self, "_h3_nonfinite_grad_guard", True))
    step_device = None
    beta2 = None
    if guard_enabled:
        step_device = canonical_counter(state, device=param.device, live=True)
        seed_device = canonical_counter(state, "triton_sr_seed", device=param.device, live=True)
        seed = (seed_device + 1) & 0x7FFFFFFF
    else:
        for key in ("step", "triton_sr_seed"):
            canonical_counter(state, key, live=True)
            state.pop(f"_h3_{key}_device", None)
        state["step"] += 1
        beta2 = 1.0 - state["step"] ** group["decay_rate"]
        seed = state["triton_sr_seed"] = (state["triton_sr_seed"] + 1) & 0x7FFFFFFF
    loss_finite = getattr(self, "_h3_step_loss_finite", None)
    nonfinite_flag = _triton_matrix_step(
        param,
        param.grad,
        state["exp_avg_sq_row"],
        state["exp_avg_sq_col"],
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
