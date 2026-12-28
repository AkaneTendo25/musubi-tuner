# Copyright (c) 2025-2026, IST Austria, developed by Erik Schultheis
# SPDX-License-Identifier: Apache-2.0
#
# Vendored from Quartet-II (github.com/IST-DASLab/Quartet-II) @5f2a47e8 with the
# h3-tuner current-stream port. Modifications relative to the port's
# python/quartet2/quant.py:
#   - native calls dispatch by exported symbol name through the ctypes
#     _native.native_call (no nanobind / DLPack / torch extension);
#   - M/N are passed explicitly to the native call (the nanobind binding read
#     them from tensor metadata);
#   - custom ops live in the isolated "h3nvfp4::*" namespace so this vendored
#     copy can coexist with an installed quartet2 package;
#   - the nanobind CudaArray/c_contig/dtype/shape argument checks are restored
#     as explicit boundary validation in each custom op (the ctypes ABI takes
#     raw pointers, so device/dtype/capacity errors would otherwise become
#     silent memory corruption). Structural and capacity checks run before the
#     device check so wrong inputs are rejected even on CPU-only hosts;
#   - seeds are validated int64 scalars passed by value: the upstream binding
#     dereferenced a CPU tensor on the host, which crashes when the tensor is
#     not on CPU (e.g. under a CUDA default device). When no seed is given the
#     draw is taken explicitly on the CPU default generator, preserving the
#     upstream single-draw CPU RNG consumption;
#   - group_transform_128_eden, dequant_tp_had_quant, quant_had_eden and
#     dequant_tp_had_eden are not vendored: they are not reachable from
#     Quartet_II_fn (the only entry point used by h3-tuner);
#   - signatures, mutates_args, allocation shapes, seed draws and assertions
#     are otherwise unchanged.
import operator
from collections import namedtuple
from enum import Enum

import torch

from ._native import native_call


def _bad(op: str, detail: str) -> RuntimeError:
    return RuntimeError(f"h3 nvfp4 {op}: {detail}")


def _check_alignment(value, alignment, name, op):
    if value.data_ptr() % alignment:
        raise ValueError(f"h3 nvfp4 {op}: {name} must be {alignment}-byte aligned")


def _aligned_input(value, alignment, name, op):
    """Keep contiguous aligned inputs zero-copy. contiguous() alone preserves sliced storage offsets."""
    if value.data_ptr() % alignment == 0:
        return value
    aligned = torch.empty_like(value, memory_format=torch.contiguous_format)
    _check_alignment(aligned, alignment, name, op)
    if value.is_cuda:
        value.record_stream(torch.cuda.current_stream(value.device))
    return aligned.copy_(value)


def _check_meta(value, name, op, *, dtype=None, dims=None, esize=None, alignment=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"h3 nvfp4 {op}: {name} must be a torch.Tensor")
    if dtype is not None and value.dtype != dtype:
        raise _bad(op, f"{name} must be {dtype}, got {value.dtype}")
    if dims is not None and value.dim() != dims:
        raise _bad(op, f"{name} must be {dims}-D, got {value.dim()}-D")
    if esize is not None and value.element_size() != esize:
        raise _bad(op, f"{name} must be an 8-bit type, got {value.dtype}")
    if not value.is_contiguous():
        raise _bad(op, f"{name} must be contiguous")
    if alignment is not None:
        _check_alignment(value, alignment, name, op)


def _check_extent(rows, cols, op, *, transpose=None):
    if not (0 < rows < 2**31 and 0 < cols < 2**31):
        raise _bad(op, "dimensions must be positive int32 values")
    if transpose is None:
        if rows * cols // (8 * 256) >= 2**31:
            raise _bad(op, "quantization exceeds CUDA grid.x limit")
    else:
        if not transpose and rows * cols // 128 > 2**31:
            raise _bad(op, "flattened TMA dimension exceeds signed coordinate range")
        if (cols if transpose else rows) // 64 > 65535:
            raise _bad(op, "scale conversion exceeds CUDA grid.y limit")


def _check_cuda(pairs, op):
    for name, value in pairs:
        if not value.is_cuda:
            raise _bad(op, f"{name} must be a CUDA tensor, got {value.device}")


def _check_no_overlap(outputs, op):
    spans = [(name, tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()) for name, tensor in outputs]
    for i, (left_name, left_start, left_end) in enumerate(spans):
        for right_name, right_start, right_end in spans[i + 1 :]:
            if left_start and right_start and left_start < right_end and right_start < left_end:
                raise _bad(op, f"{left_name} must not alias {right_name}")


def _check_quant_layout(op, o, s, t, x, amax):
    """Validation of four_six_fp4_binding / rtn_fp4_binding / eden_fp4_binding."""
    _check_meta(x, "x", op, dtype=torch.bfloat16, dims=2)
    _check_meta(o, "o", op, dims=2, esize=1, alignment=4)
    _check_meta(s, "s", op, esize=1)
    _check_meta(t, "t", op, dtype=torch.float32, dims=0, alignment=4)
    _check_meta(amax, "amax", op, dtype=torch.float32)
    if amax.numel() == 0:
        raise _bad(op, "amax must contain at least one value")
    if x.shape[0] % 128 != 0 or x.shape[1] % 128 != 0:
        raise _bad(op, "x rows and cols must be divisible by 128")
    _check_extent(*x.shape, op)
    if o.shape[0] != x.shape[0] or o.numel() * 2 != x.numel():
        raise _bad(op, f"o must pack ({x.shape[0]}, {x.shape[1] // 2}) fp4 values, got {tuple(o.shape)}")
    if s.numel() * 16 != x.numel():
        raise _bad(op, f"s must hold {x.numel() // 16} group scales, got {s.numel()}")
    _check_no_overlap((("o", o), ("s", s), ("t", t)), op)
    if t.data_ptr() == amax.data_ptr():
        raise _bad(op, "t must not alias amax")
    _check_cuda((("x", x), ("o", o), ("s", s), ("t", t), ("amax", amax)), op)
    return _aligned_input(x, 16, "x", op), _aligned_input(amax, 4, "amax", op)


def _check_quant_layout_padded(op, o, s, t, x, amax):
    """Validation of zero-copy row-padded four_six_fp4_padded."""
    _check_meta(x, "x", op, dtype=torch.bfloat16, dims=2)
    _check_meta(o, "o", op, dims=2, esize=1, alignment=4)
    _check_meta(s, "s", op, esize=1)
    _check_meta(t, "t", op, dtype=torch.float32, dims=0, alignment=4)
    _check_meta(amax, "amax", op, dtype=torch.float32)
    if amax.numel() == 0:
        raise _bad(op, "amax must contain at least one value")
    padded_rows = o.shape[0]
    valid_rows, cols = x.shape
    if padded_rows <= 0 or padded_rows % 128 != 0 or cols % 128 != 0:
        raise _bad(op, "o rows and x cols must be positive multiples of 128")
    if not (0 < valid_rows <= padded_rows):
        raise _bad(op, f"x rows ({valid_rows}) must be in [1, {padded_rows}]")
    _check_extent(padded_rows, cols, op)
    if tuple(o.shape) != (padded_rows, cols // 2):
        raise _bad(op, f"o must pack ({padded_rows}, {cols // 2}) fp4 values, got {tuple(o.shape)}")
    if s.numel() * 16 != padded_rows * cols:
        raise _bad(op, f"s must hold {padded_rows * cols // 16} group scales, got {s.numel()}")
    _check_no_overlap((("o", o), ("s", s), ("t", t)), op)
    if t.data_ptr() == amax.data_ptr():
        raise _bad(op, "t must not alias amax")
    _check_cuda((("x", x), ("o", o), ("s", s), ("t", t), ("amax", amax)), op)
    return _aligned_input(x, 16, "x", op), _aligned_input(amax, 4, "amax", op)


def _check_rht_outputs(o, s, t, scratch, max_scale, op):
    """Caller-owned buffers cannot be copied. FP4/FP8 stores use int2, scratch loads int4."""
    _check_meta(o, "o", op, dtype=torch.uint8, dims=2, alignment=8)
    _check_meta(s, "s", op, dims=2, esize=1, alignment=8)
    _check_meta(t, "t", op, dtype=torch.float32, dims=0, alignment=4)
    _check_meta(scratch, "scratch_scales", op, dtype=torch.bfloat16, dims=1, alignment=16)
    _check_meta(max_scale, "scratch_max", op, dtype=torch.uint32, dims=0, alignment=4)
    _check_no_overlap((("o", o), ("s", s), ("t", t), ("scratch_scales", scratch), ("scratch_max", max_scale)), op)


def _check_rht_eden_layout(o, s, t, scratch, max_scale, h, x, transpose):
    """Validation of rht_128_eden_binding."""
    op = "rht128_eden"
    _check_meta(x, "x", op, dtype=torch.bfloat16, dims=2)
    _check_meta(h, "h", op, dtype=torch.bfloat16)
    _check_rht_outputs(o, s, t, scratch, max_scale, op)
    if x.shape[0] % 128 != 0 or x.shape[1] % 128 != 0:
        raise _bad(op, "x rows and cols must be divisible by 128")
    _check_extent(*x.shape, op, transpose=transpose)
    if h.numel() != 16 * 16 * 8:
        raise _bad(op, f"h must hold the 16x128 hadamard slice, got {h.numel()} elements")
    if transpose:
        want_o, want_s = (x.shape[1], x.shape[0] // 2), (x.shape[1], x.shape[0] // 16)
    else:
        want_o, want_s = (x.shape[0], x.shape[1] // 2), (x.shape[0], x.shape[1] // 16)
    if tuple(o.shape) != want_o:
        raise _bad(op, f"o must have shape {want_o}, got {tuple(o.shape)}")
    if tuple(s.shape) != want_s:
        raise _bad(op, f"s must have shape {want_s}, got {tuple(s.shape)}")
    if scratch.numel() != x.numel() // 16:
        raise _bad(op, f"scratch_scales must hold {x.numel() // 16} elements, got {scratch.numel()}")
    _check_cuda((("x", x), ("h", h), ("o", o), ("s", s), ("t", t), ("scratch_scales", scratch), ("scratch_max", max_scale)), op)
    return _aligned_input(h, 16, "h", op), _aligned_input(x, 16, "x", op)


def _check_rht_eden_layout_padded(o, s, t, scratch, max_scale, h, x, transpose):
    """Validation of zero-copy row-padded rht128_eden_padded."""
    if transpose:
        return _check_rht_eden_layout(o, s, t, scratch, max_scale, h, x, transpose)
    op = "rht128_eden_padded"
    _check_meta(x, "x", op, dtype=torch.bfloat16, dims=2)
    _check_meta(h, "h", op, dtype=torch.bfloat16)
    _check_rht_outputs(o, s, t, scratch, max_scale, op)
    padded_rows = o.shape[0]
    valid_rows, cols = x.shape
    if padded_rows <= 0 or padded_rows % 128 != 0 or cols % 128 != 0:
        raise _bad(op, "o rows and x cols must be positive multiples of 128")
    if not (0 < valid_rows <= padded_rows):
        raise _bad(op, f"x rows ({valid_rows}) must be in [1, {padded_rows}]")
    _check_extent(padded_rows, cols, op, transpose=False)
    if h.numel() != 16 * 16 * 8:
        raise _bad(op, f"h must hold the 16x128 hadamard slice, got {h.numel()} elements")
    want_o, want_s = (padded_rows, cols // 2), (padded_rows, cols // 16)
    if tuple(o.shape) != want_o:
        raise _bad(op, f"o must have shape {want_o}, got {tuple(o.shape)}")
    if tuple(s.shape) != want_s:
        raise _bad(op, f"s must have shape {want_s}, got {tuple(s.shape)}")
    if scratch.numel() != padded_rows * cols // 16:
        raise _bad(op, f"scratch_scales must hold {padded_rows * cols // 16} elements, got {scratch.numel()}")
    _check_cuda((("x", x), ("h", h), ("o", o), ("s", s), ("t", t), ("scratch_scales", scratch), ("scratch_max", max_scale)), op)
    return _aligned_input(h, 16, "h", op), _aligned_input(x, 16, "x", op)


def _check_rht_requant_layout(o, s, t, scratch, max_scale, h, x, x_scales, x_tensor_scale):
    """Validation of rht128_requant_binding."""
    op = "rht128_requant"
    _check_meta(x, "x", op, dtype=torch.uint8, dims=2)
    _check_meta(h, "h", op, dtype=torch.bfloat16)
    _check_rht_outputs(o, s, t, scratch, max_scale, op)
    _check_meta(x_scales, "x_group_scales", op, dims=2, esize=1)
    _check_meta(x_tensor_scale, "x_tensor_scale", op, dtype=torch.float32, dims=0)
    if x.shape[0] % 128 != 0 or x.shape[1] % 64 != 0:
        raise _bad(op, "x rows must be divisible by 128 and packed cols by 64")
    _check_extent(x.shape[0], x.shape[1] * 2, op, transpose=True)
    if h.numel() != 16 * 16 * 8:
        raise _bad(op, f"h must hold the 16x128 hadamard slice, got {h.numel()} elements")
    if tuple(o.shape) != (x.shape[1] * 2, x.shape[0] // 2):
        raise _bad(op, f"o must have shape {(x.shape[1] * 2, x.shape[0] // 2)}, got {tuple(o.shape)}")
    if tuple(s.shape) != (x.shape[1] * 2, x.shape[0] // 16):
        raise _bad(op, f"s must have shape {(x.shape[1] * 2, x.shape[0] // 16)}, got {tuple(s.shape)}")
    if tuple(x_scales.shape) != (x.shape[0], x.shape[1] // 8):
        raise _bad(op, f"x_group_scales must have shape {(x.shape[0], x.shape[1] // 8)}, got {tuple(x_scales.shape)}")
    if scratch.numel() != x.numel() // 8:
        raise _bad(op, f"scratch_scales must hold {x.numel() // 8} elements, got {scratch.numel()}")
    _check_cuda(
        (
            ("x", x),
            ("h", h),
            ("o", o),
            ("s", s),
            ("t", t),
            ("x_group_scales", x_scales),
            ("x_tensor_scale", x_tensor_scale),
            ("scratch_scales", scratch),
            ("scratch_max", max_scale),
        ),
        op,
    )
    return (
        _aligned_input(h, 16, "h", op),
        _aligned_input(x, 16, "x", op),
        _aligned_input(x_scales, 4, "x_group_scales", op),
        _aligned_input(x_tensor_scale, 4, "x_tensor_scale", op),
    )


def _resolve_seed(seed, op):
    """Return a by-value int64 seed.

    A missing seed is drawn once from the CPU default generator (identical RNG
    consumption to the upstream draw, which the nanobind binding required to be
    a CPU int64 scalar). A provided seed may be a python int or the upstream
    CPU int64 scalar tensor; everything else is rejected before it can reach a
    host dereference.
    """
    if seed is None:
        return int(torch.randint(0, 2**32, (), dtype=torch.int64, device="cpu").item())
    if isinstance(seed, torch.Tensor):
        if seed.dtype != torch.int64 or seed.dim() != 0 or seed.device.type != "cpu":
            raise _bad(op, "seed must be a CPU int64 scalar tensor or an int")
        return int(seed.item())
    try:
        value = operator.index(seed)
    except TypeError:
        raise TypeError(f"h3 nvfp4 {op}: seed must be an int or a CPU int64 scalar tensor")
    if not -(1 << 63) <= value <= (1 << 63) - 1:
        raise _bad(op, f"seed must fit in int64, got {value}")
    return value


# torch-compile compatible wrapping
@torch.library.custom_op("h3nvfp4::four_six", mutates_args=("o", "s", "t"))
def _four_six_fp4_op(
    o: torch.Tensor, s: torch.Tensor, t: torch.Tensor, x: torch.Tensor, amax: torch.Tensor, scale_override: float
) -> None:
    x, amax = _check_quant_layout("four_six", o, s, t, x, amax)
    native_call("four_six_fp4", o, s.view(torch.uint8), t, x.detach(), amax, scale_override, x.shape[0], x.shape[1])


@torch.library.custom_op("h3nvfp4::four_six_padded", mutates_args=("o", "s", "t"))
def _four_six_fp4_padded_op(
    o: torch.Tensor, s: torch.Tensor, t: torch.Tensor, x: torch.Tensor, amax: torch.Tensor, scale_override: float
) -> None:
    x, amax = _check_quant_layout_padded("four_six_padded", o, s, t, x, amax)
    native_call(
        "four_six_fp4_padded",
        o,
        s.view(torch.uint8),
        t,
        x.detach(),
        amax,
        scale_override,
        o.shape[0],
        x.shape[0],
        x.shape[1],
    )


@torch.library.custom_op("h3nvfp4::rtn", mutates_args=("o", "s", "t"))
def _rtn_fp4_op(
    o: torch.Tensor, s: torch.Tensor, t: torch.Tensor, x: torch.Tensor, amax: torch.Tensor, scale_override: float
) -> None:
    x, amax = _check_quant_layout("rtn", o, s, t, x, amax)
    native_call("rtn_fp4", o, s.view(torch.uint8), t, x.detach(), amax, scale_override, x.shape[0], x.shape[1])


@torch.library.custom_op("h3nvfp4::eden", mutates_args=("o", "s", "t"))
def _eden_fp4_op(
    o: torch.Tensor, s: torch.Tensor, t: torch.Tensor, x: torch.Tensor, amax: torch.Tensor, scale_override: float, seed: int
) -> None:
    x, amax = _check_quant_layout("eden", o, s, t, x, amax)
    native_call("eden_fp4", o, s.view(torch.uint8), t, x.detach(), amax, scale_override, seed, x.shape[0], x.shape[1])


@torch.library.custom_op("h3nvfp4::rht128_eden", mutates_args=("o", "s", "t", "scratch_scales", "scratch_max"))
def _transform_rht128_eden(
    o: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    scratch_scales: torch.Tensor,
    scratch_max: torch.Tensor,
    h: torch.Tensor,
    x: torch.Tensor,
    seed: int,
    fp4_max: float,
    fp8_max: float,
    transpose: bool,
) -> None:
    h, x = _check_rht_eden_layout(o, s, t, scratch_scales, scratch_max, h, x, transpose)
    native_call(
        "rht128_eden",
        o,
        s.view(torch.uint8),
        t,
        scratch_scales,
        scratch_max,
        h,
        x.detach(),
        seed,
        x.shape[0],
        x.shape[1],
        fp4_max=fp4_max,
        fp8_max=fp8_max,
        transpose=transpose,
    )


@torch.library.custom_op("h3nvfp4::rht128_eden_padded", mutates_args=("o", "s", "t", "scratch_scales", "scratch_max"))
def _transform_rht128_eden_padded(
    o: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    scratch_scales: torch.Tensor,
    scratch_max: torch.Tensor,
    h: torch.Tensor,
    x: torch.Tensor,
    seed: int,
    fp4_max: float,
    fp8_max: float,
    transpose: bool,
) -> None:
    h, x = _check_rht_eden_layout_padded(o, s, t, scratch_scales, scratch_max, h, x, transpose)
    padded_rows = x.shape[0] if transpose else o.shape[0]
    native_call(
        "rht128_eden_padded",
        o,
        s.view(torch.uint8),
        t,
        scratch_scales,
        scratch_max,
        h,
        x.detach(),
        seed,
        padded_rows,
        x.shape[0],
        x.shape[1],
        fp4_max=fp4_max,
        fp8_max=fp8_max,
        transpose=transpose,
    )


@torch.library.custom_op("h3nvfp4::had128_requant", mutates_args=("o", "s", "t", "scratch_scales", "scratch_max"))
def _rht128_requant(
    o: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    scratch_scales: torch.Tensor,
    scratch_max: torch.Tensor,
    h: torch.Tensor,
    x: torch.Tensor,
    x_group_scales: torch.Tensor,
    x_tensor_scale: torch.Tensor,
    seed: int,
    fp4_max: float,
    fp8_max: float,
) -> None:
    h, x, x_group_scales, x_tensor_scale = _check_rht_requant_layout(
        o, s, t, scratch_scales, scratch_max, h, x, x_group_scales, x_tensor_scale
    )
    native_call(
        "rht128_requant",
        o,
        s.view(torch.uint8),
        t,
        scratch_scales,
        scratch_max,
        h,
        x,
        x_group_scales,
        x_tensor_scale,
        seed,
        x.shape[0],
        x.shape[1] * 2,
        fp4_max=fp4_max,
        fp8_max=fp8_max,
    )


NVFP4Quant = namedtuple("NVFP4Quant", ["fp4", "micro_scales", "tensor_scale"])


class NVFP4QuantMode(Enum):
    RNE = 0
    FOUR_SIX = 1
    EDEN = 2


def quant_fp4(
    x, *, scale_override: float, amax: torch.Tensor = None, mode=NVFP4QuantMode.RNE, seed=None, pad_rows: bool = False
) -> NVFP4Quant:
    """Copy misaligned read-only inputs (16-byte x, 4-byte amax) before vector loads."""
    assert x.dtype == torch.bfloat16
    assert x.is_cuda
    assert x.is_contiguous()
    assert x.shape[1] % 128 == 0
    use_padded = pad_rows and (x.shape[0] % 128 != 0)
    if use_padded:
        if mode != NVFP4QuantMode.FOUR_SIX:
            raise ValueError("pad_rows=True is only supported for NVFP4QuantMode.FOUR_SIX")
        out_rows = ((x.shape[0] + 127) // 128) * 128
    else:
        assert x.shape[0] % 128 == 0
        out_rows = x.shape[0]

    q = torch.empty((out_rows, x.shape[1] // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((out_rows, x.shape[1] // 16), device=x.device, dtype=torch.float8_e4m3fn)

    if amax is None:
        amax = torch.max(torch.abs(x)).to(torch.float32)
    else:
        assert amax.dtype == torch.float32
    global_scale = torch.empty((), device=x.device, dtype=torch.float32)
    if mode == NVFP4QuantMode.FOUR_SIX:
        if use_padded:
            _four_six_fp4_padded_op(q, s, global_scale, x, amax, scale_override)
        else:
            _four_six_fp4_op(q, s, global_scale, x, amax, scale_override)
    elif mode == NVFP4QuantMode.RNE:
        _rtn_fp4_op(q, s, global_scale, x, amax, scale_override)
    elif mode == NVFP4QuantMode.EDEN:
        assert seed is not None
        _eden_fp4_op(q, s, global_scale, x, amax, scale_override, _resolve_seed(seed, "eden"))
    else:
        raise ValueError(f"Unknown NVFP4QuantMode: {mode}")

    return NVFP4Quant(q, s, global_scale)


def rht128_quant_eden(
    *,
    out: torch.Tensor = None,
    group_scales: torch.Tensor = None,
    tensor_scale: torch.Tensor = None,
    scratch_scales: torch.Tensor = None,
    scratch_amax: torch.Tensor = None,
    h: torch.Tensor,
    x: torch.Tensor,
    seed=None,
    scale_override: float = 1.0,
    transpose: bool = False,
    pad_rows: bool = False,
):
    """
    Transforms tensor `x` using `h` as `x h^t`, and converts the result to nvfp4.

    Misaligned x/h inputs are copied to 16-byte boundaries. Preallocated out and
    group_scales require 8-byte alignment, scratch_scales 16 bytes, and scalars 4 bytes.

    :param out: Target tensor to place the fp4 values. Will be allocated if not provided
    :param group_scales: Target tensor to place the fp8 group scales. Will be allocated if not provided
    :param tensor_scale: Target scalar to place the fp32 tensor scale. Will be allocated if not provided
    :param scratch_scales: Scratch tensor to use for intermediate bf16 group scales. Will be allocated if not provided.
    :param scratch_amax: Scratch tensor to use for intermediate abs-max values (size 1). Will be allocated if not provided.
    :param h: The top 16x128 slice of a 128x128 hadamard matrix. The rest of the matrix is generated from this through
        Sylvester's construction, except that rows are reordered as implemented in the kernel.
    :param x: input
    :param seed: seed to use for deterministic stochastic rounding (int or CPU int64 scalar tensor).
    :param scale_override: Modulate the scaling factor to use when converting to fp4.
    :param transpose: transpose `x` before transforming
    :param pad_rows: zero-pad non-multiple-of-128 rows in hardware TMA without copying `x` (transpose=False only)
    :return: (out, group_scales, tensor_scale)
    """
    seed = _resolve_seed(seed, "rht128_eden")

    assert x.dim() == 2
    assert x.dtype == torch.bfloat16
    assert x.is_cuda
    assert x.is_contiguous()
    assert x.shape[1] % 128 == 0
    use_padded = pad_rows and (x.shape[0] % 128 != 0)
    if use_padded:
        if transpose:
            raise ValueError("pad_rows=True is only supported when transpose=False")
        rows = ((x.shape[0] + 127) // 128) * 128
        cols = x.shape[1]
    else:
        assert x.shape[0] % 128 == 0
        rows, cols = x.shape
        if transpose:
            rows, cols = cols, rows

    assert h.dtype == torch.bfloat16
    assert h.is_cuda
    assert h.is_contiguous()
    assert h.numel() == 16 * 128

    if out is None:
        out = torch.empty((rows, cols // 2), dtype=torch.uint8, device=x.device)
    else:
        out = out.view(-1, out.shape[-1])

    if group_scales is None:
        group_scales = torch.empty((rows, cols // 16), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        group_scales = group_scales.view(-1, group_scales.shape[-1])

    if tensor_scale is None:
        tensor_scale = torch.empty((), device=x.device, dtype=torch.float32)

    if scratch_scales is None:
        scratch_scales = torch.empty((rows * cols // 16), device=x.device, dtype=torch.bfloat16)
    if scratch_amax is None:
        scratch_amax = torch.empty((), device=x.device, dtype=torch.uint32)

    op = _transform_rht128_eden_padded if use_padded else _transform_rht128_eden
    op(
        out,
        group_scales,
        tensor_scale,
        scratch_scales,
        scratch_amax,
        h,
        x,
        seed,
        fp4_max=6.0 / scale_override,
        fp8_max=256.0,
        transpose=transpose,
    )

    group_scales = group_scales.reshape(rows, cols // 16)

    return NVFP4Quant(out, group_scales, tensor_scale)


def rht128_requant(
    *,
    out: torch.Tensor = None,
    group_scales: torch.Tensor = None,
    tensor_scale: torch.Tensor = None,
    scratch_scales: torch.Tensor = None,
    scratch_amax: torch.Tensor = None,
    h: torch.Tensor,
    x: torch.Tensor,
    x_group_scales: torch.Tensor,
    x_tensor_scale: torch.Tensor,
    seed=None,
    scale_override: float = 1.0,
):
    """
    Transforms tensor `x` using `h` as `x^t h^t`, and converts the result to nvfp4.
    `x` is given as a nvfp4-quantized tensor.

    :param out: Target tensor to place the fp4 values. Will be allocated if not provided
    :param group_scales: Target tensor to place the fp8 group scales. Will be allocated if not provided
    :param tensor_scale: Target scalar to place the fp32 tensor scale. Will be allocated if not provided
    :param scratch_scales: Scratch tensor to use for intermediate bf16 group scales. Will be allocated if not provided.
    :param scratch_amax: Scratch tensor to use for intermediate abs-max values (size 1). Will be allocated if not provided.
    :param h: The top 16x128 slice of a 128x128 hadamard matrix. The rest of the matrix is generated from this through
        Sylvester's construction, except that rows are reordered as implemented in the kernel.
    :param x: fp4 quants for input `x`
    :param x_group_scales: group scales for `x`
    :param x_tensor_scale: tensor scale for `x`
    :param seed: seed to use for deterministic stochastic rounding (int or CPU int64 scalar tensor).
    :param scale_override: Modulate the scaling factor to use when converting to fp4.
    :return: (out, group_scales, tensor_scale)

    Misaligned inputs are copied (16 bytes for x/h, 4 for input scales).
    Preallocated out and group_scales require 8-byte alignment, scratch_scales
    16 bytes, and scalars 4 bytes.
    """
    seed = _resolve_seed(seed, "rht128_requant")

    assert x.dim() == 2
    rows, cols = x.shape
    rows, cols = 2 * cols, rows  # transpose and take into account 2 vals per element

    assert x.dtype == torch.uint8
    assert x.is_cuda
    assert x.is_contiguous()
    assert x.shape[0] % 128 == 0
    assert x.shape[1] % 64 == 0
    assert x_group_scales.dtype == torch.float8_e4m3fn
    assert x_group_scales.shape[0] == x.shape[0]
    assert x_group_scales.shape[1] == x.shape[1] // 8
    assert x_group_scales.is_cuda
    assert x_group_scales.is_contiguous()
    assert x_tensor_scale.dim() == 0
    assert x_tensor_scale.dtype == torch.float32

    assert h.dtype == torch.bfloat16
    assert h.is_cuda
    assert h.is_contiguous()
    assert h.numel() == 16 * 128

    if out is None:
        out = torch.empty((rows, cols // 2), dtype=torch.uint8, device=x.device)
    else:
        out = out.view(-1, out.shape[-1])

    if group_scales is None:
        group_scales = torch.empty((rows, cols // 16), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        group_scales = group_scales.view(-1, group_scales.shape[-1])

    if tensor_scale is None:
        tensor_scale = torch.empty((), device=x.device, dtype=torch.float32)

    if scratch_scales is None:
        scratch_scales = torch.empty((rows * cols // 16), device=x.device, dtype=torch.bfloat16)

    if scratch_amax is None:
        scratch_amax = torch.empty((), device=x.device, dtype=torch.uint32)

    _rht128_requant(
        out,
        group_scales.view(torch.uint8),
        tensor_scale,
        scratch_scales,
        scratch_amax,
        h,
        x,
        x_group_scales.view(torch.uint8),
        x_tensor_scale,
        seed,
        fp4_max=6.0 / scale_override,
        fp8_max=256.0,
    )

    group_scales = group_scales.reshape(rows, cols // 16)

    return NVFP4Quant(out, group_scales, tensor_scale)
