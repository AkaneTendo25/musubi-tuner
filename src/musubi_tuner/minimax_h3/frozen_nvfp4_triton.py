"""Decode a contiguous NVFP4 payload with a single Triton kernel."""

import torch

from musubi_tuner.minimax_h3.perf_telemetry import record_fallback

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _decode_kernel(payload, output, N: tl.constexpr, PACKED_BYTES: tl.constexpr, BLOCK: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = index < N
        byte = tl.load(payload + 4 + index // 2, mask=mask, other=0).to(tl.uint32)
        code = tl.where(index % 2 == 0, byte >> 4, byte & 15)
        mag_code = code & 7
        magnitude = tl.where(
            mag_code == 0,
            0.0,
            tl.where(
                mag_code == 1,
                0.5,
                tl.where(
                    mag_code == 2,
                    1.0,
                    tl.where(
                        mag_code == 3,
                        1.5,
                        tl.where(mag_code == 4, 2.0, tl.where(mag_code == 5, 3.0, tl.where(mag_code == 6, 4.0, 6.0))),
                    ),
                ),
            ),
        )
        # Flip the IEEE sign bit to retain -0.0 for FP4 code 8.
        signed = (magnitude.to(tl.int32, bitcast=True) ^ ((code & 8).to(tl.int32) << 28)).to(tl.float32, bitcast=True)
        scale_bits = tl.load(payload + 4 + PACKED_BYTES + index // 16, mask=mask, other=0)
        scale = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        global_scale = tl.load(payload.to(tl.pointer_type(tl.float32)))
        # Preserve the reference's separate FP32 multiply, then final cast.
        scaled = scale * global_scale
        value = signed * scaled
        tl.store(output + index, value, mask=mask)


_FP8_TRITON_MIN_CAPABILITY = (8, 9)


def _supports_fp8_triton(device: torch.device) -> bool:
    """Return True if the CUDA device supports Triton tl.float8e4nv (SM89+)."""
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) >= _FP8_TRITON_MIN_CAPABILITY


def _can_decode_static(payload, rows, width, dtype) -> bool:
    """Trace-safe layout/device/shape checks (excludes runtime data_ptr alignment)."""
    if triton is None or not isinstance(payload, torch.Tensor):
        return False
    return not (
        payload.device.type != "cuda"
        or not _supports_fp8_triton(payload.device)
        or payload.dtype != torch.uint8
        or payload.ndim != 1
        or not payload.is_contiguous()
        or not isinstance(rows, int)
        or not isinstance(width, int)
        or rows <= 0
        or width <= 0
        or width % 16
        # Index arithmetic is int32, including the masked lanes in the last CTA.
        or rows * width > (1 << 31) - 1024
        or dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or payload.numel() != 4 + rows * width // 2 + rows * width // 16
    )


def _launch_decode_triton(payload: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    result = torch.empty((rows, width), device=payload.device, dtype=dtype)
    n = rows * width
    with torch.cuda.device(payload.device):
        _decode_kernel[(triton.cdiv(n, 1024),)](payload, result, n, n // 2, 1024, num_warps=4, enable_fp_fusion=False)
    return result


@torch.library.custom_op("h3_frozen_nvfp4::decode", mutates_args=())
def _decode_custom_op(payload: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    if _can_decode_static(payload, rows, width, dtype) and payload.data_ptr() % 16 == 0:
        return _launch_decode_triton(payload, rows, width, dtype)
    if triton is None:
        reason = "no_triton"
        unexpected = payload.device.type == "cuda"
    elif payload.device.type != "cuda":
        reason = "non_cuda"
        unexpected = False
    elif not _supports_fp8_triton(payload.device):
        reason = "unsupported_arch"
        unexpected = False
    else:
        reason = "layout_or_alignment"
        unexpected = True
    record_fallback("frozen_nvfp4_decode", reason, unexpected=unexpected)
    from musubi_tuner.minimax_h3.frozen_nvfp4 import _decode_weight_reference

    return _decode_weight_reference(payload, rows, width, dtype)


@_decode_custom_op.register_fake
def _decode_custom_op_fake(payload: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    return payload.new_empty((rows, width), dtype=dtype)


def can_decode(payload, rows, width, dtype):
    """Guard the supported aligned CUDA layout; unsupported cases use reference."""
    if not _can_decode_static(payload, rows, width, dtype):
        return False
    # Runtime alignment (data_ptr % 16) cannot be proven during Dynamo tracing;
    # decode_or_reference dispatches via _decode_custom_op to check it eagerly.
    if torch.compiler.is_compiling():
        return False
    return payload.data_ptr() % 16 == 0


def decode_or_reference(payload, rows, width, dtype, reference):
    if torch.compiler.is_compiling():
        if _can_decode_static(payload, rows, width, dtype):
            return _decode_custom_op(payload, rows, width, dtype)
        return reference(payload, rows, width, dtype)
    if not can_decode(payload, rows, width, dtype):
        if triton is None:
            reason = "no_triton"
            unexpected = isinstance(payload, torch.Tensor) and payload.device.type == "cuda"
        elif not isinstance(payload, torch.Tensor) or payload.device.type != "cuda":
            reason = "non_cuda"
            unexpected = False
        elif not _supports_fp8_triton(payload.device):
            reason = "unsupported_arch"
            unexpected = False
        else:
            reason = "layout_or_alignment"
            unexpected = True
        record_fallback("frozen_nvfp4_decode", reason, unexpected=unexpected)
        return reference(payload, rows, width, dtype)
    return _launch_decode_triton(payload, rows, width, dtype)
