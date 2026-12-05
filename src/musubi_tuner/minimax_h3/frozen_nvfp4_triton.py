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


def can_decode(payload, rows, width, dtype):
    """Guard the supported aligned CUDA layout; unsupported cases use reference."""
    if triton is None or not isinstance(payload, torch.Tensor):
        return False
    if (
        payload.device.type != "cuda"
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
    ):
        return False
    # data_ptr() is intentionally outside a Dynamo trace.  Until a trace-safe
    # integration is reviewed, keep compiled calls on the original decoder.
    if torch.compiler.is_compiling():
        return False
    return payload.data_ptr() % 16 == 0


def decode_or_reference(payload, rows, width, dtype, reference):
    if not can_decode(payload, rows, width, dtype):
        if not torch.compiler.is_compiling():
            if triton is None:
                reason = "no_triton"
                unexpected = isinstance(payload, torch.Tensor) and payload.device.type == "cuda"
            elif not isinstance(payload, torch.Tensor) or payload.device.type != "cuda":
                reason = "non_cuda"
                unexpected = False
            else:
                reason = "layout_or_alignment"
                unexpected = True
            record_fallback("frozen_nvfp4_decode", reason, unexpected=unexpected)
        return reference(payload, rows, width, dtype)
    result = torch.empty((rows, width), device=payload.device, dtype=dtype)
    n = rows * width
    with torch.cuda.device(payload.device):
        _decode_kernel[(triton.cdiv(n, 1024),)](payload, result, n, n // 2, 1024, num_warps=4, enable_fp_fusion=False)
    return result
