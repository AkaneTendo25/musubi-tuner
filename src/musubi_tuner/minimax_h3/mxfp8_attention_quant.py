"""Pinned block-32 MXFP8 quantization and scaled GEMM for H3 attention."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from musubi_tuner.minimax_h3.mxfp8_attention import _round128


def validate_scaled_mm_api() -> None:
    """Check the required public dtype, scaling and swizzle API before probing it."""
    try:
        if not callable(F.scaled_mm):
            raise TypeError("torch.nn.functional.scaled_mm is not callable")
        torch.float8_e4m3fn
        torch.float8_e8m0fnu
        F.ScalingType.BlockWise1x32
        F.SwizzleType.SWIZZLE_32_4_4
    except (AttributeError, TypeError) as exc:
        raise RuntimeError("MXFP8 attention requires PyTorch scaled_mm block-32 E4M3/E8M0 and 32_4_4 swizzle support") from exc


@triton.jit
def _quantize_mx32_kernel(
    src,
    q_out,
    scales_out,
    stride0: tl.constexpr,
    stride1: tl.constexpr,
    valid_rows,
    valid_cols,
    COLS: tl.constexpr,
    SCALE_BLOCKS: tl.constexpr,
    seed,
    STOCHASTIC: tl.constexpr,
    PAD_ROWS: tl.constexpr,
    PAD_COLS: tl.constexpr,
):
    # 8 rows x 4 adjacent groups of 32. The grid spans the padded output.
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    groups = tl.program_id(1) * 4 + tl.arange(0, 4)
    lanes = tl.arange(0, 32)
    rr = rows[:, None, None]
    cc = groups[None, :, None] * 32 + lanes[None, None, :]
    src_offset = rr.to(tl.int64) * stride0 + cc.to(tl.int64) * stride1
    # Keep every output store. A zero block follows the normal reduction
    # and writes E4M3 +0 and E8M0 exponent 0 (byte 127) in swizzled order.
    if PAD_COLS:
        mask = (rr < valid_rows) & (cc < valid_cols)
        v = tl.load(src + src_offset, mask=mask, other=0.0).to(tl.float32)
    elif PAD_ROWS:
        v = tl.load(src + src_offset, mask=rr < valid_rows, other=0.0).to(tl.float32)
    else:
        v = tl.load(src + src_offset).to(tl.float32)

    # Positive IEEE float bit patterns have the same ordering as their
    # magnitudes.  Integer reduction preserves BF16 subnormals even if the
    # GPU's float arithmetic flushes denormals.  Any NaN/Inf gets an E8M0
    # NaN scale so that a bad block is not silently changed into finite data.
    bits = v.to(tl.int32, bitcast=True)
    absbits = bits & 0x7FFFFFFF
    maxbits = tl.max(absbits, 2)
    biased = (maxbits >> 23) & 255
    mantissa = maxbits & 0x7FFFFF
    invalid = biased == 255

    # ceil(log2(amax / 448)): 448 = 1.75 * 2**8.  This is exact
    # for normalized FP32 maxima, including the 1.75 tie.  Restrict the
    # exponent to -126 so the reciprocal is finite and normal in FP32.
    exponent = biased - 127 - 8 + (mantissa > 0x600000).to(tl.int32)
    exponent = tl.maximum(exponent, -126)
    exponent = tl.minimum(exponent, 127)
    exponent = tl.where(maxbits == 0, 0, exponent)
    encoded_scale = tl.where(invalid, 255, exponent + 127).to(tl.uint8)
    reciprocal = tl.exp2((-exponent).to(tl.float32))
    norm = v * reciprocal[:, :, None]

    # Recover BF16 subnormals through integer mantissas, rather than relying
    # on an arithmetic operation whose FP32 input might be flushed to zero.
    component_exp = (absbits >> 23) & 255
    component_mant = absbits & 0x7FFFFF
    subnorm_mag = component_mant.to(tl.float32) * 1.1920928955078125e-7 * tl.exp2((-126 - exponent).to(tl.float32))[:, :, None]
    subnorm = tl.where(bits < 0, -subnorm_mag, subnorm_mag)
    norm = tl.where(component_exp == 0, subnorm, norm)
    norm = tl.where(invalid[:, :, None], float("nan"), norm)

    if STOCHASTIC:
        # E4M3FN spacings are 2**max(floor(log2(abs(v)))-3,-9).
        # A Bernoulli choice between adjacent levels is unbiased for finite
        # values up to the finite resolution of Philox/uniform FP32 draws.
        mag = tl.abs(norm)
        mag_bits = mag.to(tl.int32, bitcast=True)
        step_exp = tl.maximum(((mag_bits >> 23) & 255) - 127 - 3, -9)
        step = tl.exp2(step_exp.to(tl.float32))
        units = mag / step
        lower = tl.floor(units)
        logical_offset = (rr * COLS + cc).to(tl.uint32)
        u = tl.rand(seed, logical_offset)
        rounded = (lower + (u < units - lower).to(tl.float32)) * step
        rounded = tl.minimum(rounded, 448.0)
        norm = tl.where(norm < 0.0, -rounded, rounded)
    dst_offset = rr.to(tl.int64) * COLS + cc.to(tl.int64)
    tl.store(q_out + dst_offset, norm.to(tl.float8e4nv))

    # NVIDIA 32x4x4 scale swizzle; one 512-byte tile contains 128 rows
    # and 4 K-blocks.  This is an address calculation, not a data matmul.
    r = rows[:, None]
    s = groups[None, :]
    tile = (r // 128) * SCALE_BLOCKS + s // 4
    offset = tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + s % 4
    tl.store(scales_out + offset, encoded_scale)


def _check_matrix(x: torch.Tensor, name: str) -> None:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.device.type != "cuda" or min(x.shape) <= 0:
        raise ValueError(f"{name} must be a positive BF16 CUDA matrix")
    if _round128(x.shape[0]) * _round128(x.shape[1]) >= 1 << 32:
        raise ValueError(f"{name} exceeds the 32-bit per-element Philox counter space")


def _pack(
    x: torch.Tensor, *, transpose: bool = False, stochastic: bool = False, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack directly into 128-aligned E4M3FN and swizzled E8M0, zero-extending the input."""
    _check_matrix(x, "MXFP8 input")
    if transpose:
        x = x.transpose(0, 1)
    valid_rows, valid_cols = x.shape
    rows, cols = _round128(valid_rows), _round128(valid_cols)
    q = torch.empty((rows, cols), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, cols // 32), device=x.device, dtype=torch.uint8)
    with torch.cuda.device(x.device):
        _quantize_mx32_kernel[(rows // 8, cols // 128)](
            x,
            q,
            scales,
            x.stride(0),
            x.stride(1),
            valid_rows,
            valid_cols,
            cols,
            cols // 128,
            seed,
            stochastic,
            rows != valid_rows,
            cols != valid_cols,
            num_warps=4,
        )
    return q, scales.view(torch.float8_e8m0fnu)


def _mm(a: tuple[torch.Tensor, torch.Tensor], b_rows: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """A @ B.T; row-major qdata for each, block-32 scales for K."""
    aq, a_scale = a
    bq, b_scale = b_rows
    if aq.shape[1] != bq.shape[1]:
        raise ValueError("MXFP8 GEMM contraction mismatch")
    return F.scaled_mm(
        aq,
        bq.t(),
        scale_a=a_scale,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=b_scale,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
