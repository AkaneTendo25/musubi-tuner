"""Native Blackwell W4A4 / MXFP8 compute kernels for frozen NVFP4 LoRA projections."""

from __future__ import annotations

import logging
import torch
from torch.nn import functional as F

from musubi_tuner.minimax_h3.comfy_quant import swizzle_nvfp4_scales, unswizzle_nvfp4_scales
from musubi_tuner.minimax_h3.perf_telemetry import record_fallback

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

FROZEN_NVFP4_COMPUTE_MODES = ("bf16", "mxfp8", "w4a4_mxfp8", "w4a4")
_BLOCK = 16
_NATIVE_ALIGN = 128
_W4A4_BACKWARD_SCALE_OVERRIDE = (17.0 / 16.0) * 0.93
_W4A4_STREAM_STATE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Generator, torch.Generator]] = {}


def validate_compute_mode(compute_mode: str) -> str:
    if compute_mode not in FROZEN_NVFP4_COMPUTE_MODES:
        raise ValueError(f"unsupported --h3_frozen_nvfp4_compute={compute_mode!r}; expected one of {FROZEN_NVFP4_COMPUTE_MODES}")
    return compute_mode


def uses_native_payload(compute_mode: str) -> bool:
    validate_compute_mode(compute_mode)
    return compute_mode != "bf16"


def preflight_frozen_nvfp4_compute(compute_mode: str, device: torch.device | str | None = None) -> None:
    """Verify hardware and PyTorch scaled_mm support before loading a checkpoint."""
    validate_compute_mode(compute_mode)
    if compute_mode == "bf16":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"--h3_frozen_nvfp4_compute {compute_mode} requires a CUDA GPU (SM100+/SM120+)")
    dev = torch.device("cuda") if device is None else torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(f"--h3_frozen_nvfp4_compute {compute_mode} requires a CUDA device, got {dev}")
    major, minor = torch.cuda.get_device_capability(dev)
    if major < 10:
        raise RuntimeError(f"--h3_frozen_nvfp4_compute {compute_mode} requires Blackwell SM100+/SM120+, got SM{major}{minor}")
    if compute_mode in ("mxfp8", "w4a4_mxfp8"):
        from musubi_tuner.minimax_h3.mxfp8_attention_quant import validate_scaled_mm_api

        validate_scaled_mm_api()
    if compute_mode in ("w4a4", "w4a4_mxfp8"):
        try:
            torch.float4_e2m1fn_x2
            torch.float8_e4m3fn
            F.ScalingType.BlockWise1x16
            F.ScalingType.TensorWise
            F.SwizzleType.SWIZZLE_32_4_4
        except AttributeError as exc:
            raise RuntimeError(f"--h3_frozen_nvfp4_compute {compute_mode} requires PyTorch NVFP4 scaled_mm support") from exc
        # Trigger native extension / module import check early so broken nvcc fails fast.
        from musubi_tuner.minimax_h3.nvfp4.linear import _fp4_mm  # noqa: F401
        from musubi_tuner.minimax_h3.nvfp4.quant import quant_fp4  # noqa: F401


def _round128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _check_native_dims(rows: int, width: int) -> None:
    if rows <= 0 or width <= 0 or rows % _NATIVE_ALIGN != 0 or width % _NATIVE_ALIGN != 0:
        raise ValueError(f"native frozen NVFP4 compute requires rows and width divisible by {_NATIVE_ALIGN}, got ({rows}, {width})")


def _split_native_payload(payload: torch.Tensor, rows: int, width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice a 256-byte-aligned native payload into (w_fp4, w_scales_swizzled, w_global_scale)."""
    _check_native_dims(rows, width)
    packed_bytes = rows * width // 2
    scale_bytes = rows * width // _BLOCK
    if payload.dtype != torch.uint8 or payload.ndim != 1 or payload.numel() != packed_bytes + scale_bytes + 4:
        raise ValueError("invalid native frozen NVFP4 payload")
    if (
        not payload.is_contiguous()
        or payload.storage_offset() % 4 != 0
        or (payload.device.type == "cuda" and payload.data_ptr() % 16 != 0)
        or (payload.device.type != "cuda" and payload.data_ptr() % 4 != 0)
    ):
        payload = payload.clone()
    w_fp4 = payload[:packed_bytes].view(rows, width // 2)
    w_scales = payload[packed_bytes : packed_bytes + scale_bytes].view(torch.float8_e4m3fn).view(rows, width // _BLOCK)
    w_global_scale = payload[packed_bytes + scale_bytes :].view(torch.float32).reshape(())
    return w_fp4, w_scales, w_global_scale


@torch.no_grad()
def convert_comfy_payload_to_native(payload: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """Convert a comfy_quant [scale4 | hi/lo packed | row-major scales] payload to native Blackwell layout."""
    _check_native_dims(rows, width)
    packed_bytes = rows * width // 2
    scale_bytes = rows * width // _BLOCK
    if payload.dtype != torch.uint8 or payload.ndim != 1 or payload.numel() != 4 + packed_bytes + scale_bytes:
        raise ValueError("invalid comfy frozen NVFP4 payload")
    if not payload.is_contiguous():
        payload = payload.contiguous()
    global_scale = payload[:4]
    packed_hilo = payload[4 : 4 + packed_bytes]
    packed_lohi = ((packed_hilo & 0x0F) << 4) | (packed_hilo >> 4)
    scales_rm = payload[4 + packed_bytes :].view(rows, width // _BLOCK)
    scales_swizzled = swizzle_nvfp4_scales(scales_rm).view(torch.uint8).reshape(-1)
    return torch.cat((packed_lohi, scales_swizzled, global_scale))


@torch.no_grad()
def pack_weight_native(weight: torch.Tensor) -> torch.Tensor:
    """Pack a 2D weight into native Blackwell layout: [w_fp4_lohi | swizzled_scales | global_scale_f32]."""
    if weight.ndim != 2:
        raise ValueError("frozen NVFP4 requires a 2D weight")
    rows, width = weight.shape
    _check_native_dims(rows, width)
    if weight.device.type == "cuda" and torch.cuda.get_device_capability(weight.device)[0] >= 10:
        from musubi_tuner.minimax_h3.nvfp4.quant import NVFP4QuantMode, quant_fp4

        w_bf16 = weight.to(torch.bfloat16).contiguous()
        amax = w_bf16.abs().max().to(torch.float32).clamp_min(1e-12)
        q = quant_fp4(w_bf16, amax=amax, scale_override=1.0, mode=NVFP4QuantMode.FOUR_SIX)
        return torch.cat(
            (
                q.fp4.reshape(-1),
                q.micro_scales.view(torch.uint8).reshape(-1),
                q.tensor_scale.reshape(1).view(torch.uint8),
            )
        )
    # CPU / non-Blackwell fallback: exact reference packing converted to native layout.
    from musubi_tuner.minimax_h3.frozen_nvfp4 import pack_weight

    return convert_comfy_payload_to_native(pack_weight(weight), rows, width)


def decode_native_weight_reference(payload: torch.Tensor, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Pure-PyTorch reference decoder for native Blackwell NVFP4 payloads."""
    w_fp4, w_scales, w_global_scale = _split_native_payload(payload, rows, width)
    scales_rm = unswizzle_nvfp4_scales(w_scales, rows, width // _BLOCK).float()
    gscale = w_global_scale.float()
    values = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=payload.device, dtype=torch.float32)
    codes = torch.stack((w_fp4 & 15, w_fp4 >> 4), dim=-1).reshape(rows, width)
    magnitude = values[(codes & 7).long()]
    signed = magnitude * torch.where((codes & 8) != 0, -1.0, 1.0)
    decoded = signed.view(rows, width // _BLOCK, _BLOCK) * (scales_rm * gscale).unsqueeze(-1)
    return decoded.reshape(rows, width).to(dtype)


# ---------------------------------------------------------------------------
# Fused Triton NVFP4 -> MXFP8 decoders (forward & transposed backward)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _e2m1_decode_f32(code):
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
                        tl.where(
                            mag_code == 4,
                            2.0,
                            tl.where(mag_code == 5, 3.0, tl.where(mag_code == 6, 4.0, 6.0)),
                        ),
                    ),
                ),
            ),
        )
        return (magnitude.to(tl.int32, bitcast=True) ^ ((code & 8).to(tl.int32) << 28)).to(tl.float32, bitcast=True)

    @triton.jit
    def _quantize_block32_mxfp8(v):
        """Quantize [R, G, 32] float32 values into (e4m3fn, e8m0_uint8)."""
        bits = v.to(tl.int32, bitcast=True)
        absbits = bits & 0x7FFFFFFF
        maxbits = tl.max(absbits, 2)
        biased = (maxbits >> 23) & 255
        mantissa = maxbits & 0x7FFFFF
        invalid = biased == 255

        exponent = biased - 127 - 8 + (mantissa > 0x600000).to(tl.int32)
        exponent = tl.maximum(exponent, -126)
        exponent = tl.minimum(exponent, 127)
        exponent = tl.where(maxbits == 0, 0, exponent)
        encoded_scale = tl.where(invalid, 255, exponent + 127).to(tl.uint8)
        reciprocal = tl.exp2((-exponent).to(tl.float32))
        norm = v * reciprocal[:, :, None]

        component_exp = (absbits >> 23) & 255
        component_mant = absbits & 0x7FFFFF
        subnorm_mag = component_mant.to(tl.float32) * 1.1920928955078125e-7 * tl.exp2((-126 - exponent).to(tl.float32))[:, :, None]
        subnorm = tl.where(bits < 0, -subnorm_mag, subnorm_mag)
        norm = tl.where(component_exp == 0, subnorm, norm)
        norm = tl.where(invalid[:, :, None], float("nan"), norm)
        return norm.to(tl.float8e4nv), encoded_scale

    @triton.jit
    def _decode_nvfp4_to_mxfp8_kernel(
        packed_ptr,
        nv_scales_ptr,
        gscale_ptr,
        q_out_ptr,
        mx_scales_out_ptr,
        WIDTH: tl.constexpr,
        NV_SCALE_BLOCKS: tl.constexpr,
        MX_SCALE_BLOCKS: tl.constexpr,
    ):
        # 8 rows x 4 MXFP8 groups of 32 cols = 8x128 tile.
        rows = tl.program_id(0) * 8 + tl.arange(0, 8)
        groups = tl.program_id(1) * 4 + tl.arange(0, 4)
        lanes = tl.arange(0, 32)
        rr = rows[:, None, None]
        cc = groups[None, :, None] * 32 + lanes[None, None, :]

        packed_off = rr.to(tl.int64) * (WIDTH // 2) + (cc >> 1).to(tl.int64)
        byte = tl.load(packed_ptr + packed_off).to(tl.uint32)
        code = tl.where((lanes[None, None, :] & 1) == 0, byte & 15, byte >> 4)
        signed = _e2m1_decode_f32(code)

        s_nv = groups[None, :, None] * 2 + (lanes[None, None, :] >> 4)
        nv_tile = (rr // 128) * NV_SCALE_BLOCKS + (s_nv // 4)
        nv_off = nv_tile * 512 + (rr % 32) * 16 + ((rr % 128) // 32) * 4 + (s_nv % 4)
        nv_scale = tl.load(nv_scales_ptr + nv_off.to(tl.int64)).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        gscale = tl.load(gscale_ptr)
        v = signed * (nv_scale * gscale)

        q_val, encoded_scale = _quantize_block32_mxfp8(v)
        dst_off = rr.to(tl.int64) * WIDTH + cc.to(tl.int64)
        tl.store(q_out_ptr + dst_off, q_val)

        r = rows[:, None]
        s = groups[None, :]
        mx_tile = (r // 128) * MX_SCALE_BLOCKS + (s // 4)
        mx_off = mx_tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (s % 4)
        tl.store(mx_scales_out_ptr + mx_off.to(tl.int64), encoded_scale)

    @triton.jit
    def _decode_nvfp4_to_mxfp8_transposed_kernel(
        packed_ptr,
        nv_scales_ptr,
        gscale_ptr,
        q_out_ptr,
        mx_scales_out_ptr,
        N_ROWS: tl.constexpr,
        K_WIDTH: tl.constexpr,
        NV_SCALE_BLOCKS: tl.constexpr,
        MX_SCALE_BLOCKS: tl.constexpr,
    ):
        # Decode W[n, k] (128x32 tile) -> transpose -> MXFP8 W^T[k, n] (32x128 tile).
        k_idx = tl.program_id(0) * 32 + tl.arange(0, 32)
        n_idx = tl.program_id(1) * 128 + tl.arange(0, 128)
        nn = n_idx[:, None]
        kk = k_idx[None, :]

        packed_off = nn.to(tl.int64) * (K_WIDTH // 2) + (kk >> 1).to(tl.int64)
        byte = tl.load(packed_ptr + packed_off).to(tl.uint32)
        code = tl.where((kk & 1) == 0, byte & 15, byte >> 4)
        signed = _e2m1_decode_f32(code)

        s_nv = kk >> 4
        nv_tile = (nn // 128) * NV_SCALE_BLOCKS + (s_nv // 4)
        nv_off = nv_tile * 512 + (nn % 32) * 16 + ((nn % 128) // 32) * 4 + (s_nv % 4)
        nv_scale = tl.load(nv_scales_ptr + nv_off.to(tl.int64)).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        gscale = tl.load(gscale_ptr)
        v_nk = signed * (nv_scale * gscale)

        v = tl.reshape(tl.trans(v_nk), (32, 4, 32))
        q_val, encoded_scale = _quantize_block32_mxfp8(v)
        q_tile = tl.reshape(q_val, (32, 128))
        dst_off = k_idx[:, None].to(tl.int64) * N_ROWS + n_idx[None, :].to(tl.int64)
        tl.store(q_out_ptr + dst_off, q_tile)

        r = k_idx[:, None]
        s = (tl.program_id(1) * 4 + tl.arange(0, 4))[None, :]
        mx_tile = (r // 128) * MX_SCALE_BLOCKS + (s // 4)
        mx_off = mx_tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (s % 4)
        tl.store(mx_scales_out_ptr + mx_off.to(tl.int64), encoded_scale)


def decode_nvfp4_to_mxfp8(payload: torch.Tensor, rows: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode native NVFP4 weight W[rows, width] directly into block-32 MXFP8 (e4m3fn, swizzled e8m0)."""
    w_fp4, w_scales, w_gscale = _split_native_payload(payload, rows, width)
    if triton is None or payload.device.type != "cuda":
        record_fallback("frozen_nvfp4_mxfp8", "no_triton_or_cuda", unexpected=payload.device.type == "cuda")
        from musubi_tuner.minimax_h3.mxfp8_attention_quant import _pack

        return _pack(decode_native_weight_reference(payload, rows, width, torch.bfloat16))
    q_out = torch.empty((rows, width), device=payload.device, dtype=torch.float8_e4m3fn)
    mx_scales = torch.empty((rows, width // 32), device=payload.device, dtype=torch.uint8)
    with torch.cuda.device(payload.device):
        _decode_nvfp4_to_mxfp8_kernel[(rows // 8, width // 128)](
            w_fp4,
            w_scales.view(torch.uint8),
            w_gscale,
            q_out,
            mx_scales,
            WIDTH=width,
            NV_SCALE_BLOCKS=width // 64,
            MX_SCALE_BLOCKS=width // 128,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return q_out, mx_scales.view(torch.float8_e8m0fnu)


def decode_nvfp4_to_mxfp8_transposed(payload: torch.Tensor, rows: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode native NVFP4 weight W[rows, width] directly into transposed MXFP8 W^T[width, rows]."""
    w_fp4, w_scales, w_gscale = _split_native_payload(payload, rows, width)
    if triton is None or payload.device.type != "cuda":
        record_fallback("frozen_nvfp4_mxfp8_t", "no_triton_or_cuda", unexpected=payload.device.type == "cuda")
        from musubi_tuner.minimax_h3.mxfp8_attention_quant import _pack_transposed

        return _pack_transposed(decode_native_weight_reference(payload, rows, width, torch.bfloat16))
    q_out = torch.empty((width, rows), device=payload.device, dtype=torch.float8_e4m3fn)
    mx_scales = torch.empty((width, rows // 32), device=payload.device, dtype=torch.uint8)
    with torch.cuda.device(payload.device):
        _decode_nvfp4_to_mxfp8_transposed_kernel[(width // 32, rows // 128)](
            w_fp4,
            w_scales.view(torch.uint8),
            w_gscale,
            q_out,
            mx_scales,
            N_ROWS=rows,
            K_WIDTH=width,
            NV_SCALE_BLOCKS=width // 64,
            MX_SCALE_BLOCKS=rows // 128,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return q_out, mx_scales.view(torch.float8_e8m0fnu)


def _get_w4a4_stream_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Generator, torch.Generator]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, stream_id)
    state = _W4A4_STREAM_STATE.get(key)
    if state is None:
        from musubi_tuner.minimax_h3.nvfp4.linear import get_hadamard_matrix

        had = get_hadamard_matrix(128, torch.bfloat16, device).contiguous()
        scratch_amax = torch.empty((), dtype=torch.uint32, device=device)
        # Private CPU/CUDA RNGs so W4A4 backward stochastic rounding never perturbs
        # global dataloader / timestep / noise sampling RNG streams.
        seed_base = (0x5A3F19C7 + idx * 1009 + (stream_id & 0xFFFF)) & 0x7FFFFFFF
        cuda_gen = torch.Generator(device=device).manual_seed(seed_base)
        cpu_gen = torch.Generator(device="cpu").manual_seed(seed_base ^ 0x13572468)
        state = (had, scratch_amax, cuda_gen, cpu_gen)
        _W4A4_STREAM_STATE[key] = state
    return state


if triton is not None and tl is not None:

    @triton.jit
    def _abs_max_bf16_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
        CLAMP_MIN_EPS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
        base = pid * BLOCK_SIZE
        lane = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        acc_max = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        has_nan = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        while base < n_elements:
            offs = base + lane
            mask = offs < n_elements
            val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            has_nan = has_nan | (val != val).to(tl.int32)
            acc_max = tl.maximum(acc_max, tl.abs(val))
            base += step
        blk_max = tl.max(acc_max, axis=0)
        any_nan = tl.sum(has_nan, axis=0) > 0
        # IEEE-754 non-negative float32 bit order is strictly monotonic:
        # 0.0 (0x00000000) < 1e-12 (0x2B8CBCCC) < finite < +Inf (0x7F800000) < qNaN (0x7FC00000).
        val_bits = blk_max.to(tl.int32, bitcast=True)
        if CLAMP_MIN_EPS:
            val_bits = tl.maximum(val_bits, 0x2B8CBCCC)
        bits = tl.where(any_nan, 0x7FC00000, val_bits)
        tl.atomic_max(out_ptr, bits)
else:  # pragma: no cover
    _abs_max_bf16_kernel = None


def _abs_max_bf16(x: torch.Tensor, *, clamp_min_eps: bool = True) -> torch.Tensor:
    """Single-pass fused abs-max, bit-exact to x.abs().max().float() (optionally clamped to 1e-12)."""
    n_elements = x.numel()
    if n_elements == 0:
        return torch.full((), 1e-12 if clamp_min_eps else 0.0, device=x.device, dtype=torch.float32)
    if triton is None or _abs_max_bf16_kernel is None or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        out = x.abs().max().to(torch.float32)
        return out.clamp_min(1e-12) if clamp_min_eps else out
    out = torch.zeros((), device=x.device, dtype=torch.int32)
    block_size = 4096
    grid = (min(triton.cdiv(n_elements, block_size), 512),)
    with torch.cuda.device(x.device):
        _abs_max_bf16_kernel[grid](x, out, n_elements, BLOCK_SIZE=block_size, CLAMP_MIN_EPS=clamp_min_eps, num_warps=8)
    return out.view(torch.float32)


def _pad_rows_128(x_2d: torch.Tensor) -> tuple[torch.Tensor, int]:
    m, k = x_2d.shape
    m_pad = _round128(m)
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    if m_pad == m:
        return x_bf16.contiguous(), m
    padded = torch.empty((m_pad, k), device=x_2d.device, dtype=torch.bfloat16)
    padded[m:].zero_()
    padded[:m].copy_(x_bf16)
    return padded, m


# ---------------------------------------------------------------------------
# Compile-safe custom_op boundaries (0 graph breaks under --compile)
# ---------------------------------------------------------------------------


@torch.library.custom_op("h3_frozen_nvfp4::linear_w4a4_fwd", mutates_args=())
def _linear_w4a4_fwd_op(
    inputs: torch.Tensor, payload: torch.Tensor, bias: torch.Tensor | None, rows: int, width: int
) -> torch.Tensor:
    orig_shape = inputs.shape
    orig_dtype = inputs.dtype
    if inputs.ndim < 1 or orig_shape[-1] != width:
        raise ValueError(f"frozen NVFP4 forward expected last dim {width}, got shape {tuple(orig_shape)}")
    x_2d = inputs.reshape(-1, width)
    m = x_2d.shape[0]
    if m == 0:
        return inputs.new_empty(orig_shape[:-1] + (rows,))
    from musubi_tuner.minimax_h3.nvfp4.linear import _fp4_mm
    from musubi_tuner.minimax_h3.nvfp4.quant import NVFP4QuantMode, quant_fp4

    w_fp4, w_scales, w_gscale = _split_native_payload(payload, rows, width)
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    if not x_bf16.is_contiguous():
        x_bf16 = x_bf16.contiguous()
    x_amax = _abs_max_bf16(x_bf16)
    x_fp4 = quant_fp4(x_bf16, amax=x_amax, scale_override=1.0, mode=NVFP4QuantMode.FOUR_SIX, pad_rows=True)
    out = _fp4_mm(
        x_fp4.fp4,
        w_fp4,
        x_fp4.micro_scales,
        w_scales,
        alpha=x_fp4.tensor_scale * w_gscale,
    )[:m]
    if bias is not None:
        out = out + bias.to(out.dtype)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.reshape(orig_shape[:-1] + (rows,))


@_linear_w4a4_fwd_op.register_fake
def _linear_w4a4_fwd_fake(
    inputs: torch.Tensor, payload: torch.Tensor, bias: torch.Tensor | None, rows: int, width: int
) -> torch.Tensor:
    return inputs.new_empty(inputs.shape[:-1] + (rows,))


@torch.library.custom_op("h3_frozen_nvfp4::linear_w4a4_dx", mutates_args=())
def _linear_w4a4_dx_op(grad_output: torch.Tensor, payload: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    orig_shape = grad_output.shape
    orig_dtype = grad_output.dtype
    if grad_output.ndim < 1 or orig_shape[-1] != rows:
        raise ValueError(f"frozen NVFP4 backward expected last dim {rows}, got shape {tuple(orig_shape)}")
    g_2d = grad_output.reshape(-1, rows)
    m = g_2d.shape[0]
    if m == 0:
        return grad_output.new_empty(orig_shape[:-1] + (width,))
    from musubi_tuner.minimax_h3.nvfp4.linear import _fp4_mm, rerotate_hadamard
    from musubi_tuner.minimax_h3.nvfp4.quant import rht128_quant_eden, rht128_requant

    w_fp4, w_scales, w_gscale = _split_native_payload(payload, rows, width)
    g_bf16 = g_2d if g_2d.dtype == torch.bfloat16 else g_2d.to(torch.bfloat16)
    if not g_bf16.is_contiguous():
        g_bf16 = g_bf16.contiguous()
    had_base, scratch_amax, cuda_gen, cpu_gen = _get_w4a4_stream_state(grad_output.device)
    had = rerotate_hadamard(had_base, generator=cuda_gen)[:16, :].contiguous()
    e_seed, wt_seed = torch.randint(0, 2**32, (2,), dtype=torch.int64, generator=cpu_gen).tolist()
    e_ht = rht128_quant_eden(
        x=g_bf16,
        h=had,
        seed=e_seed,
        scale_override=_W4A4_BACKWARD_SCALE_OVERRIDE,
        scratch_amax=scratch_amax,
        pad_rows=True,
    )
    wt_ht = rht128_requant(
        x=w_fp4,
        x_group_scales=w_scales,
        x_tensor_scale=w_gscale,
        h=had,
        seed=wt_seed,
        scale_override=_W4A4_BACKWARD_SCALE_OVERRIDE,
        scratch_amax=scratch_amax,
    )
    dx = _fp4_mm(
        e_ht.fp4,
        wt_ht.fp4,
        e_ht.micro_scales,
        wt_ht.micro_scales,
        alpha=e_ht.tensor_scale * wt_ht.tensor_scale,
    )[:m]
    if dx.dtype != orig_dtype:
        dx = dx.to(orig_dtype)
    return dx.reshape(orig_shape[:-1] + (width,))


@_linear_w4a4_dx_op.register_fake
def _linear_w4a4_dx_fake(grad_output: torch.Tensor, payload: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    return grad_output.new_empty(grad_output.shape[:-1] + (width,))


@torch.library.custom_op("h3_frozen_nvfp4::linear_mxfp8_fwd", mutates_args=())
def _linear_mxfp8_fwd_op(
    inputs: torch.Tensor, payload: torch.Tensor, bias: torch.Tensor | None, rows: int, width: int
) -> torch.Tensor:
    orig_shape = inputs.shape
    orig_dtype = inputs.dtype
    if inputs.ndim < 1 or orig_shape[-1] != width:
        raise ValueError(f"frozen NVFP4 forward expected last dim {width}, got shape {tuple(orig_shape)}")
    x_2d = inputs.reshape(-1, width)
    m = x_2d.shape[0]
    if m == 0:
        return inputs.new_empty(orig_shape[:-1] + (rows,))
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack

    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    xq = _pack(x_bf16)
    wq = decode_nvfp4_to_mxfp8(payload, rows, width)
    out = _mm(xq, wq)[:m, :rows]
    if bias is not None:
        out = out + bias.to(out.dtype)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out.reshape(orig_shape[:-1] + (rows,))


@_linear_mxfp8_fwd_op.register_fake
def _linear_mxfp8_fwd_fake(
    inputs: torch.Tensor, payload: torch.Tensor, bias: torch.Tensor | None, rows: int, width: int
) -> torch.Tensor:
    return inputs.new_empty(inputs.shape[:-1] + (rows,))


@torch.library.custom_op("h3_frozen_nvfp4::linear_mxfp8_dx", mutates_args=())
def _linear_mxfp8_dx_op(grad_output: torch.Tensor, payload: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    orig_shape = grad_output.shape
    orig_dtype = grad_output.dtype
    if grad_output.ndim < 1 or orig_shape[-1] != rows:
        raise ValueError(f"frozen NVFP4 backward expected last dim {rows}, got shape {tuple(orig_shape)}")
    g_2d = grad_output.reshape(-1, rows)
    m = g_2d.shape[0]
    if m == 0:
        return grad_output.new_empty(orig_shape[:-1] + (width,))
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack

    g_bf16 = g_2d if g_2d.dtype == torch.bfloat16 else g_2d.to(torch.bfloat16)
    gq = _pack(g_bf16)
    wtq = decode_nvfp4_to_mxfp8_transposed(payload, rows, width)
    dx = _mm(gq, wtq)[:m, :width]
    if dx.dtype != orig_dtype:
        dx = dx.to(orig_dtype)
    return dx.reshape(orig_shape[:-1] + (width,))


@_linear_mxfp8_dx_op.register_fake
def _linear_mxfp8_dx_fake(grad_output: torch.Tensor, payload: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    return grad_output.new_empty(grad_output.shape[:-1] + (width,))


def frozen_nvfp4_forward(
    inputs: torch.Tensor,
    payload: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    width: int,
    compute_mode: str,
) -> torch.Tensor:
    if compute_mode == "bf16":
        from musubi_tuner.minimax_h3.frozen_nvfp4 import decode_weight

        return F.linear(inputs, decode_weight(payload, rows, width, inputs.dtype), bias)
    if compute_mode in ("w4a4", "w4a4_mxfp8"):
        return _linear_w4a4_fwd_op(inputs, payload, bias, rows, width)
    if compute_mode == "mxfp8":
        return _linear_mxfp8_fwd_op(inputs, payload, bias, rows, width)
    raise ValueError(f"unsupported frozen NVFP4 compute_mode: {compute_mode!r}")


def frozen_nvfp4_backward_dx(
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    rows: int,
    width: int,
    compute_mode: str,
) -> torch.Tensor:
    if compute_mode == "bf16":
        from musubi_tuner.minimax_h3.frozen_nvfp4 import decode_weight

        weight = decode_weight(payload, rows, width, grad_output.dtype)
        return (grad_output.reshape(-1, rows) @ weight).reshape(grad_output.shape[:-1] + (width,))
    if compute_mode == "w4a4":
        return _linear_w4a4_dx_op(grad_output, payload, rows, width)
    if compute_mode in ("mxfp8", "w4a4_mxfp8"):
        return _linear_mxfp8_dx_op(grad_output, payload, rows, width)
    raise ValueError(f"unsupported frozen NVFP4 compute_mode: {compute_mode!r}")
