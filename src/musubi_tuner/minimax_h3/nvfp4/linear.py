# Copyright (c) 2025-2026, IST Austria, developed by Erik Schultheis
# SPDX-License-Identifier: Apache-2.0
#
# Vendored from Quartet-II (github.com/IST-DASLab/Quartet-II) @5f2a47e8 with the
# h3-tuner current-stream port. Modifications relative to the port's
# python/quartet2/linear.py:
#   - FlashInfer mm_fp4 replaced by torch.nn.functional.scaled_mm with the
#     BlockWise1x16+TensorWise "NV" recipe; the kernels already emit scales in
#     the required SWIZZLE_32_4_4 layout (see cvt_quant_to_fp4_get_sf_out_offset
#     in csrc/utils.cuh). The single `alpha` contract is preserved: the combined
#     tensor scale is bound to operand A while operand B gets a unit scale.
#   - scipy.linalg.hadamard replaced by an equivalent pure-torch Sylvester
#     construction (identical +/-1 ordering).
#   - nvtx annotations replaced by nullcontext (code paths unchanged).
#   - the fp4_mm custom op is registered in the isolated "h3nvfp4::*"
#     namespace so this vendored copy can coexist with an installed quartet2.
#   - pseudoquant is not vendored: SM<100 devices raise instead of falling back
#     (h3-tuner preflights SM100a/103a/120a before ever calling this).
import torch
import torch.nn.functional as F
import contextlib

from .quant import quant_fp4, rht128_quant_eden, rht128_requant, NVFP4QuantMode


def get_hadamard_matrix(group_size: int, dtype: torch.dtype, device: torch.device):
    # Sylvester construction, identical ordering to scipy.linalg.hadamard.
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < group_size:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    if h.shape[0] != group_size:
        raise ValueError(f"hadamard group size must be a power of two, got {group_size}")
    return (h * group_size**-0.5).to(dtype=dtype, device=device)


def nvtx_annotate(name: str, color: str = "green"):
    return contextlib.nullcontext()


def rerotate_hadamard(hadamard_matrix, *, generator=None):
    bits = torch.randint(
        0, 2, (hadamard_matrix.size(0),), device=hadamard_matrix.device, dtype=hadamard_matrix.dtype, generator=generator
    )
    signs = bits * 2 - 1
    return hadamard_matrix * signs[None, :]  # NOTE: rerotate along last dim, inner dim for TN GEMM


_units: dict[tuple[torch.device, int], torch.Tensor] = {}


def _unit_scale(device: torch.device) -> torch.Tensor:
    # First use is ordered on the consumer stream. Never publish graph-private allocations.
    with torch.cuda.device(device):
        key = (device, torch.cuda.current_stream(device).cuda_stream)
        unit = _units.get(key)
        if unit is None:
            unit = torch.ones((), device=device, dtype=torch.float32)
            if not torch.cuda.is_current_stream_capturing():
                unit = _units.setdefault(key, unit)
        return unit


@torch.library.custom_op("h3nvfp4::fp4_mm", mutates_args=())
def _fp4_mm(x_fp4: torch.Tensor, w_fp4: torch.Tensor, x_mx: torch.Tensor, w_mx: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    m, packed_k = x_fp4.shape
    n = w_fp4.shape[0]
    unit = _unit_scale(x_fp4.device)
    return F.scaled_mm(
        x_fp4.view(torch.float4_e2m1fn_x2),
        w_fp4.view(torch.float4_e2m1fn_x2).t(),
        scale_a=[x_mx.flatten(), alpha.reshape(())],
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        scale_b=[w_mx.flatten(), unit],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=torch.bfloat16,
    )


@_fp4_mm.register_fake
def _fp4_mm_fake(
    x_fp4: torch.Tensor, w_fp4: torch.Tensor, x_mx: torch.Tensor, w_mx: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    return torch.empty((x_fp4.shape[0], w_fp4.shape[0]), device=x_fp4.device, dtype=torch.bfloat16)


def to_blocked(input_matrix) -> torch.Tensor:
    """
    Rearrange a large matrix by breaking it into blocks and applying the rearrangement pattern.

    This function is copied from qutlass, but compatible with torch.compile.

    See:
        https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

    Args:
        input_matrix: Input tensor of shape (H, W)

    Returns:
        Rearranged tensor of shape (32*ceil_div(H,128), 16*ceil_div(W,4))
    """
    rows, cols = input_matrix.shape
    n_row_blocks = (rows + 127) // 128
    n_col_blocks = (cols + 3) // 4

    # Calculate the padded shape
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    padded = input_matrix
    # Note: No second argument to assert, that broke torch.compile
    assert (rows, cols) == (padded_rows, padded_cols)

    # Rearrange the blocks
    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)

    return rearranged.flatten()


def unblock(blocked_scales, rows, cols):
    n_row_blocks, n_col_blocks = rows // 128, (cols // 16) // 4
    rearranged = blocked_scales.reshape(-1, 32, 4, 4)
    rearranged = rearranged.permute(0, 2, 1, 3).reshape(-1, n_col_blocks, 128, 4)
    rearranged = rearranged.permute(0, 2, 1, 3)
    # Reverse: view(n_row_blocks, 128, n_col_blocks, 4)
    return rearranged.reshape(n_row_blocks * 128, n_col_blocks * 4)


@torch.compile
def _dq_fp4(x_e2m1: torch.Tensor, x_e4m3: torch.Tensor, alpha: float):
    device = x_e2m1.device

    x_e2m1_i32 = x_e2m1.view(dtype=torch.uint8).to(dtype=torch.int32)
    x_e2m1_unpacked = torch.stack([x_e2m1_i32 & 0xF, (x_e2m1_i32 >> 4) & 0xF], dim=-1).flatten(start_dim=-2)

    grid_dq = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    x_fp4_dq = grid_dq[x_e2m1_unpacked]

    scales_dq = x_e4m3.to(torch.float32)
    scales_dq = unblock(scales_dq, x_e2m1.shape[0], x_e2m1.shape[1] * 2)
    x_dq = (x_fp4_dq.unflatten(dim=-1, sizes=(-1, 16)) * scales_dq[..., None]).flatten(start_dim=-2) * alpha
    return x_dq.to(torch.bfloat16)


def abs_max(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and not torch.compiler.is_compiling():
        from musubi_tuner.minimax_h3.frozen_nvfp4_quant import _abs_max_bf16

        return _abs_max_bf16(x, clamp_min_eps=False)
    return x.abs().max().to(torch.float32)


class Quartet_II_fn(torch.autograd.Function):
    group_size = 16
    # H3 can skip global RNG isolation for this deterministic forward and
    # provide its backward CPU/CUDA seed pair on the shared autograd context.
    explicit_rng_mode = NVFP4QuantMode.FOUR_SIX

    # @torch.compile(dynamic=False)
    @staticmethod
    def forward(
        ctx,
        input,
        weight,
        had,
        mode: NVFP4QuantMode,
        disable_backward_quant: bool = False,
        weight_amax: torch.Tensor = None,
        input_amax: torch.Tensor = None,
        scratch_amax: torch.Tensor = None,
    ):
        # H3 slices the output after the projection and trims dX in its wrapper.
        ctx.orig_shape = getattr(ctx, "_h3_x_shape", input.shape)

        flat_input = input.reshape(-1, input.shape[-1])

        ctx.batch = flat_input.shape[0]
        ctx.in_dim = weight.shape[1]
        ctx.out_dim = weight.shape[0]
        ctx.disable_backward_quant = disable_backward_quant
        ctx.scratch_amax = scratch_amax

        autocast_enabled = torch.is_autocast_enabled("cuda")
        if autocast_enabled:
            flat_input = flat_input.to(torch.bfloat16)
            weight = weight.to(torch.bfloat16)

        assert flat_input.dtype == torch.bfloat16

        forward_scale_override = 1.0

        with nvtx_annotate("Abs-max", color="red"):
            if input_amax is None:
                input_amax = abs_max(flat_input)
            if weight_amax is None:
                weight_amax = abs_max(weight)

        with nvtx_annotate("Quant", color="yellow"):
            input_fp4 = quant_fp4(
                flat_input,
                amax=input_amax,
                scale_override=forward_scale_override,
                mode=mode,
                pad_rows=ctx.orig_shape != input.shape,
            )
            weight_fp4 = quant_fp4(weight, amax=weight_amax, scale_override=forward_scale_override, mode=mode)
        ctx.save_for_backward(
            input_fp4.fp4,
            input_fp4.micro_scales,
            input_fp4.tensor_scale,
            weight_fp4.fp4,
            weight_fp4.micro_scales,
            weight_fp4.tensor_scale,
            had,
        )
        cached_out = getattr(ctx, "_h3_cached_output", None)
        if cached_out is not None:
            ctx._h3_cached_output = None
            return cached_out.view_as(cached_out)

        with nvtx_annotate("Matmul", color="blue"):
            res = _fp4_mm(
                input_fp4.fp4,
                weight_fp4.fp4,
                input_fp4.micro_scales,
                weight_fp4.micro_scales,
                alpha=input_fp4.tensor_scale * weight_fp4.tensor_scale,
            )

        return res.reshape(
            ctx.orig_shape[:-1] + (ctx.out_dim,),
        )

    # @torch.compile(dynamic=False)
    @staticmethod
    def backward(ctx, grad_output):
        # Load ctx and reshape
        xfp4, xs, xm, wfp4, ws, wm, had = ctx.saved_tensors
        backward_scale_override = (17 / 16) * 0.93

        autocast_enabled = torch.is_autocast_enabled("cuda")
        if autocast_enabled:
            grad_output = grad_output.to(torch.bfloat16)

        # Preserve the standalone API's global draws when called without H3.
        seeds = getattr(ctx, "_h3_backward_seeds", None)
        rotation = None
        e_seed = wt_seed = et_seed = xt_seed = None
        if seeds is not None:
            cpu_seed, cuda_seed = seeds
            rotation = torch.Generator(device=had.device).manual_seed(cuda_seed)
            cpu = torch.Generator(device="cpu").manual_seed(cpu_seed)
            # Same four uint32 draws, in EW then EtX order, as _resolve_seed(None).
            e_seed, wt_seed, et_seed, xt_seed = torch.randint(
                0, 2**32, (4,), dtype=torch.int64, device="cpu", generator=cpu
            ).tolist()
        had = rerotate_hadamard(had, generator=rotation)
        flat_grad_output = grad_output.reshape(-1, grad_output.shape[-1])
        pad_grad = flat_grad_output.shape[0] != xfp4.shape[0]
        if pad_grad and ((flat_grad_output.shape[0] + 127) // 128) * 128 != xfp4.shape[0]:
            raise ValueError(f"grad_output rows ({flat_grad_output.shape[0]}) must pad to input rows ({xfp4.shape[0]})")

        if ctx.disable_backward_quant:
            xr = _dq_fp4(xfp4, xs, xm)
            wr = _dq_fp4(wfp4, ws, wm)
            grad_input = flat_grad_output @ wr
            if pad_grad:
                grad_input = torch.nn.functional.pad(grad_input, (0, 0, 0, xfp4.shape[0] - flat_grad_output.shape[0]))
                xr = xr[: flat_grad_output.shape[0]]
            grad_weight = flat_grad_output.T @ xr
            return grad_input.reshape(ctx.orig_shape), grad_weight, None, None, None, None, None, None

        # EW
        with nvtx_annotate("Quant", color="yellow"):
            e_ht_fp4, e_ht_ms, e_ht_ts = rht128_quant_eden(
                x=flat_grad_output,
                h=had[:16, :],
                scale_override=backward_scale_override,
                scratch_amax=ctx.scratch_amax,
                seed=e_seed,
                pad_rows=pad_grad,
            )
            wt_ht_fp4, wt_ht_ms, wt_ht_ts = rht128_requant(
                x=wfp4,
                seed=wt_seed,
                x_group_scales=ws,
                x_tensor_scale=wm,
                h=had[:16, :],
                scale_override=backward_scale_override,
                scratch_amax=ctx.scratch_amax,
            )
        with nvtx_annotate("Matmul", color="blue"):
            grad_input = _fp4_mm(e_ht_fp4, wt_ht_fp4, e_ht_ms, wt_ht_ms, alpha=e_ht_ts * wt_ht_ts)

        # EtX
        with nvtx_annotate("Quant", color="yellow"):
            et_ht_fp4, et_ht_ms, et_ht_ts = rht128_quant_eden(
                x=flat_grad_output,
                seed=et_seed,
                h=had[:16, :],
                scale_override=backward_scale_override,
                transpose=True,
                scratch_amax=ctx.scratch_amax,
                pad_rows=pad_grad,
            )
            xt_ht_fp4, xt_ht_ms, xt_ht_ts = rht128_requant(
                x=xfp4,
                seed=xt_seed,
                x_group_scales=xs,
                x_tensor_scale=xm,
                h=had[:16, :],
                scale_override=backward_scale_override,
                scratch_amax=ctx.scratch_amax,
            )
        with nvtx_annotate("Matmul", color="blue"):
            grad_weight = _fp4_mm(et_ht_fp4, xt_ht_fp4, et_ht_ms, xt_ht_ms, alpha=et_ht_ts * xt_ht_ts)
        return grad_input.reshape(ctx.orig_shape), grad_weight, None, None, None, None, None, None


class Quartet_II_linear(torch.nn.Linear):
    def __init__(self, *args, four_over_six=True, disable_backward_quant=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = NVFP4QuantMode.FOUR_SIX if four_over_six else NVFP4QuantMode.RNE
        self.disable_backward_quant = disable_backward_quant
        self.weight_abs_max = None
        # initialize hadamard matrix.
        # *if* we are on meta device, initialization will be deferred until we move to real device (handled in _apply)
        had = get_hadamard_matrix(128, torch.bfloat16, self.weight.device) if self.weight.device.type != "meta" else None
        self.register_buffer("had", had, persistent=False)
        self.register_buffer("scratch_amax", torch.empty((), dtype=torch.uint32, device=self.weight.device), persistent=False)

    def _apply(self, fn):
        old_device = self.weight.device
        super()._apply(fn)
        # if we move from meta device to real device, we need to create the hadamard matrix
        if old_device.type == "meta" and self.weight.device.type != "meta":
            self.had = get_hadamard_matrix(128, torch.bfloat16, self.weight.device)
        return self

    def forward(self, x, disable_backward_quant=False, input_abs_max=None):
        major, minor = torch.cuda.get_device_capability(x.device)

        if major >= 10:
            return Quartet_II_fn.apply(
                x,
                self.weight[...],
                self.had,
                self.mode,
                self.disable_backward_quant or disable_backward_quant,
                self.weight_abs_max,
                input_abs_max,
                self.scratch_amax,
            )
        else:
            raise RuntimeError(
                "the self-contained Quartet-II runtime does not vendor pseudoquant; "
                "NVFP4 requires SM100+ (h3-tuner preflights SM100a/103a/120a)"
            )
