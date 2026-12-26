"""SM120 BF16 weight gradient using row-major TMA loads across main H3 projections."""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:  # pragma: no cover - CPU environments without Triton
    triton = None
    tl = None
    TensorDescriptor = None

BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
NUM_STAGES, NUM_WARPS = 2, 4
MIN_TMA_DW_TOKENS = 1808

_SM120_CACHE: dict[int, bool] = {}


if triton is not None and tl is not None:

    @triton.jit
    def _weight_grad(
        dy, x, out, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr
    ):
        p = tl.program_id(0)
        nt: tl.constexpr = tl.cdiv(n, bn)
        row, col = (p // nt) * bm, (p % nt) * bn
        acc = tl.full((bm, bn), 0, tl.float32)
        for kk in tl.range(tl.cdiv(k, bk), num_stages=2):
            x_tile = x.load([kk * bk, col])
            dy_tile = dy.load([kk * bk, row])
            acc = tl.dot(tl.trans(dy_tile), x_tile, acc)
        rr = row + tl.arange(0, bm)
        cc = col + tl.arange(0, bn)
        tl.store(out + rr[:, None].to(tl.int64) * n + cc[None, :], acc, (rr[:, None] < m) & (cc[None, :] < n))
else:  # pragma: no cover
    _weight_grad = None


def _is_sm120(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM120_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(device) == (12, 0)
        _SM120_CACHE[idx] = cached
    return cached


def preflight_bf16_tma_dw(device: torch.device) -> None:
    """Validate SM120 TMA descriptor support before loading the transformer."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("H3 BF16 TMA dW requires an SM120 CUDA device")
    if triton is None or TensorDescriptor is None or _weight_grad is None:
        raise RuntimeError("H3 BF16 TMA dW requires Triton with TensorDescriptor.from_tensor support")
    with torch.cuda.device(device):
        dy = torch.empty((128, 28672), device=device, dtype=torch.bfloat16)
        x = torch.empty((128, 5376), device=device, dtype=torch.bfloat16)
        try:
            TensorDescriptor.from_tensor(dy, [BLOCK_K, BLOCK_M])
            TensorDescriptor.from_tensor(x, [BLOCK_K, BLOCK_N])
        except Exception as exc:
            raise RuntimeError("H3 BF16 TMA dW requires compatible Triton TensorDescriptor.from_tensor support") from exc


def tma_dw_eligible(dy: torch.Tensor, x: torch.Tensor, *, min_tokens: int = MIN_TMA_DW_TOKENS) -> bool:
    """Return True when ``dy.T @ x`` should dispatch to the SM120 BF16 TMA dW kernel."""
    if (
        TensorDescriptor is None
        or _weight_grad is None
        or not dy.is_cuda
        or not x.is_cuda
        or dy.device != x.device
        or dy.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or dy.ndim != 2
        or x.ndim != 2
        or dy.shape[0] != x.shape[0]
        or dy.shape[0] < min_tokens
        or dy.shape[1] < BLOCK_M
        or x.shape[1] < BLOCK_N
        or (dy.shape[1] & 15) != 0
        or (x.shape[1] & 15) != 0
        or not dy.is_contiguous()
        or not x.is_contiguous()
        or (dy.data_ptr() & 15) != 0
        or (x.data_ptr() & 15) != 0
    ):
        return False
    return _is_sm120(dy.device)


def weight_grad(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if triton is None or TensorDescriptor is None or _weight_grad is None:
        raise RuntimeError("H3 BF16 TMA dW requires Triton with TensorDescriptor.from_tensor support")
    dy = dy.resolve_neg().contiguous()
    x = x.resolve_neg().contiguous()
    tokens, outputs = dy.shape
    inputs = x.shape[1]
    bm, bn, bk = BLOCK_M, BLOCK_N, BLOCK_K
    grad = dy.new_empty((outputs, inputs))
    with torch.cuda.device(dy.device):
        desc_dy = TensorDescriptor.from_tensor(dy, [bk, bm])
        desc_x = TensorDescriptor.from_tensor(x, [bk, bn])
        _weight_grad[(triton.cdiv(outputs, bm) * triton.cdiv(inputs, bn),)](
            desc_dy,
            desc_x,
            grad,
            outputs,
            inputs,
            tokens,
            bm,
            bn,
            bk,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
    return grad


def compute_weight_grad(dy: torch.Tensor, x: torch.Tensor, *, min_tokens: int = MIN_TMA_DW_TOKENS) -> torch.Tensor:
    """Compute ``dy.T @ x`` using SM120 BF16 TMA when eligible, otherwise cuBLAS ``matmul``."""
    if (
        TensorDescriptor is not None
        and _weight_grad is not None
        and dy.is_cuda
        and x.is_cuda
        and dy.device == x.device
        and dy.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and dy.ndim == 2
        and x.ndim == 2
        and dy.shape[0] == x.shape[0]
        and dy.shape[0] >= min_tokens
        and dy.shape[1] >= BLOCK_M
        and x.shape[1] >= BLOCK_N
        and (dy.shape[1] & 15) == 0
        and (x.shape[1] & 15) == 0
        and _is_sm120(dy.device)
    ):
        dy_c = dy.resolve_neg().contiguous()
        x_c = x.resolve_neg().contiguous()
        if (dy_c.data_ptr() & 15) == 0 and (x_c.data_ptr() & 15) == 0:
            return weight_grad(dy_c, x_c)
    return torch.matmul(dy.t(), x)


class _Bf16TmaDwLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type) and x.dtype != torch.float64 and weight.dtype != torch.float64:
            compute_dtype = torch.get_autocast_dtype(device_type)
            x_in = x.to(compute_dtype) if x.dtype != compute_dtype else x
            w_in = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight
            b_in = (bias.to(compute_dtype) if bias.dtype != compute_dtype else bias) if bias is not None else None
        else:
            x_in, w_in, b_in = x, weight, bias
        out = F.linear(x_in, w_in, b_in)
        ctx.save_for_backward(x_in, w_in)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_in, w_in = ctx.saved_tensors
        g = grad_output.to(w_in.dtype) if grad_output.dtype != w_in.dtype else grad_output
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.matmul(g, w_in)
            if grad_x.dtype != ctx.x_dtype:
                grad_x = grad_x.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            g2 = g.reshape(-1, w_in.shape[0])
            x2 = x_in.reshape(-1, w_in.shape[1])
            grad_w = compute_weight_grad(g2, x2)
            if grad_w.dtype != ctx.w_dtype:
                grad_w = grad_w.to(ctx.w_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = g.reshape(-1, w_in.shape[0]).sum(dim=0)
            if ctx.b_dtype is not None and grad_b.dtype != ctx.b_dtype:
                grad_b = grad_b.to(ctx.b_dtype)
        return grad_x, grad_w, grad_b


def wrap_bf16_tma_dw_linear(linear: nn.Linear, enabled: bool = True) -> bool:
    """Attach or toggle SM120 BF16 TMA dW on a stock or linear-cache-wrapped ``nn.Linear``."""
    if type(linear) is not nn.Linear:
        return False
    if not enabled:
        linear._h3_bf16_tma_dw = False
        return False
    if getattr(linear, "_h3_linear_cache_wrapped", False):
        linear._h3_bf16_tma_dw = True
        return True
    if getattr(linear, "_h3_bf16_tma_dw_wrapped", False):
        linear._h3_bf16_tma_dw = True
        return True
    # Skip layers already wrapped by another projection path (e.g., MXFP8 attention).
    if getattr(linear.forward, "__func__", None) is not nn.Linear.forward:
        return False

    base_forward = linear.forward

    @torch.compiler.disable
    def forward(module: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if (
            getattr(module, "_h3_bf16_tma_dw", False)
            and torch.is_grad_enabled()
            and module.weight.requires_grad
            and x.dtype != torch.float64
            and module.weight.dtype != torch.float64
        ):
            return _Bf16TmaDwLinear.apply(x, module.weight, module.bias)
        return base_forward(x)

    linear.forward = types.MethodType(forward, linear)
    linear._h3_bf16_tma_dw_wrapped = True
    linear._h3_bf16_tma_dw = True
    return True
