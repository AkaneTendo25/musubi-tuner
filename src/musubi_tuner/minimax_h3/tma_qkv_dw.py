"""SM120 BF16 weight gradient using row-major TMA loads across main H3 projections."""

from __future__ import annotations

import threading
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


_TELEMETRY_LOCK = threading.Lock()
_HITS = {"compute_weight_grad": 0, "mxfp8_attention": 0}
_FALLBACKS: dict[str, dict[str, int]] = {source: {} for source in _HITS}


def record_tma_dw_hit(source: str) -> None:
    with _TELEMETRY_LOCK:
        _HITS[source] += 1


def record_tma_dw_fallback(reason: str, source: str) -> None:
    with _TELEMETRY_LOCK:
        counts = _FALLBACKS[source]
        counts[reason] = counts.get(reason, 0) + 1


def tma_dw_telemetry(*, reset: bool = False) -> dict[str, object]:
    """Return process-wide and per-source dispatch counts before any reset."""
    with _TELEMETRY_LOCK:
        hits = _HITS.copy()
        fallbacks = {source: counts.copy() for source, counts in _FALLBACKS.items()}
        if reset:
            for source in _HITS:
                _HITS[source] = 0
                _FALLBACKS[source].clear()
    totals = {}
    by_source = {}
    for source, counts in fallbacks.items():
        by_source[source] = {
            "tma_hits": hits[source],
            "fallbacks": sum(counts.values()),
            "fallback_reasons": counts,
        }
        for reason, count in counts.items():
            totals[reason] = totals.get(reason, 0) + count
    return {"tma_hits": sum(hits.values()), "fallbacks": sum(totals.values()), "fallback_reasons": totals, "by_source": by_source}


def _tma_dw_rejection_reason(
    dy: torch.Tensor, x: torch.Tensor, *, min_tokens: int = MIN_TMA_DW_TOKENS, require_contiguous: bool = True
) -> str | None:
    if dy.ndim != 2 or x.ndim != 2:
        return "not_2d"
    if dy.size(0) != x.size(0):
        return "token_mismatch"
    if dy.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return "not_bf16"
    if dy.size(0) < min_tokens:
        return "below_min_tokens"
    if dy.size(1) < BLOCK_M:
        return "small_output_dim"
    if x.size(1) < BLOCK_N:
        return "small_input_dim"
    if dy.size(1) & 15:
        return "unaligned_output_dim"
    if x.size(1) & 15:
        return "unaligned_input_dim"
    if not dy.is_cuda or not x.is_cuda:
        return "not_cuda"
    if dy.device != x.device:
        return "device_mismatch"
    if triton is None or TensorDescriptor is None or _weight_grad is None:
        return "no_triton"
    if require_contiguous:
        if not dy.is_contiguous() or not x.is_contiguous():
            return "not_contiguous"
        if dy.data_ptr() & 15 or x.data_ptr() & 15:
            return "unaligned_ptr"
    if not _is_sm120(dy.device):
        return "not_sm120"
    return None


def tma_dw_eligible(dy: torch.Tensor, x: torch.Tensor, *, min_tokens: int = MIN_TMA_DW_TOKENS) -> bool:
    return _tma_dw_rejection_reason(dy, x, min_tokens=min_tokens) is None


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
    reason = _tma_dw_rejection_reason(dy, x, min_tokens=min_tokens, require_contiguous=False)
    if reason is None:
        dy_c = dy.resolve_neg().contiguous()
        x_c = x.resolve_neg().contiguous()
        if (dy_c.data_ptr() & 15) == 0 and (x_c.data_ptr() & 15) == 0:
            result = weight_grad(dy_c, x_c)
            record_tma_dw_hit("compute_weight_grad")
            return result
        reason = "unaligned_ptr"
    record_tma_dw_fallback(reason, "compute_weight_grad")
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
