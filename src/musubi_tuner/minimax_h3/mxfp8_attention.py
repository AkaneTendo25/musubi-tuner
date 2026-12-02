"""Opt-in MXFP8 training projections for the main H3 attention blocks."""

from __future__ import annotations

from collections import Counter

import torch
import torch.nn.functional as F
from torch import Tensor

PROJECTIONS = {"qkv_proj": (21504, 5376), "out_proj": (5376, 7168)}
TMA_QKV_DW_MODE = "forward_dx_tma_qkv_dw"


def preflight(device: torch.device, mode: str | None = None) -> None:
    """Reject unsupported systems before loading the transformer."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("MXFP8 attention requires an SM120 CUDA device")
    try:
        from musubi_tuner.minimax_h3.mxfp8_attention_quant import validate_scaled_mm_api
    except ImportError as exc:
        raise RuntimeError("MXFP8 attention requires the PyTorch Triton runtime") from exc
    validate_scaled_mm_api()
    if mode == TMA_QKV_DW_MODE:
        _preflight_tma_qkv_dw(device)


def _preflight_tma_qkv_dw(device: torch.device) -> None:
    """Exercise the TMA descriptors used by QKV dW before loading the transformer."""
    try:
        from musubi_tuner.minimax_h3.tma_qkv_dw import BLOCK_K, BLOCK_M, BLOCK_N, TensorDescriptor
    except Exception as exc:
        raise RuntimeError("MXFP8 TMA QKV dW requires compatible Triton TensorDescriptor.from_tensor support") from exc

    outputs, inputs = PROJECTIONS["qkv_proj"]
    with torch.cuda.device(device):
        # Keep the probe tiny while retaining the real projection widths and
        # descriptor tile shapes. These are the same descriptors used by
        # weight_grad on every training batch.
        dy = torch.empty((128, outputs), device=device, dtype=torch.bfloat16)
        x = torch.empty((128, inputs), device=device, dtype=torch.bfloat16)
        try:
            TensorDescriptor.from_tensor(dy, [BLOCK_K, BLOCK_M])
            TensorDescriptor.from_tensor(x, [BLOCK_K, BLOCK_N])
        except Exception as exc:
            raise RuntimeError("MXFP8 TMA QKV dW requires compatible Triton TensorDescriptor.from_tensor support") from exc


def _round128(value: int) -> int:
    return (value + 127) // 128 * 128


def _native_mx(a: Tensor, weight: Tensor) -> Tensor:
    """RNE both operands in blocks of 32; pad M/N/K and crop A @ W.T."""
    from musubi_tuner.minimax_h3.mxfp8_attention_quant import _mm, _pack

    rows, inner = a.shape
    outputs, weight_inner = weight.shape
    if inner != weight_inner:
        raise ValueError("MXFP8 attention contraction mismatch")
    padded_rows, padded_outputs, padded_inner = map(_round128, (rows, outputs, inner))
    ap = F.pad(a, (0, padded_inner - inner, 0, padded_rows - rows)) if (padded_rows != rows or padded_inner != inner) else a
    wp = (
        F.pad(weight, (0, padded_inner - inner, 0, padded_outputs - outputs))
        if (padded_outputs != outputs or padded_inner != inner)
        else weight
    )
    return _mm(_pack(ap, stochastic=False, seed=0), _pack(wp, stochastic=False, seed=0))[:rows, :outputs]


@torch.library.custom_op("h3_mxfp8_attention::project", mutates_args=())
def project(x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False) -> Tensor:
    del mx_dx, tma_dw
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("MXFP8 attention requires compatible projection dimensions")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.device != weight.device:
        raise ValueError("MXFP8 attention requires same-device BF16 operands and BF16 autocast")
    return _native_mx(x.reshape(-1, weight.shape[1]), weight).reshape(*x.shape[:-1], weight.shape[0]).contiguous()


@project.register_fake
def _project_fake(x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False) -> Tensor:
    del mx_dx, tma_dw
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("h3_mxfp8_attention::backward", mutates_args=())
def _backward(grad: Tensor, x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False) -> tuple[Tensor, Tensor]:
    rows = x.numel() // x.shape[-1]
    g = grad.contiguous().reshape(rows, weight.shape[0])
    with torch.autocast(device_type=x.device.type, enabled=False):
        dx = (_native_mx(g, weight.t()) if mx_dx else g.mm(weight)).reshape_as(x).contiguous()
        activation = x.reshape(rows, weight.shape[1])
        if (
            tma_dw
            and rows >= 1808
            and (g.shape[1], activation.shape[1]) == (21504, 5376)
            and g.is_cuda
            and g.data_ptr() % 16 == 0
            and activation.data_ptr() % 16 == 0
        ):
            from musubi_tuner.minimax_h3.tma_qkv_dw import weight_grad

            dw = weight_grad(g, activation.contiguous())
        else:
            dw = g.t().mm(activation).contiguous()
    return dx, dw


@_backward.register_fake
def _backward_fake(grad: Tensor, x: Tensor, weight: Tensor, mx_dx: bool, tma_dw: bool = False) -> tuple[Tensor, Tensor]:
    del grad, mx_dx, tma_dw
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(
        weight, memory_format=torch.contiguous_format
    )


def _setup_context(ctx, inputs, output) -> None:
    x, weight, mx_dx, tma_dw = inputs
    ctx.save_for_backward(x, weight)
    ctx.mx_dx = mx_dx
    ctx.tma_dw = tma_dw


def _grad_rule(ctx, grad: Tensor):
    if torch.is_grad_enabled():
        raise RuntimeError("MXFP8 attention does not support higher-order gradients")
    x, weight = ctx.saved_tensors
    dx, dw = _backward(grad, x, weight, ctx.mx_dx, ctx.tma_dw)
    return dx if ctx.needs_input_grad[0] else None, dw if ctx.needs_input_grad[1] else None, None, None


torch.library.register_autograd(project, _grad_rule, setup_context=_setup_context)
torch.library.register_autocast(project, "cuda", torch.bfloat16)
torch.library.register_autocast(project, "cpu", torch.bfloat16)


def install(transformer, mode: str) -> None:
    """Wrap only stock main-block Linear projections, leaving parameters untouched."""
    if mode not in {"forward", "forward_dx", TMA_QKV_DW_MODE}:
        raise ValueError(f"unsupported MXFP8 attention mode: {mode}")
    if getattr(transformer, "checkpoint_keep", "none") not in {"none", "attention"}:
        raise ValueError("MXFP8 attention cannot use checkpoint keep=qkv/adaln/mlp")
    layers = []
    weight_ids = set()
    for block in transformer.blocks:
        attention = block.attn
        for name, shape in PROJECTIONS.items():
            layer = getattr(attention, name)
            forward = layer.forward
            if (
                type(layer) is not torch.nn.Linear
                or layer.bias is not None
                or tuple(layer.weight.shape) != shape
                or layer.weight.dtype != torch.bfloat16
                or not layer.weight.is_contiguous()
                or getattr(forward, "__self__", None) is not layer
                or getattr(forward, "__func__", None) is not torch.nn.Linear.forward
                or id(layer.weight) in weight_ids
            ):
                raise ValueError(f"MXFP8 attention requires an unwrapped, unaliased H3 {name} Linear")
            weight_ids.add(id(layer.weight))
            layers.append((attention, layer, forward, name == "qkv_proj"))
    references = Counter(id(parameter) for _, parameter in transformer.named_parameters(remove_duplicate=False))
    if not layers or any(references[id(layer.weight)] != 1 for _, layer, _, _ in layers):
        raise ValueError("MXFP8 attention requires nonempty blocks and unaliased projection weights")

    def wrap(attention, layer, original, is_qkv):
        def forward(value):
            if attention.training and torch.is_grad_enabled():
                return project(value, layer.weight, mode != "forward", mode == TMA_QKV_DW_MODE and is_qkv)
            return original(value)

        return forward

    for attention, layer, original, is_qkv in layers:
        layer.forward = wrap(attention, layer, original, is_qkv)
