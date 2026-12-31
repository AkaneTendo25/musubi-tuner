"""Experimental frozen NVFP4 weights for H3 LoRA block streaming."""

import logging
import math
import os
import types
from collections import deque
from contextlib import nullcontext
from typing import Optional

from safetensors import safe_open

import torch
from torch import nn
from tqdm import tqdm

from musubi_tuner.minimax_h3.comfy_quant import quantize_nvfp4_weight, unswizzle_nvfp4_scales
from musubi_tuner.minimax_h3.frozen_nvfp4_quant import (
    convert_comfy_payload_to_native,
    frozen_nvfp4_backward_dx,
    frozen_nvfp4_forward,
    pack_weight_native,
    uses_native_payload,
    validate_compute_mode,
)
from musubi_tuner.utils.safetensors_utils import MemoryEfficientSafeOpen, TensorWeightAdapter

logger = logging.getLogger(__name__)

_BLOCK = 16
_CHUNK_ELEMENTS = 16 * 1024 * 1024
FROZEN_NVFP4_PACK_MODES = ("rtn", "four_over_six", "fp8_pm1")


def validate_pack_mode(pack_mode: str) -> str:
    if pack_mode not in FROZEN_NVFP4_PACK_MODES:
        raise ValueError(f"unsupported --h3_frozen_nvfp4_pack_mode={pack_mode!r}; expected one of {FROZEN_NVFP4_PACK_MODES}")
    return pack_mode


def validate_options(
    *,
    blocks_to_swap,
    h2d_only,
    granularity,
    fp8_base,
    int8_base,
    convrot_int8,
    compute_mode="bf16",
    pack_mode="rtn",
    calibrated_file=None,
):
    validate_compute_mode(compute_mode)
    validate_pack_mode(pack_mode)
    if pack_mode != "rtn" and calibrated_file:
        raise ValueError("--h3_frozen_nvfp4_pack_mode cannot be combined with --h3_frozen_nvfp4_file")
    if fp8_base or int8_base or convrot_int8:
        raise ValueError("frozen NVFP4 cannot be combined with FP8 or ConvRot INT8")
    blocks_to_swap = 0 if blocks_to_swap is None else int(blocks_to_swap)
    if blocks_to_swap < 0:
        raise ValueError("frozen NVFP4 requires nonnegative blocks_to_swap")
    if blocks_to_swap and not (h2d_only and granularity == "block"):
        raise ValueError("frozen NVFP4 requires H2D-only whole-block streaming when block swapping is enabled")


@torch.no_grad()
def pack_weight(weight, pack_mode="rtn"):
    validate_pack_mode(pack_mode)
    if weight.ndim != 2 or weight.shape[1] % _BLOCK:
        raise ValueError("frozen NVFP4 requires a 2D weight with width divisible by 16")
    if pack_mode != "rtn":
        from musubi_tuner.minimax_h3.frozen_nvfp4_gptq import calibrate_weight

        scale_search = "fp8_pm1" if pack_mode == "fp8_pm1" else "default"
        return calibrate_weight(weight, None, None, four_over_six=True, gptq=False, scale_search=scale_search)
    rows, width = weight.shape
    packed, scales, global_scale = quantize_nvfp4_weight(weight)
    scales = unswizzle_nvfp4_scales(scales, rows, width // _BLOCK)
    return torch.cat((global_scale.reshape(1).view(torch.uint8), packed.flatten(), scales.view(torch.uint8).flatten()))


def _decode_weight_reference(payload, rows, width, dtype):
    if payload.dtype != torch.uint8 or payload.ndim != 1 or width % _BLOCK:
        raise ValueError("invalid frozen NVFP4 payload")
    packed_bytes = rows * width // 2
    scale_bytes = rows * width // _BLOCK
    if payload.numel() != 4 + packed_bytes + scale_bytes:
        raise ValueError("invalid frozen NVFP4 payload length")
    if not payload.is_contiguous():
        payload = payload.contiguous()
    header = payload[:4]
    if torch.compiler.is_compiling() or header.storage_offset() % 4:
        header = header.clone()
    global_scale = header.view(torch.float32).reshape(())
    packed = payload[4 : 4 + packed_bytes].view(rows, width // 2)
    scales = payload[4 + packed_bytes :].view(torch.float8_e4m3fn).view(rows, width // _BLOCK)
    values = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=payload.device)
    result = torch.empty((rows, width), device=payload.device, dtype=dtype)
    chunk_rows = max(1, _CHUNK_ELEMENTS // width)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        codes = torch.stack((packed[start:end] >> 4, packed[start:end] & 15), dim=-1).reshape(end - start, width)
        magnitude = values[(codes & 7).long()]
        decoded = magnitude * torch.where((codes & 8) != 0, -1.0, 1.0)
        decoded = decoded.view(end - start, width // _BLOCK, _BLOCK)
        decoded = decoded * (scales[start:end].float() * global_scale).unsqueeze(-1)
        result[start:end].copy_(decoded.reshape(end - start, width))
    return result


def decode_weight(payload, rows, width, dtype):
    from .frozen_nvfp4_triton import decode_or_reference

    return decode_or_reference(payload, rows, width, dtype, _decode_weight_reference)


@torch.library.custom_op("h3_frozen::linear_fwd", mutates_args=())
def _frozen_linear_fwd_op(
    inputs: torch.Tensor,
    payload: torch.Tensor,
    bias: Optional[torch.Tensor],
    rows: int,
    width: int,
    save_snapshot: bool,
    compute_mode: str,
    tag: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Snapshot streamed ring-slot payloads inside the opaque forward op so AOTAutograd
    # cannot rematerialize or elide the clone after the ring slot is overwritten.
    snapshot = payload.clone() if save_snapshot else payload.new_empty((0,))
    if tag:
        from musubi_tuner.minimax_h3.linear_cache import _SKIPPED, _LinearOffloadHandle, _active_linear_cache

        cache = _active_linear_cache.get()
        if cache is not None and tag in cache.tags:
            if not cache._recorded:
                out = frozen_nvfp4_forward(inputs, payload, bias, rows, width, compute_mode)
                offloaded = cache.offloader.offload(cache.block_key, tag, out)
                cache.handles.setdefault(tag, deque()).append(offloaded if offloaded is not None else _SKIPPED)
                return out.view_as(out), snapshot
            queue = cache.handles.get(tag)
            entry = queue.popleft() if queue else _SKIPPED
            if entry is _SKIPPED:
                out = frozen_nvfp4_forward(inputs, payload, bias, rows, width, compute_mode)
                return out.view_as(out), snapshot
            assert isinstance(entry, _LinearOffloadHandle)
            cache.on_recompute_enter()
            cache.offloader.recompute_hits += 1
            out = cache.offloader.materialize(entry)
            return out.view_as(out), snapshot
    return frozen_nvfp4_forward(inputs, payload, bias, rows, width, compute_mode), snapshot


@_frozen_linear_fwd_op.register_fake
def _frozen_linear_fwd_fake(
    inputs: torch.Tensor,
    payload: torch.Tensor,
    bias: Optional[torch.Tensor],
    rows: int,
    width: int,
    save_snapshot: bool,
    compute_mode: str,
    tag: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = inputs.new_empty((*inputs.shape[:-1], rows))
    snapshot = payload.new_empty(payload.shape) if save_snapshot else payload.new_empty((0,))
    return out, snapshot


@torch.library.custom_op("h3_frozen::linear_bwd_dx", mutates_args=())
def _frozen_linear_bwd_dx_op(
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    rows: int,
    width: int,
    compute_mode: str,
) -> torch.Tensor:
    return frozen_nvfp4_backward_dx(grad_output, payload, rows, width, compute_mode)


@_frozen_linear_bwd_dx_op.register_fake
def _frozen_linear_bwd_dx_fake(
    grad_output: torch.Tensor,
    payload: torch.Tensor,
    rows: int,
    width: int,
    compute_mode: str,
) -> torch.Tensor:
    return grad_output.new_empty((*grad_output.shape[:-1], width))


def _frozen_linear_setup(ctx, inputs, output):
    inp, payload, bias, rows, width, save_snapshot, compute_mode, _tag = inputs
    _out, snapshot = output
    ctx.shape = inp.shape
    ctx.rows = rows
    ctx.width = width
    ctx.compute_mode = compute_mode
    ctx.has_bias = bias is not None
    # A ring slot can be overwritten before dX, even if the module has since been
    # rebound. Resident frozen payloads (save_snapshot=False) are immutable and zero-copy.
    ctx.save_for_backward(snapshot if save_snapshot else payload)


def _frozen_linear_backward(ctx, grad_output: torch.Tensor, _grad_snapshot: Optional[torch.Tensor]):
    grad_input = None
    if ctx.needs_input_grad[0]:
        (payload,) = ctx.saved_tensors
        grad_input = _frozen_linear_bwd_dx_op(grad_output, payload, ctx.rows, ctx.width, ctx.compute_mode)
        if grad_input.shape != ctx.shape:
            grad_input = grad_input.reshape(ctx.shape)
    grad_bias = grad_output.reshape(-1, ctx.rows).sum(0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
    return grad_input, None, grad_bias, None, None, None, None, None


_frozen_linear_fwd_op.register_autograd(_frozen_linear_backward, setup_context=_frozen_linear_setup)


def _forward(module, inputs):
    bias = module.bias
    if torch.is_autocast_enabled(inputs.device.type):
        dtype = torch.get_autocast_dtype(inputs.device.type)
        inputs = inputs.to(dtype)
        if bias is not None:
            bias = bias.to(dtype)
    streamed = bool(getattr(module, "_musubi_h2d_streamed_weight", False))
    save_snapshot = bool(streamed and inputs.requires_grad and torch.is_grad_enabled())
    compute_mode = str(getattr(module, "_h3_frozen_nvfp4_compute", "bf16"))
    tag = getattr(module, "_h3_linear_cache_tag", None) or ""
    out, _ = _frozen_linear_fwd_op(
        inputs, module.weight, bias, module.out_features, module.in_features, save_snapshot, compute_mode, tag
    )
    return out


def prepare_linear(module, payload, compute_mode="bf16"):
    validate_compute_mode(compute_mode)
    if type(module) is not nn.Linear:
        raise TypeError("frozen NVFP4 requires an exact nn.Linear")
    expected = 4 + module.out_features * module.in_features // 2 + module.out_features * module.in_features // _BLOCK
    if module.in_features % _BLOCK or payload.dtype != torch.uint8 or payload.ndim != 1 or payload.numel() != expected:
        raise ValueError("frozen NVFP4 payload does not match Linear dimensions")
    if uses_native_payload(compute_mode) and (module.out_features % 128 or module.in_features % 128):
        raise ValueError(f"frozen NVFP4 compute_mode={compute_mode!r} requires out_features and in_features divisible by 128")
    module.weight = nn.Parameter(payload, requires_grad=False)
    module._h3_frozen_nvfp4 = True
    module._h3_frozen_nvfp4_compute = compute_mode
    module.forward = types.MethodType(_forward, module)
    return module


PROJECTIONS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def validate_calibrated_file(path, enabled, base_weights):
    if path:
        if not enabled or base_weights:
            raise ValueError("--h3_frozen_nvfp4_file requires --h3_frozen_nvfp4 and excludes --base_weights")
        if not os.path.isfile(path):
            raise ValueError(f"missing --h3_frozen_nvfp4_file: {path}")


class FrozenNvfp4Quantizer:
    """Quantize selected model Linear weights as safetensors are streamed."""

    def __init__(self, model, calibrated_file=None, compute_mode="bf16", pack_mode="rtn"):
        self.calibrated_file = calibrated_file
        self.compute_mode = validate_compute_mode(compute_mode)
        self.pack_mode = validate_pack_mode(pack_mode)
        if self.pack_mode != "rtn" and self.calibrated_file:
            raise ValueError("--h3_frozen_nvfp4_pack_mode cannot be combined with --h3_frozen_nvfp4_file")
        self._native_layout = uses_native_payload(self.compute_mode)
        suffixes = PROJECTIONS
        self.modules = {}
        for name, module in model.named_modules():
            parts = name.split(".", 2)
            if len(parts) != 3 or parts[0] != "blocks" or not parts[1].isdigit() or parts[2] not in suffixes:
                continue
            if type(module) is not nn.Linear or module.in_features % _BLOCK:
                raise ValueError(f"unsupported frozen NVFP4 target: {name}")
            if self._native_layout and (module.out_features % 128 or module.in_features % 128):
                raise ValueError(f"frozen NVFP4 compute_mode={self.compute_mode!r} requires 128-aligned dims for {name}")
            self.modules[name + ".weight"] = module
        expected = {f"blocks.{i}.{suffix}.weight" for i in range(len(model.blocks)) for suffix in suffixes}
        if not expected or self.modules.keys() != expected:
            raise ValueError("frozen NVFP4 requires all four target Linear projections in every block")
        self.packed_keys = set()

    def load_and_quantize(
        self,
        model_files,
        calc_device,
        move_to_device=False,
        weight_hook=None,
        disable_numpy_memmap=False,
        weight_transform_hooks=None,
        placement_fn=None,
    ):
        context = safe_open(self.calibrated_file, framework="pt") if self.calibrated_file else nullcontext()
        with context as calibrated:
            if calibrated is not None:
                if set(calibrated.keys()) != self.modules.keys():
                    raise ValueError("calibrated NVFP4 projection keys do not match model")
                for key, module in self.modules.items():
                    view = calibrated.get_slice(key)
                    size = module.in_features * module.out_features
                    if view.get_dtype() != "U8" or view.get_shape() != [4 + size // 2 + size // 16]:
                        raise ValueError(f"invalid calibrated NVFP4 payload: {key}")
                    scale = view[:4].view(torch.float32).item()
                    if not (math.isfinite(scale) and scale > 0):
                        raise ValueError(f"invalid calibrated NVFP4 scale: {key}")
                meta = calibrated.metadata() or {}
                if meta.get("format") != "h3-frozen-nvfp4-v1":
                    raise ValueError("invalid calibrated NVFP4 metadata format")
                checkpoint = meta.get("checkpoint")
                if checkpoint and checkpoint not in {os.path.basename(str(f)) for f in model_files}:
                    logger.warning("Calibrated NVFP4 checkpoint %s does not match the base model filenames", checkpoint)
            return self._load(
                model_files,
                calc_device,
                move_to_device,
                weight_hook,
                disable_numpy_memmap,
                weight_transform_hooks,
                placement_fn,
                calibrated,
            )

    def _load(
        self,
        model_files,
        calc_device,
        move_to_device,
        weight_hook,
        disable_numpy_memmap,
        weight_transform_hooks,
        placement_fn,
        calibrated,
    ):
        state = {}
        for model_file in model_files:
            with MemoryEfficientSafeOpen(model_file, disable_numpy_memmap=disable_numpy_memmap) as original:
                source = TensorWeightAdapter(weight_transform_hooks, original) if weight_transform_hooks else original
                for key in tqdm(source.keys(), desc=f"Loading {os.path.basename(model_file)}", unit="key"):
                    if key in state:
                        raise ValueError(f"duplicate checkpoint key: {key}")
                    if calibrated is not None and key in self.modules:
                        target = calc_device if move_to_device and calc_device is not None else torch.device("cpu")
                        if placement_fn is not None:
                            target = placement_fn(key, target)
                        tensor = calibrated.get_tensor(key)
                        if self._native_layout:
                            mod = self.modules[key]
                            src = tensor.to(calc_device) if calc_device is not None else tensor
                            tensor = convert_comfy_payload_to_native(src, mod.out_features, mod.in_features)
                        state[key] = tensor.to(target)
                        self.packed_keys.add(key)
                        continue
                    value = source.get_tensor(key)
                    original_device = value.device
                    if weight_hook is not None:
                        value = weight_hook(key, value, keep_on_calc_device=calc_device is not None)
                    module = self.modules.get(key)
                    if module is not None:
                        if tuple(value.shape) != (module.out_features, module.in_features) or value.dtype not in (
                            torch.bfloat16,
                            torch.float16,
                            torch.float32,
                        ):
                            raise ValueError(f"invalid dense source for frozen NVFP4: {key}")
                        src = value.to(calc_device) if calc_device is not None else value
                        if self._native_layout:
                            if self.pack_mode == "rtn":
                                value = pack_weight_native(src)
                            else:
                                value = convert_comfy_payload_to_native(
                                    pack_weight(src, pack_mode=self.pack_mode),
                                    module.out_features,
                                    module.in_features,
                                )
                        else:
                            value = pack_weight(src, pack_mode=self.pack_mode)
                        self.packed_keys.add(key)
                    target = calc_device if move_to_device and calc_device is not None else original_device
                    if placement_fn is not None:
                        target = placement_fn(key, target)
                    state[key] = value.to(target)
        missing = self.modules.keys() - self.packed_keys
        if missing:
            raise ValueError(f"frozen NVFP4 missing selected checkpoint weights: {sorted(missing)[:5]}")
        return state

    def prepare(self, state):
        for key in self.packed_keys:
            prepare_linear(self.modules[key], torch.empty_like(state[key], device="meta"), compute_mode=self.compute_mode)
