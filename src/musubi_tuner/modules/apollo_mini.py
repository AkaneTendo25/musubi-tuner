"""APOLLO-Mini updates for the dense H3 fused-backward optimizer."""

import math

import torch
from transformers import Adafactor


def _tensor_step_scale(projected, grad_norm, state, lr):
    state["apollo_step"] += 1
    step = state["apollo_step"]
    first = state["apollo_first"].mul_(0.9).add_(projected, alpha=0.1)
    second = state["apollo_second"].mul_(0.999).addcmul_(projected, projected, value=0.001)
    normalized = first / (second.sqrt() + 1e-6)
    factor = normalized.norm() / (projected.norm() + 1e-8)
    scaled_norm = grad_norm * factor
    if "apollo_previous_norm" in state:
        # Zero is the checkpoint-compatible sentinel for no positive history.
        previous = state["apollo_previous_norm"]
        limiter = (scaled_norm / (previous + 1e-8)).clamp_min(1.01) / 1.01
        limiter = torch.where(previous > 0, limiter, 1.0)
        factor = factor / limiter
        scaled_norm = torch.where(scaled_norm > 0, scaled_norm / limiter, previous)
    state["apollo_previous_norm"] = scaled_norm
    corrected_lr = lr * math.sqrt(128.0 * (1 - 0.999**step)) / (1 - 0.9**step)
    return corrected_lr * factor


def _apply_scaled_gradient(parameter, gradient, scale, seed):
    from musubi_tuner.modules.apollo_mini_triton import apply_scaled_gradient

    apply_scaled_gradient(parameter, gradient, scale, seed)


def validate_apollo_state(parameter, state):
    keys = {key for key in state if isinstance(key, str) and key.startswith("apollo_")}
    if not keys:
        return
    expected = {"apollo_basis", "apollo_first", "apollo_second", "apollo_previous_norm", "apollo_step"}
    if set(state) != expected or parameter.ndim != 2 or parameter.dtype != torch.bfloat16 or min(parameter.shape) == 0:
        raise ValueError("invalid APOLLO-Mini checkpoint state")
    if type(state["apollo_step"]) is not int or state["apollo_step"] < 1:
        raise ValueError("invalid APOLLO-Mini checkpoint step")
    specifications = (
        ("apollo_basis", (min(parameter.shape),), torch.bfloat16),
        ("apollo_first", (max(parameter.shape),), torch.float32),
        ("apollo_second", (max(parameter.shape),), torch.float32),
        ("apollo_previous_norm", (), torch.float32),
    )
    for key, shape, dtype in specifications:
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f"invalid APOLLO-Mini checkpoint tensor: {key}")


@torch.no_grad()
def _apollo_step_param(self, parameter, group):
    gradient = parameter.grad
    if gradient is None:
        return
    state = self.state[parameter]
    if not self._apollo_supports_step(parameter, group):
        if "apollo_step" in state:
            raise RuntimeError("APOLLO-Mini parameter became unsupported; refusing to replace its optimizer state")
        self._apollo_fallback_step(parameter, group)
        return

    index = self._adafactor_triton_parameter_indices[id(parameter)]
    if not state:
        dimension = min(gradient.shape)
        if dimension == 0:
            raise ValueError("APOLLO-Mini cannot update an empty matrix")
        generator = torch.Generator(device=gradient.device).manual_seed(1234 + index)
        state["apollo_basis"] = (
            torch.randn(dimension, device=gradient.device, dtype=torch.bfloat16, generator=generator) / dimension**0.5
        )
        projected_size = max(gradient.shape)
        state["apollo_first"] = torch.zeros(projected_size, device=gradient.device, dtype=torch.float32)
        state["apollo_second"] = torch.zeros(projected_size, device=gradient.device, dtype=torch.float32)
        state["apollo_step"] = 0
    elif "apollo_step" not in state:
        raise RuntimeError("APOLLO-Mini cannot use existing Adafactor state; start a new optimizer")

    for key, dtype in (("apollo_basis", torch.bfloat16), ("apollo_first", torch.float32), ("apollo_second", torch.float32)):
        state[key] = state[key].to(device=gradient.device, dtype=dtype)
    if "apollo_previous_norm" in state:
        state["apollo_previous_norm"] = state["apollo_previous_norm"].to(device=gradient.device, dtype=torch.float32)
    basis = state["apollo_basis"]
    projected = (gradient @ basis if gradient.shape[0] >= gradient.shape[1] else basis @ gradient).float()
    scale = _tensor_step_scale(projected, gradient.norm(dtype=torch.float32), state, float(group["lr"]))
    seed = ((index + 1) * 2654435761 + state["apollo_step"]) & 0x7FFFFFFF
    _apply_scaled_gradient(parameter, gradient, scale, seed)


@torch.no_grad()
def _apollo_step(self, closure=None):
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    for group in self.param_groups:
        for parameter in group["params"]:
            self.step_param(parameter, group)
    return loss


def patch_apollo_mini(optimizer):
    if not isinstance(optimizer, Adafactor):
        raise ValueError("APOLLO-Mini requires Adafactor")
    for group in optimizer.param_groups:
        if group.get("scale_parameter", True) or group.get("relative_step", True):
            raise ValueError("APOLLO-Mini requires manual-LR Adafactor")
        if group.get("beta1") is not None or float(group.get("weight_decay") or 0) != 0:
            raise ValueError("APOLLO-Mini requires Adafactor beta1=None and weight_decay=0")

    from musubi_tuner.modules.adafactor_triton import _supports_triton_step, patch_adafactor_triton
    from musubi_tuner.training.h3_dense_state import install_adafactor_state_restore

    patch_adafactor_triton(optimizer)
    optimizer._apollo_fallback_step = optimizer.step_param
    optimizer._apollo_supports_step = _supports_triton_step
    optimizer._h3_apollo_mini = True
    for group in optimizer.param_groups:
        group["h3_apollo_mini"] = True
    optimizer.step_param = _apollo_step_param.__get__(optimizer)
    optimizer.step = _apollo_step.__get__(optimizer)
    install_adafactor_state_restore(optimizer)
