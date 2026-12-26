# copy from sd-scripts

import math
import torch
from transformers import Adafactor

# stochastic rounding for bfloat16
# The implementation was provided by 2kpr. Thank you very much!


def _stochastic_candidate(source):
    result = torch.randint_like(source, dtype=torch.int32, low=0, high=1 << 16)
    return result.add_(source.view(torch.int32)).bitwise_and_(-65536).view(torch.float32)


def copy_stochastic_(target: torch.Tensor, source: torch.Tensor, *, mask: torch.Tensor | None = None):
    """
    copies source into target using stochastic rounding

    Args:
        target: the target tensor with dtype=bfloat16
        source: the target tensor with dtype=float32
        mask: optional 0-D bool tensor; when False, leaves target unchanged without host sync
    """
    rounded = _stochastic_candidate(source)
    target.copy_(rounded if mask is None else torch.where(mask, rounded.to(target.dtype), target))


def canonical_counter(state, key="step", *, device=None, live=False):
    """Reconcile serialized counters, migrate live tensors, or snapshot at a host boundary.

    The host mirror can legitimately lag between checkpoints. Only loaded
    counters must agree when both values are positive.
    """
    name = f"_h3_{key}_device"
    value = state.get(name)
    if name in state and (
        not isinstance(value, torch.Tensor)
        or value.numel() != 1
        or value.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError(f"{name} must be a single-element integer tensor")
    if live and device is not None:
        if value is None:
            value = torch.full((), state[key], device=device, dtype=torch.int64)
        elif value.device != device or value.dtype != torch.int64 or value.ndim:
            value = value.to(device=device, dtype=torch.int64).reshape(())
        state[name] = value
        return value

    host = int(state.get(key, 0))
    if host < 0:
        raise ValueError(f"Negative Adafactor {key}")
    if value is not None:
        count = int(value.item())
        if count < 0:
            raise ValueError(f"Negative Adafactor {name}")
        if not live and count and host and count != host:
            raise ValueError(f"Conflicting Adafactor {key} and {name}")
        host = count if live else count or host
        if count != host or value.ndim or value.dtype != torch.int64:
            state[name] = torch.full((), host, dtype=torch.int64, device=value.device)
    state[key] = host
    return host


def reset_step_nonfinite_state(optimizer):
    optimizer._h3_step_failed_host = False
    optimizer._h3_step_nonfinite_skips_host = 0
    optimizer._h3_step_failed_param_names = []
    for key in ("_h3_step_failed_device", "_h3_step_nonfinite_skips_device"):
        counter = getattr(optimizer, key, None)
        if counter is not None:
            counter.zero_()


def record_nonfinite_skip(optimizer, name=None):
    optimizer._h3_nonfinite_grad_skips = getattr(optimizer, "_h3_nonfinite_grad_skips", 0) + 1
    optimizer._h3_step_failed_host = True
    optimizer._h3_step_nonfinite_skips_host = getattr(optimizer, "_h3_step_nonfinite_skips_host", 0) + 1
    if not hasattr(optimizer, "_h3_step_failed_param_names"):
        optimizer._h3_step_failed_param_names = []
    if name:
        optimizer._h3_step_failed_param_names.append(name)


def record_device_failure(optimizer, failed):
    for key in ("_h3_nonfinite_grad_skips_device", "_h3_step_nonfinite_skips_device"):
        counter = getattr(optimizer, key, None)
        if counter is None:
            counter = torch.zeros((), device=failed.device, dtype=torch.int64)
            setattr(optimizer, key, counter)
        counter.add_(failed.to(counter.device))
    flag = getattr(optimizer, "_h3_step_failed_device", None)
    if flag is None:
        flag = torch.zeros((), device=failed.device, dtype=torch.bool)
        optimizer._h3_step_failed_device = flag
    flag.logical_or_(failed.to(flag.device))


def check_step_nonfinite_failure(optimizer) -> tuple[bool, int, list[str]]:
    count = getattr(optimizer, "_h3_step_nonfinite_skips_host", 0)
    failed = getattr(optimizer, "_h3_step_failed_host", False)
    device_count = getattr(optimizer, "_h3_step_nonfinite_skips_device", None)
    if device_count is not None:
        skips, flag = torch.stack((device_count, optimizer._h3_step_failed_device)).tolist()
        count += skips
        failed |= bool(flag)
    return failed or count > 0, count, getattr(optimizer, "_h3_step_failed_param_names", [])


def all_finite(*values):
    return torch.stack([torch.isfinite(value).all() for value in values]).all()


def nonfinite_grad_skip_count(optimizer) -> int:
    """Return total parameters skipped due to non-finite gradients."""
    total = int(getattr(optimizer, "_h3_nonfinite_grad_skips", 0))
    device_counter = getattr(optimizer, "_h3_nonfinite_grad_skips_device", None)
    if isinstance(device_counter, torch.Tensor):
        total += int(device_counter.item())
    return total


@torch.no_grad()
def adafactor_step_param(self, p, group):
    if p.grad is None:
        return
    grad = p.grad
    if grad.dtype in {torch.float16, torch.bfloat16}:
        grad = grad.float()
    if grad.is_sparse:
        raise RuntimeError("Adafactor does not support sparse gradients.")

    guard_enabled = bool(getattr(self, "_h3_nonfinite_grad_guard", True))
    loss_finite = getattr(self, "_h3_step_loss_finite", None)
    use_branchless = guard_enabled and (grad.is_cuda or bool(getattr(self, "_h3_force_branchless_guard", False)))
    state = self.state[p]
    grad_shape = grad.shape

    factored, use_first_moment = Adafactor._get_options(group, grad_shape)
    # State Initialization
    if len(state) == 0:
        state["step"] = 0

        if use_first_moment:
            # Exponential moving average of gradient values
            state["exp_avg"] = torch.zeros_like(grad)
        if factored:
            state["exp_avg_sq_row"] = torch.zeros(grad_shape[:-1]).to(grad)
            state["exp_avg_sq_col"] = torch.zeros(grad_shape[:-2] + grad_shape[-1:]).to(grad)
        else:
            state["exp_avg_sq"] = torch.zeros_like(grad)

        state["RMS"] = 0
    else:
        if use_first_moment:
            state["exp_avg"] = state["exp_avg"].to(grad)
        if factored:
            state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(grad)
            state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(grad)
        else:
            state["exp_avg_sq"] = state["exp_avg_sq"].to(grad)

    p_data_fp32 = p
    if p.dtype in {torch.float16, torch.bfloat16}:
        p_data_fp32 = p_data_fp32.float()

    rms = Adafactor._rms(p_data_fp32)
    if use_branchless:
        step_device = canonical_counter(state, device=p.device, live=True)
        step = step_device + 1
        step_f = step.clamp_min(1).float()
        beta2t = 1.0 - step_f.pow(group["decay_rate"])
        lr = group["lr"]
        if group["relative_step"]:
            limit = step_f * 1e-6 if group["warmup_init"] else torch.full_like(step_f, 1e-2)
            lr = torch.minimum(limit, step_f.rsqrt())
        if group["scale_parameter"]:
            lr = rms.clamp_min(group["eps"][1]) * lr
    else:
        if "_h3_step_device" in state:
            canonical_counter(state, live=True)
        if not guard_enabled and "_h3_triton_sr_seed_device" in state:
            canonical_counter(state, "triton_sr_seed", live=True)
            del state["_h3_triton_sr_seed_device"]
        step = state["step"] + 1
        lr = Adafactor._get_lr(group, {"step": step, "RMS": rms})
        beta2t = 1.0 - math.pow(step, group["decay_rate"])

    candidates = {}

    def blend(key, sample, decay):
        previous = state[key] * decay
        if use_branchless:
            result = previous + sample * (1.0 - decay)
        else:
            result = previous.add_(sample, alpha=1.0 - decay)
        candidates[key] = result
        return result

    grad_sq = grad * grad
    update_sq = grad_sq + group["eps"][0]
    if guard_enabled:
        step_ok = all_finite(grad, grad_sq, update_sq, rms)
        if isinstance(loss_finite, torch.Tensor):
            step_ok &= loss_finite.to(device=p.device, dtype=torch.bool).all()
    del grad_sq
    if factored:
        row = blend("exp_avg_sq_row", update_sq.mean(dim=-1), beta2t)
        col = blend("exp_avg_sq_col", update_sq.mean(dim=-2), beta2t)
        update = Adafactor._approx_sq_grad(row, col).mul_(grad)
    else:
        update = blend("exp_avg_sq", update_sq, beta2t).rsqrt().mul_(grad)
    del update_sq
    clip = (Adafactor._rms(update) / group["clip_threshold"]).clamp_min_(1.0)
    if guard_enabled:
        step_ok &= all_finite(update, clip)
    update.div_(clip)
    if guard_enabled:
        step_ok &= torch.isfinite(update).all()
    update.mul_(lr)
    if use_first_moment:
        update = blend("exp_avg", update, group["beta1"])

    if use_branchless:
        next_p = p_data_fp32 - update
        if group["weight_decay"]:
            next_p.sub_(p_data_fp32 * (group["weight_decay"] * lr))
    else:
        next_p = p_data_fp32
        if group["weight_decay"]:
            next_p = next_p.add(next_p, alpha=-group["weight_decay"] * lr)
        next_p = next_p - update
    cast = next_p.to(p.dtype)
    if guard_enabled:
        step_ok &= all_finite(*candidates.values(), next_p)
        if cast is not next_p:
            step_ok &= torch.isfinite(cast).all()
    if p.dtype == torch.bfloat16:
        cast = _stochastic_candidate(next_p).to(p.dtype)
        if guard_enabled:
            step_ok &= torch.isfinite(cast).all()

    if use_branchless:
        record_device_failure(self, ~step_ok)
        step_device.add_(step_ok)
        old_rms = state["RMS"]
        if isinstance(old_rms, torch.Tensor):
            old_rms = old_rms.to(rms)
        state["RMS"] = torch.where(step_ok, rms, old_rms)
        for key, value in candidates.items():
            state[key].copy_(torch.where(step_ok, value, state[key]))
        p.copy_(torch.where(step_ok, cast, p))
    elif guard_enabled and not bool(step_ok):
        record_nonfinite_skip(self)
    else:
        state.pop("_h3_step_device", None)
        state["step"] = step
        state["RMS"] = rms
        for key, value in candidates.items():
            state[key].copy_(value)
        p.copy_(cast)


@torch.no_grad()
def adafactor_step(self, closure=None):
    """
    Performs a single optimization step

    Arguments:
        closure (callable, optional): A closure that reevaluates the model
            and returns the loss.
    """
    loss = None
    if closure is not None:
        loss = closure()

    for group in self.param_groups:
        for p in group["params"]:
            adafactor_step_param(self, p, group)

    return loss


def patch_adafactor_fused(optimizer: Adafactor):
    from musubi_tuner.training.h3_dense_state import install_adafactor_state_restore

    raw = getattr(optimizer, "optimizer", optimizer)
    install_adafactor_state_restore(raw)
    raw.step_param = adafactor_step_param.__get__(raw)
    raw.step = adafactor_step.__get__(raw)
    if optimizer is not raw:
        optimizer.step_param = raw.step_param
