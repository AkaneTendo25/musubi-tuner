"""Cautious periodic Muon for matrix weights with AdamW for other parameters."""

import math

import torch


def _validate_options(group):
    if any(group.get(key) for key in ("capturable", "differentiable", "fused", "foreach", "amsgrad")):
        raise ValueError("CMuon does not support capturable, differentiable, fused, foreach or amsgrad mode")
    for key in ("lr", "adamw_lr", "momentum", "weight_decay", "rms_scale", "eps", "adamw_eps"):
        value = group[key]
        if key == "adamw_lr" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"CMuon requires a finite nonnegative scalar {key}")
        if key in ("rms_scale", "eps", "adamw_eps") and value == 0:
            raise ValueError(f"CMuon requires positive {key}")
    if group["momentum"] >= 1:
        raise ValueError("CMuon requires momentum < 1")
    betas = group["adamw_betas"]
    if (
        not isinstance(betas, (list, tuple))
        or len(betas) != 2
        or any(type(beta) not in (int, float) or not 0 <= beta < 1 for beta in betas)
    ):
        raise ValueError("CMuon requires two scalar adamw_betas in [0, 1)")
    for key in ("nesterov", "cautious", "rowwise_rms", "maximize"):
        if not isinstance(group[key], bool):
            raise ValueError(f"CMuon requires a boolean {key}")
    for key in ("ns_steps", "orth_interval"):
        if type(group[key]) is not int or group[key] < 1:
            raise ValueError(f"CMuon requires a positive integer {key}")
    if type(group["chunk_dim"]) is not int or group["chunk_dim"] not in (0, 1):
        raise ValueError("CMuon requires chunk_dim 0 or 1")
    splits = group["chunk_splits"]
    if splits is not None:
        sizes = splits if isinstance(splits, tuple) else (splits,)
        if not sizes or any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("chunk_splits must be a positive count or a tuple of positive sizes")


def _is_matrix(param):
    return param.ndim == 2 and min(param.shape) >= 2


def _newton_schulz(x, steps, eps):
    """Approximate the polar factor with the smaller Gram matrix."""
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    # Rescale both terms of x / (norm(x) + eps) to avoid FP32 sum-of-squares overflow.
    eff_eps = max(eps, torch.finfo(x.dtype).tiny)
    scale = x.abs().amax().clamp_min(eff_eps)
    x = x / scale
    x.div_(x.norm() + eff_eps / scale)
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.addmm(x, poly, x, beta=3.4445)
    # The quintic oscillates around unit singular values. Restore the polar
    # factor's Frobenius norm so periodic steps have the same RMS.
    x.div_(x.norm().clamp_min(eff_eps)).mul_(math.sqrt(x.size(0)))
    return x.T if tall else x


def _matrix_step(param, grad, direction, group, orthogonalize):
    eff_eps = max(group["eps"], torch.finfo(direction.dtype).tiny)
    if orthogonalize:
        direction = _newton_schulz(direction, group["ns_steps"], eff_eps)
    if group["rowwise_rms"] or not orthogonalize:
        dim = 1 if group["rowwise_rms"] else (0, 1)
        count = direction.size(1) if group["rowwise_rms"] else direction.numel()
        scale = direction.abs().amax(dim=dim, keepdim=True).clamp_min(eff_eps)
        direction = direction / scale
        rms = direction.norm(dim=dim, keepdim=True) / math.sqrt(count)
        direction.div_(rms.clamp_min(eff_eps / scale))
        factor = group["rms_scale"]
    else:
        factor = group["rms_scale"] * math.sqrt(max(param.shape))
    if group["cautious"]:
        mask = (direction * grad > 0).float()
        direction.mul_(mask.div_(mask.mean().clamp_min(1e-3)))
    param.add_(direction, alpha=-group["lr"] * factor)


def _adamw_step(param, grad, state, group):
    lr = group["lr"] if group["adamw_lr"] is None else group["adamw_lr"]
    if group["adamw_lr"] is not None:
        ref_lr = group.get("max_lr", group.get("initial_lr"))
        if ref_lr is not None and ref_lr > 0:
            lr *= group["lr"] / ref_lr
        elif ref_lr == 0 and group["lr"] == 0:
            lr = 0.0
    beta1, beta2 = group["adamw_betas"]
    low_precision = param.dtype in (torch.float16, torch.bfloat16)
    p = param.float() if low_precision else param
    g = grad.float() if low_precision else grad
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(p)
        state["exp_avg_sq"] = torch.zeros_like(p)
    elif state["exp_avg"].dtype != p.dtype:
        # Optimizer.load_state_dict casts floating state to the parameter dtype.
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = state[key].to(p.dtype)
    first, second = state["exp_avg"], state["exp_avg_sq"]
    first.lerp_(g, 1 - beta1)
    second.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    denominator = second.sqrt().div_(math.sqrt(1 - beta2 ** state["step"])).add_(group["adamw_eps"])
    p.mul_(1 - lr * group["weight_decay"])
    p.addcdiv_(first, denominator, value=-lr / (1 - beta1 ** state["step"]))
    if low_precision:
        param.copy_(p)


class CMuon(torch.optim.Optimizer):
    """Apply periodic Muon per matrix or projection, and AdamW to non-matrix and singleton weights.

    Set chunk_splits on a parameter group to an equal chunk count or explicit projection sizes.
    Matrix momentum follows the weight dtype. Newton-Schulz uses FP32 even under autocast.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        orth_interval: int = 1,
        cautious: bool = True,
        rowwise_rms: bool = False,
        rms_scale: float = 0.2,
        eps: float = 1e-7,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        adamw_lr: float | None = None,
        maximize: bool = False,
        chunk_splits: int | tuple[int, ...] | None = None,
        chunk_dim: int = 0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            orth_interval=orth_interval,
            cautious=cautious,
            rowwise_rms=rowwise_rms,
            rms_scale=rms_scale,
            eps=eps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            adamw_lr=adamw_lr,
            maximize=maximize,
            chunk_splits=chunk_splits,
            chunk_dim=chunk_dim,
        )
        _validate_options(defaults)
        super().__init__(params, defaults)
        self._validate_groups()

    def _validate_groups(self):
        for group in self.param_groups:
            _validate_options(group)
            splits = group["chunk_splits"]
            for param in group["params"]:
                if param.is_complex():
                    raise RuntimeError("CMuon does not support complex parameters")
                if not param.is_floating_point() or param.layout != torch.strided:
                    raise RuntimeError("CMuon requires dense floating-point parameters")
                if param.grad is not None and param.grad.layout != torch.strided:
                    raise RuntimeError("CMuon does not support sparse gradients")
                if splits is not None and _is_matrix(param):
                    size = param.size(group["chunk_dim"])
                    valid = sum(splits) == size if isinstance(splits, tuple) else size % splits == 0
                    if not valid:
                        raise ValueError("chunk_splits must partition the selected matrix dimension exactly")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._validate_groups()
        for group in self.param_groups:
            momentum = group["momentum"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = -param.grad if group["maximize"] else param.grad
                state = self.state[param]
                state["step"] = state.get("step", 0) + 1
                if not _is_matrix(param):
                    _adamw_step(param, grad, state, group)
                    continue

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1 - momentum)
                direction = grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                orthogonalize = (state["step"] - 1) % group["orth_interval"] == 0
                param.mul_(1 - group["lr"] * group["weight_decay"])
                splits, dim = group["chunk_splits"], group["chunk_dim"]
                with torch.autocast(param.device.type, enabled=False):
                    if splits is None:
                        _matrix_step(param, grad, direction.float(), group, orthogonalize)
                    else:
                        sizes = param.size(dim) // splits if isinstance(splits, int) else splits
                        for p, g, d in zip(param.split(sizes, dim), grad.split(sizes, dim), direction.split(sizes, dim)):
                            _matrix_step(p, g, d.float(), group, orthogonalize)
        return loss
