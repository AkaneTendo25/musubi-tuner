"""AdamW with cautious weight decay (https://arxiv.org/abs/2510.12402)."""

import math

import torch


class AdamWCWD(torch.optim.AdamW):
    """Apply decoupled weight decay only where Adam's direction agrees with the parameter."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False, *, maximize=False):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if any(group.get(option) for option in ("capturable", "differentiable", "fused", "foreach")):
                raise ValueError("AdamWCWD does not support capturable, differentiable, fused, or foreach mode")
            if isinstance(group["lr"], torch.Tensor) or any(isinstance(beta, torch.Tensor) for beta in group["betas"]):
                raise ValueError("AdamWCWD requires scalar learning rates and betas")
            for param in group["params"]:
                if param.grad is not None:
                    if param.grad.is_sparse:
                        raise RuntimeError("AdamWCWD does not support sparse gradients")
                    if torch.is_complex(param):
                        raise RuntimeError("AdamWCWD does not support complex parameters")

        for group in self.param_groups:
            lr, (beta1, beta2) = group["lr"], group["betas"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = -param.grad if group["maximize"] else param.grad
                state = self.state[param]
                if not state:
                    state["step"] = torch.tensor(0.0, device="cpu")
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

                state["step"] += 1
                step = state["step"].item()
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                if group["amsgrad"]:
                    torch.maximum(state["max_exp_avg_sq"], exp_avg_sq, out=state["max_exp_avg_sq"])
                    variance = state["max_exp_avg_sq"]
                else:
                    variance = exp_avg_sq

                if group["weight_decay"]:
                    # The Adam denominator is nonnegative, so momentum has the update's sign.
                    aligned = ((exp_avg >= 0) & (param >= 0)) | ((exp_avg <= 0) & (param <= 0))
                    param.copy_(torch.where(aligned, param * (1 - lr * group["weight_decay"]), param))
                denominator = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(group["eps"])
                param.addcdiv_(exp_avg, denominator, value=-lr / (1 - beta1**step))

        return loss
