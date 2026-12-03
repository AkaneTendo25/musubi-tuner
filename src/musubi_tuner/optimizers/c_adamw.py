"""Cautious AdamW optimizer (Liang et al., https://arxiv.org/abs/2411.16085)."""

import math

import torch


class CAdamW(torch.optim.AdamW):
    """AdamW with a per-tensor, normalized agreement mask on the update."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False, *, maximize=False):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Reject unsupported group overrides before changing any parameter.
        for group in self.param_groups:
            if any(group.get(option) for option in ("capturable", "differentiable", "fused", "foreach")):
                raise ValueError("CAdamW does not support capturable, differentiable, fused, or foreach mode")
            if isinstance(group["lr"], torch.Tensor) or any(isinstance(beta, torch.Tensor) for beta in group["betas"]):
                raise ValueError("CAdamW requires scalar learning rates and betas")
            for param in group["params"]:
                if param.grad is not None:
                    if param.grad.is_sparse:
                        raise RuntimeError("CAdamW does not support sparse gradients")
                    if torch.is_complex(param):
                        raise RuntimeError("CAdamW does not support complex parameters")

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
                param.mul_(1 - lr * group["weight_decay"])
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                if group["amsgrad"]:
                    torch.maximum(state["max_exp_avg_sq"], exp_avg_sq, out=state["max_exp_avg_sq"])
                    variance = state["max_exp_avg_sq"]
                else:
                    variance = exp_avg_sq

                mask = (exp_avg * grad > 0).to(exp_avg.dtype)
                mask.div_(mask.mean().clamp(min=1e-3))
                denominator = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(group["eps"])
                param.addcdiv_(exp_avg * mask, denominator, value=-lr / (1 - beta1**step))

        return loss
