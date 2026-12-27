"""Offline group GPTQ for frozen H3 projections. No calibration state is needed at inference."""

import math

import torch


def _factor(gram, shift, damp):
    # Reverse Cholesky gives an upper U with U.T @ U = inv(H) in one
    # factorization and one triangular solve, without forming a dense inverse.
    matrix = gram.flip((0, 1))
    diagonal = matrix.diagonal()
    scale = diagonal.mean() + shift
    ridge = scale.clamp_min(torch.finfo(torch.float32).tiny) * damp
    diagonal.add_(shift)
    for _ in range(8):
        trial = matrix.clone()
        trial.diagonal().add_(ridge)
        lower, info = torch.linalg.cholesky_ex(trial)
        if not info.item():
            eye = torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
            return torch.linalg.solve_triangular(lower, eye, upper=False).flip((0, 1))
        ridge = torch.maximum(ridge * 10, matrix.abs().amax().clamp_min(1e-20) * 1e-6)
    raise ValueError("could not stabilize activation Gram matrix")


def _groups(x, gram, shifts, global_scale, divisors, levels):
    # Score the actual representable candidates, including any clipping
    # after error feedback pushes a group above the original maximum.
    scales = (x.abs().amax(-1, keepdim=True) / divisors / global_scale).clamp_max(448).to(torch.float8_e4m3fn)
    step = (scales.float() * global_scale).unsqueeze(-1)
    normalized = x[:, None, :] / torch.where(step == 0, 1.0, step)
    a = normalized.abs()
    # Alternating strict and inclusive midpoints implement E2M1 ties-to-even.
    code = (a > 0.25).byte() + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5)
    q = torch.copysign(levels[code.long()], normalized) * step
    code |= normalized.signbit().byte() << 3
    error = x[:, None, :] - q
    if gram is None:
        score = error.square().sum(-1)
    else:
        score = ((error @ gram) * error).sum(-1) + shifts[:, None] * error.square().sum(-1)
    pick = score.argmin(-1)
    row = torch.arange(len(x), device=x.device)
    codes = code[row, pick]
    return error[row, pick], (codes[:, ::2] << 4) | codes[:, 1::2], scales.view(torch.uint8)[row, pick]


@torch.no_grad()
def calibrate_weight(
    weight, gram=None, energy=None, *, lambda_dx=0.3, normalize_lambda=True, bins=8, damp=0.01, four_over_six=True, gptq=True
):
    """Pack W using X.T @ X and the column sums of squared output gradients.

    A positive scalar multiplying a row's entire metric cancels in both
    candidate ordering and GPTQ feedback. An additive shift changes both.
    Only feedback uses the bin mean. Scale selection uses the exact row shift.
    """
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % 16:
        raise ValueError("expected nonempty [N,K] weight with K divisible by 16")
    if bins < 1 or not (math.isfinite(lambda_dx) and lambda_dx >= 0 and math.isfinite(damp) and damp >= 0):
        raise ValueError("invalid calibration options")
    n, k = weight.shape
    w = weight.float()
    device = w.device
    if not w.isfinite().all():
        raise ValueError("nonfinite weight")
    shifts = w.new_zeros(n)
    if gram is not None:
        gram = gram.to(w)
        if gram.shape != (k, k) or not gram.isfinite().all():
            raise ValueError("invalid activation Gram")
        if energy is not None:
            energy = energy.to(w)
            if energy.shape != (n,) or not energy.isfinite().all() or (energy < 0).any():
                raise ValueError("invalid gradient energy")
            shifts = energy * lambda_dx
            if normalize_lambda:
                shifts = shifts / energy.mean().clamp_min(torch.finfo(w.dtype).tiny) * gram.diagonal().mean()
        if not gram.count_nonzero():
            gram = None
    # Power-of-two headroom keeps both /4 and /6 available at the largest group.
    global_scale = (w.abs().amax() / (448 * (4 if four_over_six else 6))).clamp_min(torch.finfo(w.dtype).tiny).log2().ceil().exp2()
    levels = w.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    divisors = w.new_tensor([6, 4] if four_over_six else [6])
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    scales = packed.new_empty((n, k // 16))
    order = shifts.argsort(stable=True)
    count = min(n, bins) if gptq and gram is not None and shifts.min() != shifts.max() else 1
    for rows in order.tensor_split(count):
        local = w.index_select(0, rows)
        shift = shifts[rows]
        upper = _factor(gram, shift.mean(), damp) if gptq and gram is not None else None
        for start in range(0, k, 128):
            end = min(start + 128, k)
            feedback = torch.empty_like(local[:, start:end])
            for j in range(start, end, 16):
                stop = j + 16
                block = None if gram is None else gram[j:stop, j:stop]
                err, codes, scale = _groups(local[:, j:stop], block, shift, global_scale, divisors, levels)
                packed[rows, j // 2 : stop // 2] = codes
                scales[rows, j // 16] = scale
                if upper is not None:
                    # Freeze all 16 columns together, solving E U_gg = W_g - Q_g.
                    correction = torch.linalg.solve_triangular(upper[j:stop, j:stop], err, upper=True, left=False)
                    feedback[:, j - start : stop - start] = correction
                    if stop < end:
                        local[:, stop:end].addmm_(correction, upper[j:stop, stop:end], alpha=-1)
            if upper is not None and end < k:
                local[:, end:].addmm_(feedback, upper[start:end, end:], alpha=-1)
        del upper
    return torch.cat((global_scale.reshape(1).view(torch.uint8), packed.flatten(), scales.flatten()))
