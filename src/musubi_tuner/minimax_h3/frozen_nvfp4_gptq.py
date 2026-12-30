"""Offline group GPTQ for frozen H3 projections. No calibration state is needed at inference."""

import math

import torch


SCALE_SEARCH_MODES = ("default", "fp8_pm1")


def _factor_dtype(gram, shift, damp, dtype):
    matrix = gram.to(dtype).flip((0, 1))
    shift_t = shift.to(dtype) if isinstance(shift, torch.Tensor) else torch.tensor(shift, device=gram.device, dtype=dtype)
    diagonal = matrix.diagonal()
    scale = diagonal.mean() + shift_t
    ridge = scale.clamp_min(torch.finfo(dtype).tiny) * damp
    diagonal.add_(shift_t)
    for _ in range(8):
        trial = matrix.clone()
        trial.diagonal().add_(ridge)
        lower, info = torch.linalg.cholesky_ex(trial)
        if not info.item():
            eye = torch.eye(len(gram), device=gram.device, dtype=dtype)
            return torch.linalg.solve_triangular(lower, eye, upper=False).flip((0, 1)).to(gram.dtype)
        ridge = torch.maximum(ridge * 10, matrix.abs().amax().clamp_min(1e-20) * 1e-6)
    return None


def _factor(gram, shift, damp):
    # Reverse Cholesky gives an upper U with U.T @ U = inv(H) in one
    # factorization and one triangular solve, without forming a dense inverse.
    # Run FP32 first (fast on consumer GPUs) and fall back to FP64 only if needed.
    upper = _factor_dtype(gram, shift, damp, torch.float32)
    if upper is not None:
        return upper
    upper = _factor_dtype(gram, shift, damp, torch.float64)
    if upper is not None:
        return upper
    raise ValueError("could not stabilize activation Gram matrix")


def _score_candidates(x, scale_u8, gram, shifts, global_scale, levels):
    scales = scale_u8.view(torch.float8_e4m3fn)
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
    return error[row, pick], (codes[:, ::2] << 4) | codes[:, 1::2], scale_u8[row, pick]


def _groups(x, gram, shifts, global_scale, divisors, levels):
    # Score the actual representable candidates, including any clipping
    # after error feedback pushes a group above the original maximum.
    scale_u8 = (x.abs().amax(-1, keepdim=True) / divisors / global_scale).clamp_max(448).to(torch.float8_e4m3fn).view(torch.uint8)
    return _score_candidates(x, scale_u8, gram, shifts, global_scale, levels)


def _groups_fp8_pm1(x, gram, shifts, global_scale, deltas, four_over_six, levels):
    # Search exact {-1, 0, +1} ULPs in positive finite FP8 E4M3 code space (0..126)
    # around /6 (and /4 when four_over_six is enabled).
    amax = x.abs().amax(-1, keepdim=True)
    u6 = (amax / 6.0 / global_scale).clamp_max(448.0).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int16)
    c6 = (u6 + deltas).clamp(0, 126)
    if four_over_six:
        u4 = (amax / 4.0 / global_scale).clamp_max(448.0).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int16)
        c4 = (u4 + deltas).clamp(0, 126)
        scale_u8 = torch.cat((c6, c4), dim=-1).to(torch.uint8)
    else:
        scale_u8 = c6.to(torch.uint8)
    return _score_candidates(x, scale_u8, gram, shifts, global_scale, levels)


@torch.no_grad()
def calibrate_weight(
    weight,
    gram=None,
    energy=None,
    *,
    lambda_dx=0.3,
    normalize_lambda=True,
    bins=8,
    damp=0.01,
    four_over_six=True,
    gptq=True,
    scale_search="default",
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
    if scale_search not in SCALE_SEARCH_MODES:
        raise ValueError(f"unsupported scale_search={scale_search!r}; expected one of {SCALE_SEARCH_MODES}")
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
    # Power-of-two headroom keeps the largest candidate scale representable below 448.
    base_div = 4.0 if four_over_six else 6.0
    min_div = base_div / 1.125 if scale_search == "fp8_pm1" else base_div
    global_scale = (w.abs().amax() / (448.0 * min_div)).clamp_min(torch.finfo(w.dtype).tiny).log2().ceil().exp2()
    levels = w.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    divisors = w.new_tensor([6, 4] if four_over_six else [6]) if scale_search == "default" else None
    deltas = torch.tensor([-1, 0, 1], device=device, dtype=torch.int16) if scale_search == "fp8_pm1" else None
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
            feedback = torch.empty_like(local[:, start:end]) if upper is not None else None
            for j in range(start, end, 16):
                stop = j + 16
                block = None if gram is None else gram[j:stop, j:stop]
                if scale_search == "default":
                    err, codes, scale = _groups(local[:, j:stop], block, shift, global_scale, divisors, levels)
                else:
                    err, codes, scale = _groups_fp8_pm1(local[:, j:stop], block, shift, global_scale, deltas, four_over_six, levels)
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
