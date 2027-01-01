"""Per-clip reconstruction losses for normalized RGB videos [B, 3, T, H, W]."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class VideoVAELossConfig:
    w_l1: float = 1.0
    w_lpips: float = 0.75
    w_dog: float = 0.20
    w_tex: float = 0.15
    w_ghost: float = 0.25
    w_ink: float = 0.0
    w_phase: float = 0.03
    w_sat: float = 0.10
    relax_moving_inb: bool = False
    w_flat: float = 0.0
    w_holds: float = 0.0
    w_patch_swd: float = 0.0
    w_seam16: float = 0.0
    swd_projections: int = 64
    lpips_chunk_frames: int = 8


def create_lpips_vgg(device="cpu") -> nn.Module:
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("VGG perceptual loss requires the optional 'lpips' package") from exc
    return lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)


def _metadata(values, device, dtype, batch):
    if not isinstance(values, torch.Tensor):
        values = torch.tensor(values, dtype=dtype, device="cpu")
    return values.to(device=device, dtype=dtype, non_blocking=True).reshape(batch, 1)


def _phases(pred, starts):
    b, _, t, _, _ = pred.shape
    rem = (_metadata(starts, pred.device, torch.long, b) + torch.arange(t, device=pred.device)) % 17
    last = (rem != 0) & (rem % 4 == 0)
    inner = (rem != 0) & ~last
    weights = 1.0 + 0.15 * inner.float()
    return inner, last, weights / weights.mean(1, keepdim=True)


def _frames(video):
    return video.transpose(1, 2).flatten(0, 1)


def _luma(frames):
    return 0.299 * frames[:, :1] + 0.587 * frames[:, 1:2] + 0.114 * frames[:, 2:3]


def _features(y, smooth, derivative):
    def blur(x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), smooth)

    low = blur(y)
    gx = F.conv2d(y, derivative, padding=1)
    gy = F.conv2d(y, derivative.mT, padding=1)
    return y - low, low - blur(blur(low)), gx, gy, (gx.square() + gy.square() + 1e-8).sqrt()


def _texture(p, g, b):
    def rms(x, size):
        return (F.avg_pool2d(x.square(), size, size // 2) + 1e-6).sqrt()

    ap, ay = rms(p, 8), rms(g, 8)
    base = ((ap - ay).abs() / (ay + 0.02)).reshape(b, -1).mean(1)
    ap, ay = rms(p, 16), rms(g, 16)
    detail = ((ay - 0.001) / (ay + 0.02)).clamp(0, 1)
    return base + 0.5 * (detail * F.relu(ay - ap) / (ay + 0.02)).reshape(b, -1).mean(1)


def _contour_losses(pred, gt, pd, gd, gx, gy):
    b, _, t, h, w = pred.shape

    def pool(x):
        return F.avg_pool2d(x, 5, 1, 2)

    xx, yy, xy = pool(gx.square()), pool(gy.square()), pool(gx * gy)
    coherence = ((xx - yy).square() + 4 * xy.square() + 1e-12).sqrt() / (xx + yy + 1e-6)
    contour = (gd.abs() > 0.025) & (coherence > 0.60)
    ink = (contour & (gd < -0.025)).float()
    ink_loss = (ink * F.relu(pd - gd)).reshape(b, -1).sum(1) / ink.reshape(b, -1).sum(1).clamp_min(32)
    edges = F.max_pool2d(contour.float(), 3, 1, 1).view(b, t, h, w)[:, :, 2:-2, 2:-2] > 0.5
    gt = gt[:, :, :, 2:-2, 2:-2]
    center = gt[:, :, 1:-1]
    residual = pred[:, :, 1:-1, 2:-2, 2:-2] - center

    def leakage(neighbor):
        delta = gt[:, :, neighbor] - center
        mask = (edges[:, neighbor] & ~edges[:, 1:-1] & (delta.abs().mean(1) > 0.045)).float()
        active = (mask.sum((1, 2, 3)) >= 32).float()
        numerator = (mask * F.relu((residual * delta).sum(1))).sum((1, 2, 3))
        denom = (mask * delta.square().sum(1)).sum((1, 2, 3))
        return active * numerator / denom.clamp_min(1e-4)

    return 0.5 * (leakage(slice(None, -2)) + leakage(slice(2, None))), ink_loss


def _phase_loss(pe, ge, inner, last):
    def sharpness(edge, mask):
        means = edge[:, :, 2:-2, 2:-2].mean((2, 3)).reshape_as(mask)
        return (means * mask).sum(1) / mask.sum(1).clamp_min(1)

    y_inner = sharpness(ge, inner)
    q = sharpness(pe, last).detach() * (y_inner / (sharpness(ge, last) + 1e-4))
    return F.relu(q - sharpness(pe, inner)) / (y_inner + 0.01)


def _excess(p, g, mask, b):
    count = mask.float().reshape(b, -1).sum(1)
    value = (F.relu(p - g) * mask).reshape(b, -1).sum(1)
    return value * (count >= 64) / (3 * count.clamp_min(1))


def _flat_loss(p, g, ge, gd, b):
    mask = (F.max_pool2d(ge, 5, 1, 2) < 0.035) & (gd.abs() < 0.015)
    weights = (-0.5 * torch.arange(-3, 4, device=p.device).float().square()).softmax(0).repeat(3, 1, 1, 1)

    def high(x):
        low = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), weights, groups=3)
        return (x - F.conv2d(F.pad(low, (0, 0, 3, 3), mode="replicate"), weights.mT, groups=3)).abs()

    return _excess(high(p), high(g), mask, b)


def _seam16(p, g, b):
    h, w = p.shape[-2:]
    if min(h, w) < 32 or h % 16 or w % 16:
        return p.new_zeros(b)

    def peaks(y):
        mag = torch.fft.fft2(y - y.mean((-2, -1), keepdim=True), norm="ortho").abs()
        return torch.stack((mag[..., h // 16, 0], mag[..., 0, w // 16]))

    return F.relu(peaks(p) - peaks(g)).reshape(2, b, -1).mean((0, 2))


def _patch_swd(p, g, b, t, projections, seed):
    _, c, h, w = p.shape
    if t < 4 or min(h, w) < 24:
        return p.new_zeros(b)

    def patches(x):
        low = F.interpolate(F.avg_pool2d(x, 4, 4), (h, w), mode="bilinear", align_corners=False)
        high = (x - low).view(b, t, c, h, w)
        groups = []
        for off in (12, 4):
            tiles = high[..., off:, off:].unfold(1, 4, 2).unfold(3, 8, 16).unfold(4, 8, 16)
            groups.append(tiles.permute(0, 1, 3, 4, 2, 5, 6, 7).reshape(b, -1, c * 4 * 64))
        return torch.cat(groups, dim=1)

    pp, gg = patches(p), patches(g)
    contrast = gg.std(-1)
    generator = torch.Generator(device=p.device).manual_seed(0 if seed is None else seed)
    dirs = torch.randn(pp.size(-1), projections, generator=generator, device=p.device)
    dirs = F.normalize(dirs, dim=0, eps=1e-6)
    pp, gg = pp @ dirs, gg @ dirs
    total, weights = p.new_zeros(b), p.new_zeros(b)
    for mask, weight in ((contrast >= 0.06, 0.5), ((contrast >= 0.015) & (contrast < 0.06), 0.35), (contrast < 0.015, 0.15)):
        # Equal finite sentinels sort last and cancel without dynamic indexing.
        def ordered(values):
            return values.masked_fill(~mask[..., None], torch.finfo(values.dtype).max).sort(dim=1).values

        count = mask.sum(1)
        active = weight * (count >= 16).float()
        total += active * (ordered(pp) - ordered(gg)).abs().mean(-1).sum(1) / count.clamp_min(1)
        weights += active
    return total / weights.clamp_min(1e-6)


def _perceptual(model, p, g):
    return model(p.float() * 2 - 1, g.float() * 2 - 1).reshape(len(p))


def compute_video_vae_losses(
    pred_raw: torch.Tensor,
    target: torch.Tensor,
    lpips_model: nn.Module | None,
    start_frames: Sequence[int] | torch.Tensor,
    is_replay: Sequence[bool] | torch.Tensor,
    config: VideoVAELossConfig | None = None,
    *,
    seed=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return a differentiable batch mean and detached component means. None skips LPIPS."""
    config = config or VideoVAELossConfig()
    b, c, t, h, w = pred_raw.shape
    if target.shape != pred_raw.shape or c != 3 or min(h, w) < 16:
        raise ValueError("Expected matching RGB videos with spatial dimensions >= 16")
    inner, last, pw = _phases(pred_raw, start_frames)
    original = ~_metadata(is_replay, pred_raw.device, torch.bool, b)
    with torch.autocast(pred_raw.device.type, enabled=False):
        raw, gt = pred_raw.float(), target.float()
        pred = raw.clamp(0, 1)
        p, g = _frames(pred), _frames(gt)
        pix = pw[:, None, :, None, None]
        if config.relax_moving_inb and t >= 2:
            moving = gt.diff(dim=2).abs().mean(1) > 25 / 255
            mask = moving & (inner & original)[:, 1:, None, None]
            pix = pix * (1 - 0.25 * F.pad(mask.float(), (0, 0, 0, 0, 1, 0))[:, None])
        axis = torch.arange(-1, 2, device=p.device, dtype=torch.float32)
        row = 2 - axis.abs()
        smooth = torch.outer(row, row)[None, None] / 16
        derivative = torch.outer(row, axis)[None, None] / 4
        py, gy = _luma(p), _luma(g)
        pd, pd2, _, _, pe = _features(py, smooth, derivative)
        gd, gd2, gx, gy_grad, ge = _features(gy, smooth, derivative)
        zero = p.new_zeros(b)
        terms = dict(
            sat=(F.relu(raw - 1) + F.relu(-raw)).flatten(1).mean(1),
            l1=(((pred - gt).square() + 1e-6).sqrt() * pix).flatten(1).mean(1),
            dog=((pd - gd).abs() + 0.5 * (pd2 - gd2).abs()).reshape(b, -1).mean(1),
            tex=0.5 * (_texture(pd, gd, b) + _texture(pd2, gd2, b)),
            phase=_phase_loss(pe, ge, inner, last),
            ghost=zero,
            ink=zero,
            lpips=zero,
            flat=zero,
            holds=zero,
            patch_swd=zero,
            seam16=zero,
        )
        if t >= 3:
            ghost, ink = _contour_losses(pred, gt, pd, gd, gx, gy_grad)
            terms["ghost"], terms["ink"] = ghost * original[:, 0], ink * original[:, 0]
        if config.w_flat:
            terms["flat"] = _flat_loss(p, g, ge, gd, b)
        if config.w_holds and t >= 2:
            delta = gt.diff(dim=2).abs()
            terms["holds"] = _excess(pred.diff(dim=2).abs(), delta, delta.mean(1, keepdim=True) < 0.008, b)
        if config.w_patch_swd:
            terms["patch_swd"] = _patch_swd(p, g, b, t, config.swd_projections, seed)
        if config.w_seam16:
            terms["seam16"] = _seam16(py, gy, b)
    if lpips_model is not None and config.w_lpips:
        terms["lpips"] = (_perceptual(lpips_model, p, g).view(b, t) * pw).mean(1)
    total = sum(getattr(config, "w_" + name) * value for name, value in terms.items()).mean()
    stats = {name: value.detach().mean() for name, value in terms.items()}
    stats["total"] = total.detach()
    return total, stats


def compute_lpips_chunked_loss_and_grad(pred_raw, target, lpips_model, pw_norms, chunk_frames=8, *, loss_scale=1.0):
    """Return unscaled mean LPIPS and its scaled gradient with respect to unclamped RGB."""
    value = pred_raw.new_zeros((), dtype=torch.float32)
    if lpips_model is None:
        return value, torch.zeros_like(pred_raw)
    p, g = _frames(pred_raw.detach()), _frames(target.detach())
    grad = torch.empty_like(p)
    weights = pw_norms.reshape(len(p))
    size = chunk_frames if chunk_frames > 0 else len(p)
    for start in range(0, len(p), size):
        region = slice(start, start + size)
        leaf = p[region].float().requires_grad_(True)
        distances = _perceptual(lpips_model, leaf.clamp(0, 1), g[region])
        loss = (distances * weights[region]).sum() / len(p)
        value += loss.detach()
        grad[region] = torch.autograd.grad(loss * loss_scale, leaf)[0]
    return value, grad.unflatten(0, (pred_raw.size(0), pred_raw.size(2))).transpose(1, 2)


def backward_video_vae_losses(
    pred_raw,
    target,
    lpips_model,
    start_frames,
    is_replay,
    config,
    *,
    loss_scale=1.0,
    seed=None,
    before_backward=None,
):
    """Accumulate RGB gradients locally and traverse the decoder exactly once."""
    chunk = config.lpips_chunk_frames
    if lpips_model is None or config.w_lpips <= 0 or not 0 < chunk < pred_raw.size(0) * pred_raw.size(2):
        total, stats = compute_video_vae_losses(pred_raw, target, lpips_model, start_frames, is_replay, config, seed=seed)
        if before_backward is not None:
            before_backward(total.detach())
        (total * loss_scale).backward()
        return total.detach(), stats

    leaf = pred_raw.detach().float().requires_grad_(True)
    other, stats = compute_video_vae_losses(leaf, target, None, start_frames, is_replay, config, seed=seed)
    grad = torch.autograd.grad(other * loss_scale, leaf)[0]
    lpips, lpips_grad = compute_lpips_chunked_loss_and_grad(
        leaf, target, lpips_model, _phases(leaf, start_frames)[2], chunk, loss_scale=config.w_lpips * loss_scale
    )
    total = other.detach() + config.w_lpips * lpips
    if before_backward is not None:
        before_backward(total)
    pred_raw.backward(grad.add_(lpips_grad).to(pred_raw.dtype))
    stats.update(lpips=lpips, total=total)
    return total, stats
