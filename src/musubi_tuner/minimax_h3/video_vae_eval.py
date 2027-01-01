"""Clip diagnostics, perceptual evaluation and stock-compatible decoder export."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
import torch.nn.functional as F

from .component_loader import load_video_vae_decoder
from .video_vae_dataset import decode_video_window_u8
from .video_vae_losses import _frames, _luma as _frame_luma


def _luma(rgb01: np.ndarray) -> np.ndarray:
    return 0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]


def _sobel_mag(y: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude on [..., H, W] float32 array."""
    p = np.pad(y, [(0, 0)] * (y.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    gx = (
        -p[..., :-2, :-2] + p[..., :-2, 2:] - 2.0 * p[..., 1:-1, :-2] + 2.0 * p[..., 1:-1, 2:] - p[..., 2:, :-2] + p[..., 2:, 2:]
    ) * 0.25
    gy = (
        -p[..., :-2, :-2] - 2.0 * p[..., :-2, 1:-1] - p[..., :-2, 2:] + p[..., 2:, :-2] + 2.0 * p[..., 2:, 1:-1] + p[..., 2:, 2:]
    ) * 0.25
    return np.sqrt(gx * gx + gy * gy + 1e-12)


def _rgb_to_cbcr(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return cb, cr


def _phase_of_frame(t: int, start_frame: int = 0) -> str:
    """Map frame index in an H3 17-frame window layout (0=anchor, 1..16=4x[ph0..ph3])."""
    ft = t + start_frame
    rem = ft % 17
    if rem == 0:
        return "anchor"
    return f"ph{(rem - 1) % 4}"


def _dilate_edges(mask):
    _, height, width = mask.shape
    padded = np.pad(mask, ((0, 0), (2, 2), (2, 2)))
    result = np.zeros_like(mask)
    for y in range(5):
        for x in range(5):
            result |= padded[:, y : y + height, x : x + width]
    return result


def analyze_video_clip_metrics(
    gt_u8: np.ndarray,
    pred_u8: np.ndarray,
    start_frame: int = 0,
    edge_thresh: float = 0.12,
    motion_thresh: float = 0.06,
) -> dict[str, float | None]:
    """Run edge and motion diagnostics on a [T, H, W, 3] uint8 video pair."""
    assert gt_u8.shape == pred_u8.shape and gt_u8.ndim == 4, f"Bad shapes: {gt_u8.shape} vs {pred_u8.shape}"
    gt = gt_u8.astype(np.float32) / 255.0
    pr = pred_u8.astype(np.float32) / 255.0
    T = gt.shape[0]

    gt_y = _luma(gt)
    pr_y = _luma(pr)
    gt_edge = _sobel_mag(gt_y)
    pr_edge = _sobel_mag(pr_y)

    # Frame-to-frame motion magnitude (symmetric max with neighbors)
    mot = np.zeros_like(gt_y)
    if T > 1:
        diff = np.abs(gt[1:] - gt[:-1]).mean(axis=-1)
        mot[0] = diff[0]
        mot[-1] = diff[-1]
        if T > 2:
            mot[1:-1] = np.maximum(diff[:-1], diff[1:])

    edge_mask = gt_edge >= edge_thresh
    mov_mask = mot >= motion_thresh
    mov_edge = edge_mask & mov_mask
    stat_edge = edge_mask & (mot < 0.025)

    ghost_prev_vals, ghost_next_vals, ghost_tot_vals, ghost_neg_vals = [], [], [], []
    for t in range(1, T - 1):
        ph = _phase_of_frame(t, start_frame)
        if ph not in ("ph0", "ph1", "ph2"):
            continue
        res = pr[t] - gt[t]
        d_prev = gt[t - 1] - gt[t]
        d_next = gt[t + 1] - gt[t]

        m_prev = np.abs(d_prev).mean(axis=-1) >= motion_thresh
        m_next = np.abs(d_next).mean(axis=-1) >= motion_thresh
        gp = 0.0
        gn = 0.0
        used = False
        if m_prev.sum() >= 64:
            r_v = res[m_prev]
            d_v = d_prev[m_prev]
            gp = float(np.sum(r_v * d_v) / (np.sum(d_v * d_v) + 1e-8))
            ghost_prev_vals.append(gp)
            used = True
        if m_next.sum() >= 64:
            r_v = res[m_next]
            d_v = d_next[m_next]
            gn = float(np.sum(r_v * d_v) / (np.sum(d_v * d_v) + 1e-8))
            ghost_next_vals.append(gn)
            used = True
        if used:
            ghost_tot_vals.append(max(gp, 0.0) + max(gn, 0.0))
            ghost_neg_vals.append(min(gp, 0.0) + min(gn, 0.0))

    dil1 = _dilate_edges(edge_mask)
    halo_ring = dil1 & (~edge_mask) & mov_mask
    flat_bg = (~dil1) & (~edge_mask)
    abs_err = np.abs(pr - gt).mean(axis=-1)
    halo_ring_l1 = float(abs_err[halo_ring].mean()) if halo_ring.sum() >= 32 else None
    flat_bg_l1 = float(abs_err[flat_bg].mean()) if flat_bg.sum() >= 32 else None

    def _masked_psnr(mask: np.ndarray) -> float | None:
        if mask.sum() < 32:
            return None
        mse = float(np.mean((pr[mask] - gt[mask]) ** 2))
        return float(-10.0 * np.log10(max(mse, 1e-10)))

    mov_contrast = float(pr_edge[mov_edge].mean() / (gt_edge[mov_edge].mean() + 1e-8)) if mov_edge.sum() >= 32 else None
    stat_contrast = float(pr_edge[stat_edge].mean() / (gt_edge[stat_edge].mean() + 1e-8)) if stat_edge.sum() >= 32 else None
    # Dark ink washout on moving dark strokes (GT luma < 0.28 on moving edges)
    dark_mov = mov_edge & (gt_y < 0.28)
    dark_ink_washout = float(np.mean(np.maximum(pr_y[dark_mov] - gt_y[dark_mov], 0.0))) if dark_mov.sum() >= 32 else None

    phase_sharp = {"anchor": [], "ph0": [], "ph1": [], "ph2": [], "ph3": []}
    for t in range(T):
        ph = _phase_of_frame(t, start_frame)
        m_t = edge_mask[t]
        if m_t.sum() >= 32:
            phase_sharp[ph].append(float(pr_edge[t][m_t].mean() / (gt_edge[t][m_t].mean() + 1e-8)))

    phase_sharp_mean = {k: (round(float(np.mean(v)), 4) if v else None) for k, v in phase_sharp.items()}

    vals_4f = [phase_sharp_mean[k] for k in ("ph0", "ph1", "ph2", "ph3") if phase_sharp_mean[k] is not None]
    pulsing_cv = float(np.std(vals_4f) / (np.mean(vals_4f) + 1e-8)) if len(vals_4f) == 4 else None
    ph3_s = phase_sharp_mean["ph3"]
    inner_s = [phase_sharp_mean[k] for k in ("ph0", "ph1", "ph2") if phase_sharp_mean[k] is not None]
    ph3_drop = float((ph3_s - float(np.mean(inner_s))) / max(ph3_s, 1e-8)) if (ph3_s and inner_s) else None

    gt_cb, gt_cr = _rgb_to_cbcr(gt)
    pr_cb, pr_cr = _rgb_to_cbcr(pr)
    chroma_err = np.sqrt((pr_cb - gt_cb) ** 2 + (pr_cr - gt_cr) ** 2)
    cel_chroma_bleed = (
        float(chroma_err[mov_edge].mean())
        if mov_edge.sum() >= 32
        else (float(chroma_err[edge_mask].mean()) if edge_mask.any() else None)
    )

    hold_flicker = None
    static_flicker = None
    n_hold_transitions = 0
    if T > 1:
        gt_dt = np.abs(gt[1:] - gt[:-1]).mean(axis=-1)
        pr_dt = np.abs(pr[1:] - pr[:-1]).mean(axis=-1)
        stat_px = gt_dt < 0.008
        if stat_px.sum() >= 256:
            static_flicker = float(pr_dt[stat_px].mean())
        # Require BOTH overall static coverage >= 70% AND edge-region static coverage >= 85%
        # so a moving character over a static background is never misclassified as a hold.
        edge_union = edge_mask[:-1] | edge_mask[1:]
        hold_mask_t = np.zeros(T - 1, dtype=bool)
        for ti in range(T - 1):
            if stat_px[ti].mean() < 0.70:
                continue
            em_t = edge_union[ti]
            if em_t.sum() >= 32 and (stat_px[ti][em_t].mean() < 0.85):
                continue
            hold_mask_t[ti] = True
        n_hold_transitions = int(hold_mask_t.sum())
        if n_hold_transitions > 0:
            # Measure flicker across the ENTIRE held frame (including ink lines, not just bg)
            hold_flicker = float(pr_dt[hold_mask_t].mean())

    return {
        "ghost_prev": round(float(np.mean(ghost_prev_vals)), 4) if ghost_prev_vals else None,
        "ghost_next": round(float(np.mean(ghost_next_vals)), 4) if ghost_next_vals else None,
        "ghost_total": round(float(np.mean(ghost_tot_vals)), 4) if ghost_tot_vals else None,
        "ghost_neg_overshoot": round(float(np.mean(ghost_neg_vals)), 4) if ghost_neg_vals else None,
        "halo_ring_l1": round(halo_ring_l1, 5) if halo_ring_l1 is not None else None,
        "flat_bg_l1": round(flat_bg_l1, 5) if flat_bg_l1 is not None else None,
        "hold_flicker": round(hold_flicker, 5) if hold_flicker is not None else None,
        "static_flicker": round(static_flicker, 5) if static_flicker is not None else None,
        "moving_line_contrast": round(mov_contrast, 4) if mov_contrast is not None else None,
        "static_line_contrast": round(stat_contrast, 4) if stat_contrast is not None else None,
        "moving_line_psnr": round(_masked_psnr(mov_edge), 3) if _masked_psnr(mov_edge) is not None else None,
        "dark_ink_washout": round(dark_ink_washout, 4) if dark_ink_washout is not None else None,
        "pulsing_6hz_cv": round(pulsing_cv, 4) if pulsing_cv is not None else None,
        "ph3_to_inner_edge_drop": round(ph3_drop, 4) if ph3_drop is not None else None,
        "cel_chroma_bleed": round(cel_chroma_bleed, 5) if cel_chroma_bleed is not None else None,
    }


def _sobel_mag_u8(vid_u8: np.ndarray) -> np.ndarray:
    y = (0.299 * vid_u8[..., 0] + 0.587 * vid_u8[..., 1] + 0.114 * vid_u8[..., 2]).astype(np.float32) / 255.0
    out = np.empty_like(y)
    for t in range(len(y)):
        gx = cv2.Sobel(y[t], cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(y[t], cv2.CV_32F, 0, 1, ksize=3) * 0.25
        out[t] = np.sqrt(gx * gx + gy * gy + 1e-8)
    return out


def compute_temporal_frequency_metrics(vid_u8: np.ndarray) -> dict[str, float]:
    v = vid_u8.astype(np.float32) / 255.0
    T = len(v)
    diffs = np.abs(v[1:] - v[:-1]).mean(axis=(1, 2, 3))
    b_diffs, i_diffs = [], []
    for t in range(1, T):
        p = t % 17
        if p == 0:
            continue
        if (p - 1) % 4 == 0:
            b_diffs.append(float(diffs[t - 1]))
        else:
            i_diffs.append(float(diffs[t - 1]))
    bm = float(np.mean(b_diffs)) if b_diffs else 0.0
    im = float(np.mean(i_diffs)) if i_diffs else 1e-8
    sob = _sobel_mag_u8(vid_u8)
    ph_s = {"ph012": [], "ph3": []}
    for t in range(T):
        p = t % 17
        if p == 0:
            continue
        ph_s["ph3" if (p - 1) % 4 == 3 else "ph012"].append(float(sob[t].mean()))
    s012 = float(np.mean(ph_s["ph012"])) if ph_s["ph012"] else 1e-8
    s3 = float(np.mean(ph_s["ph3"])) if ph_s["ph3"] else s012
    y = 0.299 * v[..., 0] + 0.587 * v[..., 1] + 0.114 * v[..., 2]
    fft_r = []
    for t in range(0, T, 4):
        mag = np.abs(np.fft.fft2(y[t] - y[t].mean()))
        H, W = mag.shape
        ky, kx = H // 16, W // 16
        peak = float(mag[ky, 0] + mag[0, kx])
        bg = float(np.median(mag[max(1, ky - 3) : ky + 4, 0]) + np.median(mag[0, max(1, kx - 3) : kx + 4])) + 1e-8
        fft_r.append(peak / bg)
    return {
        "C4_rhythm": round(abs(bm - im) / max(bm + im, 1e-8), 5),
        "W_motion_shift": round((im - bm) / max(im + bm, 1e-8), 5),
        "F_phase_sharp_bias": round((s3 - s012) / max(s012, 1e-8), 5),
        "abs_F_phase_sharp_bias": round(abs(s3 - s012) / max(s012, 1e-8), 5),
        "sobel_ph012": round(s012, 5),
        "sobel_ph3": round(s3, 5),
        "edge_p95": round(float(np.percentile(sob[1:] if T > 1 else sob, 95)), 5),
        "fft16_ratio": round(float(np.mean(fft_r)), 4),
    }


def compute_halo_ring_metric(pred_raw, target, tol=3.0 / 255.0) -> tuple[torch.Tensor, float]:
    """Measure overshoot in a flat 2вЂ“4 pixel ring and a near-contour belt."""
    p, g = _frames(pred_raw.float()), _frames(target.detach().float())
    pl, gl = _frame_luma(p), _frame_luma(g)

    def dilate(x, size):
        return F.max_pool2d(x, size, 1, size // 2)

    def span(x):
        return dilate(x, 3) + dilate(-x, 3)

    rgb_span = span(g).amax(1, keepdim=True)
    edge = (rgb_span > 0.15).float()
    belt = dilate(edge, 3)
    ring = (dilate(edge, 9) - belt) * ((span(gl) < 0.04) & (rgb_span < 0.06))

    def penalty(mask, size):
        def over(x, ref):
            return F.relu(x - (dilate(ref, size) + tol)) + F.relu((-dilate(-ref, size) - tol) - x)

        excess = 0.5 * (over(pl, gl) + over(p, g).mean(1, keepdim=True))
        count = mask.sum()
        return (excess * mask).sum() * (count >= 64) / count.clamp_min(0.002 * mask.numel())

    return penalty(ring, 3) + 0.5 * penalty(belt - edge, 5), float(ring.mean())


def compute_selection_score(metrics: dict[str, float], baseline: dict[str, float] | None = None) -> float:
    bias = metrics.get("abs_F_phase_sharp_bias")
    if bias is None:
        bias = abs(metrics["F_phase_sharp_bias"])
    score = (
        metrics["B4_012"]
        + 0.80 * metrics.get("DISTS_B4", 0.0)
        + 0.40 * (metrics["ghost_total"] or 0.0)
        + 0.30 * bias
        + 0.20 * metrics["H_hump"]
    )
    if baseline is not None:
        for key in ("anchor", "ph3"):
            score += 3 * max(0.0, metrics[key] - baseline[key] - 0.002)
    return score


def create_dists_metric(device="cpu", *, optional=False) -> nn.Module | None:
    try:
        import piq
    except ImportError as exc:
        if optional:
            return None
        raise ImportError("DISTS evaluation requires the optional 'piq' package") from exc
    return piq.DISTS(reduction="none").to(device).eval().requires_grad_(False)


def _phase_distances(model, p, g, chunk, normalize):
    values = []
    for i in range(0, len(p), chunk):
        a, b = p[i : i + chunk], g[i : i + chunk]
        if normalize:
            a, b = a * 2 - 1, b * 2 - 1
        values.append(model(a, b).reshape(len(a)))
    distances = torch.cat(values).float().cpu().numpy()
    phases = np.arange(len(p)) % 17
    groups = [distances[(phases != 0) & ((phases - 1) % 4 == i)] for i in range(4)]
    inner = [group.mean(dtype=np.float64) for group in groups[:3] if len(group)]
    return (
        float(np.mean(inner)) if inner else None,
        float(groups[3].mean(dtype=np.float64)) if len(groups[3]) else None,
        float(distances[phases == 0].mean(dtype=np.float64)),
    )


def _evaluate_clip(model, item, device, amp_dtype, chunk, lpips_model, dists_model):
    z = item.get("latents")
    if z is None:
        with safe_open(item["cache_path"], framework="pt") as src:
            z = src.get_tensor("latents")
    if z.ndim == 4:
        z = z.unsqueeze(0)
    if z.size(0) != 1:
        raise ValueError("Each evaluation item must contain exactly one clip")
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        decoded = _decode(model, z.to(device))
    pred = decoded[0].float().clamp(0, 1).permute(1, 2, 3, 0).mul(255).round().byte().cpu().numpy()
    gt = item.get("gt_u8")
    if gt is None:
        gt = decode_video_window_u8(
            item["video_path"], item.get("frame_offset", 0), item.get("num_frames", len(pred)), *pred.shape[1:3]
        )
    gt = np.asarray(gt)
    n = len(pred)
    if n != len(gt):
        raise ValueError(f"Temporal length mismatch: decoded {n}, expected {len(gt)}")
    if not n or pred.shape[1:] != gt.shape[1:]:
        raise ValueError("Expected nonempty, spatially aligned RGB clips")
    metrics = {**analyze_video_clip_metrics(gt, pred), **compute_temporal_frequency_metrics(pred)}
    p, g = (torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 255 for x in (pred, gt))
    halo, _ = compute_halo_ring_metric(p.transpose(0, 1)[None], g.transpose(0, 1)[None])
    metrics.update(halo_v2=round(float(halo), 5), B4_012=None, ph3=None, anchor=None, H_hump=None, sel_score=None)
    chunk = chunk if chunk > 0 else n
    if dists_model is not None:
        ds = _phase_distances(dists_model, p, g, chunk, False)[0]
        if ds is not None:
            metrics["DISTS_B4"] = round(ds, 5)
    if lpips_model is not None:
        inner, last, anchor = _phase_distances(lpips_model, p, g, chunk, True)
        metrics["anchor"] = round(anchor, 5)
        if inner is not None:
            metrics["B4_012"] = round(inner, 5)
        if last is not None:
            metrics.update(ph3=round(last, 5), H_hump=round(inner - last, 5))
            metrics["sel_score"] = compute_selection_score(metrics)
    return metrics


@torch.no_grad()
def evaluate_video_vae_decoder(
    decoder_model, eval_items, *, lpips_model=None, dists_model=None, amp_dtype=None, device=None, eval_chunk_frames=8
) -> dict:
    """Evaluate decoded clips. Unavailable perceptual scores are reported as None."""
    device = torch.device(device or next(decoder_model.parameters(), torch.empty(0)).device)
    per_clip = {}
    training = decoder_model.training
    decoder_model.eval()
    try:
        for item in eval_items:
            key = item["clip_id"]
            if key in per_clip:
                raise ValueError(f"Duplicate clip_id: {key}")
            per_clip[key] = _evaluate_clip(decoder_model, item, device, amp_dtype, eval_chunk_frames, lpips_model, dists_model)
    finally:
        decoder_model.train(training)
    mean = {}
    for key in sorted({k for row in per_clip.values() for k in row}):
        values = [row[key] for row in per_clip.values() if row.get(key) is not None]
        mean[key] = round(float(np.mean(values)), 5) if values else None
    if mean.get("H_hump") is not None:
        mean["sel_score"] = compute_selection_score(mean)
    return {"mean": mean, "per_clip": per_clip}


PROTECTED_STOCK_PREFIXES = ("encoder.", "quant_conv.")
PROTECTED_STOCK_EXACT_KEYS = frozenset(("latents_mean", "latents_std", "decoder.mask_token"))


def is_protected_stock_key(key: str) -> bool:
    return key.startswith(PROTECTED_STOCK_PREFIXES) or key in PROTECTED_STOCK_EXACT_KEYS


def verify_protected_stock_tensors(candidate_sd, stock_sd, *, expected_count: int | None = 121, context: str = "export") -> int:
    count = 0
    for key, ref in stock_sd.items():
        if not is_protected_stock_key(key):
            continue
        value = candidate_sd.get(key)
        if value is None or value.dtype != ref.dtype or value.shape != ref.shape:
            raise ValueError(f"{context}: missing or incompatible protected tensor {key}")
        if not value.contiguous().reshape(-1).view(torch.uint8).equal(ref.contiguous().reshape(-1).view(torch.uint8)):
            raise ValueError(f"{context}: protected bytes differ for {key}")
        count += 1
    if expected_count is not None and count != expected_count:
        raise ValueError(f"{context}: expected {expected_count} protected tensors, found {count}")
    return count


def _stock_checkpoint(path):
    with safe_open(path, framework="pt") as src:
        return {key: src.get_tensor(key) for key in src.keys()}, src.metadata() or {}


@contextmanager
def _write_checkpoint(path, tensors, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as handle:
        temp = Path(handle.name)
    try:
        save_file(tensors, temp, metadata=metadata)
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _decoder_weights(model, base, preserve_frozen):
    for name, module in model.named_modules():
        merge = getattr(module, "merged_weight_fp32", None)
        if callable(merge):
            key = name + ".weight"
            if preserve_frozen and hasattr(module, "lora_delta_fp32"):
                yield key, base[key].float() + module.lora_delta_fp32().cpu()
            else:
                yield key, merge()
            bias = getattr(module, "bias", None)
            if bias is None:
                bias = getattr(getattr(module, "base", None), "bias", None)
            if bias is not None and (not preserve_frozen or bias.requires_grad):
                yield name + ".bias", bias
    if preserve_frozen:
        yield from ((key, p) for key, p in model.named_parameters() if p.requires_grad)
    else:
        yield from model.state_dict().items()


def _decode(model, z):
    if z.device.type != "cpu":
        return model.decode(z)
    # CPU decode disables autocast for BF16. FP32 register tokens can also
    # promote the residual stream before a half-precision output LayerNorm.
    norm = getattr(getattr(model, "decoder", None), "norm_out", None)
    promote_all = any(p.dtype == torch.bfloat16 for p in model.parameters())
    promote_norm = (
        isinstance(norm, nn.LayerNorm)
        and norm.weight is not None
        and norm.weight.dtype == torch.float16
        and any(p.dtype == torch.float32 for p in model.decoder.parameters())
    )
    if not promote_all and not promote_norm:
        return model.decode(z)

    class Decode(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model.decode(x)

    wrapper = Decode()
    weights = {k: v.float() for k, v in wrapper.named_parameters() if promote_all or k.startswith("model.decoder.norm_out.")}
    return torch.func.functional_call(wrapper, weights, (z,))


def _decode_for_parity(model, latents):
    param = next(model.parameters())
    training = model.training
    model.eval()
    try:
        return _decode(model, latents.to(param.device)).float().cpu()
    finally:
        model.train(training)


@torch.no_grad()
def export_video_vae_decoder_safetensors(
    stock_path,
    decoder_model,
    out_path,
    *,
    base_path=None,
    preserve_frozen: bool = False,
    verify_reload=True,
    reload_device="cpu",
    parity_latents=None,
    parity_rtol: float | None = None,
    parity_atol: float | None = None,
    expected_protected_count: int | None = 121,
) -> dict:
    stock, metadata = _stock_checkpoint(stock_path)
    base = load_file(base_path) if base_path is not None else stock
    out = {}
    for key, value in _decoder_weights(decoder_model, base, preserve_frozen):
        if key in out or key not in stock or is_protected_stock_key(key):
            continue
        if key.startswith(("decoder.", "post_quant_conv.")):
            out[key] = value.detach().to(device="cpu", dtype=stock[key].dtype)
    updated = len(out)
    for key, ref in stock.items():
        if ref.dtype == torch.bfloat16 or (
            key.startswith(("decoder.", "post_quant_conv.")) and ref.dtype not in (torch.float16, torch.float32)
        ):
            raise ValueError(f"Unsupported stock dtype for {key}: {ref.dtype}")
        value = ref if is_protected_stock_key(key) else out.get(key, base.get(key))
        if value is None or value.shape != ref.shape:
            raise ValueError(f"Missing or incompatible tensor {key}")
        out[key] = value.to(device="cpu", dtype=ref.dtype).contiguous()
    count = verify_protected_stock_tensors(out, stock, expected_count=expected_protected_count)
    with _write_checkpoint(out_path, out, metadata) as temp:
        if verify_reload:
            loaded = load_video_vae_decoder(temp, device=reload_device)
            if parity_latents is not None:
                expected = _decode_for_parity(decoder_model, parity_latents)
                actual = _decode_for_parity(loaded, parity_latents)
                # BF16 to FP16 rounding accumulates across the decoder blocks.
                default_tol = 2e-2 if any(p.dtype == torch.bfloat16 for p in decoder_model.parameters()) else 1e-2
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=default_tol if parity_rtol is None else parity_rtol,
                    atol=default_tol if parity_atol is None else parity_atol,
                )
            del loaded
    return {"protected_count": count, "updated_count": updated, "verified_reload": verify_reload}
