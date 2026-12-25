from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal

import torch

from musubi_tuner.minimax_h3.architecture import AUDIO_FLOW_SHIFT, VIDEO_FLOW_SHIFT
from musubi_tuner.minimax_h3.rollout import dc_attenuated_prediction, decomposed_flow_loss

LossBalance = Literal["token", "modality"]
H3TrainingMode = Literal["fl2va", "ref2va", "ref2va_omni"]
ObservedModality = Literal["video", "audio"]

# Noise levels the released transformer uses for a modality it reads rather than
# generates. Video conditioning carries a trace of noise and rides timestep
# 0.999; audio conditioning is passed through untouched at timestep 1.0.
# ``x_t = (1 - sigma) * x0 + sigma * noise`` reproduces both exactly, so an
# observed modality is expressed by pinning its sigma rather than by a separate
# code path.
OBSERVED_VIDEO_SIGMA = 0.001
OBSERVED_AUDIO_SIGMA = 0.0


@dataclass(frozen=True)
class H3JointNoisyInputs:
    video: torch.Tensor | None
    audio: torch.Tensor | None
    video_target: torch.Tensor | None
    audio_target: torch.Tensor | None
    video_sigma: torch.Tensor
    audio_sigma: torch.Tensor
    video_timestep: torch.Tensor
    audio_timestep: torch.Tensor
    video_frame_sigma: torch.Tensor | None = None


@dataclass(frozen=True)
class H3ModelPrediction:
    video: torch.Tensor | None
    audio: torch.Tensor | None


@dataclass(frozen=True)
class H3FusedArm:
    """One training forward that shares a pass over the blocks with others.

    ``call`` is what ``predict_training`` would have been given. The two contexts
    say what makes this arm different from the arms beside it, and they are split
    because they are entered a very different number of times. ``build`` wraps the
    single construction of the packed sequence -- the right place for anything
    stateful, such as forking the RNG so a frozen arm's stochastic conditioning
    does not consume the trainable arm's draws. ``run`` wraps every one of the
    arm's block calls and its final layer, and must therefore be cheap and
    idempotent: ``torch.no_grad()`` and an adapter toggle belong there, anything
    that saves and restores device state does not.
    """

    call: dict
    build: Callable[[], AbstractContextManager] | None = None
    run: Callable[[], AbstractContextManager] | None = None


@dataclass(frozen=True)
class H3JointLoss:
    loss: torch.Tensor
    video_loss: torch.Tensor
    audio_loss: torch.Tensor
    # Counts of valid elements, for reporting and for telling an inactive
    # modality from an active one. They are not the denominator of the means
    # above whenever sample weighting is active.
    video_elements: int | torch.Tensor
    audio_elements: int | torch.Tensor


def _validate_sigma(sigma: torch.Tensor) -> None:
    if not sigma.is_floating_point():
        raise TypeError("H3 sigma must be floating point")
    if sigma.ndim != 1:
        raise ValueError(f"H3 sigma must have shape [batch], got {tuple(sigma.shape)}")
    if sigma.device.type == "cpu":
        if bool(((sigma < 0) | (sigma > 1)).any()):
            raise ValueError("H3 sigma values must be in [0, 1]")
    else:
        # This runs on every training step and every rollout sub-step; reading
        # the predicate on the host would stall the launch pipeline against the
        # whole forward that precedes it. A device-side assert keeps the guard
        # without the round-trip (the message surfaces as a CUDA assert).
        torch._assert_async(((sigma >= 0) & (sigma <= 1)).all())


def _shift_unchecked(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply H3's exponential flow shift to an unshifted noise level."""
    if shift <= 0:
        raise ValueError("H3 flow shift must be positive")
    _validate_sigma(sigma)
    return _shift_unchecked(sigma, shift)


def unshift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    """Recover the unshifted noise level from an H3 shifted sigma."""
    if shift <= 0:
        raise ValueError("H3 flow shift must be positive")
    _validate_sigma(sigma)
    return sigma / (shift - (shift - 1.0) * sigma)


def map_sigma_between_shifts(sigma: torch.Tensor, *, source_shift: float, target_shift: float) -> torch.Tensor:
    """Map one modality's sigma to the synchronized point on another H3 schedule."""
    return shift_sigma(unshift_sigma(sigma, source_shift), target_shift)


def _mix_flow_fp32(latents: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    sigma_fp32 = sigma.to(device=latents.device, dtype=torch.float32).view(latents.shape[0], *([1] * (latents.ndim - 1)))
    return ((1.0 - sigma_fp32) * latents.float() + sigma_fp32 * noise.float()).to(dtype=latents.dtype)


def _expand_batch_values(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if values.shape != (target.shape[0],):
        raise ValueError(f"expected one value per batch item, got {tuple(values.shape)} for batch {target.shape[0]}")
    return values.to(device=target.device, dtype=target.dtype).view(target.shape[0], *([1] * (target.ndim - 1)))


def _expand_scale_values(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Expand either per-item values or an explicitly broadcastable scale grid."""
    if values.ndim == 1:
        return _expand_batch_values(values, target)
    try:
        torch.broadcast_shapes(values.shape, target.shape)
    except RuntimeError as exc:
        raise ValueError(f"H3 guidance scale shape {tuple(values.shape)} cannot broadcast to {tuple(target.shape)}") from exc
    return values.to(device=target.device, dtype=target.dtype)


def prepare_joint_noisy_inputs(
    video_latents: torch.Tensor | None,
    audio_latents: torch.Tensor | None,
    video_noise: torch.Tensor | None,
    audio_noise: torch.Tensor | None,
    base_sigma: torch.Tensor,
    *,
    video_shift: float = VIDEO_FLOW_SHIFT,
    audio_shift: float = AUDIO_FLOW_SHIFT,
    observed: ObservedModality | None = None,
) -> H3JointNoisyInputs:
    """Construct synchronized H3 video/audio flow inputs and data-pointing targets.

    ``base_sigma`` is the *unshifted* schedule coordinate shared by both
    modalities. Each modality derives its own sigma from it independently, so
    the two schedules stay synchronized for any pair of shifts. Passing an
    already-shifted sigma here would shift it twice.

    H3 uses ``x_t = (1 - sigma) * x0 + sigma * noise`` and predicts the
    data-pointing velocity ``x0 - noise``.

    ``observed`` pins one modality to the noise level the released transformer
    uses for conditioning, leaving the other on the sampled schedule. Both
    modalities must be present, and the observed one carries no training signal,
    so its loss weight has to be zeroed by the caller.
    """
    if video_latents is None and audio_latents is None:
        raise ValueError("H3 training requires at least one target modality")
    if (video_latents is None) != (video_noise is None):
        raise ValueError("H3 video latents and noise must either both be present or both be absent")
    if (audio_latents is None) != (audio_noise is None):
        raise ValueError("H3 audio latents and noise must either both be present or both be absent")
    if video_latents is not None and video_latents.shape != video_noise.shape:
        raise ValueError("H3 video latents and noise must have identical shapes")
    if audio_latents is not None and audio_latents.shape != audio_noise.shape:
        raise ValueError("H3 audio latents and noise must have identical shapes")
    present = video_latents if video_latents is not None else audio_latents
    if video_latents is not None and audio_latents is not None and video_latents.shape[0] != audio_latents.shape[0]:
        raise ValueError("H3 video and audio batch sizes must match")
    if video_shift <= 0 or audio_shift <= 0:
        raise ValueError("H3 flow shifts must be positive")
    _validate_sigma(base_sigma)
    if base_sigma.shape[0] != present.shape[0]:
        raise ValueError("H3 base sigma batch size must match the latents")

    if observed is not None:
        if observed not in ("video", "audio"):
            raise ValueError(f"H3 observed modality must be 'video' or 'audio', got {observed!r}")
        if video_latents is None or audio_latents is None:
            raise ValueError("H3 observed-modality training requires both video and audio targets")

    base_sigma = base_sigma.float()
    video_sigma = _shift_unchecked(base_sigma, video_shift)
    audio_sigma = _shift_unchecked(base_sigma, audio_shift)
    if observed == "video":
        video_sigma = torch.full_like(base_sigma, OBSERVED_VIDEO_SIGMA)
    elif observed == "audio":
        audio_sigma = torch.full_like(base_sigma, OBSERVED_AUDIO_SIGMA)
    return H3JointNoisyInputs(
        video=_mix_flow_fp32(video_latents, video_noise, video_sigma) if video_latents is not None else None,
        audio=_mix_flow_fp32(audio_latents, audio_noise, audio_sigma) if audio_latents is not None else None,
        video_target=video_latents.float() - video_noise.float() if video_latents is not None else None,
        audio_target=audio_latents.float() - audio_noise.float() if audio_latents is not None else None,
        video_sigma=video_sigma,
        audio_sigma=audio_sigma,
        video_timestep=1.0 - video_sigma,
        audio_timestep=1.0 - audio_sigma,
    )


def prepare_soar_auxiliary_inputs(
    inputs: H3JointNoisyInputs,
    video_latents: torch.Tensor | None,
    audio_latents: torch.Tensor | None,
    video_noise: torch.Tensor | None,
    audio_noise: torch.Tensor | None,
    rollout_prediction: H3ModelPrediction,
    next_base_sigma: torch.Tensor,
    auxiliary_base_sigma: torch.Tensor,
    *,
    video_shift: float = VIDEO_FLOW_SHIFT,
    audio_shift: float = AUDIO_FLOW_SHIFT,
) -> H3JointNoisyInputs:
    """Build one detached SOAR correction point from an on-path data state.

    The adapted field takes one Euler step to ``next_base_sigma``.  That state is
    then re-noised toward the *same* data noise at ``auxiliary_base_sigma``.  The
    target points from the resulting auxiliary state to the original clean data,
    so ``x_aux + sigma_aux * target == x0`` (up to arithmetic precision).
    """
    if next_base_sigma.shape != inputs.video_sigma.shape or auxiliary_base_sigma.shape != inputs.video_sigma.shape:
        raise ValueError("H3 SOAR sigma tensors must have one value per batch item")
    if (
        bool((auxiliary_base_sigma <= 0).any())
        or bool((auxiliary_base_sigma < next_base_sigma).any())
        or bool((auxiliary_base_sigma > 1).any())
    ):
        raise ValueError("H3 SOAR auxiliary base sigma must be positive and lie between the rollout endpoint and 1")

    next_video_sigma = shift_sigma(next_base_sigma.float(), video_shift)
    next_audio_sigma = shift_sigma(next_base_sigma.float(), audio_shift)
    auxiliary_video_sigma = shift_sigma(auxiliary_base_sigma.float(), video_shift)
    auxiliary_audio_sigma = shift_sigma(auxiliary_base_sigma.float(), audio_shift)

    def build(clean, noise, state, velocity, current_sigma, next_sigma, auxiliary_sigma):
        if clean is None:
            if any(value is not None for value in (noise, state, velocity)):
                raise ValueError("H3 SOAR modality tensors must be present together")
            return None, None
        if noise is None or state is None or velocity is None:
            raise ValueError("H3 SOAR modality tensors must be present together")
        shape = (clean.shape[0],) + (1,) * (clean.ndim - 1)
        current = current_sigma.to(device=state.device, dtype=torch.float32).view(shape)
        following = next_sigma.to(device=state.device, dtype=torch.float32).view(shape)
        auxiliary = auxiliary_sigma.to(device=state.device, dtype=torch.float32).view(shape)
        with torch.no_grad():
            rolled = state.float() + (current - following) * velocity.detach().float()
            # Continue along the ray from the rolled state toward the original
            # noise.  This is re-noising, not a fresh stochastic draw.
            denominator = (1.0 - following).clamp_min(torch.finfo(torch.float32).eps)
            auxiliary_state = ((1.0 - auxiliary) / denominator) * rolled + ((auxiliary - following) / denominator) * noise.float()
            correction = (clean.float() - auxiliary_state) / auxiliary.clamp_min(torch.finfo(torch.float32).eps)
        return auxiliary_state.to(dtype=state.dtype), correction.to(dtype=state.dtype)

    video, video_target = build(
        video_latents,
        video_noise,
        inputs.video,
        rollout_prediction.video,
        inputs.video_sigma,
        next_video_sigma,
        auxiliary_video_sigma,
    )
    audio, audio_target = build(
        audio_latents,
        audio_noise,
        inputs.audio,
        rollout_prediction.audio,
        inputs.audio_sigma,
        next_audio_sigma,
        auxiliary_audio_sigma,
    )
    return H3JointNoisyInputs(
        video=video,
        audio=audio,
        video_target=video_target,
        audio_target=audio_target,
        video_sigma=auxiliary_video_sigma,
        audio_sigma=auxiliary_audio_sigma,
        video_timestep=1.0 - auxiliary_video_sigma,
        audio_timestep=1.0 - auxiliary_audio_sigma,
    )


def guidance_consistent_prediction(
    guided: H3ModelPrediction,
    empty: H3ModelPrediction,
    guidance_scale: float | torch.Tensor,
    *,
    audio_guidance_scale: float | torch.Tensor | None = None,
    detach_empty: bool = True,
) -> H3ModelPrediction:
    """Estimate the raw conditional field from a guidance-distilled prediction.

    With ``g = u + s * (c - u)`` and ``g(empty) ~= u``, this returns
    ``c_hat = (g + (s - 1) * g(empty)) / s``.
    """
    audio_guidance_scale = guidance_scale if audio_guidance_scale is None else audio_guidance_scale
    for scale in (guidance_scale, audio_guidance_scale):
        if isinstance(scale, torch.Tensor):
            if scale.device.type == "cpu":
                if bool((scale < 1.0).any()):
                    raise ValueError("H3 guidance distillation scale must be at least 1")
            else:
                torch._assert_async((scale >= 1.0).all())
        elif scale < 1.0:
            raise ValueError("H3 guidance distillation scale must be at least 1")
    if (guided.video is None) != (empty.video is None) or (guided.audio is None) != (empty.audio is None):
        raise ValueError("H3 prompt and empty predictions must contain the same modalities")
    if guided.video is not None and guided.video.shape != empty.video.shape:
        raise ValueError("H3 prompt and empty video predictions must have matching shapes")
    if guided.audio is not None and guided.audio.shape != empty.audio.shape:
        raise ValueError("H3 prompt and empty audio predictions must have matching shapes")
    empty_video = empty.video.detach() if detach_empty and empty.video is not None else empty.video
    empty_audio = empty.audio.detach() if detach_empty and empty.audio is not None else empty.audio
    video_scale = (
        _expand_scale_values(guidance_scale, guided.video)
        if isinstance(guidance_scale, torch.Tensor) and guided.video is not None
        else guidance_scale
    )
    audio_scale = (
        _expand_scale_values(audio_guidance_scale, guided.audio)
        if isinstance(audio_guidance_scale, torch.Tensor) and guided.audio is not None
        else audio_guidance_scale
    )
    return H3ModelPrediction(
        video=(guided.video + (video_scale - 1.0) * empty_video) / video_scale if guided.video is not None else None,
        audio=(guided.audio + (audio_scale - 1.0) * empty_audio) / audio_scale if guided.audio is not None else None,
    )


def _cfg_zero_alpha(reference: torch.Tensor, empty: torch.Tensor, eps: float) -> torch.Tensor:
    if reference.shape != empty.shape:
        raise ValueError("H3 CFG-Zero rescaling requires matching reference and empty prediction shapes")
    batch = empty.shape[0]
    reference_flat = reference.detach().float().reshape(batch, -1)
    empty_flat = empty.detach().float().reshape(batch, -1)
    dot = (reference_flat * empty_flat).sum(dim=1)
    squared_norm = empty_flat.square().sum(dim=1) + eps
    alpha = dot / squared_norm
    return alpha.reshape(batch, *([1] * (empty.ndim - 1)))


def cfg_zero_rescaled_empty(
    empty: H3ModelPrediction,
    reference: H3ModelPrediction,
    *,
    eps: float = 1e-8,
) -> H3ModelPrediction:
    """Project the null field onto the reference field before guidance is applied.

    Per sample and per modality, ``alpha = <reference, u> / (||u||^2 + eps)``
    keeps only the component of the null prediction that the conditional field
    actually opposes; an orthogonal null branch collapses to zero instead of
    being extrapolated away from.
    """
    if (empty.video is None) != (reference.video is None) or (empty.audio is None) != (reference.audio is None):
        raise ValueError("H3 CFG-Zero rescaling requires the same modalities in both predictions")
    video = None
    if empty.video is not None:
        alpha = _cfg_zero_alpha(reference.video, empty.video, eps)
        video = (empty.video.float() * alpha).to(empty.video.dtype)
    audio = None
    if empty.audio is not None:
        alpha = _cfg_zero_alpha(reference.audio, empty.audio, eps)
        audio = (empty.audio.float() * alpha).to(empty.audio.dtype)
    return H3ModelPrediction(video=video, audio=audio)


def guidance_scale_for_sigma(
    configured_scale: float | torch.Tensor, sigma: torch.Tensor, schedule: str, sigma_max: float = 1.0
) -> torch.Tensor:
    """Resolve the per-example guidance scale for one H3 modality.

    ``sigma_max`` caps the schedule: at a (shifted) sigma above it the scale is
    1, i.e. the plain data target. Measured on the released checkpoints the
    implied scale runs to 11-16 in the top of the schedule where the data are
    nearly noise, and a guidance target there multiplies noise by the scale.

    ``configured_scale`` is normally the single authoritative distillation
    scale. It may also be a tensor, which is how a per-sample scale drawn from
    ``--h3_guidance_scale_range`` reaches the schedule: the caller is then
    responsible for a shape that broadcasts against ``sigma`` (e.g. ``[batch,
    1]`` against a per-frame ``[1, frames]`` sigma). The float path is left
    bit-for-bit unchanged.
    """
    if isinstance(configured_scale, torch.Tensor):
        if not configured_scale.is_floating_point():
            raise TypeError("H3 guidance distillation scale must be floating point")
        if configured_scale.device.type == "cpu":
            if bool((configured_scale < 1.0).any()):
                raise ValueError("H3 guidance distillation scale must be at least 1")
        else:
            torch._assert_async((configured_scale >= 1.0).all())
        scale: float | torch.Tensor = configured_scale.to(device=sigma.device, dtype=sigma.dtype)
    else:
        if configured_scale < 1.0:
            raise ValueError("H3 guidance distillation scale must be at least 1")
        scale = configured_scale
    if schedule == "constant":
        if isinstance(scale, torch.Tensor):
            # ``full_like`` cannot carry a per-sample value; the multiply is the
            # broadcasting equivalent and keeps sigma's device and dtype.
            resolved = scale * torch.ones_like(sigma)
        else:
            resolved = torch.full_like(sigma, scale)
    elif schedule == "sigma":
        resolved = 1.0 + (scale - 1.0) * sigma
    else:
        raise ValueError(f"unsupported H3 guidance loss schedule: {schedule}")
    if sigma_max < 1.0:
        resolved = torch.where(sigma > sigma_max, torch.ones_like(resolved), resolved)
    return resolved


def contrastive_guidance_target(
    target: H3ModelPrediction,
    empty: H3ModelPrediction,
    guidance_scale: float | torch.Tensor,
    *,
    audio_guidance_scale: float | torch.Tensor | None = None,
) -> H3ModelPrediction:
    """Construct the guided-field target equivalent to the normalized objective."""
    audio_guidance_scale = guidance_scale if audio_guidance_scale is None else audio_guidance_scale
    video_scale = (
        _expand_scale_values(guidance_scale, target.video)
        if isinstance(guidance_scale, torch.Tensor) and target.video is not None
        else guidance_scale
    )
    audio_scale = (
        _expand_scale_values(audio_guidance_scale, target.audio)
        if isinstance(audio_guidance_scale, torch.Tensor) and target.audio is not None
        else audio_guidance_scale
    )

    def guided(data, null, scale):
        if data is None:
            return None
        # A scale of exactly 1 asks for the plain data target; return it as is
        # rather than through ``null + (data - null)``, whose cancellation is not
        # bit-exact.
        if not isinstance(scale, torch.Tensor) and float(scale) == 1.0:
            return data
        return null + scale * (data - null)

    return H3ModelPrediction(
        video=guided(target.video, empty.video, video_scale),
        audio=guided(target.audio, empty.audio, audio_scale),
    )


def _projected_increment(
    increment: torch.Tensor,
    field: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    batch = increment.shape[0]
    field_flat = field.reshape(batch, -1)
    increment_flat = increment.reshape(batch, -1)
    if mask is None:
        weighted_field = field_flat
    else:
        weighted_field = field_flat * _broadcast_mask(mask, field).to(field.dtype).reshape(batch, -1)
    coefficient = (weighted_field * increment_flat).sum(dim=1) / ((weighted_field * field_flat).sum(dim=1) + eps)
    parallel = coefficient.reshape(batch, *([1] * (increment.ndim - 1))) * field
    return increment - parallel


def _projection_modality(
    target: torch.Tensor,
    base_prompt: torch.Tensor,
    base_empty: torch.Tensor,
    scale: float | torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    scale_values = _expand_scale_values(scale, target) if isinstance(scale, torch.Tensor) else scale
    prompt = base_prompt.float()
    empty = base_empty.float()
    perpendicular = _projected_increment(target.float() - empty, prompt - empty, mask, eps)
    return (prompt + scale_values * perpendicular).to(target.dtype)


def projection_guidance_target(
    target: H3ModelPrediction,
    base_prompt: H3ModelPrediction,
    base_empty: H3ModelPrediction,
    scale: float | torch.Tensor,
    *,
    audio_scale: float | torch.Tensor | None = None,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> H3ModelPrediction:
    """Project the data increment off the frozen base guidance field."""
    if (target.video is None) != (base_prompt.video is None) or (target.video is None) != (base_empty.video is None):
        raise ValueError("H3 projection target requires the same video modality in the target and both base branches")
    if (target.audio is None) != (base_prompt.audio is None) or (target.audio is None) != (base_empty.audio is None):
        raise ValueError("H3 projection target requires the same audio modality in the target and both base branches")
    audio_scale = scale if audio_scale is None else audio_scale
    return H3ModelPrediction(
        video=(
            None
            if target.video is None
            else _projection_modality(target.video, base_prompt.video, base_empty.video, scale, video_mask, eps)
        ),
        audio=(
            None
            if target.audio is None
            else _projection_modality(target.audio, base_prompt.audio, base_empty.audio, audio_scale, audio_mask, eps)
        ),
    )


def _broadcast_mask(mask: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(target, dtype=torch.bool)
    dtype = torch.float32 if mask.is_floating_point() else torch.bool
    mask = mask.to(device=target.device, dtype=dtype)
    if mask.shape == target.shape:
        return mask
    if mask.ndim < 2 or mask.shape[0] != target.shape[0] or mask.shape[1:] != target.shape[-(mask.ndim - 1) :]:
        raise ValueError(f"loss mask shape {tuple(mask.shape)} cannot broadcast to {tuple(target.shape)}")
    shape = (mask.shape[0], *([1] * (target.ndim - mask.ndim)), *mask.shape[1:])
    return mask.view(shape).expand_as(target)


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor | float) -> torch.Tensor:
    """Keep fully masked residuals at zero even when their mask sum vanishes."""
    if isinstance(denominator, torch.Tensor):
        # A tiny divisor can overflow in backward before the mask zeroes the gradient.
        return numerator / torch.where(denominator > 0, denominator, 1.0)
    return numerator / denominator


# A single item may evaluate several objectives on the same immutable masks.
# Keep the cache local to that item, never across steps or optimizer updates.
_MaskStats = dict[tuple, tuple[torch.Tensor, torch.Tensor | float, torch.Tensor | None]]


def _modality_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    sample_weight: torch.Tensor | None,
    mask_normalization: str = "weighted",
    balance: LossBalance = "modality",
    mask_stats: _MaskStats | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int | torch.Tensor, torch.Tensor | float]:
    """Return mean, timestep-weighted sum, active count and pooled mask denominator.

    Modality balance averages normalized item losses. Token balance pools the
    valid elements. Timestep weights scale the residuals in both reductions.
    """
    if prediction.shape != target.shape:
        raise ValueError(f"H3 prediction shape {tuple(prediction.shape)} does not match target {tuple(target.shape)}")
    if mask_normalization not in {"weighted", "active", "full"}:
        raise ValueError(f"unsupported H3 loss mask normalization: {mask_normalization}")
    if target.numel() == 0:
        zero = prediction.sum() * 0.0
        return zero, zero, 0, 0.0

    squared = (prediction - target).float().square()
    elements: int | torch.Tensor = target.numel()
    denominator: torch.Tensor | float = float(target.numel())
    item_denominators = None
    if mask is not None:
        mask_weights = _broadcast_mask(mask, target)
        key = (mask, target.shape, target.device, mask_normalization, balance)
        cached = mask_stats.get(key) if mask_stats is not None else None
        if cached is None:
            elements = (mask_weights > 0).sum()
            if mask_normalization != "full":
                if balance == "modality" and target.shape[0] > 1:
                    axes = tuple(range(1, target.ndim))
                    item_denominators = mask_weights.sum(dim=axes, dtype=torch.float32) if axes else mask_weights.float()
                    denominator = item_denominators.sum()
                else:
                    denominator = mask_weights.sum(dtype=torch.float32)
            if mask_stats is not None and not mask.requires_grad:
                mask_stats[key] = elements, denominator, item_denominators
        else:
            elements, denominator, item_denominators = cached
        squared = squared * mask_weights

    # Reduce before applying timestep weights to avoid another dense loss buffer.
    if sample_weight is None and item_denominators is None:
        total = squared.sum()
        return _safe_divide(total, denominator), total, elements, denominator
    totals = squared.reshape(target.shape[0], -1).sum(dim=1)
    if sample_weight is not None:
        if sample_weight.shape != (target.shape[0],):
            raise ValueError("H3 sample weighting must contain one value per batch item")
        totals = totals * sample_weight.to(device=squared.device, dtype=torch.float32)
    total = totals.sum()
    if item_denominators is not None:
        item_means = _safe_divide(totals, item_denominators)
        active_items = (item_denominators > 0).to(dtype=item_means.dtype)
        mean = _safe_divide((item_means * active_items).sum(), active_items.sum())
    else:
        mean = _safe_divide(total, denominator)
    return mean, total, elements, denominator


def _combine_modalities(
    video: torch.Tensor,
    audio: torch.Tensor,
    video_elements: int | torch.Tensor,
    audio_elements: int | torch.Tensor,
    video_weight: float,
    audio_weight: float,
    video_denominator: float | torch.Tensor,
    audio_denominator: float | torch.Tensor,
) -> torch.Tensor:
    # Unmasked and gated modalities already have host counts. Never ask Python
    # to branch on a masked count, including when both modalities are empty.
    video_active = video_elements > 0
    audio_active = audio_elements > 0
    active_video_weight = video_active * video_weight
    active_audio_weight = audio_active * audio_weight
    numerator = active_video_weight * video + active_audio_weight * audio
    if isinstance(video_denominator, torch.Tensor) or isinstance(audio_denominator, torch.Tensor):
        denominator = active_video_weight * video_denominator + active_audio_weight * audio_denominator
    else:
        # Modality and full normalization used a Python float sum. Select the
        # pre-summed value to avoid rounding individual weights before adding.
        v = video_weight * video_denominator
        a = audio_weight * audio_denominator
        if isinstance(video_active, torch.Tensor) and isinstance(audio_active, torch.Tensor):
            denominator = torch.where(video_active, torch.where(audio_active, v + a, v), torch.where(audio_active, a, 1.0))
        elif isinstance(video_active, torch.Tensor):
            denominator = torch.where(video_active, v + (a if audio_active else 0.0), a if audio_active else 1.0)
        elif isinstance(audio_active, torch.Tensor):
            denominator = torch.where(audio_active, a + (v if video_active else 0.0), v if video_active else 1.0)
        else:
            denominator = (v if video_active else 0.0) + (a if audio_active else 0.0) or 1.0
        return numerator / denominator
    return _safe_divide(numerator, denominator)


def _joint_loss(
    prediction: H3ModelPrediction,
    target: H3ModelPrediction,
    *,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    video_sample_weight: torch.Tensor | None = None,
    audio_sample_weight: torch.Tensor | None = None,
    balance: LossBalance = "token",
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
    mask_normalization: str = "weighted",
    mask_stats: _MaskStats | None = None,
) -> H3JointLoss:
    if balance not in {"token", "modality"}:
        raise ValueError(f"unsupported H3 loss balance: {balance}")
    if video_weight < 0 or audio_weight < 0 or video_weight + audio_weight <= 0:
        raise ValueError("H3 video/audio loss weights must be non-negative and not both zero")

    zero_source = prediction.video if prediction.video is not None else prediction.audio
    if zero_source is None:
        raise ValueError("H3 prediction contains no target modality")
    zero = zero_source.sum() * 0.0
    if sample_weight is not None and (video_sample_weight is not None or audio_sample_weight is not None):
        raise ValueError("pass either shared or per-modality H3 sample weights, not both")
    video_sample_weight = sample_weight if video_sample_weight is None else video_sample_weight
    audio_sample_weight = sample_weight if audio_sample_weight is None else audio_sample_weight
    # A zero modality weight contributes nothing to the total, so its squared
    # error is never computed: it is the largest allocation in an observed-modality
    # (v2a/a2v) step, and materializing it only to multiply by zero also reported a
    # meaningless ``loss/video``/``loss/audio`` value for the conditioning modality.
    if prediction.video is None or target.video is None or video_weight == 0:
        if (prediction.video is None) != (target.video is None):
            raise ValueError("H3 video prediction and target presence differ")
        video_mean, video_total, video_elements, video_denominator = zero, zero, 0, 0.0
    else:
        loss_args = (prediction.video, target.video, video_mask, video_sample_weight)
        video_mean, video_total, video_elements, video_denominator = (
            _modality_loss(*loss_args)
            if video_mask is None and mask_normalization == "weighted"
            else _modality_loss(*loss_args, mask_normalization, balance, mask_stats)
        )
    if prediction.audio is None or target.audio is None or audio_weight == 0:
        if (prediction.audio is None) != (target.audio is None):
            raise ValueError("H3 audio prediction and target presence differ")
        audio_mean, audio_total, audio_elements, audio_denominator = zero, zero, 0, 0.0
    else:
        loss_args = (prediction.audio, target.audio, audio_mask, audio_sample_weight)
        audio_mean, audio_total, audio_elements, audio_denominator = (
            _modality_loss(*loss_args)
            if audio_mask is None and mask_normalization == "weighted"
            else _modality_loss(*loss_args, mask_normalization, balance, mask_stats)
        )

    loss = _combine_modalities(
        video_mean if balance == "modality" else video_total,
        audio_mean if balance == "modality" else audio_total,
        video_elements,
        audio_elements,
        video_weight,
        audio_weight,
        1.0 if balance == "modality" else video_denominator,
        1.0 if balance == "modality" else audio_denominator,
    )
    return H3JointLoss(loss, video_mean, audio_mean, video_elements, audio_elements)


@torch.no_grad()
def target_slot_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    mask_normalization: str = "weighted",
) -> list[torch.Tensor]:
    """Detached video velocity loss of each one-frame target slot.

    Slot ``k`` is latent frame ``k`` of a ``[B, C, slots, H, W]`` target. The
    loss mask is broadcast to the full target first and then sliced with it, so
    each slot is reduced exactly as the video loss reduces its own elements.
    """
    if prediction.ndim != 5 or prediction.shape != target.shape:
        raise ValueError(f"H3 target slot losses need matching [B, C, slots, H, W] tensors, got {tuple(prediction.shape)}")
    full_mask = None if mask is None else _broadcast_mask(mask, target)
    return [
        _modality_loss(
            prediction[:, :, slot : slot + 1],
            target[:, :, slot : slot + 1],
            None if full_mask is None else full_mask[:, :, slot : slot + 1],
            None,
            mask_normalization,
        )[0].detach()
        for slot in range(target.shape[2])
    ]


def joint_velocity_loss(
    prediction: H3ModelPrediction,
    inputs: H3JointNoisyInputs,
    *,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    video_sample_weight: torch.Tensor | None = None,
    audio_sample_weight: torch.Tensor | None = None,
    balance: LossBalance = "token",
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
    mask_normalization: str = "weighted",
    mask_stats: _MaskStats | None = None,
) -> H3JointLoss:
    """Reduce video and audio velocity errors with explicit modality balancing."""
    return _joint_loss(
        prediction,
        H3ModelPrediction(inputs.video_target, inputs.audio_target),
        video_mask=video_mask,
        audio_mask=audio_mask,
        sample_weight=sample_weight,
        video_sample_weight=video_sample_weight,
        audio_sample_weight=audio_sample_weight,
        balance=balance,
        video_weight=video_weight,
        audio_weight=audio_weight,
        mask_stats=mask_stats,
        mask_normalization=mask_normalization,
    )


def joint_teacher_match_loss(
    prediction: H3ModelPrediction,
    reference: H3ModelPrediction,
    *,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    audio_sample_weight: torch.Tensor | None = None,
    balance: LossBalance = "token",
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
    mag_weight: float = 1.0,
    dc_weight: float = 1.0,
    mask_normalization: str = "weighted",
) -> H3JointLoss:
    """Decomposed teacher match on video and ordinary data MSE on audio."""
    if balance not in {"token", "modality"}:
        raise ValueError(f"unsupported H3 loss balance: {balance}")
    if video_weight < 0 or audio_weight < 0 or video_weight + audio_weight <= 0:
        raise ValueError("H3 video/audio loss weights must be non-negative and not both zero")
    zero_source = prediction.video if prediction.video is not None else prediction.audio
    if zero_source is None:
        raise ValueError("H3 prediction contains no target modality")
    zero = zero_source.sum() * 0.0
    if prediction.video is None or reference.video is None or video_weight == 0:
        if (prediction.video is None) != (reference.video is None):
            raise ValueError("H3 video prediction and target presence differ")
        video_mean, video_total, video_elements, video_denominator = zero, zero, 0, 0.0
    else:
        teacher = reference.video.detach().float()
        student = prediction.video.float()
        valid = None if video_mask is None else _broadcast_mask(video_mask, student)
        if dc_weight != 1.0:
            student = dc_attenuated_prediction(student, teacher, dc_weight, mask=valid)
        video_total, weighted_elements = decomposed_flow_loss(student, teacher, mag_weight=mag_weight, dir_weight=1.0, mask=valid)
        video_denominator = float(student.numel()) if mask_normalization == "full" else weighted_elements
        video_mean = _safe_divide(video_total, video_denominator)
        video_elements = student.numel() if valid is None else (valid > 0).sum()
    if prediction.audio is None or reference.audio is None or audio_weight == 0:
        if (prediction.audio is None) != (reference.audio is None):
            raise ValueError("H3 audio prediction and target presence differ")
        audio_mean, audio_total, audio_elements, audio_denominator = zero, zero, 0, 0.0
    else:
        audio_mean, audio_total, audio_elements, audio_denominator = _modality_loss(
            prediction.audio,
            reference.audio.detach(),
            audio_mask,
            audio_sample_weight,
            mask_normalization,
            balance,
        )
    loss = _combine_modalities(
        video_mean if balance == "modality" else video_total,
        audio_mean if balance == "modality" else audio_total,
        video_elements,
        audio_elements,
        video_weight,
        audio_weight,
        1.0 if balance == "modality" else video_denominator,
        1.0 if balance == "modality" else audio_denominator,
    )
    return H3JointLoss(loss, video_mean, audio_mean, video_elements, audio_elements)


def joint_prediction_loss(
    prediction: H3ModelPrediction,
    reference: H3ModelPrediction,
    *,
    video_mask: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    video_sample_weight: torch.Tensor | None = None,
    audio_sample_weight: torch.Tensor | None = None,
    balance: LossBalance = "token",
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
    mask_normalization: str = "weighted",
    mask_stats: _MaskStats | None = None,
) -> H3JointLoss:
    """Measure drift from a detached base-model prediction.

    This is function-space preservation, not CFG distillation: callers must
    evaluate both branches on identical noisy inputs and conditioning.
    """
    detached_reference = H3ModelPrediction(
        reference.video.detach() if reference.video is not None else None,
        reference.audio.detach() if reference.audio is not None else None,
    )
    return _joint_loss(
        prediction,
        detached_reference,
        video_mask=video_mask,
        audio_mask=audio_mask,
        sample_weight=sample_weight,
        video_sample_weight=video_sample_weight,
        audio_sample_weight=audio_sample_weight,
        balance=balance,
        video_weight=video_weight,
        audio_weight=audio_weight,
        mask_stats=mask_stats,
        mask_normalization=mask_normalization,
    )
