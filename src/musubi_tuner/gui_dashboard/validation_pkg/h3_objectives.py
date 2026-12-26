from __future__ import annotations

import math

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig

from .common import _make_issue


def _validate_h3_objectives(config: ProjectConfig, effective_training, errors, warnings) -> None:
    t = config.training
    guidance_range: tuple[float, float] | None = None
    if t.h3_guidance_scale_range:
        pieces = [piece.strip() for piece in str(t.h3_guidance_scale_range).split(",")]
        try:
            bounds = tuple(float(piece) for piece in pieces)
        except ValueError:
            bounds = ()
        if len(bounds) != 2 or not all(math.isfinite(bound) for bound in bounds):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_scale_range",
                    "H3 guidance scale range must be two finite numbers, 'LOWER,UPPER'.",
                    label="H3 Guidance Scale Range",
                    page="training",
                )
            )
        elif bounds[0] <= 1.0 or bounds[0] > bounds[1]:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_scale_range",
                    "H3 guidance scale range must satisfy 1 < LOWER <= UPPER.",
                    label="H3 Guidance Scale Range",
                    page="training",
                )
            )
        else:
            guidance_range = (bounds[0], bounds[1])
        if t.h3_guidance_distillation_scale is not None:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_scale_range",
                    "H3 guidance scale range replaces the single distillation scale; set one, not both.",
                    label="H3 Guidance Scale Range",
                    page="training",
                )
            )
    overlay_multiplier = float(t.h3_overlay_weights_multiplier)
    if not math.isfinite(overlay_multiplier):
        errors.append(
            _make_issue(
                "error",
                "training.h3_overlay_weights_multiplier",
                "H3 overlay weights multiplier must be finite.",
                label="H3 Overlay Weights Multiplier",
                page="training",
            )
        )
    elif overlay_multiplier != 1.0 and not t.h3_overlay_weights:
        errors.append(
            _make_issue(
                "error",
                "training.h3_overlay_weights_multiplier",
                "H3 overlay weights multiplier requires an overlay LoRA path.",
                label="H3 Overlay Weights Multiplier",
                page="training",
            )
        )
    if t.h3_overlay_training_only and not t.h3_overlay_weights:
        errors.append(
            _make_issue(
                "error",
                "training.h3_overlay_training_only",
                "H3 training-only overlay mode requires an overlay LoRA path.",
                label="H3 Overlay Training Only",
                page="training",
            )
        )
    if t.h3_validate_without_overlay and t.base_weights:
        errors.append(
            _make_issue(
                "error",
                "training.h3_validate_without_overlay",
                "Validating without the overlay measures against the stock checkpoint and cannot be combined with base weights.",
                label="H3 Validate Without Overlay",
                page="training",
            )
        )
    if t.h3_validate_without_overlay and not t.h3_overlay_training_only:
        errors.append(
            _make_issue(
                "error",
                "training.h3_validate_without_overlay",
                "Validating without the overlay requires H3 training-only overlay mode.",
                label="H3 Validate Without Overlay",
                page="training",
            )
        )
    if (
        t.h3_overlay_training_only
        and not t.h3_validate_without_overlay
        and (t.h3_validation_field_probe or t.h3_validation_rollout_probe > 0)
    ):
        errors.append(
            _make_issue(
                "error",
                "training.h3_overlay_training_only",
                "H3 training-only overlay mode needs Validate Without Overlay to use validation field or rollout probes.",
                label="H3 Overlay Training Only",
                page="training",
            )
        )
    if t.h3_guidance_distillation_scale is not None or guidance_range is not None:
        scale = float(t.h3_guidance_distillation_scale) if t.h3_guidance_distillation_scale is not None else sum(guidance_range) / 2
        if not math.isfinite(scale) or scale <= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_distillation_scale",
                    "H3 guidance distillation scale must be finite and greater than 1.",
                    label="H3 Guidance Distillation Scale",
                    page="training",
                )
            )
        if not config.caching.h3_cache_guidance_empty:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_cache_guidance_empty",
                    "H3 guidance training requires cached empty-text conditioning.",
                    label="H3 Cache Guidance Empty",
                    page="caching",
                )
            )
        if float(t.network_dropout or 0.0) > 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.network_dropout",
                    "H3 guidance-consistent training cannot replay neuron dropout across different prompt lengths. Use rank or module dropout instead.",
                    label="Network Dropout",
                    page="training",
                )
            )
    preservation_weight = float(t.h3_base_preservation_loss_weight)
    if not math.isfinite(preservation_weight) or preservation_weight < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_base_preservation_loss_weight",
                "H3 base preservation loss weight must be finite and non-negative.",
                label="H3 Base Preservation Loss Weight",
                page="training",
            )
        )
    preservation_probability = float(t.h3_base_preservation_probability)
    if not math.isfinite(preservation_probability) or not 0 < preservation_probability <= 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_base_preservation_probability",
                "H3 base preservation probability must be finite and lie in (0, 1].",
                label="H3 Base Preservation Probability",
                page="training",
            )
        )
    dop_weight = float(t.h3_dop_loss_weight)
    if not math.isfinite(dop_weight) or dop_weight < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_dop_loss_weight",
                "H3 DOP loss weight must be finite and non-negative.",
                label="H3 DOP Loss Weight",
                page="training",
            )
        )
    dop_probability = float(t.h3_dop_probability)
    if not math.isfinite(dop_probability) or not 0 < dop_probability <= 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_dop_probability",
                "H3 DOP probability must be finite and lie in (0, 1].",
                label="H3 DOP Probability",
                page="training",
            )
        )
    two_teacher_weight = float(t.h3_two_teacher_loss_weight)
    if not math.isfinite(two_teacher_weight) or two_teacher_weight < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_two_teacher_loss_weight",
                "H3 two-teacher loss weight must be finite and non-negative.",
                label="H3 Two-Teacher Loss Weight",
                page="training",
            )
        )
    elif two_teacher_weight > 0:
        if int(t.h3_two_teacher_snapshot_step or 0) < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_snapshot_step",
                    "H3 two-teacher snapshot step must not be negative.",
                    label="H3 Two-Teacher Snapshot Step",
                    page="training",
                )
            )
        if t.h3_two_teacher_snapshot_step and t.h3_two_teacher_weights.strip():
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_snapshot_step",
                    "H3 two-teacher distillation takes one teacher: the snapshot step trains its own, so clear "
                    "the teacher LoRA path.",
                    label="H3 Two-Teacher Snapshot Step",
                    page="training",
                )
            )
        if not t.h3_two_teacher_snapshot_step and not t.h3_two_teacher_weights.strip():
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_weights",
                    "H3 two-teacher distillation requires the concept teacher's LoRA.",
                    label="H3 Two-Teacher Weights",
                    page="training",
                )
            )
        if not t.h3_dop_trigger.strip() or t.h3_dop_caption_mode != "bare":
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_loss_weight",
                    "H3 two-teacher distillation needs a trigger-free text cache: set the DOP trigger and the bare caption mode.",
                    label="H3 Two-Teacher Loss Weight",
                    page="training",
                )
            )
        if effective_training.h3_training_mode in {"ref2va", "ref2va_omni"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_loss_weight",
                    "H3 two-teacher distillation is not supported for Ref2VA.",
                    label="H3 Two-Teacher Loss Weight",
                    page="training",
                )
            )
        # Under the snapshot step these two are the acquisition phase and stand
        # down when the teacher is frozen, so only the single-phase form rejects
        # them; this mirrors the trainer's own rule.
        rejected = [("h3_adapter_prompt_only", "prompt-only adapter forwards")]
        if not t.h3_two_teacher_snapshot_step:
            rejected.append(("h3_rollout_supervision", "rollout supervision"))
        for field, what in rejected:
            if getattr(t, field, False):
                errors.append(
                    _make_issue(
                        "error",
                        "training.h3_two_teacher_loss_weight",
                        f"H3 two-teacher distillation does not combine with {what}.",
                        label="H3 Two-Teacher Loss Weight",
                        page="training",
                    )
                )
        if t.h3_guidance_distillation_scale is not None and not t.h3_two_teacher_snapshot_step:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_two_teacher_loss_weight",
                    "H3 two-teacher distillation does not combine with guidance distillation.",
                    label="H3 Two-Teacher Loss Weight",
                    page="training",
                )
            )
        if config.caching.h3_dop_trigger != t.h3_dop_trigger or config.caching.h3_dop_caption_mode != t.h3_dop_caption_mode:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_dop_trigger",
                    "The cached trigger and caption mode must match the ones two-teacher distillation trains with.",
                    label="H3 DOP Trigger",
                    page="caching",
                )
            )
    for name, label in (
        ("h3_two_teacher_multiplier", "H3 Two-Teacher Multiplier"),
        ("h3_two_teacher_bare_weight", "H3 Two-Teacher Bare Weight"),
        ("h3_two_teacher_data_weight", "H3 Two-Teacher Data Weight"),
    ):
        value = float(getattr(t, name))
        if not math.isfinite(value) or value < 0:
            errors.append(
                _make_issue(
                    "error",
                    f"training.{name}",
                    f"{label} must be finite and non-negative.",
                    label=label,
                    page="training",
                )
            )
    two_teacher_sigma_min = float(t.h3_two_teacher_sigma_min)
    if not math.isfinite(two_teacher_sigma_min) or not 0 <= two_teacher_sigma_min < 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_two_teacher_sigma_min",
                "H3 two-teacher sigma minimum must be finite and lie in [0, 1).",
                label="H3 Two-Teacher Sigma Minimum",
                page="training",
            )
        )
    dop_sigma_min = float(t.h3_dop_sigma_min)
    if not math.isfinite(dop_sigma_min) or not 0 <= dop_sigma_min < 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_dop_sigma_min",
                "H3 DOP sigma minimum must be finite and lie in [0, 1).",
                label="H3 DOP Sigma Minimum",
                page="training",
            )
        )
    if dop_weight > 0:
        bare_mode = t.h3_dop_caption_mode == "bare"
        if not t.h3_dop_trigger.strip() or (not bare_mode and not t.h3_dop_class_prompt.strip()):
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_dop_trigger",
                    "H3 DOP requires a trigger, and a class prompt unless the caption mode is bare.",
                    label="H3 DOP Trigger",
                    page="training",
                )
            )
        if effective_training.h3_training_mode in {"ref2va", "ref2va_omni"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_dop_loss_weight",
                    "H3 DOP is not supported for Ref2VA.",
                    label="H3 DOP Loss Weight",
                    page="training",
                )
            )
        if (
            config.caching.h3_dop_trigger != t.h3_dop_trigger
            or config.caching.h3_dop_class_prompt != t.h3_dop_class_prompt
            or config.caching.h3_dop_caption_mode != t.h3_dop_caption_mode
        ):
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_dop_trigger",
                    "The H3 text-cache DOP trigger, class prompt and caption mode must match training.",
                    label="H3 DOP Cache",
                    page="caching",
                )
            )
    guidance_probability = float(t.h3_guidance_distillation_probability)
    if not math.isfinite(guidance_probability) or not 0 < guidance_probability <= 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_guidance_distillation_probability",
                "H3 guidance distillation probability must be finite and lie in (0, 1].",
                label="H3 Guidance Distillation Probability",
                page="training",
            )
        )
    elif guidance_probability < 1 and t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range:
        errors.append(
            _make_issue(
                "error",
                "training.h3_guidance_distillation_probability",
                "H3 guidance distillation probability requires a guidance distillation scale.",
                label="H3 Guidance Distillation Probability",
                page="training",
            )
        )
    if t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range:
        if t.h3_guidance_null_source != "live":
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_null_source",
                    "H3 guidance null source requires a guidance distillation scale.",
                    label="H3 Guidance Null Source",
                    page="training",
                )
            )
        if t.h3_guidance_cfg_zero:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guidance_cfg_zero",
                    "H3 guidance CFG-Zero rescaling requires a guidance distillation scale.",
                    label="H3 Guidance CFG Zero",
                    page="training",
                )
            )
    if t.h3_null_anchor_reuse_empty and (
        t.h3_guidance_distillation_scale is None or t.h3_guidance_null_source != "frozen" or t.h3_guidance_null_anchor_weight <= 0
    ):
        warnings.append(
            _make_issue(
                "warning",
                "training.h3_null_anchor_reuse_empty",
                "Null-anchor empty reuse has no effect without guidance, a frozen null source, and a positive null-anchor weight.",
                label="Reuse Empty Null Anchor",
                page="training",
            )
        )
    if t.h3_null_anchor_shared_draws and t.h3_guidance_null_anchor_weight <= 0:
        warnings.append(
            _make_issue(
                "warning",
                "training.h3_null_anchor_shared_draws",
                "Shared null-anchor draws have no effect without a positive null-anchor weight.",
                label="Shared Null-Anchor Draws",
                page="training",
            )
        )
    if t.h3_fuse_frozen_teachers and (
        (t.h3_guidance_distillation_scale is None and not t.h3_guidance_scale_range)
        or t.h3_guidance_null_source != "frozen"
        or preservation_weight <= 0
    ):
        errors.append(
            _make_issue(
                "error",
                "training.h3_fuse_frozen_teachers",
                "Fused H3 teachers require frozen null guidance and active base preservation.",
                label="Fuse Frozen H3 Teachers",
                page="training",
            )
        )
    spatial_density_jitter = float(t.h3_spatial_density_jitter)
    if not math.isfinite(spatial_density_jitter) or spatial_density_jitter < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_spatial_density_jitter",
                "H3 spatial density jitter must be finite and non-negative.",
                label="H3 Spatial Density Jitter",
                page="training",
            )
        )
    modality_loss_weights = (
        ("h3_video_loss_weight", float(t.h3_video_loss_weight), "H3 Video Loss Weight"),
        ("h3_audio_loss_weight", float(t.h3_audio_loss_weight), "H3 Audio Loss Weight"),
    )
    for field, value, label in modality_loss_weights:
        if not math.isfinite(value) or value < 0:
            errors.append(
                _make_issue(
                    "error",
                    f"training.{field}",
                    f"{label} must be finite and non-negative.",
                    label=label,
                    page="training",
                )
            )
    if all(math.isfinite(value) and value == 0 for _, value, _ in modality_loss_weights):
        errors.append(
            _make_issue(
                "error",
                "training.h3_video_loss_weight",
                "At least one H3 modality loss weight must be positive.",
                label="H3 Modality Loss Weights",
                page="training",
            )
        )
    if t.h3_observed_modality == "video" and t.h3_audio_loss_weight == 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_audio_loss_weight",
                "Video-observed H3 training generates audio and requires a positive audio loss weight.",
                label="H3 Audio Loss Weight",
                page="training",
            )
        )
    if t.h3_observed_modality == "audio" and t.h3_video_loss_weight == 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_video_loss_weight",
                "Audio-observed H3 training generates video and requires a positive video loss weight.",
                label="H3 Video Loss Weight",
                page="training",
            )
        )
    focus_probability = float(t.h3_timestep_focus_probability)
    if not 0.0 <= focus_probability <= 1.0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_timestep_focus_probability",
                "H3 timestep focus probability must be between 0 and 1.",
                label="H3 Timestep Focus Probability",
                page="training",
            )
        )
    if focus_probability > 0:
        if not 0.0 <= t.h3_timestep_focus_min < t.h3_timestep_focus_max <= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_timestep_focus_min",
                    "H3 timestep focus must satisfy 0 <= minimum < maximum <= 1.",
                    label="H3 Timestep Focus Band",
                    page="training",
                )
            )
        if t.h3_timestep_sampling != "uniform":
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_timestep_sampling",
                    "H3 timestep focus requires uniform timestep sampling.",
                    label="H3 Timestep Sampling",
                    page="training",
                )
            )
        if t.min_timestep is not None or t.max_timestep is not None:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_timestep_focus_probability",
                    "H3 timestep focus cannot be combined with minimum or maximum timestep clipping.",
                    label="H3 Timestep Focus Probability",
                    page="training",
                )
            )
    for field, value, label in (
        ("h3_frame_sigma_jitter", t.h3_frame_sigma_jitter, "H3 Frame Sigma Jitter"),
        ("h3_caption_dropout_rate", t.h3_caption_dropout_rate, "H3 Caption Dropout"),
    ):
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0 or numeric > 1:
            errors.append(
                _make_issue(
                    "error",
                    f"training.{field}",
                    f"{label} must be finite and lie in [0, 1].",
                    label=label,
                    page="training",
                )
            )
    if t.h3_caption_dropout_rate > 0 and not config.caching.h3_cache_guidance_empty:
        errors.append(
            _make_issue(
                "error",
                "caching.h3_cache_guidance_empty",
                "H3 caption dropout requires cached empty-text conditioning.",
                label="H3 Cache Guidance Empty",
                page="caching",
            )
        )
