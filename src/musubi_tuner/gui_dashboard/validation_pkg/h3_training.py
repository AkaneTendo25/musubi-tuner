from __future__ import annotations

import argparse
import ast
import math
import re
import shlex
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.minimax_h3.options import parse_reamplify_schedule, parse_scale_schedule

from .common import _accelerate_num_processes, _build_report, _has_text, _make_issue, _normalized_cli_args
from .h3_dataset import (
    _h3_cache_route_extra_args,
    _h3_cache_route_settings,
    _h3_owned_2d_sds_conflict,
    _h3_reference_timing_extra_args,
    _validate_h3_cache_route_identity,
    _validate_h3_dataset_entry,
)
from .h3_objectives import _validate_h3_objectives


def _validate_sample_worker(t, errors, section, page):
    device = t.h3_async_sample_vae_device.strip()
    if not device:
        return
    if t.h3_sample_vae_queue_dir.strip():
        message = "Choose either a sample VAE device or a sample queue directory."
    else:
        if re.fullmatch(r"cpu|cuda:[1-9][0-9]*", device):
            return
        message = "Use cpu or another CUDA device such as cuda:1."
    errors.append(_make_issue("error", f"{section}.h3_async_sample_vae_device", message, page=page))


def _validate_h3_training(config: ProjectConfig, errors, warnings) -> dict[str, Any]:
    t = config.training
    from musubi_tuner.gui_dashboard.h3_training_validation import validate_h3_training_options

    validate_h3_training_options(config, errors, warnings)
    training_defaults = argparse.Namespace(
        h3_reference_route=t.h3_reference_route or "dual",
        h3_training_mode=t.h3_training_mode,
        one_frame=t.h3_one_frame,
        dataset_config=t.dataset_config or None,
        config_file=t.config_file or None,
    )
    effective_training, training_args_error = _h3_cache_route_extra_args(t.extra_args, training_defaults, route="training")
    effective_cache, _ = _h3_cache_route_settings(config.caching)
    gui_dataset_active = not (effective_training.dataset_config or effective_training.config_file or t.dataset_manifest)
    if training_args_error:
        errors.append(_make_issue("error", "training.extra_args", f"Invalid H3 arguments: {training_args_error}", page="training"))
    _validate_h3_cache_route_identity(config, errors, warnings, consumer="training")
    reference_fps, reference_stride, timing_error = _h3_reference_timing_extra_args(
        t.extra_args, t.reference_video_fps, t.h3_reference_video_stride_rope, route="training"
    )
    if timing_error:
        errors.append(
            _make_issue("error", "training.extra_args", f"Invalid reference timing arguments: {timing_error}", page="training")
        )
    if not math.isfinite(reference_fps) or reference_fps < 0 or (reference_stride and reference_fps == 0):
        errors.append(
            _make_issue(
                "error",
                "training.reference_video_fps",
                "Reference FPS must be finite and non-negative, and positive with source-time RoPE.",
                label="Reference Video FPS",
                page="training",
            )
        )
    if (
        gui_dataset_active
        and any(entry.fp_1f_clean_indices is not None for entry in (*config.dataset.datasets, *config.dataset.validation_datasets))
        and not effective_training.one_frame
    ):
        errors.append(
            _make_issue(
                "error",
                "training.h3_one_frame",
                "Datasets with fp_1f_clean_indices require H3 one-frame training.",
                label="H3 One Frame",
                page="training",
            )
        )
    allowed_h3_timestep_sampling = {"uniform", "sigmoid", "shift", "logsnr", "sigma"}
    if t.h3_timestep_sampling not in allowed_h3_timestep_sampling:
        errors.append(
            _make_issue(
                "error",
                "training.h3_timestep_sampling",
                "H3 timestep sampling must use an unshifted base distribution: uniform, sigmoid, shift, logsnr, or sigma.",
                label="H3 Timestep Sampling",
                page="training",
            )
        )
    if t.num_timestep_buckets is not None and t.h3_timestep_sampling == "sigma":
        errors.append(
            _make_issue(
                "error",
                "training.num_timestep_buckets",
                "H3 sigma sampling does not consume timestep buckets; use uniform or disable bucketing.",
                label="Timestep Buckets",
                page="training",
            )
        )
    cache_task = effective_cache.task
    compatible_tasks = (
        {"t2va", "i2va", "fl2va", "l2va"}
        if effective_training.h3_training_mode == "fl2va"
        else {effective_training.h3_training_mode}
    )
    if gui_dataset_active and cache_task not in compatible_tasks:
        errors.append(
            _make_issue(
                "error",
                "caching.h3_task",
                f"H3 {effective_training.h3_training_mode.upper()} training is incompatible with {cache_task.upper()} text caches.",
                label="H3 Conditioning Task",
                page="caching",
            )
        )
    if not _has_text(t.h3_model):
        errors.append(
            _make_issue("error", "training.h3_model", "MiniMax H3 DiT checkpoint is required.", label="H3 Model", page="training")
        )

    def h3_error(field: str, message: str) -> None:
        errors.append(_make_issue("error", f"training.{field}", message, page="training"))

    network_args = tuple(_normalized_cli_args(t.network_args))

    if t.h3_lora_owned_2d:
        if t.h3_training_type == "learned_context":
            h3_error("h3_lora_owned_2d", "Owned 2-D LoRA requires LoRA or slider training.")
        elif _h3_owned_2d_sds_conflict(t.network_args, t.extra_args):
            h3_error("h3_lora_owned_2d", "Owned 2-D LoRA does not support SDS-LoRA.")

    new_float_controls = (
        "h3_field_preservation_weight",
        "h3_projection_scale",
        "h3_repair_reference_weight",
        "h3_repair_null_anchor_weight",
        "h3_repair_preservation_probability",
        "h3_repair_caption_probability",
        "h3_reamplify_probability",
        "h3_rollout_inactive_weight",
        "h3_rollout_inactive_probability",
        "h3_teacher_ema_decay",
        "h3_rollout_teacher_match_sigma_max",
        "h3_rollout_teacher_match_dc_weight",
        "h3_rollout_teacher_match_mag_weight",
        "h3_rollout_teacher_match_preservation_weight",
        "h3_sparse_teacher_loss_weight",
    )
    for field in new_float_controls:
        value = getattr(t, field)
        if value is not None and not math.isfinite(value):
            h3_error(field, "This H3 control must be finite.")

    repair_options = (
        t.h3_repair_scale is not None
        or t.h3_repair_reference_weight != 0
        or t.h3_repair_null_anchor_weight != 0
        or t.h3_repair_preservation_probability != 0
        or t.h3_repair_caption_anchors != 4
        or t.h3_repair_caption_probability != 1
        or t.h3_repair_sigma_weight is not None
        or t.h3_repair_target_multiplier is not None
    )
    if repair_options and t.h3_repair_reference is None:
        h3_error("h3_repair_reference", "Repair options require an empty or caption repair reference.")
    if t.h3_repair_reference is not None and t.h3_repair_scale is None:
        h3_error("h3_repair_scale", "Repair requires a reconstruction scale.")
    if t.h3_repair_scale is not None:
        try:
            repair_schedule = parse_scale_schedule(t.h3_repair_scale)
            for field, lengths in (("h3_repair_sigma_weight", (2, 3)), ("h3_repair_target_multiplier", (3,))):
                raw_values = getattr(t, field)
                if raw_values is None:
                    continue
                values = tuple(float(item.strip()) for item in raw_values.split(","))
                if len(values) not in lengths or any(not math.isfinite(value) or value <= 0 for value in values):
                    raise ValueError(f"{field} requires {lengths} finite positive values")
            if t.h3_repair_target_multiplier:
                for sigma, multiplier in zip((0.40, 0.80, 0.95), values):
                    scale = max(1.0, repair_schedule[0] + repair_schedule[1] * sigma)
                    if multiplier * (1 - 1 / scale) > 1 + 1e-7:
                        raise ValueError("h3_repair_target_multiplier extrapolates past the reference branch")
        except (TypeError, ValueError) as error:
            h3_error("h3_repair_scale", str(error))
    repair_conflicts = (
        t.h3_guidance_distillation_scale is not None
        or bool(t.h3_guidance_scale_range)
        or bool(getattr(t, "h3_teacher_matching", False))
        or t.h3_rollout_supervision
        or t.h3_two_teacher_loss_weight > 0
        or t.h3_two_teacher_snapshot_step > 0
        or t.h3_base_preservation_loss_weight > 0
        or t.h3_guidance_null_anchor_weight > 0
        or t.h3_dop_loss_weight > 0
        or t.h3_frame_sigma_jitter > 0
        or t.h3_qwen_control_dropout_rate > 0
        or t.h3_adapter_prompt_only
        or bool(t.h3_overlay_weights)
        or t.crepa
        or (t.network_dropout is not None and t.network_dropout != 0)
        or any(
            item.strip().lower().startswith(("dropout=", "rank_dropout=", "module_dropout="))
            and item.split("=", 1)[1].strip() not in ("0", "0.0")
            for item in network_args
        )
    )
    if t.h3_repair_reference is not None and repair_conflicts:
        h3_error("h3_repair_reference", "Repair conflicts with another target-changing or auxiliary H3 objective.")
    if t.h3_repair_reference == "empty" and t.h3_repair_reference_weight != 0:
        h3_error("h3_repair_reference_weight", "Empty repair requires reference weight 0.")
    if t.h3_repair_reference_weight < 0 or t.h3_repair_null_anchor_weight < 0:
        h3_error("h3_repair_reference_weight", "Repair reference and null-anchor weights must be non-negative.")
    if t.h3_repair_reference != "caption" and (t.h3_repair_caption_anchors != 4 or t.h3_repair_caption_probability != 1):
        h3_error("h3_repair_caption_anchors", "Caption anchor controls require caption repair.")
    if t.h3_repair_caption_anchors < 1:
        h3_error("h3_repair_caption_anchors", "Caption repair requires at least one anchor.")
    if not 0 < t.h3_repair_caption_probability <= 1:
        h3_error("h3_repair_caption_probability", "Caption repair probability must lie in (0, 1].")
    if not 0 <= t.h3_repair_preservation_probability < 1:
        h3_error("h3_repair_preservation_probability", "Repair preservation probability must lie in [0, 1).")
    if t.h3_field_preservation_weight < 0 or t.h3_field_preservation_steps < 0:
        h3_error("h3_field_preservation_weight", "Field preservation weight and steps must be non-negative.")
    if t.h3_field_preservation_steps and t.h3_field_preservation_weight <= 0:
        h3_error("h3_field_preservation_steps", "A field-preservation window requires a positive weight.")
    if t.h3_field_preservation_weight > 0 and t.h3_adapter_prompt_only:
        h3_error("h3_field_preservation_weight", "Field preservation requires live prompt and empty adapter branches.")
    classic_staged = bool(t.blocks_to_swap and not t.block_swap_h2d_only and t.h3_fused_backward_pass)
    if classic_staged and (
        t.h3_field_preservation_weight > 0
        or (t.h3_repair_reference is not None and (t.h3_repair_reference_weight > 0 or t.h3_repair_null_anchor_weight > 0))
    ):
        h3_error("h3_fused_backward_pass", "Classic block-swap staged objectives cannot use fused backward updates.")
    if t.h3_projection_scale is not None and (not math.isfinite(t.h3_projection_scale) or t.h3_projection_scale <= 0):
        h3_error("h3_projection_scale", "Projection scale must be finite and greater than zero.")
    if t.h3_projection_scale is not None and (
        t.h3_guidance_distillation_scale is not None
        or bool(t.h3_guidance_scale_range)
        or t.h3_rollout_supervision
        or t.h3_two_teacher_loss_weight > 0
    ):
        h3_error("h3_projection_scale", "Projection conflicts with another replacement objective.")
    replacements = sum(
        (
            t.h3_projection_scale is not None,
            t.h3_repair_reference is not None,
            t.h3_reamplify_scale is not None,
            getattr(t, "h3_teacher_matching", False),
            t.h3_sparse_teacher_only,
        )
    )
    if replacements > 1:
        h3_error("h3_projection_scale", "Choose only one H3 replacement objective.")
    if t.h3_projection_scale is not None and t.base_weights and not t.h3_base_weights_runtime_attach:
        h3_error("h3_projection_scale", "Projection requires the unmodified checkpoint; merged base weights are incompatible.")
    if t.h3_reamplify_after < 0 or not 0 < t.h3_reamplify_probability <= 1:
        h3_error("h3_reamplify_probability", "Re-amplification needs a non-negative boundary and probability in (0, 1].")
    if t.h3_reamplify_scale is not None:
        try:
            parse_reamplify_schedule(t.h3_reamplify_scale)
        except ValueError as error:
            h3_error("h3_reamplify_scale", str(error))
        reamplify_conflicts = (
            t.h3_guidance_distillation_scale is not None
            or bool(t.h3_guidance_scale_range)
            or t.h3_rollout_supervision
            or bool(getattr(t, "h3_teacher_matching", False))
            or t.h3_two_teacher_loss_weight > 0
            or t.h3_sparse_teacher_only
            or t.h3_caption_dropout_rate > 0
            or bool(t.base_weights and not t.h3_base_weights_runtime_attach)
        )
        if reamplify_conflicts:
            h3_error("h3_reamplify_scale", "Re-amplification conflicts with another replacement objective or merged base weights.")
        if t.network_module and t.network_module not in (
            "networks.lora_minimax_h3",
            "musubi_tuner.networks.lora_minimax_h3",
        ):
            h3_error("h3_reamplify_scale", "Re-amplification requires the stock MiniMax H3 LoRA network.")
        if any(
            item.strip().lower().startswith("sds=") and item.split("=", 1)[1].strip().lower() in ("true", "1")
            for item in network_args
        ):
            h3_error("h3_reamplify_scale", "Re-amplification does not support SDS-LoRA.")
    if t.h3_reamplify_scale is None and (t.h3_reamplify_after != 0 or t.h3_reamplify_probability != 1):
        h3_error("h3_reamplify_scale", "Re-amplification schedule controls require a scale.")
    if (
        t.h3_reamplify_scale is not None
        and t.h3_reamplify_after == 0
        and not (t.h3_overlay_weights or (t.h3_base_weights_runtime_attach and t.base_weights))
    ):
        h3_error("h3_reamplify_after", "A zero-step boundary requires an overlay or runtime-attached base weights.")
    if t.h3_reamplify_scale == "auto":
        if t.h3_reamplify_after <= 0 or not t.h3_validation_field_probe:
            h3_error("h3_reamplify_scale", "Automatic re-amplification requires a positive boundary and field probe.")
        if t.validation_min_timestep != 0 or t.validation_max_timestep != 1000:
            h3_error("h3_reamplify_scale", "Automatic re-amplification requires validation timesteps 0 through 1000.")
        if t.h3_validate_ema or (t.h3_overlay_weights and t.h3_validate_without_overlay):
            h3_error("h3_reamplify_scale", "Automatic re-amplification measures the live composed adapter.")
    inactive = t.h3_rollout_inactive_supervision != "off"
    if inactive and not t.h3_rollout_supervision:
        h3_error("h3_rollout_inactive_supervision", "Inactive supervision requires rollout supervision.")
    if not inactive and (t.h3_rollout_inactive_weight != 1 or t.h3_rollout_inactive_probability != 1):
        h3_error("h3_rollout_inactive_supervision", "Inactive rollout weight and probability require a supervision mode.")
    if t.h3_rollout_inactive_weight <= 0 or not 0 < t.h3_rollout_inactive_probability <= 1:
        h3_error("h3_rollout_inactive_weight", "Inactive rollout weight must be positive and probability in (0, 1].")
    match_controls = (
        t.h3_rollout_teacher_match_sigma_max != 0.75
        or t.h3_rollout_teacher_match_dc_weight != 1
        or t.h3_rollout_teacher_match_mag_weight != 1
        or t.h3_rollout_teacher_match_preservation_weight != 1
    )
    if match_controls and t.h3_rollout_inactive_supervision != "teacher_match":
        h3_error("h3_rollout_inactive_supervision", "Teacher-match controls require teacher_match supervision.")
    if t.h3_rollout_inactive_supervision == "teacher_match" and (
        not 0 <= t.h3_rollout_teacher_match_sigma_max <= 1
        or t.h3_rollout_teacher_match_dc_weight < 0
        or t.h3_rollout_teacher_match_mag_weight < 0
        or t.h3_rollout_teacher_match_preservation_weight <= 0
    ):
        h3_error("h3_rollout_teacher_match_sigma_max", "Teacher-match controls are outside their supported ranges.")
    if t.h3_rollout_inactive_supervision == "teacher_match" and (
        t.h3_guidance_distillation_scale is not None or bool(t.h3_guidance_scale_range)
    ):
        h3_error("h3_rollout_inactive_supervision", "Teacher-match supervision conflicts with guidance distillation.")
    if t.h3_rollout_inactive_supervision == "teacher_gap" and t.h3_adapter_prompt_only:
        h3_error("h3_rollout_inactive_supervision", "Teacher-gap supervision requires live prompt and empty branches.")
    if classic_staged and t.h3_rollout_supervision:
        h3_error("h3_fused_backward_pass", "Classic block-swap rollout staging cannot use fused backward updates.")
    if t.h3_teacher_ema_decay != 0 and not (0 < t.h3_teacher_ema_decay < 1 and inactive and t.h3_rollout_supervision):
        h3_error("h3_teacher_ema_decay", "Teacher EMA requires privileged inactive supervision and decay in (0, 1).")
    if t.h3_teacher_ema_decay != 0 and (
        (t.network_module and t.network_module not in ("networks.lora_minimax_h3", "musubi_tuner.networks.lora_minimax_h3"))
        or any(
            item.strip().lower().startswith("sds=") and item.split("=", 1)[1].strip().lower() in ("true", "1")
            for item in network_args
        )
    ):
        h3_error("h3_teacher_ema_decay", "Teacher EMA requires the stock non-SDS MiniMax H3 LoRA network.")
    if t.h3_base_weights_runtime_attach and not _has_text(t.base_weights):
        h3_error("h3_base_weights_runtime_attach", "Runtime base attachment requires at least one base-weight adapter.")
    if t.h3_base_weights_runtime_attach:
        base_weights = _normalized_cli_args(t.base_weights)
        multipliers = _normalized_cli_args(t.base_weights_multiplier)
        if len(multipliers) > len(base_weights):
            h3_error("base_weights_multiplier", "Runtime base multipliers cannot outnumber base-weight adapters.")
        try:
            if any(not math.isfinite(float(value)) for value in multipliers):
                raise ValueError
        except ValueError:
            h3_error("base_weights_multiplier", "Runtime base multipliers must be finite numbers.")
    if t.h3_sparse_router:
        if effective_training.h3_training_mode != "ref2va":
            h3_error("h3_sparse_router", "The learned sparse router requires Ref2VA training.")
        if t.h3_sparse_exact_blocks <= 0 or t.h3_sparse_temporal_radius < 0:
            h3_error("h3_sparse_exact_blocks", "Sparse exact blocks must be positive and temporal radius non-negative.")
        if t.h3_int8_attention != "off" or t.h3_checkpoint_keep != "none" or t.h3_varlen_padding or t.h3_guide_specs:
            h3_error(
                "h3_sparse_router",
                "The learned sparse router conflicts with attention, checkpoint, padding, or guide controls.",
            )
        if (
            t.h3_block_sparse_kv_fraction != 0
            or t.h3_block_sparse_threshold != 0
            or t.h3_block_sparse_start_block != 0
            or t.h3_block_sparse_block_shape is not None
        ):
            h3_error("h3_sparse_router", "The learned sparse router conflicts with fixed block-sparse attention controls.")
    if t.h3_sparse_teacher_loss_weight < 0:
        h3_error("h3_sparse_teacher_loss_weight", "Sparse-teacher loss weight must be non-negative.")
    if t.h3_sparse_teacher_loss_weight > 0 and not t.h3_sparse_router:
        h3_error("h3_sparse_teacher_loss_weight", "Sparse-teacher loss requires a learned sparse router.")
    if t.h3_sparse_teacher_only and t.h3_sparse_teacher_loss_weight <= 0:
        h3_error("h3_sparse_teacher_only", "Sparse-teacher-only mode requires a positive sparse-teacher loss.")
    if t.h3_sparse_teacher_eval_only and not t.h3_sparse_teacher_only:
        h3_error("h3_sparse_teacher_eval_only", "Sparse-teacher evaluation requires sparse-teacher-only mode.")
    if t.h3_sparse_teacher_budgets and t.h3_sparse_teacher_loss_weight <= 0:
        h3_error("h3_sparse_teacher_budgets", "Sparse-teacher budgets require a positive sparse-teacher loss.")
    if t.h3_sparse_teacher_budgets:
        try:
            budgets = tuple(int(piece.strip()) for piece in t.h3_sparse_teacher_budgets.split(",") if piece.strip())
            if not budgets or any(budget <= 0 for budget in budgets):
                raise ValueError
        except ValueError:
            h3_error("h3_sparse_teacher_budgets", "Sparse-teacher budgets must be positive comma-separated integers.")
    if t.h3_sparse_teacher_eval_only and (
        t.h3_guidance_distillation_scale is not None
        or bool(t.h3_guidance_scale_range)
        or t.h3_base_preservation_loss_weight > 0
        or t.h3_field_preservation_weight > 0
        or t.h3_dop_loss_weight > 0
        or t.h3_two_teacher_loss_weight > 0
        or t.h3_guidance_null_anchor_weight > 0
        or t.h3_rollout_supervision
        or t.h3_repair_reference is not None
        or t.crepa
    ):
        h3_error("h3_sparse_teacher_eval_only", "Sparse-teacher evaluation conflicts with other H3 objectives.")
    if t.h3_sparse_teacher_budget_offset < 0:
        h3_error("h3_sparse_teacher_budget_offset", "Sparse-teacher budget offset must be non-negative.")
    if t.h3_training_type == "learned_context" and any(
        getattr(t, field) != type(t).model_fields[field].default
        for field in new_float_controls
        + (
            "h3_field_preservation_steps",
            "h3_repair_reference",
            "h3_repair_scale",
            "h3_repair_caption_anchors",
            "h3_repair_sigma_weight",
            "h3_repair_target_multiplier",
            "h3_reamplify_scale",
            "h3_reamplify_after",
            "h3_rollout_inactive_supervision",
            "h3_base_weights_runtime_attach",
            "h3_sparse_router",
            "h3_sparse_exact_blocks",
            "h3_sparse_temporal_radius",
            "h3_sparse_data_path",
            "h3_sparse_teacher_only",
            "h3_sparse_teacher_eval_only",
            "h3_sparse_teacher_budgets",
            "h3_sparse_teacher_budget_offset",
        )
    ):
        h3_error("h3_training_type", "These H3 adapter objectives require LoRA training.")
    if t.h3_training_type == "learned_context":
        has_prompt_initializer = _has_text(t.h3_learned_context_init_prompt)
        has_checkpoint_initializer = _has_text(t.h3_learned_context_init)
        if has_prompt_initializer == has_checkpoint_initializer:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_learned_context_init_prompt",
                    "Choose exactly one learned-context initializer: a prompt or an existing context checkpoint.",
                    label="Learned Context Initializer",
                    page="training",
                )
            )
        if has_prompt_initializer:
            if not _has_text(config.caching.h3_text_encoder):
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_text_encoder",
                        "Prompt initialization requires a Qwen3-VL text encoder.",
                        label="H3 Text Encoder",
                        page="caching",
                    )
                )
            if config.caching.h3_text_encoder_blocks_to_stream and config.caching.h3_text_encoder_quantization in {
                "int8",
                "nf4",
            }:
                errors.append(
                    _make_issue(
                        "error",
                        "caching.h3_text_encoder_blocks_to_stream",
                        "Qwen block streaming supports BF16 and pre-quantized NVFP4/AWQ, not bitsandbytes INT8/NF4.",
                        label="H3 Text Encoder Blocks to Stream",
                        page="caching",
                    )
                )
        context_lr = float(t.h3_learned_context_learning_rate)
        if not math.isfinite(context_lr) or context_lr <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_learned_context_learning_rate",
                    "Learned-context learning rate must be finite and greater than zero.",
                    label="Learned Context Learning Rate",
                    page="training",
                )
            )
        if t.save_precision in {"fp16"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.save_precision",
                    "H3 learned contexts can be saved as BF16 or FP32, not FP16.",
                    label="Save Precision",
                    page="training",
                )
            )
    if t.split_attn:
        errors.append(
            _make_issue(
                "error",
                "training.split_attn",
                "MiniMax H3 training does not support split attention.",
                label="Split Attention",
                page="training",
            )
        )
    selected_attention_backends = sum(bool(value) for value in (t.sdpa, t.flash_attn, t.flash3, t.flash4))
    if selected_attention_backends > 1:
        errors.append(
            _make_issue(
                "error",
                "training.flash_attn",
                "Choose one H3 attention backend: SDPA or FlashAttention 2, 3, or 4.",
                label="H3 Attention Backend",
                page="training",
            )
        )
    if t.h3_fused_backward_pass and (t.optimizer_type or "").lower() != "adafactor":
        errors.append(
            _make_issue("error", "training.h3_fused_backward_pass", "H3 fused backward requires Adafactor.", page="training")
        )
    if t.h3_fused_backward_pass and t.max_grad_norm != 0:
        errors.append(
            _make_issue("error", "training.max_grad_norm", "H3 fused backward requires max grad norm 0.", page="training")
        )
    if t.h3_fused_backward_pass and (_accelerate_num_processes(t.accelerate_extra_args) or 1) != 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_fused_backward_pass",
                "H3 fused backward currently supports one process only.",
                page="training",
            )
        )
    if t.h3_adafactor_triton and not t.h3_fused_backward_pass:
        errors.append(
            _make_issue("error", "training.h3_adafactor_triton", "Triton Adafactor requires H3 fused backward.", page="training")
        )
    if t.int8_convrot_base and (t.fp8_base or t.fp8_scaled):
        message = "MiniMax H3 INT8 ConvRot and FP8 base loading are mutually exclusive."
        errors.append(
            _make_issue("error", "training.int8_convrot_base", message, label="Pruned INT8 ConvRot Base", page="training")
        )
        errors.append(_make_issue("error", "training.fp8_base", message, label="FP8 Base", page="training"))
    _validate_h3_objectives(config, effective_training, errors, warnings)
    if (t.h3_mask_mode != "off" or t.h3_mask_audio) and not (0 < t.h3_mask_min_fraction <= t.h3_mask_max_fraction <= 1):
        errors.append(
            _make_issue(
                "error",
                "training.h3_mask_min_fraction",
                "H3 mask fractions must satisfy 0 <= minimum <= maximum <= 1.",
                label="H3 Mask Fractions",
                page="training",
            )
        )
    if t.h3_keyframe_anchors and t.h3_keyframe_random_count:
        errors.append(
            _make_issue(
                "error",
                "training.h3_keyframe_random_count",
                "Choose explicit H3 keyframe anchors or a random count, not both.",
                label="H3 Keyframes",
                page="training",
            )
        )
    if t.h3_keyframe_random_count < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_keyframe_random_count",
                "H3 random keyframe count cannot be negative.",
                label="H3 Random Keyframes",
                page="training",
            )
        )
    guide_specs = getattr(t, "h3_guide_specs", "")
    keyframes = bool(t.h3_keyframe_anchors or t.h3_keyframe_random_count or guide_specs)
    if guide_specs:
        malformed = []
        for guide in guide_specs.split(";"):
            fields = [field.strip() for field in guide.split(":")]
            if len(fields) != 3 or any(not field.lstrip("-").isdigit() for field in fields):
                malformed.append(guide)
                continue
            _, video_length, audio_length = (int(field) for field in fields)
            if video_length < 0 or audio_length < 0 or not (video_length or audio_length):
                malformed.append(guide)
        if malformed:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_guide_specs",
                    "H3 guides must use START:VIDEO_LATENTS:AUDIO_LATENTS with non-negative, non-empty streams.",
                    label="H3 Guide Spans",
                    page="training",
                )
            )
        if effective_training.h3_training_mode == "fl2va":
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_training_mode",
                    "H3 video/audio guide spans require Ref2VA or Ref2VA-Omni training.",
                    label="H3 Training Mode",
                    page="training",
                )
            )
    extension = bool(t.h3_extension_video_frames or t.h3_extension_audio_latents)
    masking = bool(t.h3_mask_mode != "off" or t.h3_mask_audio)
    if keyframes and extension:
        errors.append(
            _make_issue(
                "error",
                "training.h3_keyframe_anchors",
                "H3 keyframes and extension both claim observed rows; enable only one.",
                label="H3 Conditioning",
                page="training",
            )
        )
    if keyframes and masking:
        errors.append(
            _make_issue(
                "error",
                "training.h3_keyframe_anchors",
                "H3 keyframes and masked conditioning both claim observed rows; enable only one.",
                label="H3 Conditioning",
                page="training",
            )
        )
    mask_probability = float(t.h3_mask_probability)
    extension_probability = float(t.h3_extension_probability)
    for value, field, label in (
        (mask_probability, "training.h3_mask_probability", "H3 Mask Probability"),
        (extension_probability, "training.h3_extension_probability", "H3 Extension Probability"),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            errors.append(_make_issue("error", field, f"{label} must be finite and lie in [0, 1].", label=label, page="training"))
    if mask_probability < 1.0 and not masking:
        errors.append(
            _make_issue(
                "error",
                "training.h3_mask_probability",
                "H3 mask probability requires a mask mode or masked audio.",
                label="H3 Mask Probability",
                page="training",
            )
        )
    if extension_probability < 1.0 and not extension:
        errors.append(
            _make_issue(
                "error",
                "training.h3_extension_probability",
                "H3 extension probability requires an extension context length.",
                label="H3 Extension Probability",
                page="training",
            )
        )
    if extension and masking:
        # They may share a run only when a per-step draw picks at most one.
        if mask_probability >= 1.0 and extension_probability >= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_extension_video_frames",
                    "H3 extension and masked conditioning both claim observed rows; enable only one.",
                    label="H3 Conditioning",
                    page="training",
                )
            )
        elif mask_probability + extension_probability > 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_mask_probability",
                    "H3 mask and extension probabilities select at most one recipe per step, so together they must not exceed 1.",
                    label="H3 Conditioning",
                    page="training",
                )
            )
    # Dataset-authored masks and the procedural modes are mutually exclusive:
    # the trainer refuses a config that declares one without the other.
    mask_rows = list(config.dataset.datasets or []) + list(config.dataset.validation_datasets or [])
    declared_masks = [e for e in mask_rows if getattr(e, "conditioning_mask_directory", "")]
    if t.h3_mask_mode == "dataset":
        uncovered = [
            e
            for e in mask_rows
            if e.type != "audio" and e.h3_target_modalities != "audio" and not getattr(e, "conditioning_mask_directory", "")
        ]
        if uncovered:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_mask_mode",
                    "H3 dataset mask mode needs a conditioning mask directory on every video or image dataset.",
                    label="H3 Mask Mode",
                    page="training",
                )
            )
    elif declared_masks:
        errors.append(
            _make_issue(
                "error",
                "training.h3_mask_mode",
                "The dataset declares conditioning masks; select the Dataset mask mode to use them.",
                label="H3 Mask Mode",
                page="training",
            )
        )
    if keyframes and effective_training.h3_training_mode not in ("fl2va", "ref2va", "ref2va_omni"):
        errors.append(
            _make_issue(
                "error",
                "training.h3_training_mode",
                "H3 keyframes require FL2VA or Ref2VA training mode.",
                label="H3 Training Mode",
                page="training",
            )
        )
    if (extension or masking) and effective_training.h3_training_mode not in ("fl2va", "ref2va", "ref2va_omni"):
        errors.append(
            _make_issue(
                "error",
                "training.h3_training_mode",
                "H3 extension and masked conditioning require FL2VA or Ref2VA training mode.",
                label="H3 Training Mode",
                page="training",
            )
        )
    if extension and effective_training.h3_training_mode in ("ref2va", "ref2va_omni") and t.h3_extension_route != "per_row_sigma":
        errors.append(
            _make_issue(
                "error",
                "training.h3_extension_route",
                "H3 Ref2VA extension requires the per_row_sigma route.",
                label="H3 Extension Route",
                page="training",
            )
        )
    if extension or masking:
        accepted_tasks = (
            {"t2va"}
            if effective_training.h3_training_mode == "fl2va"
            else {"ref2va", "ref2va_omni"}
            if effective_training.h3_training_mode in ("ref2va", "ref2va_omni")
            else set()
        )
        if accepted_tasks and effective_cache.task not in accepted_tasks:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_task",
                    "H3 extension and masked conditioning require a cache matching the selected training mode.",
                    label="H3 Conditioning Task",
                    page="caching",
                )
            )
    if t.h3_frame_sigma_jitter > 0 and (keyframes or extension or masking or t.h3_observed_modality is not None):
        errors.append(
            _make_issue(
                "error",
                "training.h3_frame_sigma_jitter",
                "H3 frame sigma jitter cannot be combined with observed-modality, extension, keyframe, or masked conditioning.",
                label="H3 Frame Sigma Jitter",
                page="training",
            )
        )
    if t.h3_frame_sigma_jitter > 0 and t.weighting_scheme in {"sigma_sqrt", "cosmap"}:
        errors.append(
            _make_issue(
                "error",
                "training.weighting_scheme",
                "H3 frame sigma jitter does not support per-frame sigma_sqrt or cosmap weighting.",
                label="H3 Weighting Scheme",
                page="training",
            )
        )
    if t.h3_sigma_sqrt_max_weight <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_sigma_sqrt_max_weight",
                "H3 sigma-sqrt maximum weight must be positive.",
                label="Sigma-sqrt Max Weight",
                page="training",
            )
        )
    if (t.h3_keyframe_anchors or t.h3_keyframe_random_count or guide_specs) and effective_cache.task not in (
        "t2va",
        "ref2va",
        "ref2va_omni",
    ):
        errors.append(
            _make_issue(
                "error",
                "caching.h3_task",
                "Custom H3 keyframe anchors require T2VA or Ref2VA caches.",
                label="H3 Conditioning Task",
                page="caching",
            )
        )
    if guide_specs and effective_cache.task not in ("ref2va", "ref2va_omni"):
        errors.append(
            _make_issue(
                "error",
                "caching.h3_task",
                "H3 video/audio guide spans require Ref2VA or Ref2VA-Omni caches.",
                label="H3 Conditioning Task",
                page="caching",
            )
        )
    if t.h3_adaln_rank is not None and t.h3_adaln_rank < 1:
        errors.append(
            _make_issue(
                "error",
                "training.h3_adaln_rank",
                "H3 AdaLN rank must be at least 1.",
                label="H3 AdaLN Rank",
                page="training",
            )
        )
    if t.h3_image_flow_shift is not None and t.h3_image_flow_shift <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_image_flow_shift",
                "H3 image flow shift must be positive.",
                label="H3 Image Flow Shift",
                page="training",
            )
        )
    for field, value, label in (
        ("h3_shift_video", t.h3_shift_video, "H3 Video Shift"),
        ("h3_shift_audio", t.h3_shift_audio, "H3 Audio Shift"),
    ):
        if not math.isfinite(float(value)) or not 0.01 <= float(value) <= 100.0:
            errors.append(
                _make_issue(
                    "error",
                    f"training.{field}",
                    f"{label} must be finite and lie in [0.01, 100].",
                    label=label,
                    page="training",
                )
            )
    if t.h3_extension_video_frames < 0 or t.h3_extension_audio_latents < 0:
        errors.append(
            _make_issue(
                "error",
                "training.h3_extension_video_frames",
                "H3 extension context lengths cannot be negative.",
                label="H3 Extension Context",
                page="training",
            )
        )
    if t.reference_image_short_edge < 32:
        errors.append(
            _make_issue(
                "error",
                "training.reference_image_short_edge",
                "H3 reference image short edge must be at least 32 pixels.",
                label="H3 Reference Short Edge",
                page="training",
            )
        )
    if t.reference_video_short_edge < 16 or t.reference_video_max_pixels < 256:
        errors.append(
            _make_issue(
                "error",
                "training.reference_video_short_edge",
                "H3 reference video sizing must use a short edge of at least 16 and at least 256 pixels.",
                label="H3 Reference Video Size",
                page="training",
            )
        )
    if t.h3_attn_auto_dispatch and not t.sdpa:
        errors.append(
            _make_issue(
                "error",
                "training.h3_attn_auto_dispatch",
                "H3 attention auto-dispatch requires SDPA.",
                label="H3 Attention Auto-dispatch",
                page="training",
            )
        )
    if t.h3_attn_autotune:
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_attn_autotune",
                    "H3 attention autotune requires SDPA.",
                    label="H3 Attention Autotune",
                    page="training",
                )
            )
        elif t.h3_attn_auto_dispatch:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_attn_autotune",
                    "H3 attention autotune already probes cuDNN; auto-dispatch is redundant with it.",
                    label="H3 Attention Autotune",
                    page="training",
                )
            )
    if t.blocks_to_swap is not None and t.blocks_to_swap < 0:
        errors.append(
            _make_issue(
                "error",
                "training.blocks_to_swap",
                "H3 blocks to swap cannot be negative.",
                label="Blocks to Swap",
                page="training",
            )
        )
    if t.h3_int8_attention != "off" and t.compile:
        errors.append(
            _make_issue(
                "error",
                "training.h3_int8_attention",
                "H3 INT8 attention cannot currently be combined with torch.compile.",
                label="H3 INT8 Attention",
                page="training",
            )
        )
    if t.h3_convrot_int8 and (t.fp8_base or t.fp8_scaled or t.int8_convrot_base):
        message = "Online H3 ConvRot INT8 requires the BF16 checkpoint and cannot be combined with FP8 or a pruned INT8 checkpoint."
        errors.append(_make_issue("error", "training.h3_convrot_int8", message, label="Online ConvRot INT8", page="training"))
    convrot_int8_active = t.h3_convrot_int8 or t.int8_convrot_base
    if t.h3_convrot_int8_bwd == "int8" and not convrot_int8_active:
        errors.append(
            _make_issue(
                "error",
                "training.h3_convrot_int8_bwd",
                "INT8 ConvRot backward requires online or pre-quantized ConvRot INT8 weights.",
                label="ConvRot Backward",
                page="training",
            )
        )
    if t.h3_convrot_int8_fwd == "bf16" and not convrot_int8_active:
        errors.append(
            _make_issue(
                "error",
                "training.h3_convrot_int8_fwd",
                "BF16 ConvRot forward requires online or pre-quantized ConvRot INT8 weights.",
                label="ConvRot Forward",
                page="training",
            )
        )
    if t.h3_convrot_int8_fwd == "bf16" and t.h3_convrot_int8_bwd == "int8":
        message = "BF16 ConvRot forward cannot be combined with INT8 ConvRot backward."
        errors.append(_make_issue("error", "training.h3_convrot_int8_fwd", message, label="ConvRot Forward", page="training"))
        errors.append(_make_issue("error", "training.h3_convrot_int8_bwd", message, label="ConvRot Backward", page="training"))
    if t.h3_convrot_int8_lora_fused and not (
        convrot_int8_active and t.h3_convrot_int8_fwd == "int8" and t.h3_convrot_int8_bwd == "int8"
    ):
        errors.append(
            _make_issue(
                "error",
                "training.h3_convrot_int8_lora_fused",
                "Fused ConvRot LoRA requires online or pre-quantized ConvRot weights with INT8 forward and backward.",
                label="Fused ConvRot LoRA",
                page="training",
            )
        )
    if t.h3_lora_fused_bf16 and t.h3_training_type == "learned_context":
        errors.append(
            _make_issue(
                "error",
                "training.h3_lora_fused_bf16",
                "Fused BF16 LoRA requires LoRA or slider training.",
                label="Fused BF16 LoRA",
                page="training",
            )
        )
    checkpoint_blocks = t.h3_gradient_checkpointing_blocks
    if checkpoint_blocks is not None:
        if not 0 <= checkpoint_blocks <= 50:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_blocks",
                    "H3 checkpointed blocks must be between 0 and 50.",
                    label="Checkpointed H3 Blocks",
                    page="training",
                )
            )
        if not t.gradient_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_blocks",
                    "Checkpointed H3 blocks requires gradient checkpointing.",
                    label="Checkpointed H3 Blocks",
                    page="training",
                )
            )
        if checkpoint_blocks < 50 and (t.blocks_to_swap or 0) > 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_blocks",
                    "Partial H3 gradient checkpointing cannot be combined with block swap.",
                    label="Checkpointed H3 Blocks",
                    page="training",
                )
            )
    if t.h3_gradient_checkpointing_swapped:
        if not t.gradient_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_swapped",
                    "Checkpointing swapped H3 blocks requires gradient checkpointing.",
                    label="Checkpoint Swapped H3 Blocks",
                    page="training",
                )
            )
        if not (t.blocks_to_swap or 0) > 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_swapped",
                    "Checkpointing swapped H3 blocks requires block swap.",
                    label="Checkpoint Swapped H3 Blocks",
                    page="training",
                )
            )
        if checkpoint_blocks is not None:
            errors.append(
                _make_issue(
                    "error",
                    "training.h3_gradient_checkpointing_swapped",
                    "Checkpointing swapped H3 blocks cannot be combined with an explicit checkpointed-block count.",
                    label="Checkpoint Swapped H3 Blocks",
                    page="training",
                )
            )
    if t.h3_gradient_checkpointing_cpu_offload_pin_memory and not (
        t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload
    ):
        errors.append(
            _make_issue(
                "error",
                "training.h3_gradient_checkpointing_cpu_offload_pin_memory",
                "Pinned H3 checkpoint offload requires gradient checkpointing and checkpoint CPU offload.",
                label="Pinned Checkpoint Offload",
                page="training",
            )
        )
    if t.h3_reusable_activation_offload and not (t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload):
        errors.append(
            _make_issue(
                "error",
                "training.h3_reusable_activation_offload",
                "Reusable H3 activation offload requires gradient checkpointing with CPU offload.",
                label="Reusable Activation Offload",
                page="training",
            )
        )
    if t.gradient_checkpointing_cpu_offload_dtype != "none":
        # Compression lives at the reusable offloader's pack/unpack boundary,
        # so the plain save-on-CPU path has no hook to apply it.
        if not (t.gradient_checkpointing and t.gradient_checkpointing_cpu_offload):
            errors.append(
                _make_issue(
                    "error",
                    "training.gradient_checkpointing_cpu_offload_dtype",
                    "Compressed checkpoint offload requires gradient checkpointing with CPU offload.",
                    label="Checkpoint Offload Dtype",
                    page="training",
                )
            )
        elif not t.h3_reusable_activation_offload:
            errors.append(
                _make_issue(
                    "error",
                    "training.gradient_checkpointing_cpu_offload_dtype",
                    "Compressed checkpoint offload requires reusable H3 activation offload.",
                    label="Checkpoint Offload Dtype",
                    page="training",
                )
            )
    if t.discrete_flow_shift != 1.0:
        errors.append(
            _make_issue(
                "error",
                "training.discrete_flow_shift",
                "H3 requires discrete flow shift 1.0; use H3 Video Shift and H3 Audio Shift for modality schedules.",
                label="Discrete Flow Shift",
                page="training",
            )
        )
    if t.min_timestep is not None and not 0 <= t.min_timestep <= 999:
        errors.append(
            _make_issue(
                "error",
                "training.min_timestep",
                "H3 minimum timestep must be between 0 and 999.",
                label="Minimum Timestep",
                page="training",
            )
        )
    if t.max_timestep is not None and not 1 <= t.max_timestep <= 1000:
        errors.append(
            _make_issue(
                "error",
                "training.max_timestep",
                "H3 maximum timestep must be between 1 and 1000.",
                label="Maximum Timestep",
                page="training",
            )
        )
    if t.min_timestep is not None and t.max_timestep is not None and t.min_timestep >= t.max_timestep:
        errors.append(
            _make_issue(
                "error",
                "training.max_timestep",
                "H3 maximum timestep must be greater than the minimum timestep.",
                label="Maximum Timestep",
                page="training",
            )
        )
    if t.num_timestep_buckets is not None and t.num_timestep_buckets < 2:
        errors.append(
            _make_issue(
                "error",
                "training.num_timestep_buckets",
                "H3 timestep bucketing requires at least 2 buckets.",
                label="Timestep Buckets",
                page="training",
            )
        )
    unsupported_quantization = (
        ("int8_base", "int8 Base"),
        ("int8_base_dynamic", "int8 Base (dynamic)"),
        ("int8_convrot_dynamic", "INT8 ConvRot (dynamic)"),
        ("nf4_base", "NF4 Base"),
        ("fp8_w8a8", "FP8 W8A8"),
        ("int4_convrot_base", "INT4 ConvRot Base"),
        ("int4_convrot_dynamic", "INT4 ConvRot (dynamic)"),
        ("w4a4g4", "W4A4G4"),
        ("w4a8", "W4A8"),
        ("w4a4g8", "W4A4G8"),
    )
    for field, label in unsupported_quantization:
        if getattr(t, field, False):
            errors.append(
                _make_issue(
                    "error",
                    f"training.{field}",
                    f"MiniMax H3 training does not support {label}.",
                    label=label,
                    page="training",
                )
            )
    _validate_sample_worker(t, errors, "training", "training")
    has_sample_prompts = _has_text(t.sample_prompts) or _has_text(t.sample_prompts_text)
    sampling_scheduled = bool(t.sample_at_first or t.sample_every_n_steps or t.sample_every_n_epochs)
    if has_sample_prompts and effective_training.h3_training_mode != "fl2va":
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "MiniMax H3 training-time sampling currently supports only FL2VA; use the Inference page for Ref2VA samples.",
                label="Sample Prompts",
                page="training",
            )
        )
    if sampling_scheduled and not has_sample_prompts:
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "MiniMax H3 training-time sampling requires a prompt file or prompts from the Samples page.",
                label="Sample Prompts",
                page="training",
            )
        )
    if has_sample_prompts:
        for field, label in (
            ("h3_text_encoder", "H3 Text Encoder"),
            ("h3_video_vae", "H3 Video VAE"),
            ("h3_audio_vae", "H3 Audio VAE"),
        ):
            if field != "h3_text_encoder" and t.h3_sample_vae_queue_dir.strip() and t.h3_training_mode == "fl2va":
                continue
            if not _has_text(getattr(config.caching, field)):
                errors.append(
                    _make_issue(
                        "error",
                        f"caching.{field}",
                        f"{label} is required for MiniMax H3 training-time sampling.",
                        label=label,
                        page="caching",
                    )
                )
    if gui_dataset_active and not config.dataset.datasets:
        errors.append(
            _make_issue(
                "error",
                "dataset.datasets",
                "Add at least one H3 training dataset or supply an external dataset or trainer TOML.",
                label="Training Datasets",
                page="dataset",
            )
        )
    for index, entry in enumerate(config.dataset.datasets if gui_dataset_active else ()):
        _validate_h3_dataset_entry(entry, index, errors=errors, warnings=warnings, one_frame=effective_training.one_frame)
        target_mode = "video" if entry.type == "image" else "audio" if entry.type == "audio" else entry.h3_target_modalities
        has_active_loss = (target_mode in {"av", "video"} and t.h3_video_loss_weight > 0) or (
            target_mode in {"av", "audio"} and t.h3_audio_loss_weight > 0
        )
        if not has_active_loss:
            errors.append(
                _make_issue(
                    "error",
                    f"dataset.datasets.{index}.h3_target_modalities",
                    f"Dataset {index + 1} targets {target_mode}, but its configured H3 modality loss weight is zero.",
                    label=f"Dataset {index + 1} Target Mode",
                    page="dataset",
                )
            )
    for index, entry in enumerate(config.dataset.validation_datasets):
        _validate_h3_dataset_entry(
            entry,
            index,
            errors=errors,
            warnings=warnings,
            collection="validation_datasets",
            one_frame=effective_training.one_frame,
        )
    validation_requested = bool(t.validate_at_start or t.validate_every_n_steps or t.validate_every_n_epochs)
    has_validation_config = bool(_has_text(t.validation_dataset_config) or config.dataset.validation_datasets)
    if validation_requested and not has_validation_config:
        errors.append(
            _make_issue(
                "error",
                "dataset.validation_datasets",
                "H3 validation requires a validation dataset row or an external validation dataset config.",
                label="Validation Datasets",
                page="dataset",
            )
        )
    if _has_text(t.validation_dataset_config) and not validation_requested:
        errors.append(
            _make_issue(
                "error",
                "training.validation_dataset_config",
                "H3 validation dataset config requires Validate at Start or a validation interval.",
                label="Validation Dataset Config",
                page="training",
            )
        )
    validation_options_changed = bool(
        t.validation_seed is not None
        or t.validation_timestep_bins != 4
        or t.validation_min_timestep != 0
        or t.validation_max_timestep != 1000
        or t.max_validation_items is not None
    )
    if validation_options_changed and not validation_requested:
        errors.append(
            _make_issue(
                "error",
                "training.validation_timestep_bins",
                "H3 validation options require Validate at Start or a validation interval.",
                label="Validation Options",
                page="training",
            )
        )
    if t.validate_every_n_steps is not None and t.validate_every_n_steps < 1:
        errors.append(
            _make_issue(
                "error",
                "training.validate_every_n_steps",
                "Validate Every N Steps must be at least 1.",
                label="Validation Step Interval",
                page="training",
            )
        )
    if t.validate_every_n_epochs is not None and t.validate_every_n_epochs < 1:
        errors.append(
            _make_issue(
                "error",
                "training.validate_every_n_epochs",
                "Validate Every N Epochs must be at least 1.",
                label="Validation Epoch Interval",
                page="training",
            )
        )
    if t.validation_timestep_bins < 1:
        errors.append(
            _make_issue(
                "error",
                "training.validation_timestep_bins",
                "Validation timestep bins must be at least 1.",
                label="Validation Timestep Bins",
                page="training",
            )
        )
    if not 0 <= t.validation_min_timestep < t.validation_max_timestep <= 1000:
        errors.append(
            _make_issue(
                "error",
                "training.validation_min_timestep",
                "Validation timestep range must satisfy 0 <= minimum < maximum <= 1000.",
                label="Validation Timestep Range",
                page="training",
            )
        )
    if t.max_validation_items is not None and t.max_validation_items < 1:
        errors.append(
            _make_issue(
                "error",
                "training.max_validation_items",
                "Maximum validation items must be at least 1.",
                label="Maximum Validation Items",
                page="training",
            )
        )
    return _build_report(errors, warnings)


def _validate_h3_full_finetune_config(config: ProjectConfig) -> dict[str, Any]:
    from musubi_tuner.gui_dashboard.h3_fft_advanced import (
        effective_h3_text_cache,
        h3_fft_parser,
        parse_h3_fft_advanced,
    )

    t = config.h3_full_finetune
    c = config.caching
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def error(field: str, message: str) -> None:
        errors.append(_make_issue("error", f"h3_full_finetune.{field}", message, page="full_finetune"))

    try:
        advanced_tokens, advanced = parse_h3_fft_advanced(t.h3_advanced_options)
    except (ValueError, RuntimeError) as exc:
        advanced_tokens, advanced = [], {}
        error("h3_advanced_options", f"Invalid dense H3 advanced options: {exc}")

    from musubi_tuner.gui_dashboard.h3_training_validation import validate_attention_cache, validate_dense_options, warn_plain_fp8

    warn_plain_fp8(t.h3_attention_kernel, warnings, "h3_full_finetune", "full_finetune")
    validate_dense_options(t, advanced, error)
    _validate_sample_worker(t, errors, "h3_full_finetune", "full_finetune")
    if not _has_text(t.h3_model):
        error("h3_model", "MiniMax H3 DiT checkpoint is required.")
    if not _has_text(t.output_dir):
        error("output_dir", "Output directory is required.")
    if not _has_text(t.output_name):
        error("output_name", "Output name is required.")
    use_shared_training = not _has_text(t.dataset_config)
    use_shared_validation = bool(t.validate_at_start or t.validate_every_n_steps) and not _has_text(t.validation_dataset_config)
    shared_rows = [
        *(config.dataset.datasets if use_shared_training else []),
        *(config.dataset.validation_datasets if use_shared_validation else []),
    ]
    if use_shared_training and not config.dataset.datasets:
        error("dataset_config", "Configure an H3 training dataset or provide a dataset config.")
    if use_shared_training:
        for index, entry in enumerate(config.dataset.datasets):
            _validate_h3_dataset_entry(entry, index, errors=errors, warnings=warnings, one_frame=t.h3_one_frame)
    if use_shared_validation:
        for index, entry in enumerate(config.dataset.validation_datasets):
            _validate_h3_dataset_entry(
                entry, index, errors=errors, warnings=warnings, collection="validation_datasets", one_frame=t.h3_one_frame
            )
            if entry.batch_size != 1:
                errors.append(
                    _make_issue(
                        "error",
                        f"dataset.validation_datasets[{index}].batch_size",
                        "H3 validation requires batch size 1.",
                        page="dataset",
                    )
                )
    effective_cache = None
    if use_shared_training or use_shared_validation:
        try:
            effective_cache = effective_h3_text_cache(c)
            if effective_cache._h3_gui_external_dataset:
                # The selected cache command targets a different dataset; its
                # options say nothing reliable about the GUI dataset's caches.
                effective_cache = None
        except (ValueError, argparse.ArgumentError) as exc:
            errors.append(
                _make_issue("error", "caching.cache_text_extra_args", f"Invalid text-cache options: {exc}", page="caching")
            )
    compatible_tasks = {"t2va", "i2va", "fl2va", "l2va"} if t.h3_training_mode == "fl2va" else {t.h3_training_mode}
    if shared_rows and effective_cache is not None and effective_cache.task not in compatible_tasks:
        errors.append(
            _make_issue(
                "error", "caching.h3_task", "H3 text-cache task is incompatible with the FFT training mode.", page="caching"
            )
        )
    if effective_cache is not None:
        identity = (
            ("h3_reference_route", advanced.get("h3_reference_route", "dual"), effective_cache.h3_reference_route),
            ("h3_max_caption_tokens", advanced.get("h3_max_caption_tokens", 0), effective_cache.h3_max_caption_tokens),
            (
                "h3_text_visual_max_pixels",
                advanced.get("h3_text_visual_max_pixels", effective_cache.h3_text_visual_max_pixels),
                effective_cache.h3_text_visual_max_pixels,
            ),
            (
                "h3_text_visual_max_tokens",
                advanced.get("h3_text_visual_max_tokens", effective_cache.h3_text_visual_max_tokens),
                effective_cache.h3_text_visual_max_tokens,
            ),
            ("reference_video_fps", c.h3_reference_video_fps, effective_cache.reference_video_fps),
        )
        for name, requested, cached in identity:
            if requested != cached:
                error("h3_advanced_options", f"FFT {name}={requested!r} must match the configured text cache ({cached!r}).")
    if advanced.get("h3_text_visual_max_pixels", c.h3_text_visual_max_pixels) < 0:
        error("h3_advanced_options", "H3 text visual max pixels must be non-negative.")
    if advanced.get("h3_text_visual_max_tokens", c.h3_text_visual_max_tokens) < 0:
        error("h3_advanced_options", "H3 text visual max tokens must be non-negative.")
    if shared_rows and effective_cache is not None and advanced.get("h3_caption_dropout_rate", 0) > 0:
        if not effective_cache.cache_guidance_empty:
            error("h3_advanced_options", "Caption dropout requires text caches with empty guidance conditioning.")
    if advanced.get("h3_adaln_rank") is not None and advanced["h3_adaln_rank"] < 1:
        error("h3_advanced_options", "H3 AdaLN rank must be at least one.")
    video_weight = advanced.get("h3_video_loss_weight", 1.0)
    audio_weight = advanced.get("h3_audio_loss_weight", 1.0)
    for row in shared_rows:
        target_mode = "video" if row.type == "image" else "audio" if row.type == "audio" else row.h3_target_modalities
        if not ((target_mode in {"av", "video"} and video_weight > 0) or (target_mode in {"av", "audio"} and audio_weight > 0)):
            error("h3_advanced_options", f"The {target_mode} dataset has no enabled modality loss.")
    mask_mode = advanced.get("h3_mask_mode", "off")
    if mask_mode == "dataset":
        if any(
            row.type != "audio"
            and row.h3_target_modalities != "audio"
            and row.directory.strip()
            and not row.conditioning_mask_directory.strip()
            and not row.jsonl_file.strip()
            for row in shared_rows
        ):
            error("h3_advanced_options", "Dataset mask mode needs a conditioning mask for every visual dataset.")
    elif any(_has_text(row.conditioning_mask_directory) for row in shared_rows):
        error("h3_advanced_options", "Datasets with conditioning masks require --h3_mask_mode dataset.")
    if advanced.get("h3_target_noise_coupling") == "shared" and use_shared_training:
        if not any(row.type == "image" and row.fp_1f_target_indices is not None for row in config.dataset.datasets):
            error("h3_advanced_options", "Shared target noise requires a training image dataset with target slot indices.")
    if advanced.get("h3_validation_field_probe"):
        if not (_has_text(t.validation_dataset_config) or (use_shared_validation and config.dataset.validation_datasets)):
            error("h3_advanced_options", "The field probe requires a validation dataset.")
        if not t.validate_at_start and not (t.resume.strip() or t.autoresume):
            error(
                "h3_advanced_options", "The dense field probe needs validation at step zero or a resume with its saved reference."
            )
        if use_shared_validation and effective_cache is not None and not effective_cache.cache_guidance_empty:
            error("h3_advanced_options", "The field probe needs text caches with empty guidance conditioning.")
    if not math.isfinite(t.learning_rate) or t.learning_rate <= 0:
        error("learning_rate", "Learning rate must be finite and greater than zero.")
    if t.max_train_steps < 1:
        error("max_train_steps", "Maximum training steps must be positive.")
    if t.lr_warmup_steps < 0:
        error("lr_warmup_steps", "Warmup steps must be non-negative.")
    if t.gradient_accumulation_steps < 1:
        error("gradient_accumulation_steps", "Gradient accumulation must be at least one.")
    if not t.full_bf16:
        error("full_bf16", "H3 full fine-tuning requires BF16 weights.")
    try:
        optimizer_args = (
            _normalized_cli_args(t.optimizer_args)
            if _has_text(t.optimizer_args)
            else ["scale_parameter=False", "relative_step=False", "warmup_init=False"]
        )
        if _has_text(t.optimizer_args):
            shlex.split(t.optimizer_args, posix=False)
        values = {}
        for item in optimizer_args:
            parts = item.split("=")
            if len(parts) != 2 or not parts[0]:
                raise ValueError("optimizer arguments must use key=value")
            values[parts[0]] = ast.literal_eval(parts[1])
    except (ValueError, SyntaxError) as exc:
        values = {}
        error("optimizer_args", f"Invalid optimizer arguments: {exc}")
    unsupported_args = set(values) - {
        "eps",
        "clip_threshold",
        "decay_rate",
        "beta1",
        "weight_decay",
        "scale_parameter",
        "relative_step",
        "warmup_init",
    }
    if unsupported_args:
        error("optimizer_args", f"Unsupported Adafactor arguments: {', '.join(sorted(unsupported_args))}.")
    if values and (
        values.get("scale_parameter") is not False
        or values.get("relative_step") is not False
        or values.get("warmup_init", False) is not False
    ):
        error("optimizer_args", "Manual-LR Adafactor requires scale_parameter=False, relative_step=False and warmup_init=False.")
    if t.h3_apollo_mini:
        if not t.adafactor_triton:
            error("h3_apollo_mini", "APOLLO-Mini requires Triton Adafactor.")
        try:
            valid_apollo = values.get("beta1") is None and float(values.get("weight_decay", 0)) == 0
        except (ValueError, TypeError):
            valid_apollo = False
        if not valid_apollo:
            error("optimizer_args", "APOLLO-Mini requires beta1=None and weight_decay=0.")
    if not 0 <= t.blocks_to_swap < 50:
        error("blocks_to_swap", "H3 blocks to swap must be between 0 and 49.")
    if t.block_swap_ring_size < 1:
        error("block_swap_ring_size", "Ring size must be at least one.")
    if t.block_swap_trainable_ring and not (t.blocks_to_swap > 0 and t.use_pinned_memory_for_block_swap):
        error("block_swap_trainable_ring", "A trainable ring requires swapped blocks and pinned memory.")
    if t.h3_defer_ring_writeback and not t.block_swap_trainable_ring:
        error("h3_defer_ring_writeback", "Deferred writeback requires the trainable ring.")
    if t.h3_split_trainable_ring and not (t.block_swap_trainable_ring and t.block_swap_ring_size == 3 and t.blocks_to_swap <= 47):
        error("h3_split_trainable_ring", "The split ring requires a trainable ring with three effective slots.")
    if t.block_swap_pin_pool_blocks < 1 or (t.block_swap_pin_pool_blocks > 1 and not t.block_swap_trainable_ring):
        error("block_swap_pin_pool_blocks", "The pinned pool must be at least one; values above one require the trainable ring.")
    if t.h3_short_batch_swap or t.h3_short_batch_max_latent_frames:
        if not (
            t.block_swap_trainable_ring
            and 0 < t.h3_short_batch_swap < t.blocks_to_swap
            and t.h3_short_batch_max_latent_frames > 0
            and t.gradient_accumulation_steps == 1
        ):
            error(
                "h3_short_batch_swap",
                "Short-batch swapping needs a smaller positive swap count, a positive frame limit, a ring, and accumulation 1.",
            )
    repeated = t.h3_multi_timestep_per_clip or t.h3_sequential_draws > 0
    if t.h3_sequential_draws == 1 or (t.h3_sequential_draws and t.block_swap_trainable_ring and t.block_swap_ring_size < 3):
        error("h3_sequential_draws", "Use at least two draws and at least three trainable ring slots.")
    if t.h3_pack_tokens and not t.h3_pack_clips:
        error("h3_pack_tokens", "Enable clip packing to set a token capacity.")
    if use_shared_training and t.h3_pack_clips and any(entry.batch_size < 2 for entry in config.dataset.datasets):
        error("h3_pack_clips", "Clip packing requires dataset batch size at least 2.")
    if t.h3_pack_clips and float(advanced.get("h3_caption_dropout_rate", 0.0) or 0.0) > 0:
        error("h3_pack_clips", "Clip packing requires --h3_caption_dropout_rate 0.")
    if t.h3_pack_clips and (
        advanced.get("h3_block_sparse_kv_fraction", 0) > 0
        or advanced.get("h3_block_sparse_threshold", 0) > 0
        or advanced.get("h3_sparse_router", False)
        or advanced.get("h3_sparse_teacher_loss_weight", 0) > 0
        or advanced.get("h3_miowtion_predictor", None)
        or advanced.get("h3_int8_attention", "off") == "train"
    ):
        error("h3_pack_clips", "Clip packing is incompatible with sparse attention and --h3_int8_attention train.")
    if t.h3_pack_clips and t.h3_attention_kernel != "default" and advanced.get("compile") and advanced.get("compile_fullgraph"):
        error("h3_attention_kernel", "Clip packing with SM120 FP8 attention cannot use fullgraph compilation.")
    if t.h3_pack_clips and repeated:
        error("h3_pack_clips", "Clip packing requires distinct clips.")
    if t.h3_block_stationary_batch:
        if t.h3_pack_clips or t.h3_sequential_draws or t.h3_multi_timestep_per_clip:
            error(
                "h3_block_stationary_batch",
                "Block-stationary batch cannot be combined with clip packing or repeated timesteps.",
            )
        if t.block_swap_trainable_ring and t.block_swap_ring_size < 3:
            error("block_swap_ring_size", "Block-stationary batch requires ring size >= 3 with trainable ring.")
    if (t.h3_pack_clips or t.h3_sequential_draws or t.h3_block_stationary_batch) and (
        t.h3_linear_cache_blocks
        or (t.h3_sequential_draws and advanced.get("h3_attention_cache_blocks", 0))
        or t.h3_checkpoint_keep != "none"
    ):
        error("h3_advanced_options", "Disable checkpoint retention and unsupported caches for grouped training.")
    if repeated and (t.h3_immiscible or t.gradient_accumulation_steps != 1):
        error("h3_multi_timestep_per_clip", "Two timesteps per clip require accumulation 1 and cannot use immiscible noise.")
    if use_shared_training and repeated and any(entry.batch_size != 1 for entry in config.dataset.datasets):
        error("h3_multi_timestep_per_clip", "Two timesteps per clip require dataset batch size 1.")
    if use_shared_training and t.h3_immiscible and any(entry.batch_size not in (1, 2) for entry in config.dataset.datasets):
        error("h3_immiscible", "Immiscible noise requires dataset batch size 1 or 2.")
    if (
        use_shared_training
        and (t.h3_immiscible or repeated or t.h3_pack_clips)
        and any(
            entry.type == "audio" or (entry.type != "image" and entry.h3_target_modalities == "audio")
            for entry in config.dataset.datasets
        )
    ):
        field = "h3_immiscible" if t.h3_immiscible else "h3_multi_timestep_per_clip" if repeated else "h3_pack_clips"
        error(field, "This option requires video latents.")
    if t.h3_attention_mxfp8 != "off" and t.h3_checkpoint_keep not in {"none", "attention"}:
        error("h3_checkpoint_keep", "MXFP8 attention supports checkpoint keep=none or attention.")
    if not 0 <= t.h3_quartet2_mxfp8_tail < 50:
        error("h3_quartet2_mxfp8_tail", "Quartet MXFP8 tail must be between 0 and 49 blocks.")
    if t.h3_quartet2_mxfp8_tail and not t.h3_quartet2_ffn:
        error("h3_quartet2_mxfp8_tail", "The MXFP8 tail requires Quartet-II FFN.")
    if t.h3_quartet2_mxfp8_tail and t.h3_quartet2_mxfp8_tail + t.h3_quartet2_bf16_tail >= 50:
        error("h3_quartet2_mxfp8_tail", "The two tails must leave at least one Quartet-II block.")
    if not 0 <= t.h3_quartet2_bf16_tail < 50:
        error("h3_quartet2_bf16_tail", "Quartet BF16 tail must be between 0 and 49 blocks.")
    if t.h3_quartet2_bf16_tail and not t.h3_quartet2_ffn:
        error("h3_quartet2_bf16_tail", "The BF16 tail requires Quartet-II FFN.")
    if t.h3_quartet2_ffn and t.h3_checkpoint_keep == "mlp":
        error("h3_checkpoint_keep", "Quartet-II FFN cannot use checkpoint keep=mlp.")
    for field in ("save_every_n_steps", "sample_every_n_steps", "validate_every_n_steps"):
        value = getattr(t, field)
        if value is not None and value < 1:
            error(field, "The interval must be positive.")
    if t.resume_from_huggingface and not _has_text(t.resume):
        error("resume", "A Hugging Face resume state requires a resume path.")
    if t.sample_every_n_steps and not _has_text(t.sample_prompts):
        error("sample_prompts", "Training-time sampling requires a prompt file.")
    if _has_text(t.sample_prompts):
        for field in ("h3_text_encoder", "h3_video_vae", "h3_audio_vae"):
            if field != "h3_text_encoder" and t.h3_sample_vae_queue_dir.strip() and t.h3_training_mode == "fl2va":
                continue
            if not _has_text(getattr(c, field)):
                errors.append(
                    _make_issue(
                        "error",
                        f"caching.{field}",
                        "This cached-model path is required for training-time sampling.",
                        page="caching",
                    )
                )
        if c.h3_text_encoder_blocks_to_stream and c.h3_text_encoder_quantization in {"int8", "nf4"}:
            errors.append(
                _make_issue(
                    "error",
                    "caching.h3_text_encoder_blocks_to_stream",
                    "Qwen block streaming cannot be combined with INT8/NF4.",
                    page="caching",
                )
            )
        if c.h3_nvfp4_scaled_mm and c.h3_text_encoder_quantization != "nvfp4_awq":
            errors.append(
                _make_issue(
                    "error", "caching.h3_nvfp4_scaled_mm", "NVFP4 scaled GEMM requires NVFP4/AWQ quantization.", page="caching"
                )
            )
    if (t.validate_at_start or t.validate_every_n_steps) and not (
        _has_text(t.validation_dataset_config) or config.dataset.validation_datasets
    ):
        error("validation_dataset_config", "Configure a validation dataset before scheduling validation.")
    if (
        advanced_tokens
        or bool(t.h3_freeze_params)
        or t.h3_linear_cache_blocks
        or t.h3_bf16_tma_dw
        or t.h3_quartet2_ffn
        or t.h3_attention_kernel != "default"
    ):
        # Run the dense trainer's CPU argument gates on the actual generated
        # command. Placeholder paths avoid writing dashboard dataset exports.
        from musubi_tuner.gui_dashboard.command_builder import build_full_finetune_cmd

        try:
            from musubi_tuner.minimax_h3_train import MiniMaxH3Trainer
        except Exception as exc:
            error("h3_advanced_options", f"Dense H3 trainer preflight unavailable ({type(exc).__name__}).")
            return _build_report(errors, warnings)

        shadow = config.model_copy(deep=True)
        # Avoid expanding rejected ranges or recompiling invalid patterns in the trainer.
        for issue in errors:
            if issue.get("field") in {"h3_full_finetune.h3_freeze_blocks", "h3_full_finetune.h3_freeze_params"}:
                setattr(shadow.h3_full_finetune, issue["field"].split(".")[-1], "")
        if use_shared_training:
            shadow.h3_full_finetune.dataset_config = "__h3_gui_training_dataset__.toml"
        if use_shared_validation and config.dataset.validation_datasets:
            shadow.h3_full_finetune.validation_dataset_config = "__h3_gui_validation_dataset__.toml"
        try:
            command = build_full_finetune_cmd(shadow)
            script = next(index for index, value in enumerate(command) if value.endswith("minimax_h3_train.py"))
            args = h3_fft_parser().parse_args(command[script + 1 :])
            validate_attention_cache(args, lambda _, message: error("h3_advanced_options", message))
            if args.h3_linear_cache_blocks and not args.gradient_checkpointing:
                error("h3_linear_cache_blocks", "Linear caching requires gradient checkpointing.")
            trainer = MiniMaxH3Trainer()
            trainer._validate_full_finetune_args(args)
            # The shared trainer opens validation TOML here. GUI validation
            # checks the selected source above; do not read remote or unwritten
            # dataset paths during this otherwise side-effect-free preflight.
            args.validation_dataset_config = None
            args.h3_validation_field_probe = False
            trainer.handle_model_specific_args(args)
        except (ValueError, TypeError, OSError, argparse.ArgumentError) as exc:
            field = "h3_advanced_options"
            if t.h3_freeze_params and "cannot freeze" in str(exc):
                field = "h3_freeze_params"
            elif not advanced_tokens:
                for flag in re.findall(r"--(\w+)", str(exc)):
                    if flag in type(t).model_fields:
                        field = flag
                        break
            existing = {issue["field"] for issue in errors if issue.get("field", "").startswith("h3_full_finetune.")}
            if field == "h3_advanced_options":
                report_error = bool(advanced_tokens) or not existing
            else:
                report_error = f"h3_full_finetune.{field}" not in existing
            if report_error:
                error(field, f"Dense H3 trainer preflight: {exc}")
    return _build_report(errors, warnings)
