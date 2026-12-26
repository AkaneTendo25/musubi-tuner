from __future__ import annotations

import math
import re
from typing import Any

from musubi_tuner.gui_dashboard.cli_defaults import get_ltx2_training_network_module_default
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.modules.group_lr_args import parse_group_lr_scheduler_args

from .common import (
    _accelerate_num_processes,
    _build_report,
    _effective_gemma_safetensors,
    _has_inline_training_sample_prompts,
    _has_text,
    _has_training_checkpoint,
    _has_training_gemma_source,
    _make_issue,
    _parse_csv_ints,
    _parse_remote_stage_specs,
    _resolve_project_path,
    _split_cli_args,
    _validate_dataset_entry,
    _validate_gemma_quantization_combo,
    _validate_generated_av_metrics,
)

try:
    from musubi_tuner.ltx2_av_cross_grad_surgery import parse_av_cross_grad_surgery_args
except ModuleNotFoundError:  # LTX-2 is optional on the minimax-h3 branch.

    def parse_av_cross_grad_surgery_args(*args, **kwargs):
        del args, kwargs
        return None


def _validate_ltx2_training(config: ProjectConfig, errors, warnings) -> dict[str, Any]:
    t = config.training
    _validate_generated_av_metrics(t, page="training", errors=errors)
    if _has_text(getattr(t, "lr_group_scheduler_args", "")):
        try:
            parse_group_lr_scheduler_args(_split_cli_args(t.lr_group_scheduler_args))
        except (TypeError, ValueError, re.error) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    f"Per-group LR scheduler rules are invalid: {exc}",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
        optimizer_type = str(t.optimizer_type or "").lower()
        if optimizer_type.endswith("schedulefree") or optimizer_type in {"automagic", "automagic3", "automagicv3"}:
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    "Per-group LR schedulers cannot be combined with a schedule-free optimizer.",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
        if bool(getattr(t, "ltx2_remote_stage", False)):
            errors.append(
                _make_issue(
                    "error",
                    "training.lr_group_scheduler_args",
                    "Per-group LR schedulers are not supported with remote-stage training.",
                    label="Per-Group LR Schedulers",
                    page="training",
                )
            )
    modality_control_names = [
        f"{modality}_{suffix}"
        for modality in ("video", "audio", "cross_modal")
        for suffix in ("rank_dropout", "module_dropout", "max_grad_norm", "weight_decay")
    ]
    active_modality_controls = [name for name in modality_control_names if getattr(t, name, None) is not None]
    for name in active_modality_controls:
        value = float(getattr(t, name))
        is_dropout = name.endswith(("rank_dropout", "module_dropout"))
        valid = math.isfinite(value) and (0.0 <= value < 1.0 if is_dropout else value >= 0.0)
        if not valid:
            expected = "finite and in [0, 1)" if is_dropout else "finite and non-negative"
            errors.append(
                _make_issue(
                    "error",
                    f"training.{name}",
                    f"{name.replace('_', ' ').title()} must be {expected}.",
                    label=name.replace("_", " ").title(),
                    page="training",
                )
            )
    if active_modality_controls and "lycoris" in str(getattr(t, "network_module", "") or "").lower():
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_controls[0]}",
                "Per-modality dropout and optimizer controls require the built-in LTX LoRA network.",
                label="Per-Modality Optimization",
                page="training",
            )
        )
    active_modality_clip = [name for name in active_modality_controls if name.endswith("max_grad_norm")]
    if active_modality_clip and bool(getattr(t, "ltx2_model_parallel", False)):
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_clip[0]}",
                "Per-modality gradient clipping is not supported with model parallel training.",
                label="Per-Modality Gradient Clipping",
                page="training",
            )
        )
    active_modality_optimizer = [name for name in active_modality_controls if name.endswith(("max_grad_norm", "weight_decay"))]
    if active_modality_optimizer and bool(getattr(t, "ltx2_remote_stage", False)):
        errors.append(
            _make_issue(
                "error",
                f"training.{active_modality_optimizer[0]}",
                "Per-modality clipping and weight decay are not supported with remote-stage training.",
                label="Per-Modality Optimizer Controls",
                page="training",
            )
        )
    effective_gemma_safetensors = _effective_gemma_safetensors(t.gemma_safetensors, config.default_gemma_safetensors, t.gemma_root)

    if not _has_training_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="training",
            )
        )

    if t.log_with == "tensorboard" and not _has_text(t.logging_dir):
        errors.append(
            _make_issue(
                "error",
                "training.logging_dir",
                "Log Dir is required when Logger is set to TensorBoard.",
                label="Log Dir",
                page="training",
            )
        )

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=t.gemma_load_in_8bit,
        gemma_load_in_4bit=t.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="training",
        page="training",
    )

    if t.full_fp16 and t.full_bf16:
        message = "Full FP16 and Full BF16 cannot be enabled together."
        errors.append(_make_issue("error", "training.full_fp16", message, label="Full FP16", page="training"))
        errors.append(_make_issue("error", "training.full_bf16", message, label="Full BF16", page="training"))

    if t.fp8_w8a8 and not t.fp8_scaled:
        message = "W8A8 requires FP8 Scaled."
        errors.append(_make_issue("error", "training.fp8_w8a8", message, label="W8A8", page="training"))
        errors.append(_make_issue("error", "training.fp8_scaled", message, label="FP8 Scaled", page="training"))
    if t.fp8_w8a8 and not t.fp8_base:
        message = "W8A8 requires FP8 Base."
        errors.append(_make_issue("error", "training.fp8_w8a8", message, label="W8A8", page="training"))
        errors.append(_make_issue("error", "training.fp8_base", message, label="FP8 Base", page="training"))

    if t.loftq_init and not t.nf4_base:
        message = "LoftQ Init requires NF4 Base."
        errors.append(_make_issue("error", "training.loftq_init", message, label="LoftQ Init", page="training"))
        errors.append(_make_issue("error", "training.nf4_base", message, label="NF4 Base", page="training"))

    _quantized_base_modes = [
        ("training.int8_base", getattr(t, "int8_base", False), "int8 Base"),
        ("training.int8_base_dynamic", getattr(t, "int8_base_dynamic", False), "int8 Base (dynamic)"),
        ("training.int8_convrot_base", getattr(t, "int8_convrot_base", False), "Pruned INT8 ConvRot Base"),
        ("training.int8_convrot_dynamic", getattr(t, "int8_convrot_dynamic", False), "INT8 ConvRot (dynamic)"),
        ("training.w4a4g4", getattr(t, "w4a4g4", False), "W4A4G4"),
        ("training.w4a8", getattr(t, "w4a8", False), "W4A8"),
        ("training.w4a4g8", getattr(t, "w4a4g8", False), "W4A4G8"),
    ]
    _enabled_quantized_base_modes = [mode for mode in _quantized_base_modes if mode[1]]
    if len(_enabled_quantized_base_modes) > 1:
        message = "Only one quantized base mode can be enabled."
        for field, _enabled, label in _enabled_quantized_base_modes:
            errors.append(_make_issue("error", field, message, label=label, page="training"))
    if len(_enabled_quantized_base_modes) == 1:
        _quantized_field, _enabled, _quantized_label = _enabled_quantized_base_modes[0]
        for _conf_field, _conf_val, _conf_label in (
            ("training.fp8_base", t.fp8_base, "FP8 Base"),
            ("training.fp8_scaled", t.fp8_scaled, "FP8 Scaled"),
            ("training.nf4_base", t.nf4_base, "NF4 Base"),
        ):
            if _conf_val:
                message = f"{_quantized_label} is mutually exclusive with {_conf_label}."
                errors.append(_make_issue("error", _quantized_field, message, label=_quantized_label, page="training"))
                errors.append(_make_issue("error", _conf_field, message, label=_conf_label, page="training"))
    _int4_scale_refine_steps = int(getattr(t, "int4_convrot_scale_refine_steps", 0) or 0)
    if _int4_scale_refine_steps < 0:
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_scale_refine_steps",
                "INT4 scale refinement steps must be zero or greater.",
                label="INT4 Scale Refine Steps",
                page="training",
            )
        )
    elif _int4_scale_refine_steps and not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_scale_refine_steps",
                "INT4 scale refinement requires a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                label="INT4 Scale Refine Steps",
                page="training",
            )
        )
    _int4_group_scales = int(getattr(t, "int4_convrot_group_scales", 0) or 0)
    if _int4_group_scales < 0 or (
        _int4_group_scales and (_int4_group_scales < 16 or _int4_group_scales & (_int4_group_scales - 1))
    ):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_scales",
                "INT4 group scales must be 0/off or a power of two of at least 16.",
                label="INT4 Group Scales",
                page="training",
            )
        )
    elif _int4_group_scales and not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_scales",
                "INT4 group scales require a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                label="INT4 Group Scales",
                page="training",
            )
        )
    if getattr(t, "int4_convrot_group_ratio_q8", False) and not _int4_group_scales:
        errors.append(
            _make_issue(
                "error",
                "training.int4_convrot_group_ratio_q8",
                "INT4 Q8.8 group-ratio storage requires INT4 group scales.",
                label="INT4 Q8.8 Group Ratios",
                page="training",
            )
        )
    _int4_compare_raw = str(getattr(t, "int4_convrot_compare_group_scales", "") or "").strip()
    if _int4_compare_raw:
        try:
            _int4_compare_values = [int(part.strip()) for part in _int4_compare_raw.replace(";", ",").split(",") if part.strip()]
        except ValueError:
            _int4_compare_values = []
        _int4_compare_invalid = not _int4_compare_values or any(
            value < 0 or (value and (value < 16 or value & (value - 1))) for value in _int4_compare_values
        )
        if _int4_compare_invalid:
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 comparison sizes must be a comma-separated list of 0 or powers of two of at least 16.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
        if not (getattr(t, "w4a4g4", False) or getattr(t, "w4a8", False) or getattr(t, "w4a4g8", False)):
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 group-scale comparison requires a dynamic W4A4G4, W4A8, or W4A4G8 base mode.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
        if not getattr(t, "int4_convrot_quality_report", ""):
            errors.append(
                _make_issue(
                    "error",
                    "training.int4_convrot_compare_group_scales",
                    "INT4 group-scale comparison requires an INT4 quality report path.",
                    label="INT4 Group-Scale Comparison",
                    page="training",
                )
            )
    if getattr(t, "convrot_policy", "") and not (
        getattr(t, "int8_convrot_base", False)
        or getattr(t, "int8_convrot_dynamic", False)
        or getattr(t, "w4a4g4", False)
        or getattr(t, "w4a8", False)
        or getattr(t, "w4a4g8", False)
    ):
        errors.append(
            _make_issue(
                "error",
                "training.convrot_policy",
                "ConvRot Policy requires an INT8 or INT4 ConvRot base mode.",
                label="ConvRot Policy",
                page="training",
            )
        )

    network_module = t.network_module or get_ltx2_training_network_module_default()
    lycoris_requested = (
        "lycoris" in network_module.lower()
        or bool(getattr(t, "lycoris_config", ""))
        or bool(getattr(t, "lycoris_algo", ""))
        or getattr(t, "lycoris_factor", None) is not None
        or getattr(t, "lycoris_conv_dim", None) is not None
        or getattr(t, "lycoris_conv_alpha", None) is not None
        or getattr(t, "lycoris_dropout", None) is not None
        or str(getattr(t, "lora_target_preset", "") or "").lower() == "lycoris"
    )

    if t.use_dora:
        if network_module in {"networks.loha", "lycoris.kohya"} or lycoris_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_dora",
                    "DoRA/DokR is currently available only with the native LoRA or native LoKr backend.",
                    label="DoRA/DokR",
                    page="training",
                )
            )

    if t.use_dora_oft:
        if network_module in {"networks.loha", "lycoris.kohya"} or lycoris_requested:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_dora_oft",
                    "DoRA-OFT/DoKr-OFT is currently available only with the native LoRA or native LoKr backend.",
                    label="DoRA-OFT/DoKr-OFT",
                    page="training",
                )
            )
        if t.use_dora:
            message = "DoRA/DokR and DoRA-OFT/DoKr-OFT cannot be enabled together."
            errors.append(_make_issue("error", "training.use_dora", message, label="DoRA/DokR", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if t.adaptive_rank:
            message = "Adaptive rank is not supported with DoRA-OFT/DoKr-OFT."
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
            errors.append(_make_issue("error", "training.adaptive_rank", message, label="Adaptive Rank", page="training"))

    if getattr(t, "use_oft", False):
        # Plain OFT is honored only by the native LoRA backend. The LoKr backend
        # ignores use_oft and exposes OFT only through DoKr-OFT (use_dora_oft).
        if lycoris_requested or network_module not in {
            "networks.lora",
            "networks.lora_ltx2",
            "musubi_tuner.networks.lora",
            "musubi_tuner.networks.lora_ltx2",
        }:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_oft",
                    "OFT is currently available only with the native LoRA backend. Use DoRA-OFT/DoKr-OFT for the LoKr backend.",
                    label="OFT",
                    page="training",
                )
            )
        if t.use_dora_oft:
            message = "OFT and DoRA-OFT/DoKr-OFT cannot be enabled together."
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if t.use_dora:
            message = "OFT and DoRA/DokR cannot be enabled together."
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
            errors.append(_make_issue("error", "training.use_dora", message, label="DoRA/DokR", page="training"))

    if getattr(t, "use_rslora", False):
        if t.use_dora_oft:
            message = "rsLoRA is not supported with DoRA-OFT/DoKr-OFT."
            errors.append(_make_issue("error", "training.use_rslora", message, label="rsLoRA", page="training"))
            errors.append(_make_issue("error", "training.use_dora_oft", message, label="DoRA-OFT/DoKr-OFT", page="training"))
        if getattr(t, "use_oft", False):
            message = "rsLoRA is not supported with OFT."
            errors.append(_make_issue("error", "training.use_rslora", message, label="rsLoRA", page="training"))
            errors.append(_make_issue("error", "training.use_oft", message, label="OFT", page="training"))
        if lycoris_requested or network_module not in {
            "networks.lora",
            "networks.lora_ltx2",
            "musubi_tuner.networks.lora",
            "musubi_tuner.networks.lora_ltx2",
        }:
            errors.append(
                _make_issue(
                    "error",
                    "training.use_rslora",
                    "rsLoRA is currently available only with the native LoRA backend.",
                    label="rsLoRA",
                    page="training",
                )
            )

    if getattr(t, "lycoris_factor", None) is not None and t.lycoris_factor <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_factor",
                "LyCORIS factor must be greater than 0.",
                label="LyCORIS Factor",
                page="training",
            )
        )
    if getattr(t, "lycoris_conv_dim", None) is not None and t.lycoris_conv_dim <= 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_conv_dim",
                "LyCORIS conv dim must be greater than 0.",
                label="LyCORIS Conv Dim",
                page="training",
            )
        )
    if getattr(t, "lycoris_conv_alpha", None) is not None and t.lycoris_conv_alpha < 0:
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_conv_alpha",
                "LyCORIS conv alpha cannot be negative.",
                label="LyCORIS Conv Alpha",
                page="training",
            )
        )
    if getattr(t, "lycoris_dropout", None) is not None and not (0 <= t.lycoris_dropout <= 1):
        errors.append(
            _make_issue(
                "error",
                "training.lycoris_dropout",
                "LyCORIS dropout must be between 0 and 1.",
                label="LyCORIS Dropout",
                page="training",
            )
        )

    if t.blockwise_checkpointing:
        warnings.append(
            _make_issue(
                "warning",
                "training.blockwise_checkpointing",
                "Blockwise checkpointing checkpoints blocks individually and reloads state during backward. On the 832x480x49 video dataset, peak VRAM is typically 4-6 GiB with --blocks_to_swap 47.",
                label="Blockwise Checkpointing",
                page="training",
            )
        )

    if t.block_swap_h2d_only:
        if t.blocks_to_swap in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_h2d_only",
                    "H2D-only block swap requires Blocks To Swap to be greater than 0.",
                    label="H2D-only Block Swap",
                    page="training",
                )
            )
        if not (t.gradient_checkpointing or t.blockwise_checkpointing):
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_h2d_only",
                    "H2D-only block swap requires gradient checkpointing for training.",
                    label="H2D-only Block Swap",
                    page="training",
                )
            )
        if t.block_swap_ring_size < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.block_swap_ring_size",
                    "Block swap ring size must be at least 1.",
                    label="Block Swap Ring Size",
                    page="training",
                )
            )

    if getattr(t, "ltx2_compile_inner_blocks", False):
        if not t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires torch.compile.",
                    label="Compile Inner LTX Blocks",
                    page="training",
                )
            )
        if t.blocks_to_swap not in (None, 0) or t.blockwise_checkpointing or t.gradient_checkpointing_cpu_offload:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires resident weights and activations.",
                    label="Compile Inner LTX Blocks",
                    page="training",
                )
            )

    if getattr(t, "ltx2_bounded_activation_offload", False):
        conflicts = []
        if not t.gradient_checkpointing:
            conflicts.append("Gradient Checkpointing must be enabled")
        if t.gradient_checkpointing_cpu_offload:
            conflicts.append("Checkpoint CPU Offload")
        if t.blockwise_checkpointing:
            conflicts.append("Blockwise Checkpointing")
        if t.ltx2_partial_gradient_checkpointing:
            conflicts.append("Partial Gradient Checkpointing")
        if t.compile:
            conflicts.append("torch.compile")
        if t.ltx2_model_parallel:
            conflicts.append("Model Parallel")
        if t.ltx2_remote_stage:
            conflicts.append("Remote Stage")
        if conflicts:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_bounded_activation_offload",
                    "Bounded Activation Offload configuration conflict: " + ", ".join(conflicts) + ".",
                    label="Bounded Activation Offload",
                    page="training",
                )
            )
        max_inflight = t.ltx2_activation_offload_max_inflight
        keep_trailing = t.ltx2_activation_offload_keep_trailing
        min_mb = t.ltx2_activation_offload_min_mb
        if max_inflight is not None and max_inflight < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_max_inflight",
                    "Activation offload maximum in-flight calls must be at least 1.",
                    label="Activation Offload In-Flight Limit",
                    page="training",
                )
            )
        if keep_trailing is not None and keep_trailing < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_keep_trailing",
                    "Activation offload trailing block count cannot be negative.",
                    label="Activation Offload Trailing Blocks",
                    page="training",
                )
            )
        if min_mb is not None and min_mb < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_activation_offload_min_mb",
                    "Activation offload minimum size cannot be negative.",
                    label="Activation Offload Minimum Size",
                    page="training",
                )
            )

    try:
        video_anchor_strength = float(t.video_anchor_strength)
    except (TypeError, ValueError):
        video_anchor_strength = float("nan")
    if not math.isfinite(video_anchor_strength) or not 0.0 <= video_anchor_strength <= 1.0:
        errors.append(
            _make_issue(
                "error",
                "training.video_anchor_strength",
                "Video Anchor Strength must be a finite number in the inclusive range 0.0 to 1.0.",
                label="Video Anchor Strength",
                page="conditioning",
            )
        )
    elif video_anchor_strength != 1.0 and not t.ltx2_graded_conditioning:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_graded_conditioning",
                "Enable Graded Conditioning to use Video Anchor Strength below 1.0.",
                label="Graded Conditioning",
                page="conditioning",
            )
        )

    if t.ltx2_causal_temporal_attention:
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires a video training path.",
                    label="Causal Temporal Attention",
                    page="conditioning",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires SDPA.",
                    label="Causal Temporal Attention",
                    page="conditioning",
                )
            )

    try:
        soft_av_sigma = float(t.ltx2_soft_av_alignment_sigma)
    except (TypeError, ValueError):
        soft_av_sigma = float("nan")
    if not math.isfinite(soft_av_sigma) or soft_av_sigma <= 0.0:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_soft_av_alignment_sigma",
                "Soft AV Alignment Sigma must be finite and greater than zero.",
                label="Soft AV Alignment Sigma",
                page="conditioning",
            )
        )
    if t.ltx2_soft_av_alignment:
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires AV mode.",
                    label="Soft AV Alignment",
                    page="conditioning",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires SDPA.",
                    label="Soft AV Alignment",
                    page="conditioning",
                )
            )

    if t.ltx2_model_parallel:
        if t.ltx2_remote_stage:
            message = "LTX2 Model Parallel and LTX2 Remote Stage cannot be enabled together."
            errors.append(_make_issue("error", "training.ltx2_model_parallel", message, label="Model Parallel", page="training"))
            errors.append(_make_issue("error", "training.ltx2_remote_stage", message, label="Remote Stage", page="training"))

        if t.blocks_to_swap not in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.blocks_to_swap",
                    "LTX2 Model Parallel is incompatible with block swapping.",
                    label="Blocks To Swap",
                    page="training",
                )
            )
        if t.blockwise_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.blockwise_checkpointing",
                    "LTX2 Model Parallel is not compatible with blockwise checkpointing yet.",
                    label="Blockwise Checkpointing",
                    page="training",
                )
            )
        if t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.compile",
                    "LTX2 Model Parallel is not compatible with torch.compile yet.",
                    label="Compile",
                    page="training",
                )
            )

        accelerate_args = _split_cli_args(t.accelerate_extra_args)
        if "--multi_gpu" in accelerate_args:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel is single-process; remove --multi_gpu from Accelerate Extra Args.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        num_processes = _accelerate_num_processes(t.accelerate_extra_args)
        if num_processes is not None and num_processes != 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel requires Accelerate --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        elif num_processes is None:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.accelerate_extra_args",
                    "LTX2 Model Parallel should be launched with --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )

        device_ids = _parse_csv_ints(t.ltx2_model_parallel_devices)
        if device_ids is None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_model_parallel_devices",
                    "Model Parallel Devices must be a comma-separated integer list.",
                    label="Model Parallel Devices",
                    page="training",
                )
            )
        elif device_ids:
            if len(device_ids) < 2:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_devices",
                        "LTX2 Model Parallel requires at least two CUDA devices.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )
            if len(set(device_ids)) != len(device_ids):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_devices",
                        "Model Parallel Devices must be unique.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )
            if device_ids[0] != 0:
                warnings.append(
                    _make_issue(
                        "warning",
                        "training.ltx2_model_parallel_devices",
                        "The first model-parallel device should usually be 0 after CUDA_VISIBLE_DEVICES remapping.",
                        label="Model Parallel Devices",
                        page="training",
                    )
                )

        split_points = _parse_csv_ints(t.ltx2_model_parallel_splits)
        if split_points is None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_model_parallel_splits",
                    "Model Parallel Splits must be a comma-separated integer list.",
                    label="Model Parallel Splits",
                    page="training",
                )
            )
        elif split_points:
            if split_points != sorted(split_points) or len(set(split_points)) != len(split_points):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must be strictly increasing.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )
            if split_points[0] <= 0 or split_points[-1] >= 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must be inside the LTX2 transformer block range 1..47.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )
            if device_ids and len(split_points) != len(device_ids) - 1:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_model_parallel_splits",
                        "Model Parallel Splits must contain one fewer value than Model Parallel Devices.",
                        label="Model Parallel Splits",
                        page="training",
                    )
                )

        if t.ltx2_mp_profile_log_every <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_mp_profile_log_every",
                    "Model-parallel profile log interval must be greater than 0.",
                    label="MP Profile Log Every",
                    page="training",
                )
            )
        if t.ltx2_mp_int8_block_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_mp_int8_block_size",
                    "Model-parallel codec block size must be greater than 0.",
                    label="MP Codec Block Size",
                    page="training",
                )
            )

    if t.ltx2_remote_stage:
        if t.blocks_to_swap not in (None, 0):
            errors.append(
                _make_issue(
                    "error",
                    "training.blocks_to_swap",
                    "LTX2 Remote Stage is incompatible with block swapping.",
                    label="Blocks To Swap",
                    page="training",
                )
            )
        if t.blockwise_checkpointing:
            errors.append(
                _make_issue(
                    "error",
                    "training.blockwise_checkpointing",
                    "LTX2 Remote Stage is not compatible with blockwise checkpointing yet.",
                    label="Blockwise Checkpointing",
                    page="training",
                )
            )
        if t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "training.compile",
                    "LTX2 Remote Stage is not compatible with torch.compile yet.",
                    label="Compile",
                    page="training",
                )
            )

        accelerate_args = _split_cli_args(t.accelerate_extra_args)
        if "--multi_gpu" in accelerate_args:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage is single-process; remove --multi_gpu from Accelerate Extra Args.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        num_processes = _accelerate_num_processes(t.accelerate_extra_args)
        if num_processes is not None and num_processes != 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage requires Accelerate --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )
        elif num_processes is None:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.accelerate_extra_args",
                    "LTX2 Remote Stage should be launched with --num_processes 1.",
                    label="Accelerate Extra Args",
                    page="training",
                )
            )

        specs, specs_error = _parse_remote_stage_specs(t.ltx2_remote_stage_specs)
        if specs_error:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_specs",
                    specs_error,
                    label="Remote Stage Specs",
                    page="training",
                )
            )
        elif specs:
            first_start = specs[0][2]
            last_end = specs[-1][3]
            if first_start < 0 or last_end > 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_specs",
                        "Remote Stage Specs block ranges must stay inside 0..48 for LTX-2.",
                        label="Remote Stage Specs",
                        page="training",
                    )
                )
            if last_end != 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_specs",
                        "Remote Stage Specs must currently cover the suffix through block 48.",
                        label="Remote Stage Specs",
                        page="training",
                    )
                )
        else:
            if not _has_text(t.ltx2_remote_stage_host):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_host",
                        "Remote Stage Host is required when specs are empty.",
                        label="Remote Stage Host",
                        page="training",
                    )
                )
            if not (0 < int(t.ltx2_remote_stage_port) < 65536):
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_port",
                        "Remote Stage Port must be in 1..65535.",
                        label="Remote Stage Port",
                        page="training",
                    )
                )
            if t.ltx2_remote_stage_split < 0 or t.ltx2_remote_stage_split >= 48:
                errors.append(
                    _make_issue(
                        "error",
                        "training.ltx2_remote_stage_split",
                        "Remote Stage Split must be a block index in 0..47.",
                        label="Remote Stage Split",
                        page="training",
                    )
                )

        if t.ltx2_remote_stage_timeout <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_timeout",
                    "Remote Stage Timeout must be greater than 0.",
                    label="Remote Stage Timeout",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_int8_block_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_int8_block_size",
                    "Remote Stage codec block size must be greater than 0.",
                    label="Remote Stage Codec Block Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_metadata_cache_size <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_metadata_cache_size",
                    "Remote Stage Metadata Cache Size must be greater than 0.",
                    label="Remote Metadata Cache Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_aq_cache_size < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_aq_cache_size",
                    "Remote Stage AQ Cache Size must be >= 0.",
                    label="Remote AQ Cache Size",
                    page="training",
                )
            )
        if t.ltx2_remote_stage_trainable_scope != "auto" and not t.ltx2_remote_stage_trainable:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_trainable_scope",
                    "Remote Stage Trainable Scope requires Remote Stage Trainable.",
                    label="Remote Trainable Scope",
                    page="training",
                )
            )

    if t.awq_calibration and not t.nf4_base:
        message = "AWQ Calibration requires NF4 Base."
        errors.append(_make_issue("error", "training.awq_calibration", message, label="AWQ Calibration", page="training"))
        errors.append(_make_issue("error", "training.nf4_base", message, label="NF4 Base", page="training"))

    if t.av_cross_grad_surgery:
        if t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery requires LTX2 Mode = av.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        if t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery requires a video+audio transformer, not Audio-only Model.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        if t.ltx2_remote_stage:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery",
                    "AV Cross Grad Surgery is not supported with Remote Stage.",
                    label="AV Cross Grad Surgery",
                    page="training",
                )
            )
        try:
            parse_av_cross_grad_surgery_args(_split_cli_args(t.av_cross_grad_surgery_args), total_layers=48)
        except (TypeError, ValueError) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_cross_grad_surgery_args",
                    f"AV Cross Grad Surgery Args are invalid: {exc}",
                    label="AV Cross Grad Surgery Args",
                    page="training",
                )
            )

    if t.av_attention_loss_weighting:
        if t.ltx2_mode != "av":
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_weighting",
                    "AV Attention Loss Weighting requires LTX2 Mode = av.",
                    label="AV Attention Loss Weighting",
                    page="training",
                )
            )
        if t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_weighting",
                    "AV Attention Loss Weighting requires a video+audio transformer, not Audio-only Model.",
                    label="AV Attention Loss Weighting",
                    page="training",
                )
            )
        if t.av_attention_loss_max < 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_max",
                    "AV Attention Loss Max must be >= 1.0.",
                    label="AV Attention Loss Max",
                    page="training",
                )
            )
        if t.av_attention_loss_warmup_steps < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_attention_loss_warmup_steps",
                    "AV Attention Loss Warmup Steps must be >= 0.",
                    label="AV Attention Loss Warmup",
                    page="training",
                )
            )

    if t.av_curriculum_mode != "none":
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    "AV Curriculum requires LTX2 Mode = av and a joint video+audio transformer.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )
        if t.av_curriculum_interval_steps <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_interval_steps",
                    "AV Curriculum Interval Steps must be greater than 0.",
                    label="AV Curriculum Interval",
                    page="techniques",
                )
            )
        if t.av_curriculum_mode == "two_stage":
            if t.av_curriculum_stage1_steps <= 0:
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage1_steps",
                        "Two-stage AV Curriculum requires Stage 1 Steps greater than 0.",
                        label="AV Curriculum Stage 1 Steps",
                        page="techniques",
                    )
                )
            if t.av_curriculum_stage1_policy == t.av_curriculum_stage2_policy:
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage2_policy",
                        "Two-stage AV Curriculum requires different stage policies.",
                        label="AV Curriculum Stage 2 Policy",
                        page="techniques",
                    )
                )
            covered_policies = {t.av_curriculum_stage1_policy, t.av_curriculum_stage2_policy}
            if not (
                ("video" in covered_policies or "joint" in covered_policies)
                and ("audio" in covered_policies or "joint" in covered_policies)
            ):
                errors.append(
                    _make_issue(
                        "error",
                        "training.av_curriculum_stage2_policy",
                        "Two-stage AV Curriculum policies must collectively train video and audio.",
                        label="AV Curriculum Stage 2 Policy",
                        page="techniques",
                    )
                )
        conflicts = []
        inferred_ic_strategy = t.ic_lora_strategy
        if inferred_ic_strategy == "auto" and t.lora_target_preset in {
            "v2v",
            "audio_ref_ic",
            "av_ic",
            "video_ref_only_av",
        }:
            inferred_ic_strategy = t.lora_target_preset
        if inferred_ic_strategy not in {"auto", "none"}:
            conflicts.append("IC-LoRA")
        if t.ltx2_train_direction != "joint":
            conflicts.append("Directional Training")
        if t.audio_loss_balance_mode != "none":
            conflicts.append("Audio Loss Balance")
        if t.modality_freeze_check_interval > 0:
            conflicts.append("Modality Freeze")
        if t.audio_silence_regularizer:
            conflicts.append("Audio Silence Regularizer")
        if t.self_flow:
            conflicts.append("Self-Flow")
        if t.crepa:
            conflicts.append("CREPA")
        if t.cts_lambda_video_driven > 0 or t.cts_lambda_audio_driven > 0:
            conflicts.append("Cross-Task Synergy")
        if conflicts:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    f"AV Curriculum cannot be combined with: {', '.join(conflicts)}.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )
        if t.video_loss_weight <= 0 or t.audio_loss_weight <= 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.av_curriculum_mode",
                    "AV Curriculum requires positive Video Loss Weight and Audio Loss Weight.",
                    label="AV Curriculum",
                    page="techniques",
                )
            )

    if t.differential_guidance:
        try:
            from musubi_tuner.differential_guidance import DifferentialGuidanceConfig

            DifferentialGuidanceConfig.from_args(t)
        except (TypeError, ValueError) as exc:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    str(exc),
                    label="Differential Guidance",
                    page="techniques",
                )
            )
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    "Differential Guidance requires a video/main prediction loss and cannot be used with audio-only training.",
                    label="Differential Guidance",
                    page="techniques",
                )
            )
        if t.hfato:
            errors.append(
                _make_issue(
                    "error",
                    "training.differential_guidance",
                    "Differential Guidance cannot be combined with HFATO because HFATO replaces the video target loss.",
                    label="Differential Guidance",
                    page="techniques",
                )
            )

    if t.keyframe_endpoint_training:
        keyframe_probs = [
            ("training.keyframe_first_frame_p", "Keyframe First Frame Probability", t.keyframe_first_frame_p),
            ("training.keyframe_last_frame_p", "Keyframe Last Frame Probability", t.keyframe_last_frame_p),
            ("training.keyframe_random_interior_p", "Keyframe Random Interior Probability", t.keyframe_random_interior_p),
        ]
        parsed_keyframe_probs: list[float] = []
        for field, label, raw_value in keyframe_probs:
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                value = float("nan")
            parsed_keyframe_probs.append(value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                errors.append(
                    _make_issue(
                        "error",
                        field,
                        f"{label} must be a finite number in the inclusive range 0.0 to 1.0.",
                        label=label,
                        page="conditioning",
                    )
                )
        try:
            keyframe_max_random_interior = int(t.keyframe_max_random_interior)
        except (TypeError, ValueError):
            keyframe_max_random_interior = -1
        if keyframe_max_random_interior < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.keyframe_max_random_interior",
                    "Keyframe Max Random Interior must be at least 0.",
                    label="Keyframe Max Random Interior",
                    page="conditioning",
                )
            )
        if parsed_keyframe_probs == [0.0, 0.0, 0.0]:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.keyframe_endpoint_training",
                    "Endpoint Keyframe Training is enabled, but all keyframe probabilities are 0.",
                    label="Endpoint Keyframe Training",
                    page="conditioning",
                )
            )

    if t.video_anchor_training:
        try:
            video_anchor_probability = float(t.video_anchor_probability)
        except (TypeError, ValueError):
            video_anchor_probability = float("nan")
        if not math.isfinite(video_anchor_probability) or not 0.0 <= video_anchor_probability <= 1.0:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_probability",
                    "Video Anchor Probability must be a finite number in the inclusive range 0.0 to 1.0.",
                    label="Video Anchor Probability",
                    page="techniques",
                )
            )
        try:
            video_anchor_count = int(t.video_anchor_count)
        except (TypeError, ValueError):
            video_anchor_count = -1
        if video_anchor_count < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_count",
                    "Video Anchor Count must be at least 0.",
                    label="Video Anchor Count",
                    page="techniques",
                )
            )
        if str(t.video_anchor_strategy or "endpoints_random") == "random" and video_anchor_count < 1:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_count",
                    "Video Anchor Count must be at least 1 when Video Anchor Strategy is random.",
                    label="Video Anchor Count",
                    page="techniques",
                )
            )
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "training.video_anchor_training",
                    "Video Anchor Training requires a video-target training path and cannot be used with audio-only training.",
                    label="Video Anchor Training",
                    page="techniques",
                )
            )

    if not t.save_every_n_steps and not t.save_every_n_epochs:
        warnings.append(
            _make_issue(
                "warning",
                "training.save_every_n_epochs",
                "No checkpoint save frequency is set. Set Save Every N Epochs or Save Every N Steps to make checkpoint output explicit.",
                label="Checkpoint Save Frequency",
                page="training",
            )
        )

    if t.sample_two_stage and not (_has_text(t.spatial_upsampler_path) or _has_text(getattr(t, "temporal_upsampler_path", ""))):
        errors.append(
            _make_issue(
                "error",
                "training.spatial_upsampler_path",
                "Spatial or Temporal Upsampler Path is required when Two-Stage sampling is enabled.",
                label="Upsampler Path",
                page="training",
            )
        )

    sampling_enabled = bool(t.sample_at_first or t.sample_every_n_steps or t.sample_every_n_epochs)
    has_inline_sample_prompts = _has_inline_training_sample_prompts(config)
    has_sample_prompt_source = _has_text(t.sample_prompts) or has_inline_sample_prompts

    if sampling_enabled and not has_sample_prompt_source:
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "Define sample prompts on the Samples page or set Sample Prompts File when training sampling is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    if t.use_precached_sample_prompts and not has_sample_prompt_source:
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                "Define sample prompts on the Samples page or set Sample Prompts File when Precached sample prompts is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    sample_prompts_path = _resolve_project_path(config, t.sample_prompts)
    if sample_prompts_path is not None and not sample_prompts_path.exists():
        errors.append(
            _make_issue(
                "error",
                "training.sample_prompts",
                f"Sample Prompts file not found: {sample_prompts_path}",
                label="Sample Prompts",
                page="training",
            )
        )

    if sampling_enabled and not t.use_precached_sample_prompts and not _has_training_gemma_source(config):
        message = "Gemma Root or Gemma Safetensors is required for non-precached sample prompts."
        errors.append(_make_issue("error", "training.gemma_root", message, label="Gemma Root", page="training"))
        errors.append(_make_issue("error", "training.gemma_safetensors", message, label="Gemma Safetensors", page="training"))

    if has_sample_prompt_source and not sampling_enabled:
        warnings.append(
            _make_issue(
                "warning",
                "training.sample_prompts",
                "Sample Prompts are defined, but no sampling trigger is enabled.",
                label="Sample Prompts",
                page="training",
            )
        )

    if t.validate_every_n_steps or t.validate_every_n_epochs:
        if not config.dataset.validation_datasets:
            warnings.append(
                _make_issue(
                    "warning",
                    "dataset.validation_datasets",
                    "Validation frequency is set, but no validation datasets are configured.",
                    label="Validation Datasets",
                    page="dataset",
                )
            )

    if t.model_type != "minimax_h3" and _has_text(t.dataset_manifest):
        if config.dataset.datasets:
            warnings.append(
                _make_issue(
                    "warning",
                    "training.dataset_manifest",
                    "Dataset Manifest is set, so training datasets from the Dataset page will be ignored.",
                    label="Dataset Manifest",
                    page="training",
                )
            )
    else:
        if not config.dataset.datasets:
            errors.append(
                _make_issue(
                    "error",
                    "dataset.datasets",
                    "Add at least one training dataset or set Dataset Manifest.",
                    label="Training Datasets",
                    page="dataset",
                )
            )
        for index, entry in enumerate(config.dataset.datasets):
            _validate_dataset_entry(entry, index, errors=errors, warnings=warnings)

    return _build_report(errors, warnings)
