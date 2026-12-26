from __future__ import annotations

import math
import shlex
from typing import Any

from musubi_tuner.gui_dashboard.project_schema import ProjectConfig

from .common import (
    _build_report,
    _effective_gemma_safetensors,
    _has_full_finetune_checkpoint,
    _has_text,
    _make_issue,
    _parse_remote_stage_specs,
    _resolve_project_path,
    _validate_extra_args,
    _validate_gemma_quantization_combo,
)
from .h3_training import _validate_h3_full_finetune_config


def validate_full_finetune_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate GUI full fine-tune config before launch."""
    if config.full_finetune.backend == "minimax_h3":
        return _validate_h3_full_finetune_config(config)
    t = config.full_finetune
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    _validate_extra_args(t.extra_args, "full_finetune.extra_args", errors)
    effective_gemma_safetensors = _effective_gemma_safetensors(t.gemma_safetensors, config.default_gemma_safetensors, t.gemma_root)

    if not _has_full_finetune_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "full_finetune.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="full_finetune",
            )
        )

    if t.log_with == "tensorboard" and not _has_text(t.logging_dir):
        errors.append(
            _make_issue(
                "error",
                "full_finetune.logging_dir",
                "Log Dir is required when Logger is set to TensorBoard.",
                label="Log Dir",
                page="full_finetune",
            )
        )

    _validate_gemma_quantization_combo(
        errors=errors,
        gemma_load_in_8bit=t.gemma_load_in_8bit,
        gemma_load_in_4bit=t.gemma_load_in_4bit,
        gemma_safetensors=effective_gemma_safetensors,
        field_prefix="full_finetune",
        page="full_finetune",
    )

    if t.full_fp16 and t.full_bf16:
        message = "Full FP16 and Full BF16 cannot be enabled together."
        errors.append(_make_issue("error", "full_finetune.full_fp16", message, label="Full FP16", page="full_finetune"))
        errors.append(_make_issue("error", "full_finetune.full_bf16", message, label="Full BF16", page="full_finetune"))

    if getattr(t, "ltx2_compile_inner_blocks", False):
        if not t.compile:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires torch.compile.",
                    label="Compile Inner LTX Blocks",
                    page="full_finetune",
                )
            )
        if t.blocks_to_swap not in (None, 0) or t.blockwise_checkpointing or t.gradient_checkpointing_cpu_offload:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_compile_inner_blocks",
                    "Compile inner LTX blocks requires resident weights and activations.",
                    label="Compile Inner LTX Blocks",
                    page="full_finetune",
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
                    "full_finetune.ltx2_bounded_activation_offload",
                    "Bounded Activation Offload configuration conflict: " + ", ".join(conflicts) + ".",
                    label="Bounded Activation Offload",
                    page="full_finetune",
                )
            )
        max_inflight = t.ltx2_activation_offload_max_inflight
        keep_trailing = t.ltx2_activation_offload_keep_trailing
        min_mb = t.ltx2_activation_offload_min_mb
        if max_inflight is not None and max_inflight < 1:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_max_inflight",
                    "Activation offload maximum in-flight calls must be at least 1.",
                    label="Activation Offload In-Flight Limit",
                    page="full_finetune",
                )
            )
        if keep_trailing is not None and keep_trailing < 0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_keep_trailing",
                    "Activation offload trailing block count cannot be negative.",
                    label="Activation Offload Trailing Blocks",
                    page="full_finetune",
                )
            )
        if min_mb is not None and min_mb < 0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_activation_offload_min_mb",
                    "Activation offload minimum size cannot be negative.",
                    label="Activation Offload Minimum Size",
                    page="full_finetune",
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
                "full_finetune.video_anchor_strength",
                "Video Anchor Strength must be a finite number in the inclusive range 0.0 to 1.0.",
                label="Video Anchor Strength",
                page="full_finetune",
            )
        )
    elif video_anchor_strength != 1.0 and not t.ltx2_graded_conditioning:
        errors.append(
            _make_issue(
                "error",
                "full_finetune.ltx2_graded_conditioning",
                "Enable Graded Conditioning to use Video Anchor Strength below 1.0.",
                label="Graded Conditioning",
                page="full_finetune",
            )
        )

    if t.ltx2_causal_temporal_attention:
        if t.ltx2_mode == "audio" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires a video training path.",
                    label="Causal Temporal Attention",
                    page="full_finetune",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_causal_temporal_attention",
                    "Causal Temporal Attention requires SDPA.",
                    label="Causal Temporal Attention",
                    page="full_finetune",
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
                "full_finetune.ltx2_soft_av_alignment_sigma",
                "Soft AV Alignment Sigma must be finite and greater than zero.",
                label="Soft AV Alignment Sigma",
                page="full_finetune",
            )
        )
    if t.ltx2_soft_av_alignment:
        if t.ltx2_mode != "av" or t.ltx2_audio_only_model:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires AV mode.",
                    label="Soft AV Alignment",
                    page="full_finetune",
                )
            )
        if not t.sdpa:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.ltx2_soft_av_alignment",
                    "Soft AV Alignment requires SDPA.",
                    label="Soft AV Alignment",
                    page="full_finetune",
                )
            )

    if getattr(t, "int8_weights_w8a8", False):
        if not getattr(t, "int8_weights", False):
            message = "Int8 W8A8 requires Int8 Weights."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(_make_issue("error", "full_finetune.int8_weights", message, label="Int8 Weights", page="full_finetune"))
        if int(getattr(t, "int8_weights_group_size", 0) or 0) != 0:
            message = "Int8 W8A8 requires Int8 Weights Group Size = 0."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.int8_weights_group_size",
                    message,
                    label="Int8 Weights Group Size",
                    page="full_finetune",
                )
            )
        if float(getattr(t, "int8_weights_sparse_ratio", 0.0) or 0.0) != 0.0:
            message = "Int8 W8A8 requires Int8 Weights Sparse Ratio = 0."
            errors.append(_make_issue("error", "full_finetune.int8_weights_w8a8", message, label="Int8 W8A8", page="full_finetune"))
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.int8_weights_sparse_ratio",
                    message,
                    label="Int8 Weights Sparse Ratio",
                    page="full_finetune",
                )
            )

    if t.qgalore_full_ft:
        opt = str(t.optimizer_type or "").lower()
        qgalore_aliases = {
            "",
            "qgalore",
            "q_galore",
            "qgaloreadamw8bit",
            "q_galore_adamw8bit",
            "q-galore-adamw8bit",
            "qapollo",
            "q_apollo",
            "qapollo_adamw",
            "qapolloadamw",
            "q_apollo_adamw",
            "apollo_torch.qapolloadamw",
            "apollo_torch.q_apollo.adamw",
        }
        if opt not in qgalore_aliases:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.optimizer_type",
                    "Quantized full fine-tuning requires optimizer type QGaLoreAdamW8bit or QAPOLLOAdamW.",
                    label="Optimizer",
                    page="full_finetune",
                )
            )
        if not t.fused_backward_pass:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.fused_backward_pass",
                    "Q-GaLore full fine-tuning requires fused backward.",
                    label="Fused Backward",
                    page="full_finetune",
                )
            )
        if float(t.max_grad_norm or 0.0) != 0.0:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.max_grad_norm",
                    "Q-GaLore fused backward requires Max Grad Norm = 0.",
                    label="Max Grad Norm",
                    page="full_finetune",
                )
            )
        if t.fp8_base or t.fp8_scaled:
            message = "Q-GaLore full fine-tuning cannot be combined with FP8 base/scaled loading."
            errors.append(_make_issue("error", "full_finetune.fp8_base", message, label="FP8 Base", page="full_finetune"))
            errors.append(_make_issue("error", "full_finetune.fp8_scaled", message, label="FP8 Scaled", page="full_finetune"))
        if t.nf4_base:
            errors.append(
                _make_issue(
                    "error",
                    "full_finetune.nf4_base",
                    "Q-GaLore full fine-tuning cannot be combined with NF4 base loading.",
                    label="NF4 Base",
                    page="full_finetune",
                )
            )

    return _build_report(errors, warnings)


def _has_remote_stage_server_checkpoint(config: ProjectConfig) -> bool:
    return _has_text(config.remote_stage_server.ltx2_checkpoint) or _has_text(config.default_ltx2_checkpoint)


def validate_remote_stage_server_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate the remote stage server launcher config."""
    r = config.remote_stage_server
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not _has_remote_stage_server_checkpoint(config):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.ltx2_checkpoint",
                "LTX-2 Checkpoint is required.",
                label="LTX-2 Checkpoint",
                page="training",
            )
        )

    if _has_text(r.ltx2_checkpoint):
        checkpoint_path = _resolve_project_path(config, r.ltx2_checkpoint)
        if checkpoint_path is not None and not checkpoint_path.exists():
            errors.append(
                _make_issue(
                    "error",
                    "remote_stage_server.ltx2_checkpoint",
                    f"LTX-2 Checkpoint file not found: {checkpoint_path}",
                    label="LTX-2 Checkpoint",
                    page="training",
                )
            )

    if not _has_text(r.bind):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.bind",
                "Bind host is required.",
                label="Bind",
                page="training",
            )
        )

    if not (0 < int(r.port) < 65536):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.port",
                "Port must be in 1..65535.",
                label="Port",
                page="training",
            )
        )

    if not _has_text(r.device):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.device",
                "Device is required.",
                label="Device",
                page="training",
            )
        )

    if r.split < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.split",
                "Split block index must be >= 0.",
                label="Split",
                page="training",
            )
        )
    if r.end != -1 and r.end <= r.split:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.end",
                "End block index must be greater than Split, or left at -1.",
                label="End",
                page="training",
            )
        )

    if r.stage_only_device_placement and r.full_model_device_placement:
        message = "Stage-only device placement and full-model device placement cannot both be enabled."
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.stage_only_device_placement",
                message,
                label="Stage Only Device Placement",
                page="training",
            )
        )
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.full_model_device_placement",
                message,
                label="Full Model Device Placement",
                page="training",
            )
        )

    if r.block_only_load and r.full_model_device_placement:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.block_only_load",
                "Block-only load is incompatible with full-model device placement.",
                label="Block Only Load",
                page="training",
            )
        )

    if not r.trainable and r.trainable_scope != "auto":
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.trainable_scope",
                "Trainable scope requires trainable mode.",
                label="Trainable Scope",
                page="training",
            )
        )

    if r.int8_block_size <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.int8_block_size",
                "Int8 block size must be greater than 0.",
                label="Int8 Block Size",
                page="training",
            )
        )

    if r.nf4_block_size <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.nf4_block_size",
                "NF4 block size must be greater than 0.",
                label="NF4 Block Size",
                page="training",
            )
        )

    if r.split_attn_chunk_size < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.split_attn_chunk_size",
                "Split-attention chunk size must be >= 0.",
                label="Split Attn Chunk Size",
                page="training",
            )
        )

    if r.ffn_chunk_size < 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.ffn_chunk_size",
                "FFN chunk size must be >= 0.",
                label="FFN Chunk Size",
                page="training",
            )
        )

    if r.network_lr is not None and r.network_lr <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.network_lr",
                "Network learning rate must be greater than 0.",
                label="Network LR",
                page="training",
            )
        )

    if r.learning_rate is not None and r.learning_rate <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.learning_rate",
                "Learning rate must be greater than 0.",
                label="Learning Rate",
                page="training",
            )
        )

    return _build_report(errors, warnings)


def validate_remote_stage_launcher_config(config: ProjectConfig) -> dict[str, Any]:
    """Validate the master-side SSH orchestration config."""
    launcher = config.remote_stage_launcher
    server = config.remote_stage_server
    training = config.training
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not training.ltx2_remote_stage:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_remote_stage",
                "Enable Remote Stage before launching remote slaves.",
                label="Remote Stage",
                page="training",
            )
        )

    if not _has_text(launcher.remote_root):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.remote_root",
                "Remote root path is required.",
                label="Remote Root",
                page="training",
            )
        )

    if not _has_text(launcher.remote_python):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.remote_python",
                "Remote Python executable is required.",
                label="Remote Python",
                page="training",
            )
        )

    if not (0 < int(launcher.ssh_port) < 65536):
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ssh_port",
                "SSH port must be in 1..65535.",
                label="SSH Port",
                page="training",
            )
        )

    if launcher.ready_timeout <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ready_timeout",
                "Ready timeout must be greater than 0.",
                label="Ready Timeout",
                page="training",
            )
        )

    if launcher.ready_poll_interval <= 0:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_launcher.ready_poll_interval",
                "Ready poll interval must be greater than 0.",
                label="Ready Poll Interval",
                page="training",
            )
        )

    if server.bind in {"127.0.0.1", "localhost", "::1"}:
        errors.append(
            _make_issue(
                "error",
                "remote_stage_server.bind",
                "Remote stage servers are bound to loopback only; remote orchestration will not be reachable from other machines.",
                label="Bind",
                page="training",
            )
        )

    try:
        specs, specs_error = _parse_remote_stage_specs(training.ltx2_remote_stage_specs)
    except Exception as exc:
        errors.append(
            _make_issue(
                "error",
                "training.ltx2_remote_stage_specs",
                str(exc),
                label="Remote Stage Specs",
                page="training",
            )
        )
        specs = []
    else:
        if specs_error is not None:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_specs",
                    specs_error,
                    label="Remote Stage Specs",
                    page="training",
                )
            )
        elif not specs and training.ltx2_remote_stage_split < 0:
            errors.append(
                _make_issue(
                    "error",
                    "training.ltx2_remote_stage_split",
                    "Set either Remote Stage Specs or a single remote stage split before launching slaves.",
                    label="Remote Stage Split",
                    page="training",
                )
            )
        else:
            for idx, spec in enumerate(specs):
                host = spec[0]
                if host in {"127.0.0.1", "localhost", "::1"}:
                    errors.append(
                        _make_issue(
                            "error",
                            "training.ltx2_remote_stage_specs",
                            f"Remote stage spec {idx} targets loopback host {host!r}; use the machine's reachable LAN address or DNS name.",
                            label="Remote Stage Specs",
                            page="training",
                        )
                    )
                    break

    if launcher.ssh_extra_args:
        try:
            shlex.split(launcher.ssh_extra_args, posix=False)
        except ValueError as exc:
            errors.append(
                _make_issue(
                    "error",
                    "remote_stage_launcher.ssh_extra_args",
                    f"Invalid SSH extra args: {exc}",
                    label="SSH Extra Args",
                    page="training",
                )
            )

    return _build_report(errors, warnings)
